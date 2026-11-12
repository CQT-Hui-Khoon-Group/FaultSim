////////////////////////////////////////////////////////////
/// @file test_channel_composition.cpp
/// @brief Compares ordered channel composition and signed-decomposition costs.
///
/// Checks ordered Pauli transfer matrix (PTM) composition at explicit child infidelities and compares
/// its signed-decomposition cost with separately decomposed channels. Cancellation
/// cases verify that composition can reduce negativity without changing the map.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Noise/Channel/ScaledComposition.hpp>

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <test_paths.hpp>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values that differ from their expected value only by double-precision rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values whose computation accumulates rounding over many floating-point operations.
////////////////////////////////////////////////////////////
constexpr double ACCUMULATED_ROUNDING_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Primal and dual feasibility tolerance of the minimum-L1 linear program.
////////////////////////////////////////////////////////////
constexpr double LINEAR_PROGRAM_SOLVER_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for the normalization and reconstruction of linear-program decompositions and for
///        comparing the L1 norms of repeated decompositions.
////////////////////////////////////////////////////////////
constexpr double LINEAR_PROGRAM_RECONSTRUCTION_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Slack allowed when the minimum-L1 norm is compared with the norm of the proxy distribution.
////////////////////////////////////////////////////////////
constexpr double L1_COMPARISON_SLACK = 1e-7;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for reconstructing a composite PTM from its proxy distribution.
////////////////////////////////////////////////////////////
constexpr double PROXY_RECONSTRUCTION_TOLERANCE = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Smallest PTM difference that counts as a change caused by reversing the composition order.
////////////////////////////////////////////////////////////
constexpr double ORDER_DIFFERENCE_THRESHOLD = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Magnitude below which a quasi-distribution coefficient counts as zero.
////////////////////////////////////////////////////////////
constexpr double ZERO_COEFFICIENT_THRESHOLD = 1e-14;

////////////////////////////////////////////////////////////
/// @brief Lower bound required of the product of the separate rotation and inverse-rotation L1 norms; a decomposition
///        without negative weights has norm one.
////////////////////////////////////////////////////////////
constexpr double SIGNED_OVERHEAD_THRESHOLD = 1.01;

////////////////////////////////////////////////////////////
/// @brief Solves minimum L1 decomposition with exact PTM constraints for comparison.
///
/// This diagnostic does not replace the production decomposition objective.
///
/// @param target Channel PTM to reconstruct.
/// @param basis Stabilizer-channel PTMs indexed by operation label.
/// @return Minimum-L1 signed coefficients in the supplied basis.
/// @throws std::runtime_error If the linear program is not solved to proven optimality.
////////////////////////////////////////////////////////////
static std::unordered_map<std::string, double> TestChannelCompositionMinimumL1(
    const Eigen::MatrixXd& target,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basis) {
  std::vector<std::string> labels;
  for (const auto& [label, ptm] : basis) {
    (void)ptm;
    labels.push_back(label);
  }
  std::sort(labels.begin(), labels.end());
  const int rows = static_cast<int>(target.size());
  const int columns = static_cast<int>(labels.size() * 2);
  CoinPackedMatrix matrix(true, 0, 0);
  matrix.setDimensions(rows, 0);
  for (const auto& label : labels) {
    const auto& ptm = basis.at(label);
    for (const double sign : {1.0, -1.0}) {
      CoinPackedVector column;
      for (int row = 0; row < rows; ++row) {
        if (ptm.data()[row] != 0.0) {
          column.insert(row, sign * ptm.data()[row]);
        }
      }
      matrix.appendCol(column);
    }
  }
  std::vector<double> lower(columns, 0.0);
  std::vector<double> upper(columns, COIN_DBL_MAX);
  std::vector<double> cost(columns, 1.0);
  ClpSimplex model;
  model.setLogLevel(0);
  model.setPrimalTolerance(LINEAR_PROGRAM_SOLVER_TOLERANCE);
  model.setDualTolerance(LINEAR_PROGRAM_SOLVER_TOLERANCE);
  model.loadProblem(matrix, lower.data(), upper.data(), cost.data(), target.data(), target.data());
  model.dual();
  if (!model.isProvenOptimal()) {
    throw std::runtime_error("Minimum-L1 diagnostic: L1 solve failed.");
  }
  std::unordered_map<std::string, double> result;
  const auto solution = model.primalColumnSolution();
  for (std::size_t i = 0; i < labels.size(); ++i) {
    const auto value = solution[2 * i] - solution[2 * i + 1];
    if (value != 0.0) {
      result[labels[i]] = value;
    }
  }
  Eigen::MatrixXd reconstructed = Eigen::MatrixXd::Zero(target.rows(), target.cols());
  double normalization = 0.0;
  for (const auto& [label, coefficient] : result) {
    reconstructed += coefficient * basis.at(label);
    normalization += coefficient;
  }
  EXPECT_NEAR(normalization, 1.0, LINEAR_PROGRAM_RECONSTRUCTION_TOLERANCE);
  EXPECT_LT((reconstructed - target).norm(), LINEAR_PROGRAM_RECONSTRUCTION_TOLERANCE);
  return result;
}

////////////////////////////////////////////////////////////
/// @brief Returns the sum of absolute quasi-distribution coefficients.
///
/// @param distribution Signed coefficients indexed by operation label.
/// @return L1 importance-sampling normalization.
////////////////////////////////////////////////////////////
static double TestChannelCompositionL1(const std::unordered_map<std::string, double>& distribution) {
  double value = 0;
  for (const auto& [label, weight] : distribution) {
    (void)label;
    value += std::abs(weight);
  }
  return value;
}

////////////////////////////////////////////////////////////
/// @brief Computes the nonidentity negativity proxy used by the comparison report.
///
/// @param distribution Signed coefficients indexed by operation label.
/// @return Negative-weight proxy after excluding the identity term.
////////////////////////////////////////////////////////////
static double TestChannelCompositionProxyNegativity(const std::unordered_map<std::string, double>& distribution) {
  const double nonIdentity = 1.0 - (distribution.contains("I") ? distribution.at("I") : 0.0);
  if (std::abs(nonIdentity) < ZERO_COEFFICIENT_THRESHOLD) {
    return 0.0;
  }
  double absolute = 0.0;
  for (const auto& [label, weight] : distribution) {
    if (label != "I") {
      absolute += std::abs(weight);
    }
  }
  return (absolute / std::abs(nonIdentity) - 1.0) / 2.0;
}

////////////////////////////////////////////////////////////
/// @brief Computes rejection acceptance between normalized absolute-weight distributions.
///
/// @param reference Proposal quasi-distribution.
/// @param target Desired quasi-distribution.
/// @return Acceptance probability, or zero when proposal support is insufficient.
////////////////////////////////////////////////////////////
static double TestChannelCompositionRejectionAcceptance(
    const std::unordered_map<std::string, double>& reference,
    const std::unordered_map<std::string, double>& target) {
  const double referenceNorm = TestChannelCompositionL1(reference);
  const double targetNorm = TestChannelCompositionL1(target);
  double envelope = 1.0;
  for (const auto& [label, coefficient] : target) {
    if (std::abs(coefficient) < ZERO_COEFFICIENT_THRESHOLD) {
      continue;
    }
    const auto found = reference.find(label);
    if (found == reference.end() || std::abs(found->second) < ZERO_COEFFICIENT_THRESHOLD) {
      return 0.0;
    }
    envelope = std::max(envelope, std::abs(coefficient / found->second) * referenceNorm / targetNorm);
  }
  return 1.0 / envelope;
}

////////////////////////////////////////////////////////////
/// @brief Computes L1 importance-estimator variance for a Z observable on the all-zero input.
///
/// Enumerates small diagnostic decompositions using conditional expectations,
/// without additional measurement-outcome sampling.
///
/// @param distributions Signed decompositions in application order.
/// @param basis Stabilizer-channel PTMs indexed by operation label.
/// @param target Composite PTM used to compute the exact mean.
/// @return Estimator variance for the selected input and observable.
////////////////////////////////////////////////////////////
static double TestChannelCompositionEstimatorVariance(
    const std::vector<std::unordered_map<std::string, double>>& distributions,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basis,
    const Eigen::MatrixXd& target) {
  Eigen::VectorXd input = Eigen::VectorXd::Zero(target.rows());
  for (Eigen::Index i = 0; i < input.size(); ++i) {
    auto digits = i;
    bool zOnly = true;
    while (digits) {
      const auto digit = digits % 4;
      zOnly &= (digit == 0 || digit == 3);
      digits /= 4;
    }
    if (zOnly) {
      input[i] = 1.0;
    }
  }
  double norm = 1.0;
  for (const auto& distribution : distributions) {
    norm *= TestChannelCompositionL1(distribution);
  }
  double secondMoment = 0.0;
  std::function<void(std::size_t, const Eigen::VectorXd&, double)> Visit;
  Visit = [&](std::size_t index, const Eigen::VectorXd& state, double absoluteWeight) {
    if (index == distributions.size()) {
      secondMoment += norm * absoluteWeight * state[3] * state[3];
      return;
    }
    for (const auto& [label, weight] : distributions[index]) {
      Visit(index + 1, (basis.at(label) * state).eval(), absoluteWeight * std::abs(weight));
    }
  };
  Visit(0, input, 1.0);
  const double mean = (target * input)[3];
  return std::max(0.0, secondMoment - mean * mean);
}

////////////////////////////////////////////////////////////
/// @brief PTM composition applies the children in list order, each at its own infidelity, so reversing the list
///        changes the result; an empty list gives the identity and an unsupported arity is rejected.
////////////////////////////////////////////////////////////
TEST(ChannelComposition, OrderedIndividualStrengthsAndEmptyComposition) {
  Channel damping("AmplitudeDamping", {1e-5, 0.1, 5});
  Channel rotation("Unitary(X)", {1e-5, 0.1, 5});
  for (std::size_t qubits : {1U, 2U}) {
    auto composed = ScaledComposition::ComposePTM({{damping, 0.01}, {rotation, 0.02}}, qubits);
    const Eigen::MatrixXd expected =
        rotation().GetPauliTransferMatrix(0.02, qubits) * damping().GetPauliTransferMatrix(0.01, qubits);
    EXPECT_LT((composed - expected).norm(), ROUNDING_TOLERANCE);
    EXPECT_GT(
        (composed - ScaledComposition::ComposePTM({{rotation, 0.02}, {damping, 0.01}}, qubits)).norm(),
        ORDER_DIFFERENCE_THRESHOLD);
    EXPECT_TRUE(ScaledComposition::ComposePTM({}, qubits).isIdentity(ROUNDING_TOLERANCE));
  }
  EXPECT_THROW(ScaledComposition::ComposePTM({}, 3), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Compares separate and composed decompositions, reporting overhead, variance, timing, and reuse.
///
/// Covers one- and two-qubit channel sequences at independent strengths: decomposition cost, L1 overhead,
/// observable variance and neighboring-strength sample reuse. By default it checks two strengths and one two-qubit
/// sequence; setting the environment variable FAULTSIM_COMPOSITION_BENCHMARK runs every sequence at five strengths
/// from 1e-5 to 0.1, for example
/// `(cd build && FAULTSIM_COMPOSITION_BENCHMARK=1 ./FaultSimTests --gtest_filter='ChannelComposition.*')`.
/// Either way it writes `channel-composition.csv` to GetTestResultsPath() (`build/Testing/Results`). It measures
/// decomposition overhead only and gives no end-to-end time-to-precision guarantee.
////////////////////////////////////////////////////////////
TEST(ChannelComposition, NegativityAndCostComparison) {
  const bool extensive = (std::getenv("FAULTSIM_COMPOSITION_BENCHMARK") != nullptr);
  const std::vector<double> strengths =
      (extensive ? std::vector<double>{1e-5, 1e-4, 1e-3, 1e-2, 0.1} : std::vector<double>{0.001, 0.01});
  const std::vector<std::vector<std::string>> sequences = {
      {"AmplitudeDamping", "Depolarizing"},
      {"Depolarizing", "AmplitudeDamping"},
      {"Unitary(X)", "Depolarizing"},
      {"AmplitudeDamping", "Unitary(X)", "Depolarizing"},
      {"Unitary(X)", "Unitary(Z)"},
      {"Depolarizing", "Depolarizing"}};
  std::ofstream report(GetTestResultsPath() / "channel-composition.csv");
  report << "qubits,sequence,strength,unequal,separate_l1,composed_proxy_l1,separate_optimal_l1,composed_optimal_l1,"
            "composed_proxy_negativity,separate_variance,composed_variance,cold_ms,warm_ms,separate_rejection_"
            "acceptance,composed_rejection_acceptance\n";
  for (const std::size_t qubits : {1U, 2U}) {
    const auto& basis = GetStabilizerChannelPTMs(qubits);
    for (const auto& names : sequences) {
      if (!extensive && qubits == 2 && names != sequences.back()) {
        continue;
      }
      std::vector<Channel> channels;
      for (const auto& name : names) {
        channels.emplace_back(name, std::tuple{1e-5, 0.1, std::size_t{5}});
      }
      for (const double strength : strengths) {
        for (bool unequal : {false, true}) {
          SCOPED_TRACE(names.front() + " q=" + std::to_string(qubits) + " r=" + std::to_string(strength));
          std::vector<std::pair<Channel, double>> applications;
          std::vector<std::unordered_map<std::string, double>> separate;
          double separateL1 = 1;
          double separateOptimalL1 = 1;
          for (std::size_t i = 0; i < channels.size(); ++i) {
            const double value = (unequal ? strength / (i + 1) : strength);
            applications.emplace_back(channels[i], value);
            separate.push_back(channels[i]().GetQuasiDistribution(value, qubits));
            separateL1 *= TestChannelCompositionL1(separate.back());
            separateOptimalL1 *= TestChannelCompositionL1(
                TestChannelCompositionMinimumL1(channels[i]().GetPauliTransferMatrix(value, qubits), basis));
          }
          const auto begin = std::chrono::steady_clock::now();
          const auto target = ScaledComposition::ComposePTM(applications, qubits);
          auto proxy = CalculateChannelDistribution(target, strength);
          const auto cold = std::chrono::steady_clock::now();
          const auto warmTarget = ScaledComposition::ComposePTM(applications, qubits);
          const auto warmProxy = CalculateChannelDistribution(warmTarget, strength);
          const auto warm = std::chrono::steady_clock::now();
          EXPECT_LT((warmTarget - target).norm(), ROUNDING_TOLERANCE);
          EXPECT_NEAR(
              TestChannelCompositionL1(warmProxy),
              TestChannelCompositionL1(proxy),
              LINEAR_PROGRAM_RECONSTRUCTION_TOLERANCE);
          const auto optimum = TestChannelCompositionMinimumL1(target, basis);
          EXPECT_LE(TestChannelCompositionL1(optimum), TestChannelCompositionL1(proxy) + L1_COMPARISON_SLACK);
          Eigen::MatrixXd reconstructed = Eigen::MatrixXd::Zero(target.rows(), target.cols());
          for (const auto& [label, weight] : proxy) {
            reconstructed += weight * basis.at(label);
          }
          EXPECT_LT((reconstructed - target).norm(), PROXY_RECONSTRUCTION_TOLERANCE);
          std::string name;
          for (const auto& part : names) {
            name += (name.empty() ? "" : "+") + part;
          }
          double separateAcceptance = 1.0;
          auto neighborApplications = applications;
          for (std::size_t i = 0; i < channels.size(); ++i) {
            neighborApplications[i].second = std::min(0.1, applications[i].second * 1.1);
            separateAcceptance *= TestChannelCompositionRejectionAcceptance(
                separate[i], channels[i]().GetQuasiDistribution(neighborApplications[i].second, qubits));
          }
          const auto neighbor =
              CalculateChannelDistribution(ScaledComposition::ComposePTM(neighborApplications, qubits), strength);
          report << qubits << ',' << name << ',' << strength << ',' << unequal << ',' << separateL1 << ','
                 << TestChannelCompositionL1(proxy) << ',' << separateOptimalL1 << ','
                 << TestChannelCompositionL1(optimum) << ',' << TestChannelCompositionProxyNegativity(proxy) << ','
                 << TestChannelCompositionEstimatorVariance(separate, basis, target) << ','
                 << TestChannelCompositionEstimatorVariance({proxy}, basis, target) << ','
                 << std::chrono::duration<double, std::milli>(cold - begin).count() << ','
                 << std::chrono::duration<double, std::milli>(warm - cold).count() << ',' << separateAcceptance << ','
                 << TestChannelCompositionRejectionAcceptance(proxy, neighbor) << '\n';
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A rotation composed with its inverse gives the identity, whose minimum-L1 decomposition has norm one,
///        although the separate rotation and inverse decompositions carry signed-weight overhead.
////////////////////////////////////////////////////////////
TEST(ChannelComposition, InverseUnitaryCancelsNegativity) {
  Channel rotation("Unitary(X)", {0.01, 0.01, 1});
  const auto u = rotation().GetPauliTransferMatrix(0.01, 1);
  const Eigen::MatrixXd inverse = u.transpose();
  const Eigen::MatrixXd composed = inverse * u;
  EXPECT_TRUE(composed.isIdentity(ROUNDING_TOLERANCE));
  const auto& basis = GetStabilizerChannelPTMs(1);
  EXPECT_GT(
      TestChannelCompositionL1(TestChannelCompositionMinimumL1(u, basis)) *
          TestChannelCompositionL1(TestChannelCompositionMinimumL1(inverse, basis)),
      SIGNED_OVERHEAD_THRESHOLD);
  EXPECT_NEAR(
      TestChannelCompositionL1(TestChannelCompositionMinimumL1(composed, basis)), 1.0, ACCUMULATED_ROUNDING_TOLERANCE);
}
