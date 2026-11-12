////////////////////////////////////////////////////////////
/// @file test_channel_base.cpp
/// @brief ChannelBase construction, representations, metric conversion and caches.
///
/// This test file checks the ChannelBase class functionality including:
/// - Channel construction and identifier management
/// - Kraus operator generation per channel (isolates failures by channel type)
/// - Pauli transfer matrix (PTM) computation per channel (ditto)
/// - Quasi- and sampling-distribution calculations
/// - Channel strength optimization
/// - File-based caching and retrieval
///
/// Metric-conversion tests also check bounded solver failures and cache separation by arity.
/// Quantum Exact Simulation Toolkit (QuEST) cache tests verify validation before sharing, retained ownership and
/// parallel application.
/// Runtime finite-value assertions guard both the test compiler flags and optimized channel checks.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Noise/Channel/AmplitudeDamping.hpp>
#include <Simulation/Noise/Channel/Channel.hpp>
#include <Simulation/Noise/Channel/ChannelBase.hpp>
#include <Simulation/Noise/Channel/ChannelCalculations.hpp>
#include <Simulation/Noise/Channel/Depolarizing.hpp>
#include <Simulation/Noise/Channel/Nonunitary.hpp>
#include <Simulation/Noise/Channel/Unitary.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <Eigen/Dense>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include <limits>
#include <test_paths.hpp>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values that differ from their expected value only by double-precision rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values whose computation accumulates rounding over many floating-point operations.
////////////////////////////////////////////////////////////
constexpr double ACCUMULATED_ROUNDING_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for Kraus operators rebuilt from their Pauli expansion.
////////////////////////////////////////////////////////////
constexpr double PAULI_EXPANSION_RECONSTRUCTION_TOLERANCE = 1e-13;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for Kraus operators read back from a warm cache.
////////////////////////////////////////////////////////////
constexpr double CACHED_KRAUS_TOLERANCE = 1e-14;

////////////////////////////////////////////////////////////
/// @brief Allowed metric error passed to the monotone solver by the synthetic solver probes.
////////////////////////////////////////////////////////////
constexpr double SYNTHETIC_METRIC_SOLVER_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Relative tolerance for the infidelity reached by a channel calibrated to a target infidelity.
////////////////////////////////////////////////////////////
constexpr double CALIBRATION_RELATIVE_TOLERANCE = 1e-3;

////////////////////////////////////////////////////////////
/// @brief Absolute floor of the tolerance for the infidelity reached by a calibrated channel.
////////////////////////////////////////////////////////////
constexpr double CALIBRATION_ABSOLUTE_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Absolute floor of the tolerance for a resolved Z-rotation angle.
////////////////////////////////////////////////////////////
constexpr double ROTATION_ANGLE_ABSOLUTE_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Relative tolerance for a resolved Z-rotation angle.
////////////////////////////////////////////////////////////
constexpr double ROTATION_ANGLE_RELATIVE_TOLERANCE = 5e-3;

////////////////////////////////////////////////////////////
/// @brief Relative tolerance for the infidelity recomputed analytically from a resolved Z-rotation angle.
////////////////////////////////////////////////////////////
constexpr double ROTATION_INFIDELITY_RELATIVE_TOLERANCE = 1e-2;

////////////////////////////////////////////////////////////
/// @brief Smallest strength difference that shows one- and two-qubit calibrations are kept apart.
////////////////////////////////////////////////////////////
constexpr double ARITY_STRENGTH_DIFFERENCE_THRESHOLD = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Coefficient magnitude below which terms of the reference distribution are pruned.
////////////////////////////////////////////////////////////
constexpr double REFERENCE_PRUNING_THRESHOLD = 1e-15;

////////////////////////////////////////////////////////////
/// @brief Largest number of metric evaluations allowed for the bracketed monotone search.
////////////////////////////////////////////////////////////
constexpr std::size_t MAXIMUM_BRACKETED_SEARCH_EVALUATIONS = 40;

////////////////////////////////////////////////////////////
/// @brief Cached Pauli expansions reproduce each damping Kraus operator and stay valid after the cache is cleared.
////////////////////////////////////////////////////////////
TEST(ChannelCoherentExpansion, ReconstructionAndCacheLifetime) {
  Channel channel("AmplitudeDamping", {0.0, 0.3, 2}, "ChannelInfidelity(WRST)");
  for (const std::size_t arity : {1U, 2U}) {
    for (const double strength : {0.0, 0.07, 0.21}) {
      const auto operators = channel().GetKrausOperators(strength, arity);
      const auto expansion = channel().GetKrausPauliExpansion(strength, arity);
      EXPECT_EQ(expansion, channel().GetKrausPauliExpansion(strength, arity));
      ASSERT_EQ(expansion->size(), operators.size());
      for (std::size_t j = 0; j < operators.size(); ++j) {
        Eigen::MatrixXcd reconstructed = Eigen::MatrixXcd::Zero(operators[j].rows(), operators[j].cols());
        for (const auto& term : expansion->at(j).terms) {
          Eigen::MatrixXcd matrix = Eigen::MatrixXcd::Ones(1, 1);
          for (std::size_t q = arity; q-- > 0;) {
            const auto bit = std::size_t{1} << q;
            const Eigen::MatrixXcd factor = ((term.x & bit) ? ((term.z & bit) ? Y : X) : ((term.z & bit) ? Z : I));
            matrix = Eigen::kroneckerProduct(matrix, factor).eval();
          }
          reconstructed += term.coefficient * matrix;
        }
        EXPECT_LT((reconstructed - operators[j]).norm(), PAULI_EXPANSION_RECONSTRUCTION_TOLERANCE);
      }
      channel().ClearKrausCaches();
      EXPECT_EQ(expansion->size(), operators.size());
      EXPECT_NE(expansion, channel().GetKrausPauliExpansion(strength, arity));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Distribution labels longer than one mebibyte round-trip.
////////////////////////////////////////////////////////////
TEST(ChannelDistributionCache, LargeLabelRoundTrip) {
  const auto path = GetTestScratchPath() / "large-distribution-label.bin";
  const std::unordered_map<std::string, double> expected{{std::string((1U << 20U) + 1, 'X'), 0.25}};
  ChannelBaseSaveDistributionMap(path, expected);
  EXPECT_EQ(ChannelBaseLoadDistributionMap(path), expected);
  std::filesystem::remove(path);
}

////////////////////////////////////////////////////////////
/// @brief Distributions with more than 2^20 entries round-trip.
////////////////////////////////////////////////////////////
TEST(ChannelDistributionCache, LargeEntryCountRoundTrip) {
  const auto path = GetTestScratchPath() / "large-distribution-count.bin";
  const std::size_t count = (1U << 20U) + 1;
  std::unordered_map<std::string, double> expected;
  expected.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    expected.emplace(std::to_string(i), static_cast<double>(i));
  }
  ChannelBaseSaveDistributionMap(path, expected);
  EXPECT_EQ(ChannelBaseLoadDistributionMap(path), expected);
  std::filesystem::remove(path);
}

////////////////////////////////////////////////////////////
/// @brief Kraus validation rejects a dimension mismatch before allocating the completeness matrix, and rejects
/// empty, non-trace-preserving and non-finite inputs.
////////////////////////////////////////////////////////////
TEST(ChannelCoherentExpansion, InvalidKrausInputsAreRejected) {
  EXPECT_THROW(ValidateKrausOperators({I}, 32), std::runtime_error);
  EXPECT_THROW(ExpandKrausOperators({}, 1), std::runtime_error);
  EXPECT_THROW(ExpandKrausOperators({0.5 * I}, 1), std::runtime_error);
  Eigen::MatrixXcd invalid = I;
  invalid(0, 0) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(ExpandKrausOperators({invalid}, 1), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @class ChannelBaseTest
/// @brief Fixture holding one depolarizing, amplitude-damping, unitary and nonunitary channel.
///
/// Channel caches use the configured resource directory and may persist between tests; the nonunitary index
/// determines the generated random channel.
////////////////////////////////////////////////////////////
class ChannelBaseTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Creates the fixture channels.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      CreateTestChannels();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Removes the bounded-channel probe cache.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      std::filesystem::remove_all(GetChannelDir() / SanitizeFilenameToken("BoundedAverageInfidelityChannel"));
    }

    ////////////////////////////////////////////////////////////
    /// @brief Creates one depolarizing, amplitude-damping, unitary and nonunitary fixture on the shared noise range.
    ////////////////////////////////////////////////////////////
    void CreateTestChannels() {
      testNoiseRange = {0.001, 0.1, 10};

      depolarizingChannel = std::make_unique<Depolarizing>("X:1|Y:1|Z:1", testNoiseRange);

      amplitudeDampingChannel = std::make_unique<AmplitudeDamping>("", testNoiseRange);

      unitaryChannel = std::make_unique<Unitary>("X", testNoiseRange);

      nonunitaryChannel = std::make_unique<Nonunitary>("2|0", testNoiseRange);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Owned depolarizing-channel fixture.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> depolarizingChannel;

    ////////////////////////////////////////////////////////////
    /// @brief Owned amplitude-damping-channel fixture.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> amplitudeDampingChannel;

    ////////////////////////////////////////////////////////////
    /// @brief Owned unitary-channel fixture.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> unitaryChannel;

    ////////////////////////////////////////////////////////////
    /// @brief Owned nonunitary-channel fixture.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> nonunitaryChannel;

    ////////////////////////////////////////////////////////////
    /// @brief Minimum physical metric, maximum physical metric, and grid resolution.
    ////////////////////////////////////////////////////////////
    std::tuple<double, double, std::size_t> testNoiseRange;

    ////////////////////////////////////////////////////////////
    /// @brief Compares matrices using Eigen's isApprox tolerance.
    ///
    /// @param A First matrix.
    /// @param B Second matrix.
    /// @param tolerance Comparison tolerance.
    /// @return True when Eigen reports approximate equality.
    ////////////////////////////////////////////////////////////
    bool MatricesApproximatelyEqual(
        const Eigen::MatrixXcd& A,
        const Eigen::MatrixXcd& B,
        double tolerance = ACCUMULATED_ROUNDING_TOLERANCE) {
      return A.isApprox(B, tolerance);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Compares matrices using Eigen's isApprox tolerance.
    ///
    /// @param A First matrix.
    /// @param B Second matrix.
    /// @param tolerance Comparison tolerance.
    /// @return True when Eigen reports approximate equality.
    ////////////////////////////////////////////////////////////
    bool MatricesApproximatelyEqual(
        const Eigen::MatrixXd& A,
        const Eigen::MatrixXd& B,
        double tolerance = ACCUMULATED_ROUNDING_TOLERANCE) {
      return A.isApprox(B, tolerance);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Compares equally sized ordered Kraus lists using Eigen's isApprox tolerance.
    ///
    /// @param A First ordered Kraus list.
    /// @param B Second ordered Kraus list.
    /// @param tolerance Comparison tolerance.
    /// @return True when list sizes and every corresponding matrix match.
    ////////////////////////////////////////////////////////////
    bool KrausOperatorsApproximatelyEqual(
        const std::vector<Eigen::MatrixXcd>& A,
        const std::vector<Eigen::MatrixXcd>& B,
        double tolerance = ACCUMULATED_ROUNDING_TOLERANCE) {
      if (A.size() != B.size()) {
        return false;
      }
      for (std::size_t i = 0; i < A.size(); ++i) {
        if (!A[i].isApprox(B[i], tolerance)) {
          return false;
        }
      }
      return true;
    }
};

////////////////////////////////////////////////////////////
/// @brief Resolves the cached worst-infidelity mapping for a channel and physical metric.
///
/// @param channel Channel whose cache identity is used.
/// @param physicalMetric Physical-metric identifier.
/// @return Path to resolved_worst_channel_infidelity.bin.
////////////////////////////////////////////////////////////
static std::filesystem::path ResolvedWorstInfidelityCachePath(
    const ChannelBase& channel,
    const std::string& physicalMetric) {
  return GetChannelDir() / channel.GetChannelIdentifier(true) / "PhysicalMetrics" /
      SanitizeFilenameToken(physicalMetric) / "resolved_worst_channel_infidelity.bin";
}

////////////////////////////////////////////////////////////
/// @class BoundedAverageInfidelityChannel
/// @brief One-qubit amplitude-damping probe with a restricted physical strength domain.
////////////////////////////////////////////////////////////
class BoundedAverageInfidelityChannel : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a one-qubit amplitude-damping fixture limited to strength 0.25.
    ////////////////////////////////////////////////////////////
    BoundedAverageInfidelityChannel() : ChannelBase("BoundedAverageInfidelityChannel", {1e-5, 1e-1, 5}) {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Copies this probe through its base-class ownership interface.
    ///
    /// @return Independent heap-allocated copy of the probe.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> Clone() const override {
      return std::make_unique<BoundedAverageInfidelityChannel>(*this);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Constructs one-qubit amplitude-damping Kraus matrices, rejecting strengths above 0.25.
    ///
    /// @param channelStrength Channel's internal strength parameter.
    /// @param numQubits Number of qubits in the test register.
    /// @return Two amplitude-damping Kraus matrices.
    /// @throws std::invalid_argument If @p numQubits is not one.
    /// @throws std::runtime_error If @p channelStrength exceeds 0.25.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(double channelStrength, std::size_t numQubits) const override {
      if (numQubits != 1) {
        throw std::invalid_argument("BoundedAverageInfidelityChannel supports one qubit.");
      }
      if (channelStrength > 0.25) {
        throw std::runtime_error("BoundedAverageInfidelityChannel strength is outside its physical range.");
      }

      Eigen::MatrixXcd noDecay = Eigen::MatrixXcd::Zero(2, 2);
      noDecay(0, 0) = 1.0;
      noDecay(1, 1) = std::sqrt(1.0 - channelStrength);

      Eigen::MatrixXcd decay = Eigen::MatrixXcd::Zero(2, 2);
      decay(0, 1) = std::sqrt(channelStrength);

      return {noDecay, decay};
    }
};

////////////////////////////////////////////////////////////
/// @class CountingMonotoneMetricChannel
/// @brief Synthetic bounded channel exposing monotone-solver failures and evaluation counts.
////////////////////////////////////////////////////////////
class CountingMonotoneMetricChannel : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a synthetic bounded channel for counting monotone-solver evaluations.
    ////////////////////////////////////////////////////////////
    CountingMonotoneMetricChannel() : ChannelBase("CountingMonotoneMetricChannel", {1e-5, 1e-1, 5}) {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Copies this probe through its base-class ownership interface.
    ///
    /// @return Independent heap-allocated copy of the probe.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> Clone() const override {
      return std::make_unique<CountingMonotoneMetricChannel>(*this);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Returns the identity channel for the synthetic solver fixture, rejecting strengths above 0.8.
    ///
    /// @param channelStrength Channel's internal strength parameter.
    /// @param numQubits Number of qubits in the test register.
    /// @return Single identity Kraus matrix.
    /// @throws std::invalid_argument If @p numQubits is not one.
    /// @throws std::runtime_error If @p channelStrength exceeds 0.8.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(double channelStrength, std::size_t numQubits) const override {
      if (numQubits != 1) {
        throw std::invalid_argument("CountingMonotoneMetricChannel supports one qubit.");
      }
      if (channelStrength > 0.8) {
        throw std::runtime_error("CountingMonotoneMetricChannel strength is not physical.");
      }
      return {I};
    }

    ////////////////////////////////////////////////////////////
    /// @brief Solves the synthetic squared-strength metric on its valid interval and counts evaluations.
    ///
    /// @param targetMetric Target value of the synthetic metric.
    /// @return Resolved channel strength.
    ////////////////////////////////////////////////////////////
    double SolveSquaredMetric(double targetMetric) const {
      evaluationCount = 0;
      return SolveMonotoneChannelMetric(
          targetMetric,
          1.0,
          SYNTHETIC_METRIC_SOLVER_TOLERANCE,
          [&](double channelStrength) -> std::optional<double> {
            ++evaluationCount;
            if (channelStrength > 0.8) {
              return std::nullopt;
            }
            return channelStrength * channelStrength;
          },
          "CountingMonotoneMetricChannel::SolveSquaredMetric");
    }

    ////////////////////////////////////////////////////////////
    /// @brief Exercises a metric callback that fails during the monotone search.
    ///
    /// @param targetMetric Target value of the synthetic metric.
    /// @return Resolved strength if the solver succeeds.
    /// @throws std::runtime_error When the metric callback fails during the search.
    ////////////////////////////////////////////////////////////
    double SolveFailingMetric(double targetMetric) const {
      return SolveMonotoneChannelMetric(
          targetMetric,
          1.0,
          SYNTHETIC_METRIC_SOLVER_TOLERANCE,
          [](double channelStrength) -> std::optional<double> {
            if (channelStrength > 0.4) {
              throw std::runtime_error("metric evaluation failed");
            }
            return channelStrength;
          },
          "CountingMonotoneMetricChannel::SolveFailingMetric");
    }

    ////////////////////////////////////////////////////////////
    /// @brief Reads the number of synthetic metric evaluations.
    ///
    /// @return Evaluation counter.
    ////////////////////////////////////////////////////////////
    std::size_t EvaluationCount() const {
      return evaluationCount;
    }

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Number of synthetic metric evaluations since the last reset.
    ////////////////////////////////////////////////////////////
    mutable std::size_t evaluationCount = 0;
};

////////////////////////////////////////////////////////////
/// @brief Each fixture channel is constructed and reports its expected identifier.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ChannelConstructionAndIdentifier) {
  EXPECT_NE(depolarizingChannel, nullptr) << "Depolarizing channel should be constructed";
  EXPECT_EQ(depolarizingChannel->GetChannelIdentifier(), "Depolarizing(X:1|Y:1|Z:1)")
      << "Channel identifier should match constructor argument";

  EXPECT_NE(amplitudeDampingChannel, nullptr) << "Amplitude damping channel should be constructed";
  EXPECT_EQ(amplitudeDampingChannel->GetChannelIdentifier(), "AmplitudeDamping")
      << "Channel identifier should match constructor argument";

  EXPECT_NE(unitaryChannel, nullptr) << "Unitary channel should be constructed";
  EXPECT_EQ(unitaryChannel->GetChannelIdentifier(), "Unitary(X)")
      << "Channel identifier should match constructor argument";

  EXPECT_NE(nonunitaryChannel, nullptr) << "Nonunitary channel should be constructed";
  EXPECT_EQ(nonunitaryChannel->GetChannelIdentifier(), "Nonunitary(2|0)")
      << "Channel identifier should match constructor argument";
}

////////////////////////////////////////////////////////////
/// @brief Depolarizing and amplitude-damping fixtures return the constructor's infidelity range.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ChannelInfidelityRange) {
  auto [min, max, resolution] = depolarizingChannel->GetChannelInfidelityRange();
  EXPECT_EQ(min, std::get<0>(testNoiseRange)) << "Minimum infidelity should match constructor";
  EXPECT_EQ(max, std::get<1>(testNoiseRange)) << "Maximum infidelity should match constructor";
  EXPECT_EQ(resolution, std::get<2>(testNoiseRange)) << "Resolution should match constructor";

  auto [min2, max2, resolution2] = amplitudeDampingChannel->GetChannelInfidelityRange();
  EXPECT_EQ(min2, std::get<0>(testNoiseRange)) << "Minimum infidelity should match constructor";
  EXPECT_EQ(max2, std::get<1>(testNoiseRange)) << "Maximum infidelity should match constructor";
  EXPECT_EQ(resolution2, std::get<2>(testNoiseRange)) << "Resolution should match constructor";
}

////////////////////////////////////////////////////////////
/// @brief Depolarizing Kraus operators at infidelity 0.05 are nonempty and 2x2, and a repeated request returns the
///        same operators.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, KrausGenerationDepolarizing) {
  constexpr double testInfidelity = 0.05;
  constexpr std::size_t numQubits = 1;
  auto krausOps = depolarizingChannel->GetKrausOperators(testInfidelity, numQubits);
  EXPECT_FALSE(krausOps.empty()) << "Depolarizing: Kraus operators should not be empty";
  for (const auto& op : krausOps) {
    EXPECT_EQ(op.rows(), 2) << "Depolarizing: Kraus should be 2x2";
    EXPECT_EQ(op.cols(), 2) << "Depolarizing: Kraus should be 2x2";
  }
  auto krausOps2 = depolarizingChannel->GetKrausOperators(testInfidelity, numQubits);
  EXPECT_TRUE(KrausOperatorsApproximatelyEqual(krausOps, krausOps2))
      << "Depolarizing: cached Kraus operators should match";
}

////////////////////////////////////////////////////////////
/// @brief Amplitude-damping Kraus operators at infidelity 0.05 are nonempty and 2x2.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, KrausGenerationAmplitudeDamping) {
  constexpr double testInfidelity = 0.05;
  constexpr std::size_t numQubits = 1;
  auto krausOps = amplitudeDampingChannel->GetKrausOperators(testInfidelity, numQubits);
  EXPECT_FALSE(krausOps.empty()) << "Amplitude damping: Kraus operators should not be empty";
  for (const auto& op : krausOps) {
    EXPECT_EQ(op.rows(), 2) << "Amplitude damping: Kraus should be 2x2";
    EXPECT_EQ(op.cols(), 2) << "Amplitude damping: Kraus should be 2x2";
  }
}

////////////////////////////////////////////////////////////
/// @brief Unitary Kraus operators at infidelity 0.05 are nonempty and 2x2.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, KrausGenerationUnitary) {
  constexpr double testInfidelity = 0.05;
  constexpr std::size_t numQubits = 1;
  auto krausOps = unitaryChannel->GetKrausOperators(testInfidelity, numQubits);
  EXPECT_FALSE(krausOps.empty()) << "Unitary: Kraus operators should not be empty";
  for (const auto& op : krausOps) {
    EXPECT_EQ(op.rows(), 2) << "Unitary: Kraus should be 2x2";
    EXPECT_EQ(op.cols(), 2) << "Unitary: Kraus should be 2x2";
  }
}

////////////////////////////////////////////////////////////
/// @brief Nonunitary Kraus operators at infidelity 0.05 are nonempty and 2x2.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, KrausGenerationNonunitary) {
  constexpr double testInfidelity = 0.05;
  constexpr std::size_t numQubits = 1;
  auto krausOps = nonunitaryChannel->GetKrausOperators(testInfidelity, numQubits);
  EXPECT_FALSE(krausOps.empty()) << "Nonunitary: Kraus operators should not be empty";
  for (const auto& op : krausOps) {
    EXPECT_EQ(op.rows(), 2) << "Nonunitary: Kraus should be 2x2";
    EXPECT_EQ(op.cols(), 2) << "Nonunitary: Kraus should be 2x2";
  }
}

////////////////////////////////////////////////////////////
/// @brief The depolarizing PTM at infidelity 0.05 is 4x4 with finite entries, and a repeated request returns the same
///        matrix.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, PTMComputationDepolarizing) {
  constexpr double testInfidelity = 0.05;
  constexpr std::size_t numQubits = 1;
  auto ptm = depolarizingChannel->GetPauliTransferMatrix(testInfidelity, numQubits);
  EXPECT_EQ(ptm.rows(), 4) << "Depolarizing: PTM should be 4x4";
  EXPECT_EQ(ptm.cols(), 4) << "Depolarizing: PTM should be 4x4";
  for (Eigen::Index i = 0; i < ptm.rows(); ++i) {
    for (Eigen::Index j = 0; j < ptm.cols(); ++j) {
      EXPECT_TRUE(std::isfinite(ptm(i, j))) << "Depolarizing: PTM entries should be finite";
    }
  }
  auto ptm2 = depolarizingChannel->GetPauliTransferMatrix(testInfidelity, numQubits);
  EXPECT_TRUE(MatricesApproximatelyEqual(ptm, ptm2)) << "Depolarizing: cached PTM should match";
}

////////////////////////////////////////////////////////////
/// @brief The amplitude-damping PTM at infidelity 0.05 is 4x4 with finite entries.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, PTMComputationAmplitudeDamping) {
  constexpr double testInfidelity = 0.05;
  constexpr std::size_t numQubits = 1;
  auto ptm = amplitudeDampingChannel->GetPauliTransferMatrix(testInfidelity, numQubits);
  EXPECT_EQ(ptm.rows(), 4) << "Amplitude damping: PTM should be 4x4";
  EXPECT_EQ(ptm.cols(), 4) << "Amplitude damping: PTM should be 4x4";
  for (Eigen::Index i = 0; i < ptm.rows(); ++i) {
    for (Eigen::Index j = 0; j < ptm.cols(); ++j) {
      EXPECT_TRUE(std::isfinite(ptm(i, j))) << "Amplitude damping: PTM entries should be finite";
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief The unitary PTM at infidelity 0.05 is 4x4 with finite entries.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, PTMComputationUnitary) {
  constexpr double testInfidelity = 0.05;
  constexpr std::size_t numQubits = 1;
  auto ptm = unitaryChannel->GetPauliTransferMatrix(testInfidelity, numQubits);
  EXPECT_EQ(ptm.rows(), 4) << "Unitary: PTM should be 4x4";
  EXPECT_EQ(ptm.cols(), 4) << "Unitary: PTM should be 4x4";
  for (Eigen::Index i = 0; i < ptm.rows(); ++i) {
    for (Eigen::Index j = 0; j < ptm.cols(); ++j) {
      EXPECT_TRUE(std::isfinite(ptm(i, j))) << "Unitary: PTM entries should be finite";
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief The nonunitary PTM at infidelity 0.05 is 4x4 with finite entries.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, PTMComputationNonunitary) {
  constexpr double testInfidelity = 0.05;
  constexpr std::size_t numQubits = 1;
  auto ptm = nonunitaryChannel->GetPauliTransferMatrix(testInfidelity, numQubits);
  EXPECT_EQ(ptm.rows(), 4) << "Nonunitary: PTM should be 4x4";
  EXPECT_EQ(ptm.cols(), 4) << "Nonunitary: PTM should be 4x4";
  for (Eigen::Index i = 0; i < ptm.rows(); ++i) {
    for (Eigen::Index j = 0; j < ptm.cols(); ++j) {
      EXPECT_TRUE(std::isfinite(ptm(i, j))) << "Nonunitary: PTM entries should be finite";
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Fixture quasi-distributions are nonempty; the depolarizing and damping ones sum to one.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, QuasiDistributionCalculation) {
  double testInfidelity = 0.05;
  int numQubits = 1;

  auto quasiDist = depolarizingChannel->GetQuasiDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(quasiDist.empty()) << "Quasi-distribution should not be empty";

  double sum = 0.0;
  for (const auto& [operation, weight] : quasiDist) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, ACCUMULATED_ROUNDING_TOLERANCE) << "Quasi-distribution should sum to 1";

  auto amplitudeQuasiDist = amplitudeDampingChannel->GetQuasiDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(amplitudeQuasiDist.empty()) << "Amplitude damping quasi-distribution should not be empty";

  sum = 0.0;
  for (const auto& [operation, weight] : amplitudeQuasiDist) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, ACCUMULATED_ROUNDING_TOLERANCE) << "Amplitude damping quasi-distribution should sum to 1";

  auto unitaryQuasiDist = unitaryChannel->GetQuasiDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(unitaryQuasiDist.empty()) << "Unitary quasi-distribution should not be empty";

  auto nonunitaryQuasiDist = nonunitaryChannel->GetQuasiDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(nonunitaryQuasiDist.empty()) << "Nonunitary quasi-distribution should not be empty";
}

////////////////////////////////////////////////////////////
/// @brief Approximate quasi-distributions are physical, metric-preserving, and isolated by tolerance.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ApproximateQuasiDistributionCertificationAndCaching) {
  const double targetInfidelity = 1e-3;
  const double approximationTolerance = 0.05;
  const std::size_t numQubits = 1;
  const auto exact = amplitudeDampingChannel->GetQuasiDistribution(targetInfidelity, numQubits, 0.0);
  const auto exactKrausBeforeApproximation = amplitudeDampingChannel->GetKrausOperators(targetInfidelity, numQubits);
  const auto approximate =
      amplitudeDampingChannel->GetQuasiDistribution(targetInfidelity, numQubits, approximationTolerance);
  const auto warmApproximate =
      amplitudeDampingChannel->GetQuasiDistribution(targetInfidelity, numQubits, approximationTolerance);
  EXPECT_EQ(approximate, warmApproximate);
  const auto exactKrausAfterApproximation = amplitudeDampingChannel->GetKrausOperators(targetInfidelity, numQubits);
  ASSERT_EQ(exactKrausBeforeApproximation.size(), exactKrausAfterApproximation.size());
  for (std::size_t index = 0; index < exactKrausBeforeApproximation.size(); ++index) {
    EXPECT_TRUE(exactKrausBeforeApproximation[index].isApprox(exactKrausAfterApproximation[index], ROUNDING_TOLERANCE));
  }

  const auto& basis = GetStabilizerChannelPTMs(numQubits);
  const Eigen::MatrixXd targetPTM = amplitudeDampingChannel->GetPauliTransferMatrix(targetInfidelity, numQubits);
  Eigen::MatrixXd reconstructedPTM = Eigen::MatrixXd::Zero(targetPTM.rows(), targetPTM.cols());
  double coefficientSum = 0.0;
  for (const auto& [label, coefficient] : approximate) {
    ASSERT_TRUE(basis.contains(label));
    EXPECT_TRUE(std::isfinite(coefficient));
    coefficientSum += coefficient;
    reconstructedPTM += coefficient * basis.at(label);
  }
  EXPECT_NEAR(coefficientSum, 1.0, ROUNDING_TOLERANCE);
  EXPECT_LE(
      (reconstructedPTM - targetPTM).norm() / std::max(1.0, targetPTM.norm()),
      approximationTolerance + ROUNDING_TOLERANCE);

  const auto kraus = ConstructKrausFromChoi(ConstructChoiFromPTM(reconstructedPTM));
  const Eigen::MatrixXcd approximateChoi = ConstructChoiFromPTM(reconstructedPTM);
  Eigen::MatrixXcd inputPartialTrace = Eigen::MatrixXcd::Zero(2, 2);
  for (Eigen::Index inputRow = 0; inputRow < 2; ++inputRow) {
    for (Eigen::Index inputColumn = 0; inputColumn < 2; ++inputColumn) {
      for (Eigen::Index output = 0; output < 2; ++output) {
        inputPartialTrace(inputRow, inputColumn) += approximateChoi(output + 2 * inputRow, output + 2 * inputColumn);
      }
    }
  }
  EXPECT_LE((inputPartialTrace - 0.5 * Eigen::MatrixXcd::Identity(2, 2)).norm(), ACCUMULATED_ROUNDING_TOLERANCE);
  Eigen::MatrixXcd completeness = Eigen::MatrixXcd::Zero(2, 2);
  for (const auto& operatorMatrix : kraus) {
    completeness += operatorMatrix.adjoint() * operatorMatrix;
  }
  EXPECT_LE((completeness - Eigen::MatrixXcd::Identity(2, 2)).norm(), ACCUMULATED_ROUNDING_TOLERANCE);
  EXPECT_NEAR(CalculateChannelInfidelity(kraus), targetInfidelity, targetInfidelity * CALIBRATION_RELATIVE_TOLERANCE);

  const auto& sampling =
      amplitudeDampingChannel->GetSamplingDistribution(targetInfidelity, numQubits, approximationTolerance);
  double probabilitySum = 0.0;
  for (const auto& [label, probability] : sampling) {
    (void)label;
    EXPECT_GE(probability, 0.0);
    probabilitySum += probability;
  }
  EXPECT_NEAR(probabilitySum, 1.0, ROUNDING_TOLERANCE);
  EXPECT_EQ(amplitudeDampingChannel->GetQuasiDistribution(targetInfidelity, numQubits, 0.0), exact);

  const auto channelDirectory = GetChannelDir() / amplitudeDampingChannel->GetChannelIdentifier(true);
  EXPECT_TRUE(
      std::filesystem::exists(
          channelDirectory / "ApproximateQuasiDistributions" /
          ("Tolerance_" + std::to_string(QuantizeDouble(approximationTolerance)))));
  EXPECT_TRUE(
      std::filesystem::exists(
          channelDirectory / "ApproximateSamplingDistributions" /
          ("Tolerance_" + std::to_string(QuantizeDouble(approximationTolerance)))));

  for (const double invalidTolerance :
       {-0.1, 1.1, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    EXPECT_THROW(
        amplitudeDampingChannel->GetQuasiDistribution(targetInfidelity, numQubits, invalidTolerance),
        std::invalid_argument);
    EXPECT_THROW(
        amplitudeDampingChannel->GetSamplingDistribution(targetInfidelity, numQubits, invalidTolerance),
        std::invalid_argument);
  }
}

////////////////////////////////////////////////////////////
/// @brief Fixture sampling distributions are nonempty; the depolarizing and damping ones sum to one.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, SamplingDistributionCalculation) {
  double testInfidelity = 0.05;
  int numQubits = 1;

  const auto& samplingDist = depolarizingChannel->GetSamplingDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(samplingDist.empty()) << "Sampling distribution should not be empty";

  double sum = 0.0;
  for (const auto& [operation, weight] : samplingDist) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, ACCUMULATED_ROUNDING_TOLERANCE) << "Sampling distribution should sum to 1";

  const auto& amplitudeSamplingDist = amplitudeDampingChannel->GetSamplingDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(amplitudeSamplingDist.empty()) << "Amplitude damping sampling distribution should not be empty";

  sum = 0.0;
  for (const auto& [operation, weight] : amplitudeSamplingDist) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, ACCUMULATED_ROUNDING_TOLERANCE) << "Amplitude damping sampling distribution should sum to 1";

  const auto& unitarySamplingDist = unitaryChannel->GetSamplingDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(unitarySamplingDist.empty()) << "Unitary sampling distribution should not be empty";

  const auto& nonunitarySamplingDist = nonunitaryChannel->GetSamplingDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(nonunitarySamplingDist.empty()) << "Nonunitary sampling distribution should not be empty";
}

////////////////////////////////////////////////////////////
/// @brief Each fixture channel resolves infidelity 0.05 to a strength in (0, 1), and a repeated depolarizing request
///        returns the same strength.
///
/// The resolved strengths are not mapped back to the metric.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ResolvedStrengthIsBoundedAndRepeatable) {
  double targetInfidelity = 0.05;
  int numQubits = 1;

  auto strength = depolarizingChannel->GetStrength(targetInfidelity, numQubits);
  EXPECT_GT(strength, 0.0) << "Channel strength should be positive";
  EXPECT_LT(strength, 1.0) << "Channel strength should be less than 1";

  // Test that the same call returns the same result (caching)
  auto strength2 = depolarizingChannel->GetStrength(targetInfidelity, numQubits);
  EXPECT_NEAR(strength, strength2, ACCUMULATED_ROUNDING_TOLERANCE) << "Cached channel strength should be identical";

  auto amplitudeStrength = amplitudeDampingChannel->GetStrength(targetInfidelity, numQubits);
  EXPECT_GT(amplitudeStrength, 0.0) << "Amplitude damping channel strength should be positive";
  EXPECT_LT(amplitudeStrength, 1.0) << "Amplitude damping channel strength should be less than 1";

  auto unitaryStrength = unitaryChannel->GetStrength(targetInfidelity, numQubits);
  EXPECT_GT(unitaryStrength, 0.0) << "Unitary channel strength should be positive";
  EXPECT_LT(unitaryStrength, 1.0) << "Unitary channel strength should be less than 1";

  auto nonunitaryStrength = nonunitaryChannel->GetStrength(targetInfidelity, numQubits);
  EXPECT_GT(nonunitaryStrength, 0.0) << "Nonunitary channel strength should be positive";
  EXPECT_LT(nonunitaryStrength, 1.0) << "Nonunitary channel strength should be less than 1";
}

////////////////////////////////////////////////////////////
/// @brief Resolving a worst-case (WRST) or unqualified channel infidelity returns the input unchanged.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ResolveChannelInfidelityWorstCaseReturnsInput) {
  const double noiseParameter = 1e-4;

  EXPECT_DOUBLE_EQ(
      amplitudeDampingChannel->ResolveChannelInfidelity(noiseParameter, 1, "ChannelInfidelity(WRST)"), noiseParameter);
  EXPECT_DOUBLE_EQ(
      amplitudeDampingChannel->ResolveChannelInfidelity(noiseParameter, 1, "ChannelInfidelity"), noiseParameter);
}

////////////////////////////////////////////////////////////
/// @brief Physical-metric names with an empty or space-padded argument are rejected.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ResolveChannelInfidelityRejectsNonExactPhysicalMetricForms) {
  EXPECT_THROW(
      amplitudeDampingChannel->ResolveChannelInfidelity(1e-4, 1, "ChannelInfidelity()"), std::invalid_argument);
  EXPECT_THROW(
      amplitudeDampingChannel->ResolveChannelInfidelity(1e-4, 1, "ChannelInfidelity( WRST )"), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief An average (AVG) infidelity target resolves to a WRST infidelity whose Kraus operators reach the AVG target.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ResolveChannelInfidelityAverageMatchesTarget) {
  const std::string uniqueChannelArgs = "X:13|Y:7|Z:5";
  const std::string physicalMetric = "ChannelInfidelity(AVG)";
  const std::string uniqueChannelIdentifier =
      ConstructParameterizedIdentifier("Depolarizing", Depolarizing::NormalizeArgumentFormat(uniqueChannelArgs));
  const std::filesystem::path channelCacheDir = GetChannelDir() / SanitizeFilenameToken(uniqueChannelIdentifier);
  std::filesystem::remove_all(channelCacheDir);

  Depolarizing channel(uniqueChannelArgs, testNoiseRange);
  const double targetAverageInfidelity = 1e-4;
  const double resolvedWorstCaseInfidelity =
      channel.ResolveChannelInfidelity(targetAverageInfidelity, 1, physicalMetric);
  const auto krausOperators = channel.GetKrausOperators(resolvedWorstCaseInfidelity, 1);

  EXPECT_GT(resolvedWorstCaseInfidelity, 0.0);
  EXPECT_NEAR(
      CalculateAverageChannelInfidelity(krausOperators),
      targetAverageInfidelity,
      targetAverageInfidelity * CALIBRATION_RELATIVE_TOLERANCE);

  std::filesystem::remove_all(channelCacheDir);
}

////////////////////////////////////////////////////////////
/// @brief An average-infidelity target above the probe's physical maximum throws with the solver context.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, AverageStrengthSolverRejectsUnreachableTarget) {
  BoundedAverageInfidelityChannel channel;

  try {
    (void)channel.ComputeChannelStrengthAtTargetAverageInfidelity(0.2, 1);
    FAIL() << "Expected an unreachable average-infidelity target to throw.";
  } catch (const std::runtime_error& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("ChannelBase::ComputeChannelStrengthAtTargetAverageInfidelity"), std::string::npos);
    EXPECT_NE(message.find("exceeds the maximum achieved metric"), std::string::npos);
    EXPECT_NE(message.find("on 1 qubits using ChannelInfidelity(AVG)"), std::string::npos);
  }
}

////////////////////////////////////////////////////////////
/// @brief The monotone metric solver finds strength 0.6 for the squared metric 0.36 within a bounded number of metric
///        evaluations, although the metric is undefined above strength 0.8.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, MonotoneMetricSolverUsesBoundedBracketedSearch) {
  CountingMonotoneMetricChannel channel;

  const double strength = channel.SolveSquaredMetric(0.36);

  EXPECT_NEAR(strength, 0.6, ACCUMULATED_ROUNDING_TOLERANCE);
  EXPECT_LT(channel.EvaluationCount(), MAXIMUM_BRACKETED_SEARCH_EVALUATIONS);
}

////////////////////////////////////////////////////////////
/// @brief A target above the largest reachable metric throws an error naming the maximum achieved metric and the
///        maximum physical strength.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, MonotoneMetricSolverReportsPhysicalEndpoint) {
  CountingMonotoneMetricChannel channel;

  try {
    (void)channel.SolveSquaredMetric(0.81);
    FAIL() << "Expected a target above the physical endpoint to throw.";
  } catch (const std::runtime_error& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("maximum achieved metric"), std::string::npos);
    EXPECT_NE(message.find("maximum physical strength"), std::string::npos);
  }
}

////////////////////////////////////////////////////////////
/// @brief An exception thrown by the metric during the search propagates out of the solver.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, MonotoneMetricSolverPropagatesMetricFailure) {
  CountingMonotoneMetricChannel channel;

  EXPECT_THROW(channel.SolveFailingMetric(0.6), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief A resolved AVG target is written once to the resolved-infidelity cache and reused unchanged by the same and a
///        fresh channel; only the fresh channel's strength lookup writes a strength cache, and both channels' Kraus
///        operators reach the AVG target and the resolved WRST infidelity.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ResolveChannelInfidelityAverageCachesResolvedWorstCaseValue) {
  const std::string uniqueChannelArgs = "X:17|Y:11|Z:3";
  const std::string physicalMetric = "ChannelInfidelity(AVG)";
  const std::string uniqueChannelIdentifier =
      ConstructParameterizedIdentifier("Depolarizing", Depolarizing::NormalizeArgumentFormat(uniqueChannelArgs));
  const std::filesystem::path channelCacheDir = GetChannelDir() / SanitizeFilenameToken(uniqueChannelIdentifier);
  std::filesystem::remove_all(channelCacheDir);

  const double targetAverageInfidelity = 1e-4;
  Depolarizing channel(uniqueChannelArgs, testNoiseRange);
  const std::filesystem::path cacheFilePath = ResolvedWorstInfidelityCachePath(channel, physicalMetric);
  const std::filesystem::path strengthCacheFilePath = channelCacheDir / "channel_strength_cache.bin";

  const double resolvedWorstCaseInfidelity =
      channel.ResolveChannelInfidelity(targetAverageInfidelity, 1, physicalMetric);
  ASSERT_TRUE(std::filesystem::exists(cacheFilePath));
  ASSERT_FALSE(std::filesystem::exists(strengthCacheFilePath));
  const auto cacheSizeAfterFirstResolve = std::filesystem::file_size(cacheFilePath);

  const double resolvedAgain = channel.ResolveChannelInfidelity(targetAverageInfidelity, 1, physicalMetric);
  EXPECT_DOUBLE_EQ(resolvedAgain, resolvedWorstCaseInfidelity);
  EXPECT_EQ(std::filesystem::file_size(cacheFilePath), cacheSizeAfterFirstResolve);

  const double channelStrength = channel.GetStrength(resolvedWorstCaseInfidelity, 1);
  EXPECT_FALSE(std::filesystem::exists(strengthCacheFilePath));
  const ChannelBase& channelBase = channel;
  const auto krausOperators = channelBase.GenerateKrausOperators(channelStrength, 1);
  EXPECT_NEAR(
      CalculateAverageChannelInfidelity(krausOperators),
      targetAverageInfidelity,
      std::max(CALIBRATION_ABSOLUTE_TOLERANCE, targetAverageInfidelity * CALIBRATION_RELATIVE_TOLERANCE));
  EXPECT_NEAR(CalculateChannelInfidelity(krausOperators), resolvedWorstCaseInfidelity, ROUNDING_TOLERANCE);

  Depolarizing freshChannel(uniqueChannelArgs, testNoiseRange);
  const double resolvedFromFile = freshChannel.ResolveChannelInfidelity(targetAverageInfidelity, 1, physicalMetric);
  EXPECT_DOUBLE_EQ(resolvedFromFile, resolvedWorstCaseInfidelity);
  EXPECT_EQ(std::filesystem::file_size(cacheFilePath), cacheSizeAfterFirstResolve);

  const double freshChannelStrength = freshChannel.GetStrength(resolvedFromFile, 1);
  EXPECT_TRUE(std::filesystem::exists(strengthCacheFilePath));
  const ChannelBase& freshChannelBase = freshChannel;
  const auto freshKrausOperators = freshChannelBase.GenerateKrausOperators(freshChannelStrength, 1);
  EXPECT_NEAR(
      CalculateAverageChannelInfidelity(freshKrausOperators),
      targetAverageInfidelity,
      std::max(CALIBRATION_ABSOLUTE_TOLERANCE, targetAverageInfidelity * CALIBRATION_RELATIVE_TOLERANCE));
  EXPECT_NEAR(CalculateChannelInfidelity(freshKrausOperators), resolvedFromFile, ROUNDING_TOLERANCE);

  std::filesystem::remove_all(channelCacheDir);
}

////////////////////////////////////////////////////////////
/// @brief A newly resolved infidelity is appended to the resolved-infidelity log as one whole record, and a record
///        that cannot be appended throws an error naming the log.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ResolvedInfidelityLogAppendsWholeRecordsAndReportsWriteFailures) {
  const std::string uniqueChannelArgs = "X:23|Y:17|Z:5";
  const std::string physicalMetric = "ChannelInfidelity(AVG)";
  const std::string uniqueChannelIdentifier =
      ConstructParameterizedIdentifier("Depolarizing", Depolarizing::NormalizeArgumentFormat(uniqueChannelArgs));
  const std::filesystem::path channelCacheDir = GetChannelDir() / SanitizeFilenameToken(uniqueChannelIdentifier);
  std::filesystem::remove_all(channelCacheDir);

  Depolarizing channel(uniqueChannelArgs, testNoiseRange);
  const std::filesystem::path cacheFilePath = ResolvedWorstInfidelityCachePath(channel, physicalMetric);
  channel.ResolveChannelInfidelity(1e-4, 1, physicalMetric);
  constexpr std::uintmax_t recordBytes = sizeof(std::uint64_t) + 2 * sizeof(double);
  EXPECT_EQ(std::filesystem::file_size(cacheFilePath), recordBytes);
  std::filesystem::remove(cacheFilePath);
  // A folder at the log path makes the append fail to open.
  std::filesystem::create_directories(cacheFilePath);
  try {
    channel.ResolveChannelInfidelity(2e-4, 1, physicalMetric);
    ADD_FAILURE() << "Appending to an unwritable resolved-infidelity log must throw.";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find(cacheFilePath.string()), std::string::npos) << error.what();
  }

  std::filesystem::remove_all(channelCacheDir);
}

////////////////////////////////////////////////////////////
/// @brief One- and two-qubit AVG targets resolve to different strengths without writing a strength cache, and the
///        Kraus operators of each arity reach the target and its resolved WRST infidelity.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, AverageResolvedStrengthCacheIsSeparatedByArity) {
  const std::string uniqueChannelArgs = "X:29|Y:29|Z:29";
  const std::string physicalMetric = "ChannelInfidelity(AVG)";
  const std::string uniqueChannelIdentifier =
      ConstructParameterizedIdentifier("Depolarizing", Depolarizing::NormalizeArgumentFormat(uniqueChannelArgs));
  const std::filesystem::path channelCacheDir = GetChannelDir() / SanitizeFilenameToken(uniqueChannelIdentifier);
  const std::filesystem::path strengthCacheFilePath = channelCacheDir / "channel_strength_cache.bin";
  std::filesystem::remove_all(channelCacheDir);

  Depolarizing channel(uniqueChannelArgs, testNoiseRange);
  const double targetAverageInfidelity = 1e-3;
  const double oneQubitResolvedInfidelity =
      channel.ResolveChannelInfidelity(targetAverageInfidelity, 1, physicalMetric);
  const double twoQubitResolvedInfidelity =
      channel.ResolveChannelInfidelity(targetAverageInfidelity, 2, physicalMetric);

  ASSERT_FALSE(std::filesystem::exists(strengthCacheFilePath));

  const double oneQubitStrength = channel.GetStrength(oneQubitResolvedInfidelity, 1);
  const double twoQubitStrength = channel.GetStrength(twoQubitResolvedInfidelity, 2);

  EXPECT_FALSE(std::filesystem::exists(strengthCacheFilePath));
  EXPECT_GT(std::abs(oneQubitStrength - twoQubitStrength), ARITY_STRENGTH_DIFFERENCE_THRESHOLD);

  const ChannelBase& channelBase = channel;
  const auto oneQubitKrausOperators = channelBase.GenerateKrausOperators(oneQubitStrength, 1);
  const auto twoQubitKrausOperators = channelBase.GenerateKrausOperators(twoQubitStrength, 2);

  EXPECT_NEAR(
      CalculateAverageChannelInfidelity(oneQubitKrausOperators),
      targetAverageInfidelity,
      std::max(CALIBRATION_ABSOLUTE_TOLERANCE, targetAverageInfidelity * CALIBRATION_RELATIVE_TOLERANCE));
  EXPECT_NEAR(
      CalculateAverageChannelInfidelity(twoQubitKrausOperators),
      targetAverageInfidelity,
      std::max(CALIBRATION_ABSOLUTE_TOLERANCE, targetAverageInfidelity * CALIBRATION_RELATIVE_TOLERANCE));
  EXPECT_NEAR(CalculateChannelInfidelity(oneQubitKrausOperators), oneQubitResolvedInfidelity, ROUNDING_TOLERANCE);
  EXPECT_NEAR(CalculateChannelInfidelity(twoQubitKrausOperators), twoQubitResolvedInfidelity, ROUNDING_TOLERANCE);

  std::filesystem::remove_all(channelCacheDir);
}

////////////////////////////////////////////////////////////
/// @brief Resolving a WRST or unqualified infidelity writes no physical-metric cache.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ResolveChannelInfidelityWorstCaseDoesNotCreatePhysicalMetricCache) {
  const std::string uniqueChannelArgs = "X:19|Y:13|Z:7";
  const std::string uniqueChannelIdentifier =
      ConstructParameterizedIdentifier("Depolarizing", Depolarizing::NormalizeArgumentFormat(uniqueChannelArgs));
  const std::filesystem::path channelCacheDir = GetChannelDir() / SanitizeFilenameToken(uniqueChannelIdentifier);
  std::filesystem::remove_all(channelCacheDir);

  Depolarizing channel(uniqueChannelArgs, testNoiseRange);
  const double noiseParameter = 1e-4;
  EXPECT_DOUBLE_EQ(channel.ResolveChannelInfidelity(noiseParameter, 1, "ChannelInfidelity"), noiseParameter);
  EXPECT_DOUBLE_EQ(channel.ResolveChannelInfidelity(noiseParameter, 1, "ChannelInfidelity(WRST)"), noiseParameter);
  EXPECT_FALSE(std::filesystem::exists(channelCacheDir / "PhysicalMetrics"));

  std::filesystem::remove_all(channelCacheDir);
}

////////////////////////////////////////////////////////////
/// @brief The Unitary(Z) strength for a target infidelity r from about 1.6e-9 to 0.2 is the Z-rotation angle
///        2 asin(sqrt(r)), and sin^2 of half that strength returns r.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, UnitaryZStrengthTracksSingleQubitChannelInfidelity) {
  const std::filesystem::path channelCacheDir = GetChannelDir() / SanitizeFilenameToken("Unitary(Z)");
  std::filesystem::remove(channelCacheDir / "channel_strength_cache.bin");

  const std::tuple<double, double, std::size_t> zNoiseRange = {1e-8, 2e-1, 6};
  auto unitaryZ = std::make_unique<Unitary>("Z", zNoiseRange);
  const ChannelBase& channel = *unitaryZ;

  const std::vector<double> targetInfidelities = {
      1.614816946826636e-09, 2.0522370469677753e-09, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 2e-1};

  for (const double targetInfidelity : targetInfidelities) {
    const double expectedTheta = 2.0 * std::asin(std::sqrt(targetInfidelity));
    const double strength = channel.GetStrength(targetInfidelity, 1);
    const double analyticInfidelity = std::pow(std::sin(strength / 2.0), 2.0);

    EXPECT_NEAR(
        strength,
        expectedTheta,
        std::max(ROTATION_ANGLE_ABSOLUTE_TOLERANCE, expectedTheta * ROTATION_ANGLE_RELATIVE_TOLERANCE))
        << "Unitary(Z) strength should be the RZ angle for target infidelity " << targetInfidelity;
    EXPECT_NEAR(
        analyticInfidelity,
        targetInfidelity,
        std::max(ACCUMULATED_ROUNDING_TOLERANCE, targetInfidelity * ROTATION_INFIDELITY_RELATIVE_TOLERANCE))
        << "Unitary(Z) strength should round-trip through sin^2(theta/2)";
  }
}

////////////////////////////////////////////////////////////
/// @brief A tiny average-infidelity target for Unitary(Z) resolves to a positive worst-case infidelity, an angle at
/// most pi and a nonempty quasi-distribution.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, UnitaryZAverageResolutionHandlesTinyInfidelity) {
  const std::filesystem::path channelCacheDir = GetChannelDir() / SanitizeFilenameToken("Unitary(Z)");
  std::filesystem::remove_all(channelCacheDir);

  const std::tuple<double, double, std::size_t> zNoiseRange = {1e-9, 1e-1, 33};
  Unitary unitaryZ("Z", zNoiseRange);
  const ChannelBase& channel = unitaryZ;

  const double targetAverageInfidelity = 1.07654461284231e-09;
  const double resolvedWorstCaseInfidelity =
      channel.ResolveChannelInfidelity(targetAverageInfidelity, 1, "ChannelInfidelity(AVG)");

  EXPECT_GT(resolvedWorstCaseInfidelity, 0.0);
  EXPECT_LE(unitaryZ.GetStrength(resolvedWorstCaseInfidelity, 1), std::acos(-1.0));
  EXPECT_NO_THROW({
    const auto quasiDistribution = unitaryZ.GetQuasiDistribution(resolvedWorstCaseInfidelity, 1);
    EXPECT_FALSE(quasiDistribution.empty());
  });

  std::filesystem::remove_all(channelCacheDir);
}

////////////////////////////////////////////////////////////
/// @brief Clones keep their identifiers, and a depolarizing clone reproduces the original Kraus operators and PTM.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ChannelCloning) {
  double testInfidelity = 0.05;
  int numQubits = 1;

  auto clonedDepolarizing = depolarizingChannel->Clone();
  EXPECT_NE(clonedDepolarizing, nullptr) << "Cloned channel should not be null";
  EXPECT_EQ(clonedDepolarizing->GetChannelIdentifier(), depolarizingChannel->GetChannelIdentifier())
      << "Cloned channel should have same identifier";

  auto originalKraus = depolarizingChannel->GetKrausOperators(testInfidelity, numQubits);
  auto clonedKraus = clonedDepolarizing->GetKrausOperators(testInfidelity, numQubits);
  EXPECT_TRUE(KrausOperatorsApproximatelyEqual(originalKraus, clonedKraus))
      << "Cloned channel should produce same Kraus operators";

  auto originalPTM = depolarizingChannel->GetPauliTransferMatrix(testInfidelity, numQubits);
  auto clonedPTM = clonedDepolarizing->GetPauliTransferMatrix(testInfidelity, numQubits);
  EXPECT_TRUE(MatricesApproximatelyEqual(originalPTM, clonedPTM)) << "Cloned channel should produce same PTM";

  auto clonedAmplitude = amplitudeDampingChannel->Clone();
  EXPECT_NE(clonedAmplitude, nullptr) << "Cloned amplitude damping channel should not be null";
  EXPECT_EQ(clonedAmplitude->GetChannelIdentifier(), amplitudeDampingChannel->GetChannelIdentifier())
      << "Cloned amplitude damping channel should have same identifier";

  auto clonedUnitary = unitaryChannel->Clone();
  EXPECT_NE(clonedUnitary, nullptr) << "Cloned unitary channel should not be null";
  EXPECT_EQ(clonedUnitary->GetChannelIdentifier(), unitaryChannel->GetChannelIdentifier())
      << "Cloned unitary channel should have same identifier";

  auto clonedNonunitary = nonunitaryChannel->Clone();
  EXPECT_NE(clonedNonunitary, nullptr) << "Cloned nonunitary channel should not be null";
  EXPECT_EQ(clonedNonunitary->GetChannelIdentifier(), nonunitaryChannel->GetChannelIdentifier())
      << "Cloned nonunitary channel should have same identifier";
}

////////////////////////////////////////////////////////////
/// @brief Two-qubit depolarizing Kraus operators and PTM have two-qubit sizes, and its distributions sum to one.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, MultiQubitChannelOperations) {
  double testInfidelity = 0.05;
  int numQubits = 2;

  auto krausOps = depolarizingChannel->GetKrausOperators(testInfidelity, numQubits);
  EXPECT_FALSE(krausOps.empty()) << "2-qubit Kraus operators should not be empty";

  for (const auto& op : krausOps) {
    EXPECT_EQ(op.rows(), 4) << "2-qubit Kraus operators should be 4x4";
    EXPECT_EQ(op.cols(), 4) << "2-qubit Kraus operators should be 4x4";
  }

  auto ptm = depolarizingChannel->GetPauliTransferMatrix(testInfidelity, numQubits);
  EXPECT_EQ(ptm.rows(), 16) << "2-qubit PTM should be 16x16";
  EXPECT_EQ(ptm.cols(), 16) << "2-qubit PTM should be 16x16";

  auto quasiDist = depolarizingChannel->GetQuasiDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(quasiDist.empty()) << "2-qubit quasi-distribution should not be empty";

  double sum = 0.0;
  for (const auto& [operation, weight] : quasiDist) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, ACCUMULATED_ROUNDING_TOLERANCE) << "2-qubit quasi-distribution should sum to 1";

  const auto& samplingDist = depolarizingChannel->GetSamplingDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(samplingDist.empty()) << "2-qubit sampling distribution should not be empty";

  sum = 0.0;
  for (const auto& [operation, weight] : samplingDist) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, ACCUMULATED_ROUNDING_TOLERANCE) << "2-qubit sampling distribution should sum to 1";
}

////////////////////////////////////////////////////////////
/// @brief Depolarizing Kraus operators and PTMs stay finite at infidelities 1e-6 and 0.099.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, NumericalStability) {
  double smallInfidelity = 1e-6;
  auto smallKraus = depolarizingChannel->GetKrausOperators(smallInfidelity, 1);
  EXPECT_FALSE(smallKraus.empty()) << "Should handle very small infidelity values";

  double largeInfidelity = 0.099;  // Just under the maximum
  auto largeKraus = depolarizingChannel->GetKrausOperators(largeInfidelity, 1);
  EXPECT_FALSE(largeKraus.empty()) << "Should handle large infidelity values";

  for (const auto& op : smallKraus) {
    EXPECT_TRUE(op.allFinite()) << "Kraus operators should be finite for small infidelity";
  }

  for (const auto& op : largeKraus) {
    EXPECT_TRUE(op.allFinite()) << "Kraus operators should be finite for large infidelity";
  }

  auto smallPTM = depolarizingChannel->GetPauliTransferMatrix(smallInfidelity, 1);
  auto largePTM = depolarizingChannel->GetPauliTransferMatrix(largeInfidelity, 1);

  EXPECT_TRUE(smallPTM.allFinite()) << "PTM should be finite for small infidelity";
  EXPECT_TRUE(largePTM.allFinite()) << "PTM should be finite for large infidelity";
}

////////////////////////////////////////////////////////////
/// @brief With a cache reset, the constructor deletes the known Kraus, physical-metric and stable-region caches and
///        keeps unknown files in the channel folder.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ConstructorInvalidatesCacheOnResetFlag) {
  const std::string uniqueChannelArgs = "X:7|Y:5|Z:3";
  const std::string uniqueChannelIdentifier =
      ConstructParameterizedIdentifier("Depolarizing", Depolarizing::NormalizeArgumentFormat(uniqueChannelArgs));
  const std::filesystem::path channelCacheDir = GetChannelDir() / SanitizeFilenameToken(uniqueChannelIdentifier);

  if (std::filesystem::exists(channelCacheDir)) {
    std::filesystem::remove_all(channelCacheDir);
  }
  std::filesystem::create_directories(channelCacheDir);

  // Write both known + unknown cache artifacts.
  const std::filesystem::path knownCacheFile = channelCacheDir / "kraus_cache.bin";
  {
    std::ofstream cacheFile(knownCacheFile, std::ios::binary);
    cacheFile << "known-stale";
  }
  const std::filesystem::path physicalMetricsDir = channelCacheDir / "PhysicalMetrics" / "ChannelInfidelity_AVG_";
  std::filesystem::create_directories(physicalMetricsDir);
  const std::filesystem::path resolvedInfidelityCacheFile =
      physicalMetricsDir / "resolved_worst_channel_infidelity.bin";
  {
    std::ofstream cacheFile(resolvedInfidelityCacheFile, std::ios::binary);
    cacheFile << "resolved-stale";
  }
  const std::filesystem::path sentinelFile = channelCacheDir / "stale_cache.bin";
  {
    std::ofstream cacheFile(sentinelFile, std::ios::binary);
    cacheFile << "stale";
  }
  ASSERT_TRUE(std::filesystem::exists(knownCacheFile));
  ASSERT_TRUE(std::filesystem::exists(resolvedInfidelityCacheFile));
  const std::filesystem::path stableRegionDir = channelCacheDir / "StableDistributionRegions";
  std::filesystem::create_directories(stableRegionDir);
  const std::filesystem::path stableRegionFile = stableRegionDir / "1q.bin";
  {
    std::ofstream cacheFile(stableRegionFile, std::ios::binary);
    cacheFile << "stable-region-stale";
  }
  ASSERT_TRUE(std::filesystem::exists(stableRegionFile));
  ASSERT_TRUE(std::filesystem::exists(sentinelFile));

  const bool priorResetCache = RESET_CACHE;
  RESET_CACHE = true;
  // Constructor should remove known cache artifacts and preserve unknown files.
  Depolarizing channel(uniqueChannelArgs, testNoiseRange);
  RESET_CACHE = priorResetCache;
  (void)channel;

  EXPECT_FALSE(std::filesystem::exists(knownCacheFile));
  EXPECT_FALSE(std::filesystem::exists(channelCacheDir / "PhysicalMetrics"));
  EXPECT_FALSE(std::filesystem::exists(stableRegionDir));
  EXPECT_TRUE(std::filesystem::exists(sentinelFile));
}

////////////////////////////////////////////////////////////
/// @brief A cache reset recalibrates derived channel data and regenerates the same random channel from its identifier.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, CacheResetRegeneratesSameChannelAndRecalibratesStrength) {
  constexpr double target = 1e-3;
  const auto originalKraus = nonunitaryChannel->GetKrausOperators(target, 1);
  const bool priorResetCache = RESET_CACHE;
  std::unique_ptr<Nonunitary> recalibrated;
  RESET_CACHE = true;
  try {
    recalibrated = std::make_unique<Nonunitary>("2|0", testNoiseRange);
  } catch (...) {
    RESET_CACHE = priorResetCache;
    throw;
  }
  RESET_CACHE = priorResetCache;
  const auto regenerated = recalibrated->GetKrausOperators(target, 1);
  EXPECT_NEAR(
      CalculateChannelInfidelity(regenerated),
      target,
      std::max(CALIBRATION_ABSOLUTE_TOLERANCE, target * CALIBRATION_RELATIVE_TOLERANCE));
  ASSERT_EQ(regenerated.size(), originalKraus.size());
  for (std::size_t k = 0; k < regenerated.size(); ++k) {
    EXPECT_LT((regenerated[k] - originalKraus[k]).norm(), ACCUMULATED_ROUNDING_TOLERANCE);
  }
  Nonunitary warm("2|0", testNoiseRange);
  const auto cached = warm.GetKrausOperators(target, 1);
  ASSERT_EQ(cached.size(), regenerated.size());
  for (std::size_t k = 0; k < cached.size(); ++k) {
    EXPECT_LT((cached[k] - regenerated[k]).norm(), CACHED_KRAUS_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief The depolarizing PTM equals the PTM of its Kraus operators, and its quasi- and sampling distributions each
///        sum to one.
///
/// The PTM is not reconstructed from the distributions.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ChannelRepresentationConsistency) {
  double testInfidelity = 0.05;
  int numQubits = 1;

  auto krausOps = depolarizingChannel->GetKrausOperators(testInfidelity, numQubits);
  auto ptm = depolarizingChannel->GetPauliTransferMatrix(testInfidelity, numQubits);
  auto quasiDist = depolarizingChannel->GetQuasiDistribution(testInfidelity, numQubits);
  const auto& samplingDist = depolarizingChannel->GetSamplingDistribution(testInfidelity, numQubits);

  auto ptmFromKraus = ComputePauliTransferMatrix(krausOps);
  EXPECT_TRUE(MatricesApproximatelyEqual(ptm, ptmFromKraus))
      << "PTM from GetPauliTransferMatrix should match PTM from Kraus operators";

  EXPECT_FALSE(quasiDist.empty()) << "Quasi-distribution should not be empty";
  EXPECT_FALSE(samplingDist.empty()) << "Sampling distribution should not be empty";

  double exactSum = 0.0;
  for (const auto& [operation, weight] : quasiDist) {
    exactSum += weight;
  }
  EXPECT_NEAR(exactSum, 1.0, ACCUMULATED_ROUNDING_TOLERANCE) << "Quasi-distribution should sum to 1";

  double samplingSum = 0.0;
  for (const auto& [operation, weight] : samplingDist) {
    samplingSum += weight;
  }
  EXPECT_NEAR(samplingSum, 1.0, ACCUMULATED_ROUNDING_TOLERANCE) << "Sampling distribution should sum to 1";
}

////////////////////////////////////////////////////////////
/// @brief Damping distributions restricted to the three-term support of the 1e-3 reference reconstruct the target PTM
///        with weights summing to one from 1e-8 to 1e-3, and the sparse distribution at 1e-9 reconstructs its PTM.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, AmplitudeDampingWeakRestrictedDistributionRetainsSupport) {
  const auto& basis = GetStabilizerChannelPTMs(1);
  const Eigen::MatrixXd referencePTM = amplitudeDampingChannel->GetPauliTransferMatrix(1e-3, 1);
  auto referenceDistribution = CalculateSparseChannelDistribution(referencePTM, 1e-3, basis);
  PruneDistributionByThreshold(referenceDistribution, REFERENCE_PRUNING_THRESHOLD);
  ASSERT_EQ(referenceDistribution.size(), 3u);

  const std::vector<double> targetInfidelities = {1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3};

  for (const double targetInfidelity : targetInfidelities) {
    const Eigen::MatrixXd targetPTM = amplitudeDampingChannel->GetPauliTransferMatrix(targetInfidelity, 1);
    const auto restrictedDistribution =
        CalculateRestrictedChannelDistribution(targetPTM, targetInfidelity, referenceDistribution);

    Eigen::MatrixXd reconstructed = Eigen::MatrixXd::Zero(4, 4);
    double weightSum = 0.0;
    for (const auto& [label, weight] : restrictedDistribution) {
      EXPECT_TRUE(referenceDistribution.contains(label)) << targetInfidelity << " " << label;
      reconstructed += weight * basis.at(label);
      weightSum += weight;
    }
    EXPECT_NEAR(weightSum, 1.0, ROUNDING_TOLERANCE) << targetInfidelity;
    EXPECT_TRUE(targetPTM.isApprox(reconstructed, ACCUMULATED_ROUNDING_TOLERANCE)) << targetInfidelity;
  }

  constexpr double sparseTargetInfidelity = 1e-9;
  const Eigen::MatrixXd sparseTargetPTM = amplitudeDampingChannel->GetPauliTransferMatrix(sparseTargetInfidelity, 1);
  const auto sparseDistribution = CalculateSparseChannelDistribution(sparseTargetPTM, sparseTargetInfidelity, basis);
  Eigen::MatrixXd sparseReconstruction = Eigen::MatrixXd::Zero(4, 4);
  for (const auto& [label, weight] : sparseDistribution) {
    sparseReconstruction += weight * basis.at(label);
  }
  EXPECT_TRUE(sparseTargetPTM.isApprox(sparseReconstruction, ACCUMULATED_ROUNDING_TOLERANCE));
}

////////////////////////////////////////////////////////////
/// @brief QuEST caches validate before sharing, separate arities and retain shared ownership.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, QuestKrausCachesValidateBeforeSharingAndRetainOwnership) {
  Channel channel("AmplitudeDamping", {0.1, 0.2, 2});
  const auto operators = channel().GetQuestKrausMatrices(0.1, 1);
  ASSERT_EQ(operators.size(), 2U);
  EXPECT_EQ(operators.front().get(), channel().GetQuestKrausMatrices(0.1, 1).front().get());
  EXPECT_NE(operators.front().get(), channel().GetQuestKrausMatrices(0.2, 1).front().get());
  EXPECT_EQ(channel().GetQuestKrausMatrices(0.1, 2).size(), 4U);
  EXPECT_THROW(channel().GetQuestCompMatr(0.1, 1), std::runtime_error);
  EXPECT_THROW(channel().GetQuestKrausMatrices(0.1, 0), std::overflow_error);
  Channel copy(channel);
  channel().ClearKrausCaches();
  EXPECT_EQ(operators.front().get(), copy().GetQuestKrausMatrices(0.1, 1).front().get());
  EXPECT_NE(operators.front().get(), channel().GetQuestKrausMatrices(0.1, 1).front().get());
  Qureg state = createQureg(1);
  initZeroState(state);
  leftapplyCompMatr(state, std::vector<int>{0}, *operators.front());
  EXPECT_NEAR(calcTotalProb(state), 1.0, ROUNDING_TOLERANCE);
  destroyQureg(state);
  Channel unitary("Unitary(Z)", {0.1, 0.1, 1});
  const auto& matrix = unitary().GetQuestCompMatr(0.1, 1);
  EXPECT_EQ(&matrix, unitary().GetQuestKrausMatrices(0.1, 1).front().get());
  EXPECT_EQ(*matrix.isApproxUnitary, 1);
  const auto& map = channel().GetQuestKrausMap(0.1, 1);
  EXPECT_EQ(*map.isApproxCPTP, 1);
  EXPECT_EQ(&map, &channel().GetQuestKrausMap(0.1, 1));
  ASSERT_EQ(*matrix.isApproxUnitary, 1);
  ASSERT_EQ(*map.isApproxCPTP, 1);
  Channel retainedUnitary(unitary);
  Channel retainedDamping(channel);
  std::vector<std::future<std::pair<double, double>>> workers;
  for (unsigned worker = 0; worker < 4; ++worker) {
    Channel unitaryCopy(unitary);
    Channel dampingCopy(channel);
    EXPECT_EQ(&matrix, &unitaryCopy().GetQuestCompMatr(0.1, 1));
    EXPECT_EQ(&map, &dampingCopy().GetQuestKrausMap(0.1, 1));
    workers.push_back(std::async(std::launch::async, [unitaryCopy, dampingCopy] {
      Qureg vector = createQureg(1);
      Qureg density = createDensityQureg(1);
      try {
        initZeroState(vector);
        initZeroState(density);
        applyCompMatr(vector, std::vector<int>{0}, unitaryCopy().GetQuestCompMatr(0.1, 1));
        applyPauliX(density, 0);
        mixKrausMap(density, std::vector<int>{0}, dampingCopy().GetQuestKrausMap(0.1, 1));
        const std::pair<double, double> result = {
            calcProbOfQubitOutcome(vector, 0, 0), calcProbOfQubitOutcome(density, 0, 0)};
        destroyQureg(vector);
        destroyQureg(density);
        return result;
      } catch (...) {
        destroyQureg(vector);
        destroyQureg(density);
        throw;
      }
    }));
  }
  unitary().ClearKrausCaches();
  channel().ClearKrausCaches();
  for (auto& worker : workers) {
    const auto [unitaryProbability, dampingProbability] = worker.get();
    EXPECT_NEAR(unitaryProbability, 1.0, ROUNDING_TOLERANCE);
    EXPECT_NEAR(dampingProbability, 0.1, ROUNDING_TOLERANCE);
  }
  EXPECT_EQ(&matrix, &retainedUnitary().GetQuestCompMatr(0.1, 1));
  EXPECT_EQ(&map, &retainedDamping().GetQuestKrausMap(0.1, 1));
  EXPECT_EQ(*matrix.isApproxUnitary, 1);
  EXPECT_EQ(*map.isApproxCPTP, 1);
}

////////////////////////////////////////////////////////////
/// @brief Runtime finite-value predicates reject not-a-number (NaN) and both infinities in tests and optimized helpers.
////////////////////////////////////////////////////////////
TEST(ChannelNumericsTest, FinitePredicatesDetectRuntimeNonfiniteValues) {
  for (const double value : {0.0, -1.0, std::numeric_limits<double>::max()}) {
    volatile double runtimeValue = value;
    EXPECT_TRUE(std::isfinite(runtimeValue));
    EXPECT_TRUE(IsFiniteDistributionDouble(runtimeValue));
  }
  for (const double value :
       {std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity()}) {
    volatile double runtimeValue = value;
    EXPECT_FALSE(std::isfinite(runtimeValue));
    EXPECT_FALSE(IsFiniteDistributionDouble(runtimeValue));
  }
}
