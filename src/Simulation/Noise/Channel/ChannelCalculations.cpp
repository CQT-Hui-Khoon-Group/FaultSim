////////////////////////////////////////////////////////////
/// @file ChannelCalculations.cpp
/// @brief Implementation of utility functions for quantum channel calculations and manipulations.
///
/// This file contains the implementation of utility functions for quantum channel calculations
/// including Pauli Transfer Matrix computations, Choi matrix constructions, Kraus operator
/// manipulations and coherent Pauli expansions, stabilizer channel calculations, distributions, and channel
/// infidelity calculations. Fidelity optimization callbacks receive the Kraus
/// operators defining the channel. MILP denotes a mixed-integer linear program.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "ChannelCalculations.hpp"

#include <Eigen/Sparse>
#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <string_view>
#include <tuple>

#include "ChannelBase.hpp"

////////////////////////////////////////////////////////////
/// @brief Frobenius-norm tolerance on the Kraus completeness residual @f$\sum_k K_k^\dagger K_k - I@f$.
////////////////////////////////////////////////////////////
static constexpr double KRAUS_COMPLETENESS_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Largest coherent Pauli expansion checked for Clifford or output-stabilizer structure (all 16 two-qubit
///        Pauli strings).
////////////////////////////////////////////////////////////
static constexpr std::size_t MAXIMUM_CLASSIFIED_PAULI_TERMS = 16;

////////////////////////////////////////////////////////////
/// @brief Absolute cutoff used when pruning negligible distribution entries.
////////////////////////////////////////////////////////////
static constexpr double DISTRIBUTION_PRUNE_THRESHOLD = 1e-16;

////////////////////////////////////////////////////////////
/// @brief Multiplicative Pauli-transfer-matrix (PTM) distance band for the final dominant-channel weight.
////////////////////////////////////////////////////////////
static constexpr double PTM_DISTANCE_BAND_FACTOR = 10.0;

////////////////////////////////////////////////////////////
/// @brief Nonidentity mass @f$1-c_I@f$ at or below which a distribution is treated as the identity channel.
////////////////////////////////////////////////////////////
static constexpr double NEGLIGIBLE_NONIDENTITY_WEIGHT = 1e-15;

////////////////////////////////////////////////////////////
/// @brief Relative part of the Choi Hermiticity tolerance, scaled by the Choi Frobenius norm.
////////////////////////////////////////////////////////////
static constexpr double CHOI_HERMITICITY_RELATIVE_TOLERANCE = 1e-11;

////////////////////////////////////////////////////////////
/// @brief Absolute floor of the Choi Hermiticity tolerance.
////////////////////////////////////////////////////////////
static constexpr double CHOI_HERMITICITY_ABSOLUTE_TOLERANCE = 1e-14;

////////////////////////////////////////////////////////////
/// @brief Relative part of the allowance for negative Choi eigenvalues, scaled by the matrix magnitude.
////////////////////////////////////////////////////////////
static constexpr double CHOI_POSITIVITY_RELATIVE_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Absolute floor of the allowance for negative Choi eigenvalues.
////////////////////////////////////////////////////////////
static constexpr double CHOI_POSITIVITY_ABSOLUTE_TOLERANCE = 1e-14;

////////////////////////////////////////////////////////////
/// @brief Frobenius-norm tolerance on the Choi input partial trace differing from @f$I/d@f$.
////////////////////////////////////////////////////////////
static constexpr double CHOI_TRACE_PRESERVATION_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Multiple of machine epsilon allowed for floating-point roundoff in tolerance floors and zero tests.
////////////////////////////////////////////////////////////
static constexpr double ROUNDOFF_EPSILON_MULTIPLE = 64.0;

////////////////////////////////////////////////////////////
/// @brief Relative deviation from the target worst-case (WRST) infidelity accepted when certifying an approximation.
////////////////////////////////////////////////////////////
static constexpr double INFIDELITY_CERTIFICATION_RELATIVE_TOLERANCE = 1e-3;

////////////////////////////////////////////////////////////
/// @brief Frobenius norm of the off-diagonal PTM entries at or below which a basis channel is Pauli-diagonal.
////////////////////////////////////////////////////////////
static constexpr double PAULI_DIAGONAL_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Left-component probabilities tried when searching two-label diluted stochastic mixtures.
////////////////////////////////////////////////////////////
static constexpr std::array<double, 9> STOCHASTIC_MIXTURE_WEIGHTS = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9};

////////////////////////////////////////////////////////////
/// @brief Iteration limit of SCS (Splitting Conic Solver) solves.
////////////////////////////////////////////////////////////
static constexpr scs_int SCS_MAXIMUM_ITERATIONS = 200000;

////////////////////////////////////////////////////////////
/// @brief Largest supported qubit count of a GHZ (Greenberger-Horne-Zeilinger) preparation layout.
////////////////////////////////////////////////////////////
static constexpr std::size_t MAXIMUM_GHZ_QUBITS = 9;

////////////////////////////////////////////////////////////
/// @brief Order of the single-qubit Clifford group modulo global phase.
////////////////////////////////////////////////////////////
static constexpr std::size_t SINGLE_QUBIT_CLIFFORD_COUNT = 24;

////////////////////////////////////////////////////////////
/// @brief Order of the two-qubit Clifford group modulo global phase.
////////////////////////////////////////////////////////////
static constexpr std::size_t TWO_QUBIT_CLIFFORD_COUNT = 11520;

////////////////////////////////////////////////////////////
/// @brief Number of single-qubit reset channels, one per Pauli eigenstate.
////////////////////////////////////////////////////////////
static constexpr std::size_t SINGLE_QUBIT_RESET_CHANNEL_COUNT = 6;

////////////////////////////////////////////////////////////
/// @brief Number of two-qubit tensor-product reset channels in the stabilizer dictionary.
////////////////////////////////////////////////////////////
static constexpr std::size_t TWO_QUBIT_RESET_CHANNEL_COUNT = 30;

////////////////////////////////////////////////////////////
/// @brief Multiple of the coefficient tolerance allowed when checking a Pauli reconstruction.
////////////////////////////////////////////////////////////
static constexpr double PAULI_RECONSTRUCTION_TOLERANCE_FACTOR = 10.0;

////////////////////////////////////////////////////////////
/// @brief Magnitude below which a Clifford matrix entry is left out of the sparse conic constraints.
////////////////////////////////////////////////////////////
static constexpr double CLIFFORD_BASIS_ENTRY_CUTOFF = 1e-15;

////////////////////////////////////////////////////////////
/// @brief Choi eigenvalue below which no Kraus operator is formed.
////////////////////////////////////////////////////////////
static constexpr double KRAUS_EIGENVALUE_CUTOFF = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute roundoff allowed in each entry of a PTM's first row when checking trace preservation.
////////////////////////////////////////////////////////////
static constexpr double PTM_TRACE_PRESERVATION_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Largest exact-decomposition tolerance; smaller target infidelities lower it.
////////////////////////////////////////////////////////////
static constexpr double DECOMPOSITION_TOLERANCE_CEILING = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Largest approximate-decomposition tolerance; smaller target infidelities lower it.
////////////////////////////////////////////////////////////
static constexpr double APPROXIMATE_DECOMPOSITION_TOLERANCE_CEILING = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Ratio of the target infidelity to the decomposition tolerance it permits.
////////////////////////////////////////////////////////////
static constexpr double DECOMPOSITION_TOLERANCE_INFIDELITY_DIVISOR = 1000.0;

////////////////////////////////////////////////////////////
/// @brief Squared Frobenius reconstruction error allowed for an exact decomposition.
////////////////////////////////////////////////////////////
static constexpr double DECOMPOSITION_SQUARED_FROBENIUS_TOLERANCE = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Floor of the normalization and solver-input roundoff tolerance of an exact decomposition.
////////////////////////////////////////////////////////////
static constexpr double DECOMPOSITION_VALIDATION_TOLERANCE_FLOOR = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Primal tolerance of the dense linear programs (LPs) solved by CLP, the linear-programming solver of the
///        Computational Infrastructure for Operations Research (COIN-OR) project, and of their independent validation.
////////////////////////////////////////////////////////////
static constexpr double STANDARD_SOLVER_PRIMAL_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Multiple of the primal tolerance allowed on proxy-weight variable bounds when validating an LP solution.
////////////////////////////////////////////////////////////
static constexpr double PROXY_BOUND_VALIDATION_FACTOR = 4.0;

////////////////////////////////////////////////////////////
/// @brief Basis size above which the dense decomposition LP is solved first with the dual simplex method.
////////////////////////////////////////////////////////////
static constexpr std::size_t DUAL_SIMPLEX_CHANNEL_THRESHOLD = 256;

////////////////////////////////////////////////////////////
/// @brief Relative reconstruction error allowed for the identity-normalized nonidentity part of a decomposition.
////////////////////////////////////////////////////////////
static constexpr double NORMALIZED_RECONSTRUCTION_TOLERANCE = 1e-7;

////////////////////////////////////////////////////////////
/// @brief Allowed multiplicative increase of conditional negativity when a search reduces support.
////////////////////////////////////////////////////////////
static constexpr double SPARSE_SUPPORT_NEGATIVITY_FACTOR = 1.05;

////////////////////////////////////////////////////////////
/// @brief Ratio of the decomposition tolerance to the feasibility tolerance handed to SCIP (Solving Constraint
///        Integer Programs) and CLP.
////////////////////////////////////////////////////////////
static constexpr double SOLVER_FEASIBILITY_TOLERANCE_DIVISOR = 10.0;

////////////////////////////////////////////////////////////
/// @brief Absolute allowance on the proxy L1 bound when checking a sparse mixed-integer solution.
////////////////////////////////////////////////////////////
static constexpr double SPARSE_PROXY_L1_ALLOWANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Branch-and-bound node limit, across restarts, of the support-minimizing approximate search.
///
/// A work limit stops the search at the same point on every machine, so the returned distribution does not depend on
/// machine speed. It allows about three minutes of the one-qubit search at a few milliseconds per node.
////////////////////////////////////////////////////////////
static constexpr long long SUPPORT_SEARCH_NODE_LIMIT = 30000;

////////////////////////////////////////////////////////////
/// @brief Simplex iteration limit of the continuous negativity-minimizing linear program solved with CLP.
///
/// A work limit gives the same result on every machine; it allows about ten seconds at the measured iteration rate.
////////////////////////////////////////////////////////////
static constexpr int NEGATIVITY_SEARCH_ITERATION_LIMIT = 1000000;

////////////////////////////////////////////////////////////
/// @brief Smallest nonidentity mass used to scale the homogeneous continuous approximate LP.
////////////////////////////////////////////////////////////
static constexpr double CONTINUOUS_SCALE_FLOOR = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Floor of the primal tolerance of the continuous approximate LP.
////////////////////////////////////////////////////////////
static constexpr double CONTINUOUS_PRIMAL_TOLERANCE_FLOOR = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Largest number of rounds of Choi negative-eigenvector cuts added to an approximate search.
////////////////////////////////////////////////////////////
static constexpr std::size_t MAXIMUM_CHOI_CUT_WAVES = 32;

////////////////////////////////////////////////////////////
/// @brief Smallest weight of the approximate solution tried when blending it into the certified incumbent.
////////////////////////////////////////////////////////////
static constexpr double MINIMUM_INCUMBENT_BLEND_FRACTION = 1.0 / 4096.0;

////////////////////////////////////////////////////////////
/// @brief Allowed multiplicative increase over minimum conditional negativity.
////////////////////////////////////////////////////////////
static constexpr double STABLE_DISTRIBUTION_NEGATIVITY_FACTOR = 1.05;

////////////////////////////////////////////////////////////
/// @brief Primal feasibility and independent-row rank tolerance for continuation.
////////////////////////////////////////////////////////////
static constexpr double STABLE_DISTRIBUTION_MINIMAX_PRIMAL_TOLERANCE = 1e-14;

////////////////////////////////////////////////////////////
/// @brief Conditional reconstruction tolerance used to validate the continuation solution.
///
/// Compact support can leave small residuals in equations omitted from the LP.
/// The final channel reconstruction check uses RESTRICTED_DISTRIBUTION_VALIDATION_TOLERANCE instead.
////////////////////////////////////////////////////////////
static constexpr double STABLE_DISTRIBUTION_MINIMAX_RECONSTRUCTION_TOLERANCE = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Normalization and negativity tolerance used to validate the continuation solution.
////////////////////////////////////////////////////////////
static constexpr double STABLE_DISTRIBUTION_MINIMAX_VALIDATION_TOLERANCE = 1e-7;

////////////////////////////////////////////////////////////
/// @brief Largest number of distinct sign patterns tried by a sampling-envelope fit.
////////////////////////////////////////////////////////////
static constexpr std::size_t MAXIMUM_SIGN_CHOICES = 3;

////////////////////////////////////////////////////////////
/// @brief Rank threshold selecting independent reconstruction rows in a sampling-envelope fit.
////////////////////////////////////////////////////////////
static constexpr double ENVELOPE_RANK_THRESHOLD = 1e-13;

////////////////////////////////////////////////////////////
/// @brief Negativity ceiling at or below which a sampling-envelope fit requires a nonnegative signed sum.
////////////////////////////////////////////////////////////
static constexpr double NONNEGATIVE_SIGNED_SUM_NEGATIVITY = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Primal tolerance of the sampling-envelope LP.
////////////////////////////////////////////////////////////
static constexpr double ENVELOPE_PRIMAL_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Successive reductions of the support-margin lower bound tried when the envelope LP has no solution.
////////////////////////////////////////////////////////////
static constexpr std::array<double, 5> SUPPORT_MARGIN_BACKOFFS = {1e-8, 1e-6, 1e-4, 1e-2, 1.0};

////////////////////////////////////////////////////////////
/// @brief Relative slack within which the distance fit keeps the optimal sampling envelope.
////////////////////////////////////////////////////////////
static constexpr double ENVELOPE_RETENTION_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Floor of the sampling-envelope entries that weight relative probability distances.
////////////////////////////////////////////////////////////
static constexpr double SAMPLING_ENVELOPE_WEIGHT_FLOOR = 1e-4;

////////////////////////////////////////////////////////////
/// @brief Primal tolerance of the final weighted-distance LP of a target envelope fit.
////////////////////////////////////////////////////////////
static constexpr double DISTANCE_FIT_PRIMAL_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Dual tolerance of the final weighted-distance LP of a target envelope fit.
////////////////////////////////////////////////////////////
static constexpr double DISTANCE_FIT_DUAL_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Iteration limit of the final weighted-distance LP of a target envelope fit.
////////////////////////////////////////////////////////////
static constexpr int DISTANCE_FIT_MAXIMUM_ITERATIONS = 2000;

////////////////////////////////////////////////////////////
/// @brief Fitted conditional probability below which an envelope-fit coefficient is set to zero.
////////////////////////////////////////////////////////////
static constexpr double ENVELOPE_PROBABILITY_CUTOFF = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Relative slack on the PTM-distance gamma band when validating an envelope fit.
////////////////////////////////////////////////////////////
static constexpr double ENVELOPE_GAMMA_RELATIVE_SLACK = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Absolute slack on the negativity ceiling when validating an envelope fit.
////////////////////////////////////////////////////////////
static constexpr double ENVELOPE_NEGATIVITY_SLACK = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Relative tolerance within which two sign choices give tied sampling envelopes.
////////////////////////////////////////////////////////////
static constexpr double ENVELOPE_TIE_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Absolute slack on the continuation proxy L1 ceiling.
////////////////////////////////////////////////////////////
static constexpr double CONTINUATION_PROXY_L1_SLACK = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Floor of the reference-coefficient magnitude that scales relative continuation deviations.
////////////////////////////////////////////////////////////
static constexpr double CONTINUATION_RELATIVE_SCALE_FLOOR = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Tolerance of the final normalization, reconstruction and sampling checks of a restricted distribution.
////////////////////////////////////////////////////////////
static constexpr double RESTRICTED_DISTRIBUTION_VALIDATION_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Relative distance from identity at or above which a channel residual is returned without projection.
////////////////////////////////////////////////////////////
static constexpr double RESIDUAL_PROJECTION_DISTANCE_LIMIT = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Multiple of machine epsilon, relative to the PTM norm, by which a residual projection may change it.
////////////////////////////////////////////////////////////
static constexpr double RESIDUAL_PROJECTION_ROUNDOFF_EPSILONS = 8.0;

////////////////////////////////////////////////////////////
/// @brief Golden ratio; @f$\sin(\phi k)@f$ for k = 1, 2, ... gives a deterministic reference perturbation direction.
////////////////////////////////////////////////////////////
static constexpr double GOLDEN_RATIO = 1.618033988749895;

////////////////////////////////////////////////////////////
/// @brief Rank threshold of the decomposition that projects the perturbation direction onto the null space.
////////////////////////////////////////////////////////////
static constexpr double NULL_SPACE_RANK_THRESHOLD = 1e-12;

////////////////////////////////////////////////////////////
/// @brief L1 norm below which the projected perturbation direction is treated as zero.
////////////////////////////////////////////////////////////
static constexpr double MINIMUM_PERTURBATION_DIRECTION_NORM = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Number of bisection steps that locate the largest admissible reference perturbation.
////////////////////////////////////////////////////////////
static constexpr std::size_t PERTURBATION_BISECTION_ITERATIONS = 40;

////////////////////////////////////////////////////////////
/// @brief Bisected admissible perturbation step above which half of that step is applied to the reference.
////////////////////////////////////////////////////////////
static constexpr double MINIMUM_PERTURBATION_STEP = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Absolute slack on the negativity ceiling when accepting a perturbed reference.
////////////////////////////////////////////////////////////
static constexpr double PERTURBATION_NEGATIVITY_SLACK = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Relative distance from identity below which a restricted decomposition is solved on an amplified residual.
////////////////////////////////////////////////////////////
static constexpr double WEAK_CHANNEL_AMPLIFICATION_DISTANCE = 1e-5;

////////////////////////////////////////////////////////////
/// @brief Relative distance from identity of the amplified weak-channel PTM.
////////////////////////////////////////////////////////////
static constexpr double AMPLIFIED_IDENTITY_DISTANCE = 1e-3;

////////////////////////////////////////////////////////////
/// @brief Target infidelity passed to the minimum-negativity solve of an amplified weak-channel PTM.
////////////////////////////////////////////////////////////
static constexpr double AMPLIFIED_SOLVE_INFIDELITY = 1e-3;

////////////////////////////////////////////////////////////
/// @brief Identity text, completed with the state dimension, whose DeriveSeed() seeds the random optimizer starts of
///        the worst-case fidelity search.
////////////////////////////////////////////////////////////
static constexpr std::string_view WORST_CASE_FIDELITY_START_IDENTITY = "WorstCaseFidelityStarts";

////////////////////////////////////////////////////////////
/// @brief Number of random general states that start the worst-case fidelity search.
////////////////////////////////////////////////////////////
static constexpr std::size_t WORST_CASE_FIDELITY_RANDOM_STARTS = 16;

////////////////////////////////////////////////////////////
/// @brief Absolute angle tolerance of each worst-case fidelity optimizer run.
////////////////////////////////////////////////////////////
static constexpr double WORST_CASE_FIDELITY_ANGLE_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance on the scaled objective of each worst-case fidelity optimizer run.
////////////////////////////////////////////////////////////
static constexpr double WORST_CASE_FIDELITY_OBJECTIVE_TOLERANCE = 1e-11;

////////////////////////////////////////////////////////////
/// @brief State amplitude at or below which a component sets no phase when converting a state to angles.
////////////////////////////////////////////////////////////
static constexpr double NEGLIGIBLE_STATE_AMPLITUDE = 1e-14;

////////////////////////////////////////////////////////////
/// @brief Remaining squared norm at or below which a polar angle is left at zero when converting a state to angles.
////////////////////////////////////////////////////////////
static constexpr double NEGLIGIBLE_REMAINING_NORM_SQUARED = 1e-28;

////////////////////////////////////////////////////////////
/// @brief Floor of the infidelity scale that divides the worst-case fidelity objective.
////////////////////////////////////////////////////////////
static constexpr double WORST_CASE_FIDELITY_OBJECTIVE_SCALE_FLOOR = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Evaluation budget of the initial global worst-case fidelity search.
////////////////////////////////////////////////////////////
static constexpr int WORST_CASE_FIDELITY_GLOBAL_EVALUATIONS = 1000;

////////////////////////////////////////////////////////////
/// @brief Evaluation budget of the global search repeated when local methods disagree.
////////////////////////////////////////////////////////////
static constexpr int WORST_CASE_FIDELITY_EXTENDED_GLOBAL_EVALUATIONS = 4000;

////////////////////////////////////////////////////////////
/// @brief Evaluation budget of the first gradient refinement from each start.
////////////////////////////////////////////////////////////
static constexpr int WORST_CASE_FIDELITY_LOCAL_EVALUATIONS = 256;

////////////////////////////////////////////////////////////
/// @brief Evaluation budget of a longer gradient refinement after a budget stop or the repeated global search.
////////////////////////////////////////////////////////////
static constexpr int WORST_CASE_FIDELITY_EXTENDED_LOCAL_EVALUATIONS = 1024;

////////////////////////////////////////////////////////////
/// @brief Evaluation budget of the derivative-free fallback and of the gradient refinements after it and after
///        polishing.
////////////////////////////////////////////////////////////
static constexpr int WORST_CASE_FIDELITY_FALLBACK_EVALUATIONS = 512;

////////////////////////////////////////////////////////////
/// @brief Evaluation budget of the derivative-free polish of the best candidate.
////////////////////////////////////////////////////////////
static constexpr int WORST_CASE_FIDELITY_POLISH_EVALUATIONS = 1200;

////////////////////////////////////////////////////////////
/// @brief Evaluation budget of the derivative-free polish after the repeated global search or a disagreement.
////////////////////////////////////////////////////////////
static constexpr int WORST_CASE_FIDELITY_EXTENDED_POLISH_EVALUATIONS = 2400;

////////////////////////////////////////////////////////////
/// @brief Evaluation budget of the gradient refinement run when the converged and best fidelities disagree.
////////////////////////////////////////////////////////////
static constexpr int WORST_CASE_FIDELITY_AGREEMENT_EVALUATIONS = 2048;

////////////////////////////////////////////////////////////
/// @brief Improvement by the polish, relative to the objective scale, that triggers the repeated global search.
////////////////////////////////////////////////////////////
static constexpr double WORST_CASE_FIDELITY_POLISH_DISAGREEMENT = 1e-7;

////////////////////////////////////////////////////////////
/// @brief Absolute floor of the agreement tolerance between the best and the best converged fidelity.
////////////////////////////////////////////////////////////
static constexpr double WORST_CASE_FIDELITY_AGREEMENT_ABSOLUTE_TOLERANCE = 2e-13;

////////////////////////////////////////////////////////////
/// @brief Agreement tolerance between the best and the best converged fidelity, relative to the objective scale.
////////////////////////////////////////////////////////////
static constexpr double WORST_CASE_FIDELITY_AGREEMENT_RELATIVE_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Magnitude of a negative average infidelity that is treated as roundoff and returned as zero.
////////////////////////////////////////////////////////////
static constexpr double AVERAGE_INFIDELITY_ROUNDOFF = 1e-12;

void ValidateKrausOperators(const std::vector<Eigen::MatrixXcd>& operators, const std::size_t numQubits) {
  if (numQubits == 0 || numQubits >= std::numeric_limits<Eigen::Index>::digits) {
    throw std::runtime_error("ValidateKrausOperators: invalid target count");
  }
  const Eigen::Index dimension = Eigen::Index{1} << numQubits;
  if (operators.empty()) {
    throw std::runtime_error("ValidateKrausOperators: empty channel");
  }
  for (const auto& op : operators) {
    if (op.rows() != dimension || op.cols() != dimension) {
      throw std::runtime_error("ValidateKrausOperators: operator dimension mismatch");
    }
    for (Eigen::Index i = 0; i < op.size(); ++i) {
      if (!IsFiniteDistributionDouble(op.data()[i].real()) || !IsFiniteDistributionDouble(op.data()[i].imag())) {
        throw std::runtime_error("ValidateKrausOperators: nonfinite operator");
      }
    }
  }
  Eigen::MatrixXcd completeness = Eigen::MatrixXcd::Zero(dimension, dimension);
  for (const auto& op : operators) {
    completeness.noalias() += op.adjoint() * op;
  }
  const double residual = (completeness - Eigen::MatrixXcd::Identity(dimension, dimension)).norm();
  if (!IsFiniteDistributionDouble(residual) || residual > KRAUS_COMPLETENESS_TOLERANCE) {
    throw std::runtime_error("ValidateKrausOperators: channel is not trace preserving");
  }
}

void ClassifyKrausPauliOperator(KrausPauliOperator& op, const std::size_t arity) {
  if (op.terms.empty() || op.terms.size() > MAXIMUM_CLASSIFIED_PAULI_TERMS || arity > 2) {
    return;
  }
  const std::array<std::complex<double>, 4> phase = {{{1, 0}, {0, 1}, {-1, 0}, {0, -1}}};
  const std::array<std::complex<int>, 4> integerPhase = {{{1, 0}, {0, 1}, {-1, 0}, {0, -1}}};
  std::vector<std::complex<int>> weights;
  for (const auto& term : op.terms) {
    unsigned p = 0;
    while (p < 4 && term.coefficient != op.terms.front().coefficient * phase[p]) {
      ++p;
    }
    if (p == 4) {
      return;  // Never snap a nearly-Clifford operator to a Clifford.
    }
    weights.push_back(integerPhase[p]);
  }
  const auto ProductPhase = [](std::size_t x, std::size_t z, std::size_t xx, std::size_t zz) {
    return (std::popcount(x & z) + std::popcount(xx & zz) - std::popcount((x ^ xx) & (z ^ zz)) +
            2 * std::popcount(z & xx)) &
        3;
  };
  const auto Conjugate = [&](std::size_t x, std::size_t z, bool inverse) {
    std::map<std::pair<std::size_t, std::size_t>, std::complex<int>> result;
    for (std::size_t a = 0; a < op.terms.size(); ++a) {
      const auto& left = op.terms[a];
      const auto firstPhase = ProductPhase(left.x, left.z, x, z);
      for (std::size_t b = 0; b < op.terms.size(); ++b) {
        const auto& right = op.terms[b];
        const auto p = (firstPhase + ProductPhase(left.x ^ x, left.z ^ z, right.x, right.z)) & 3;
        result[{left.x ^ x ^ right.x, left.z ^ z ^ right.z}] +=
            integerPhase[p] * (inverse ? std::conj(weights[a]) * weights[b] : weights[a] * std::conj(weights[b]));
      }
    }
    std::erase_if(result, [](const auto& entry) { return entry.second == std::complex<int>{}; });
    return result;
  };
  const int count = static_cast<int>(op.terms.size());
  const auto gram = Conjugate(0, 0, false);
  const auto identity = gram.find({0, 0});
  if (identity == gram.end() || identity->second != std::complex<int>(count, 0)) {
    return;
  }
  if (gram.size() == 2) {
    for (const auto& [mask, value] : gram) {
      if (mask != std::pair<std::size_t, std::size_t>{0, 0} && value.imag() == 0 && std::abs(value.real()) == count) {
        op.outputStabilizer = KrausPauliTerm{mask.first, mask.second, (value.real() > 0) ? 1.0 : -1.0};
      }
    }
  }
  if (gram.size() != 1) {
    return;
  }
  for (std::size_t q = 0; q < arity; ++q) {
    for (const bool z : {false, true}) {
      const auto bit = std::size_t{1} << (arity - 1 - q);
      const auto image = Conjugate(z ? 0 : bit, z ? bit : 0, true);
      if (image.size() != 1 || image.begin()->second.imag() != 0 || std::abs(image.begin()->second.real()) != count) {
        op.inverseCliffordImages.clear();
        return;
      }
      const auto& [mask, value] = *image.begin();
      op.inverseCliffordImages.push_back({mask.first, mask.second, (value.real() > 0) ? 1.0 : -1.0});
    }
  }
  op.cliffordProbability = static_cast<double>(count) * std::norm(op.terms.front().coefficient);
}

KrausPauliExpansion ExpandKrausOperators(const std::vector<Eigen::MatrixXcd>& operators, const std::size_t numQubits) {
  ValidateKrausOperators(operators, numQubits);
  const std::size_t dimension = std::size_t{1} << numQubits;
  const std::array<std::complex<double>, 4> phases = {{{1, 0}, {0, -1}, {-1, 0}, {0, 1}}};
  KrausPauliExpansion result(operators.size());
  std::vector<std::complex<double>> work(dimension);
  for (std::size_t j = 0; j < operators.size(); ++j) {
    for (std::size_t x = 0; x < dimension; ++x) {
      for (std::size_t b = 0; b < dimension; ++b) {
        work[b] = operators[j](b ^ x, b);
      }
      for (std::size_t stride = 1; stride < dimension; stride *= 2) {
        for (std::size_t block = 0; block < dimension; block += 2 * stride) {
          for (std::size_t i = 0; i < stride; ++i) {
            const auto a = work[block + i];
            const auto b = work[block + stride + i];
            work[block + i] = a + b;
            work[block + stride + i] = a - b;
          }
        }
      }
      for (std::size_t z = 0; z < dimension; ++z) {
        const auto coefficient = work[z] * phases[std::popcount(x & z) & 3] / static_cast<double>(dimension);
        if (coefficient != std::complex<double>{}) {
          result[j].terms.push_back({x, z, coefficient});
        }
      }
    }
    ClassifyKrausPauliOperator(result[j], numQubits);
  }
  return result;
}

bool IsFiniteDistributionDouble(double value) {
  constexpr std::uint64_t exponentMask = 0x7ff0000000000000ULL;
  return (std::bit_cast<std::uint64_t>(value) & exponentMask) != exponentMask;
}

Eigen::MatrixXd ReconstructDistributionPTM(
    const std::unordered_map<std::string, double>& distribution,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs,
    Eigen::Index dimension) {
  Eigen::MatrixXd reconstructed = Eigen::MatrixXd::Zero(dimension, dimension);
  for (const auto& [label, coefficient] : distribution) {
    const auto basisIt = basisChannelPTMs.find(label);
    if (basisIt == basisChannelPTMs.end()) {
      throw std::invalid_argument(
          "ReconstructDistributionPTM: distribution contains unknown basis label '" + label + "'.");
    }
    reconstructed += coefficient * basisIt->second;
  }
  return reconstructed;
}

double CalculateDistributionProxyNegativity(const std::unordered_map<std::string, double>& distribution) {
  const auto identityIt = distribution.find("I");
  const double identityWeight = ((identityIt == distribution.end()) ? 0.0 : identityIt->second);
  const double gamma = 1.0 - identityWeight;
  if (std::abs(gamma) <= NEGLIGIBLE_NONIDENTITY_WEIGHT) {
    return 0.0;
  }
  double negativity = 0.0;
  for (const auto& [label, coefficient] : distribution) {
    if (label != "I") {
      negativity += std::max(0.0, -coefficient / gamma);
    }
  }
  return negativity;
}

bool CertifyApproximateDistribution(
    const std::unordered_map<std::string, double>& candidate,
    double maximumProxyNegativity,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs,
    const Eigen::MatrixXd& targetPTM,
    double targetInfidelity,
    double approximationTolerance) {
  if (candidate.empty()) {
    return false;
  }
  const double identityWeight = (candidate.contains("I") ? candidate.at("I") : 0.0);
  if (!IsFiniteDistributionDouble(maximumProxyNegativity) || maximumProxyNegativity < 0.0 || identityWeight < 0.0 ||
      identityWeight > 1.0) {
    return false;
  }
  double coefficientSum = 0.0;
  for (const auto& [label, coefficient] : candidate) {
    if (!IsFiniteDistributionDouble(coefficient) || !basisChannelPTMs.contains(label)) {
      return false;
    }
    coefficientSum += coefficient;
  }
  const double numericalTolerance = 1e-12;
  if (std::abs(coefficientSum - 1.0) > numericalTolerance) {
    return false;
  }

  const Eigen::MatrixXd reconstructedPTM = ReconstructDistributionPTM(candidate, basisChannelPTMs, targetPTM.rows());
  if (!reconstructedPTM.allFinite()) {
    return false;
  }
  const double identityDistance =
      (reconstructedPTM - Eigen::MatrixXd::Identity(targetPTM.rows(), targetPTM.cols())).norm() /
      std::sqrt(static_cast<double>(targetPTM.rows()));
  const double gamma = 1.0 - identityWeight;
  if (gamma + numericalTolerance < identityDistance / PTM_DISTANCE_BAND_FACTOR ||
      gamma > PTM_DISTANCE_BAND_FACTOR * identityDistance + numericalTolerance) {
    return false;
  }
  const double relativePTMError = (reconstructedPTM - targetPTM).norm() / std::max(1.0, targetPTM.norm());
  if (relativePTMError > approximationTolerance + numericalTolerance) {
    return false;
  }

  const Eigen::MatrixXcd choi = ConstructChoiFromPTM(reconstructedPTM);
  const double hermiticityResidual = (choi - choi.adjoint()).norm();
  if (hermiticityResidual >
      std::max(CHOI_HERMITICITY_ABSOLUTE_TOLERANCE, CHOI_HERMITICITY_RELATIVE_TOLERANCE * std::max(1.0, choi.norm()))) {
    return false;
  }
  const Eigen::MatrixXcd hermitianChoi = 0.5 * (choi + choi.adjoint());
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> eigenSolver(hermitianChoi);
  if (eigenSolver.info() != Eigen::Success) {
    return false;
  }
  const double choiTolerance =
      std::max(CHOI_POSITIVITY_ABSOLUTE_TOLERANCE, CHOI_POSITIVITY_RELATIVE_TOLERANCE * std::max(1.0, choi.norm()));
  if (eigenSolver.eigenvalues().minCoeff() < -choiTolerance) {
    return false;
  }

  const Eigen::Index hilbertDimension =
      static_cast<Eigen::Index>(std::llround(std::sqrt(static_cast<double>(choi.rows()))));
  if (hilbertDimension <= 0 || hilbertDimension * hilbertDimension != choi.rows()) {
    return false;
  }
  Eigen::MatrixXcd inputPartialTrace = Eigen::MatrixXcd::Zero(hilbertDimension, hilbertDimension);
  for (Eigen::Index inputRow = 0; inputRow < hilbertDimension; ++inputRow) {
    for (Eigen::Index inputColumn = 0; inputColumn < hilbertDimension; ++inputColumn) {
      for (Eigen::Index outputIndex = 0; outputIndex < hilbertDimension; ++outputIndex) {
        inputPartialTrace(inputRow, inputColumn) +=
            choi(outputIndex + inputRow * hilbertDimension, outputIndex + inputColumn * hilbertDimension);
      }
    }
  }
  const Eigen::MatrixXcd normalizedTraceTarget =
      Eigen::MatrixXcd::Identity(hilbertDimension, hilbertDimension) / static_cast<double>(hilbertDimension);
  if ((inputPartialTrace - normalizedTraceTarget).norm() > CHOI_TRACE_PRESERVATION_TOLERANCE) {
    return false;
  }

  std::vector<Eigen::MatrixXcd> krausOperators;
  try {
    krausOperators = ConstructKrausFromChoi(choi);
  } catch (const std::exception&) {
    return false;
  }
  Eigen::MatrixXcd completeness = Eigen::MatrixXcd::Zero(hilbertDimension, hilbertDimension);
  for (const Eigen::MatrixXcd& kraus : krausOperators) {
    completeness += kraus.adjoint() * kraus;
  }
  if ((completeness - Eigen::MatrixXcd::Identity(hilbertDimension, hilbertDimension)).norm() >
      KRAUS_COMPLETENESS_TOLERANCE) {
    return false;
  }

  double achievedInfidelity = 0.0;
  try {
    achievedInfidelity = CalculateChannelInfidelity(krausOperators);
  } catch (const std::exception&) {
    return false;
  }
  const double infidelityTolerance = std::max(
      ROUNDOFF_EPSILON_MULTIPLE * std::numeric_limits<double>::epsilon(),
      INFIDELITY_CERTIFICATION_RELATIVE_TOLERANCE * targetInfidelity);
  if (!IsFiniteDistributionDouble(achievedInfidelity) ||
      std::abs(achievedInfidelity - targetInfidelity) > infidelityTolerance) {
    return false;
  }
  if (CalculateDistributionProxyNegativity(candidate) > maximumProxyNegativity + numericalTolerance) {
    return false;
  }
  return true;
}

double CalculateStochasticCandidateInfidelity(const Eigen::MatrixXd& conditionalPTM) {
  if (!conditionalPTM.allFinite()) {
    throw std::invalid_argument("CalculateStochasticCandidateInfidelity: nonfinite candidate PTM.");
  }
  static thread_local std::map<std::vector<double>, double> candidateInfidelities;
  const std::vector<double> key(conditionalPTM.data(), conditionalPTM.data() + conditionalPTM.size());
  if (const auto entry = candidateInfidelities.find(key); entry != candidateInfidelities.end()) {
    return entry->second;
  }
  const double infidelity = CalculateChannelInfidelity(conditionalPTM);
  candidateInfidelities.emplace(key, infidelity);
  return infidelity;
}

std::optional<std::unordered_map<std::string, double>> FindCertifiedStochasticApproximation(
    const Eigen::MatrixXd& targetPTM,
    double targetInfidelity,
    double approximationTolerance,
    std::size_t numQubits,
    const std::unordered_map<std::string, double>& exactIncumbent,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs) {
  const auto identityIt = basisChannelPTMs.find("I");
  if (identityIt == basisChannelPTMs.end()) {
    return std::nullopt;
  }
  const Eigen::MatrixXd& identityPTM = identityIt->second;
  std::vector<std::string> candidateLabels;
  std::vector<std::string> pairLabels;
  for (const auto& [label, basisPTM] : basisChannelPTMs) {
    if (label == "I") {
      continue;
    }
    Eigen::MatrixXd offDiagonalPTM = basisPTM;
    offDiagonalPTM.diagonal().setZero();
    const bool isPauliDiagonal = (offDiagonalPTM.norm() <= PAULI_DIAGONAL_TOLERANCE);
    if (numQubits == 1 || isPauliDiagonal || exactIncumbent.contains(label)) {
      candidateLabels.push_back(label);
    }
    if (numQubits == 1 || isPauliDiagonal) {
      pairLabels.push_back(label);
    }
  }
  std::sort(candidateLabels.begin(), candidateLabels.end());
  std::sort(pairLabels.begin(), pairLabels.end());

  const auto BuildDilutedCandidate =
      [&]<typename ComponentRange>(
          const ComponentRange& components) -> std::optional<std::unordered_map<std::string, double>> {
    Eigen::MatrixXd conditionalPTM = Eigen::MatrixXd::Zero(targetPTM.rows(), targetPTM.cols());
    for (const auto& [label, conditionalWeight] : components) {
      conditionalPTM += conditionalWeight * basisChannelPTMs.at(label);
    }
    double conditionalInfidelity = 0.0;
    try {
      conditionalInfidelity = CalculateStochasticCandidateInfidelity(conditionalPTM);
    } catch (const std::exception&) {
      return std::nullopt;
    }
    if (!IsFiniteDistributionDouble(conditionalInfidelity) || conditionalInfidelity <= 0.0) {
      return std::nullopt;
    }
    const double gamma = targetInfidelity / conditionalInfidelity;
    if (!IsFiniteDistributionDouble(gamma) || gamma < 0.0 || gamma > 1.0) {
      return std::nullopt;
    }

    std::unordered_map<std::string, double> distribution;
    if (1.0 - gamma > DISTRIBUTION_PRUNE_THRESHOLD) {
      distribution["I"] = 1.0 - gamma;
    }
    for (const auto& [label, conditionalWeight] : components) {
      const double coefficient = gamma * conditionalWeight;
      if (coefficient > DISTRIBUTION_PRUNE_THRESHOLD) {
        distribution[label] += coefficient;
      }
    }
    const Eigen::MatrixXd reconstructedPTM = (1.0 - gamma) * identityPTM + gamma * conditionalPTM;
    const double relativePTMError = (reconstructedPTM - targetPTM).norm() / std::max(1.0, targetPTM.norm());
    if (relativePTMError > approximationTolerance) {
      return std::nullopt;
    }
    return distribution;
  };

  const auto CandidatePTMError = [&](const std::unordered_map<std::string, double>& distribution) {
    return (ReconstructDistributionPTM(distribution, basisChannelPTMs, targetPTM.rows()) - targetPTM).norm();
  };
  std::optional<std::unordered_map<std::string, double>> bestCandidate;
  double bestCandidateError = std::numeric_limits<double>::infinity();
  const double candidateErrorTieTolerance =
      ROUNDOFF_EPSILON_MULTIPLE * std::numeric_limits<double>::epsilon() * std::max(1.0, targetPTM.norm());
  const auto IsStrictlyBetterCandidate = [&](double candidateError) {
    return !bestCandidate || candidateError < bestCandidateError - candidateErrorTieTolerance;
  };
  for (const std::string& label : candidateLabels) {
    const std::array<std::pair<std::string, double>, 1> components = {std::pair<std::string, double>{label, 1.0}};
    if (auto candidate = BuildDilutedCandidate(components)) {
      const double candidateError = CandidatePTMError(*candidate);
      if (IsStrictlyBetterCandidate(candidateError) &&
          CertifyApproximateDistribution(
              *candidate,
              CalculateDistributionProxyNegativity(exactIncumbent),
              basisChannelPTMs,
              targetPTM,
              targetInfidelity,
              approximationTolerance)) {
        bestCandidate = std::move(candidate);
        bestCandidateError = candidateError;
      }
    }
  }
  if (bestCandidate) {
    return bestCandidate;
  }

  for (std::size_t leftIndex = 0; leftIndex < pairLabels.size(); ++leftIndex) {
    for (std::size_t rightIndex = leftIndex + 1; rightIndex < pairLabels.size(); ++rightIndex) {
      for (const double leftWeight : STOCHASTIC_MIXTURE_WEIGHTS) {
        const std::array<std::pair<std::string, double>, 2> components = {
            std::pair<std::string, double>{pairLabels[leftIndex], leftWeight},
            std::pair<std::string, double>{pairLabels[rightIndex], 1.0 - leftWeight}};
        if (auto candidate = BuildDilutedCandidate(components)) {
          const double candidateError = CandidatePTMError(*candidate);
          if (IsStrictlyBetterCandidate(candidateError) &&
              CertifyApproximateDistribution(
                  *candidate,
                  CalculateDistributionProxyNegativity(exactIncumbent),
                  basisChannelPTMs,
                  targetPTM,
                  targetInfidelity,
                  approximationTolerance)) {
            bestCandidate = std::move(candidate);
            bestCandidateError = candidateError;
          }
        }
      }
    }
  }
  return bestCandidate;
}

std::optional<std::unordered_map<std::string, double>> CalibrateApproximateDistributionInfidelity(
    const std::unordered_map<std::string, double>& candidate,
    double maximumProxyNegativity,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs,
    const Eigen::MatrixXd& targetPTM,
    double targetInfidelity,
    double approximationTolerance) {
  const double identityWeight = (candidate.contains("I") ? candidate.at("I") : 0.0);
  const double gamma = 1.0 - identityWeight;
  if (!IsFiniteDistributionDouble(gamma) || gamma <= NEGLIGIBLE_NONIDENTITY_WEIGHT) {
    return std::nullopt;
  }

  Eigen::MatrixXd conditionalPTM = Eigen::MatrixXd::Zero(targetPTM.rows(), targetPTM.cols());
  for (const auto& [label, coefficient] : candidate) {
    if (label != "I") {
      conditionalPTM += (coefficient / gamma) * basisChannelPTMs.at(label);
    }
  }
  double conditionalInfidelity = 0.0;
  try {
    conditionalInfidelity = CalculateStochasticCandidateInfidelity(conditionalPTM);
  } catch (const std::exception&) {
    return std::nullopt;
  }
  if (!IsFiniteDistributionDouble(conditionalInfidelity) || conditionalInfidelity <= 0.0) {
    return std::nullopt;
  }
  const double calibratedGamma = targetInfidelity / conditionalInfidelity;
  if (!IsFiniteDistributionDouble(calibratedGamma) || calibratedGamma < 0.0 || calibratedGamma > 1.0) {
    return std::nullopt;
  }

  std::unordered_map<std::string, double> calibrated;
  if (1.0 - calibratedGamma > DISTRIBUTION_PRUNE_THRESHOLD) {
    calibrated["I"] = 1.0 - calibratedGamma;
  }
  for (const auto& [label, coefficient] : candidate) {
    if (label == "I") {
      continue;
    }
    const double calibratedCoefficient = calibratedGamma * coefficient / gamma;
    if (std::abs(calibratedCoefficient) > DISTRIBUTION_PRUNE_THRESHOLD) {
      calibrated[label] = calibratedCoefficient;
    }
  }
  if (!CertifyApproximateDistribution(
          calibrated, maximumProxyNegativity, basisChannelPTMs, targetPTM, targetInfidelity, approximationTolerance)) {
    return std::nullopt;
  }
  return calibrated;
}

void PruneDistributionByThreshold(std::unordered_map<std::string, double>& distribution, double threshold) {
  for (auto it = distribution.begin(); it != distribution.end();) {
    if (std::abs(it->second) <= threshold) {
      it = distribution.erase(it);
    } else {
      ++it;
    }
  }
}

Eigen::VectorXd SolveConicProblemWithSCS(
    const Eigen::SparseMatrix<double>& constraintMatrix,
    const Eigen::VectorXd& constraintVector,
    const Eigen::VectorXd& objectiveVector,
    scs_int zeroConeSize,
    const std::vector<scs_int>& secondOrderConeSizes,
    double solverTolerance,
    const std::string& context) {
  if (constraintMatrix.rows() != constraintVector.size()) {
    throw std::invalid_argument(context + ": constraint matrix row count must match constraint vector size.");
  }
  if (constraintMatrix.cols() != objectiveVector.size()) {
    throw std::invalid_argument(context + ": constraint matrix column count must match objective vector size.");
  }

  Eigen::SparseMatrix<double> compressedConstraintMatrix = constraintMatrix;
  compressedConstraintMatrix.makeCompressed();

  const auto ToScsInt = [&context](Eigen::Index value) -> scs_int {
    return CheckedIntegerCast<scs_int>(value, context + " SCS integer value");
  };

  std::vector<scs_float> matrixValues;
  std::vector<scs_int> rowIndices;
  std::vector<scs_int> columnPointers;
  {
    const Eigen::SparseMatrix<double>& sparseMatrix = compressedConstraintMatrix;
    matrixValues.resize(sparseMatrix.nonZeros());
    rowIndices.resize(sparseMatrix.nonZeros());
    columnPointers.resize(sparseMatrix.outerSize() + 1);

    for (Eigen::Index index = 0; index < sparseMatrix.nonZeros(); ++index) {
      matrixValues[index] = sparseMatrix.valuePtr()[index];
      rowIndices[index] = ToScsInt(sparseMatrix.innerIndexPtr()[index]);
    }
    for (Eigen::Index index = 0; index < sparseMatrix.outerSize(); ++index) {
      columnPointers[index] = ToScsInt(sparseMatrix.outerIndexPtr()[index]);
    }
    columnPointers.back() = ToScsInt(sparseMatrix.nonZeros());
  }

  ScsMatrix scsConstraintMatrix{};
  scsConstraintMatrix.x = (matrixValues.empty() ? SCS_NULL : matrixValues.data());
  scsConstraintMatrix.i = (rowIndices.empty() ? SCS_NULL : rowIndices.data());
  scsConstraintMatrix.p = columnPointers.data();
  scsConstraintMatrix.m = ToScsInt(compressedConstraintMatrix.rows());
  scsConstraintMatrix.n = ToScsInt(compressedConstraintMatrix.cols());

  std::vector<scs_float> rhs(constraintVector.size());
  std::vector<scs_float> objective(objectiveVector.size());
  for (Eigen::Index index = 0; index < constraintVector.size(); ++index) {
    rhs[index] = constraintVector(index);
  }
  for (Eigen::Index index = 0; index < objectiveVector.size(); ++index) {
    objective[index] = objectiveVector(index);
  }

  ScsData problemData{};
  problemData.m = ToScsInt(constraintMatrix.rows());
  problemData.n = ToScsInt(constraintMatrix.cols());
  problemData.A = &scsConstraintMatrix;
  problemData.P = SCS_NULL;
  problemData.b = rhs.data();
  problemData.c = objective.data();

  std::vector<scs_int> socSizes = secondOrderConeSizes;
  ScsCone cone{};
  cone.z = zeroConeSize;
  cone.q = (socSizes.empty() ? SCS_NULL : socSizes.data());
  cone.qsize = CheckedIntegerCast<scs_int>(socSizes.size(), context + " second-order cone count");

  ScsSettings settings{};
  scs_set_default_settings(&settings);
  settings.verbose = 0;
  settings.eps_abs = solverTolerance;
  settings.eps_rel = solverTolerance;
  settings.eps_infeas = solverTolerance;
  settings.max_iters = SCS_MAXIMUM_ITERATIONS;

  std::vector<scs_float> primalSolution(problemData.n, 0.0);
  std::vector<scs_float> dualSolution(problemData.m, 0.0);
  std::vector<scs_float> slackSolution(problemData.m, 0.0);
  ScsSolution solution{};
  solution.x = primalSolution.data();
  solution.y = dualSolution.data();
  solution.s = slackSolution.data();

  ScsInfo info{};
  const scs_int status = scs(&problemData, &cone, &settings, &solution, &info);
  if (status != SCS_SOLVED && status != SCS_SOLVED_INACCURATE) {
    throw std::runtime_error(context + ": SCS failed with status " + std::string(info.status) + ".");
  }

  Eigen::VectorXd primalVector(problemData.n);
  for (scs_int index = 0; index < problemData.n; ++index) {
    primalVector(index) = primalSolution[index];
  }
  return primalVector;
}

const std::unordered_map<std::string, CircuitLayout>& GetStabilizerChannelCircuitLayouts(std::size_t numQubits) {
  if (numQubits == 1) {
    ////////////////////////////////////////////////////////////
    /// @brief Lazily constructed single-qubit stabilizer-channel circuits, keyed by operation label.
    ////////////////////////////////////////////////////////////
    static const std::unordered_map<std::string, CircuitLayout> singleQubitCircuits =
        ConstructStabilizerChannelCircuitLayouts(1);
    return singleQubitCircuits;
  }
  if (numQubits == 2) {
    ////////////////////////////////////////////////////////////
    /// @brief Lazily constructed two-qubit stabilizer-channel circuits, keyed by operation label.
    ////////////////////////////////////////////////////////////
    static const std::unordered_map<std::string, CircuitLayout> twoQubitCircuits =
        ConstructStabilizerChannelCircuitLayouts(2);
    return twoQubitCircuits;
  }
  throw std::invalid_argument(
      "GetStabilizerChannelCircuitLayouts: numQubits must be 1 or 2, got " + std::to_string(numQubits));
}

CircuitLayout ConstructGHZCircuit(std::size_t n) {
  if (n < 2 || n > MAXIMUM_GHZ_QUBITS) {
    throw std::invalid_argument("ConstructGHZCircuit: n must be in [2, 9], got " + std::to_string(n));
  }

  CircuitLayout layout;
  layout.emplace_back();
  layout.back()["H"] = {QubitCoordinates{0}};

  const std::size_t maxRound = std::bit_width(n - 1);
  for (std::size_t round = 1; round <= maxRound; ++round) {
    const std::size_t offset = std::size_t{1} << (round - 1);
    const std::size_t pairCount = std::size_t{1} << (round - 1);
    std::vector<QubitCoordinates> cnotQubits;
    cnotQubits.reserve(2 * pairCount);
    for (std::size_t k = 0; k < pairCount; ++k) {
      const std::size_t control = k;
      const std::size_t target = k + offset;
      if (target < n) {
        cnotQubits.push_back(QubitCoordinates{static_cast<std::uint16_t>(control)});
        cnotQubits.push_back(QubitCoordinates{static_cast<std::uint16_t>(target)});
      }
    }
    if (!cnotQubits.empty()) {
      layout.emplace_back();
      layout.back()["CNOT"] = std::move(cnotQubits);
    }
  }

  return layout;
}

const CircuitLayout& GetGhzCircuitLayout(std::size_t n) {
  if (n < 2 || n > MAXIMUM_GHZ_QUBITS) {
    throw std::invalid_argument("GetGhzCircuitLayout: n must be in [2, 9], got " + std::to_string(n));
  }

  ////////////////////////////////////////////////////////////
  /// @brief Shared GHZ preparation layouts indexed by qubit count minus two.
  ////////////////////////////////////////////////////////////
  static const std::array<CircuitLayout, MAXIMUM_GHZ_QUBITS - 1> ghzCircuitLayouts = [] {
    std::array<CircuitLayout, MAXIMUM_GHZ_QUBITS - 1> layouts{};
    for (std::size_t qubitCount = 2; qubitCount <= MAXIMUM_GHZ_QUBITS; ++qubitCount) {
      layouts[qubitCount - 2] = ConstructGHZCircuit(qubitCount);
    }
    return layouts;
  }();
  return ghzCircuitLayouts[n - 2];
}

std::vector<std::pair<std::string, Eigen::MatrixXcd>> GetOrderedPauliBasis(std::size_t numQubits) {
  if (numQubits < 1) {
    throw std::invalid_argument("GetOrderedPauliBasis: numQubits must be at least 1.");
  }

  const std::vector<std::pair<std::string, Eigen::MatrixXcd>> singleQubitPaulis = {
      {"I", I}, {"X", X}, {"Y", Y}, {"Z", Z}};

  std::vector<std::pair<std::string, Eigen::MatrixXcd>> pauliOperators = {{"", Eigen::MatrixXcd::Identity(1, 1)}};

  for (std::size_t qubitIndex = 0; qubitIndex < numQubits; ++qubitIndex) {
    std::vector<std::pair<std::string, Eigen::MatrixXcd>> currentPaulis = std::move(pauliOperators);

    pauliOperators.clear();
    pauliOperators.reserve(currentPaulis.size() * singleQubitPaulis.size());

    for (const auto& [currentLabel, currentMatrix] : currentPaulis) {
      for (const auto& [singleLabel, singleMatrix] : singleQubitPaulis) {
        std::string newLabel;
        if (currentLabel.empty()) {
          newLabel = singleLabel;
        } else if (currentLabel == "I" && singleLabel == "I") {
          newLabel = "I";
        } else {
          newLabel = currentLabel + "|" + singleLabel;
        }
        pauliOperators.emplace_back(newLabel, Eigen::kroneckerProduct(currentMatrix, singleMatrix).eval());
      }
    }
  }

  return pauliOperators;
}

std::unordered_map<std::string, Eigen::MatrixXcd> GetPauliOperators(std::size_t numQubits) {
  const auto orderedBasis = GetOrderedPauliBasis(numQubits);
  std::unordered_map<std::string, Eigen::MatrixXcd> namedPaulis;
  namedPaulis.reserve(orderedBasis.size());
  for (const auto& [label, pauliMatrix] : orderedBasis) {
    namedPaulis.emplace(label, pauliMatrix);
  }
  return namedPaulis;
}

const std::unordered_map<std::string, Eigen::MatrixXcd>& GetSingleQubitCliffordOperators() {
  ////////////////////////////////////////////////////////////
  /// @brief Shared single-qubit Clifford matrices keyed by canonical operation label.
  ////////////////////////////////////////////////////////////
  static const std::unordered_map<std::string, Eigen::MatrixXcd> singleQubitCliffordOperators = [] {
    const std::unordered_map<std::string, Eigen::MatrixXcd> hadamardGroup = {{"I", I}, {"H", H}};
    const std::unordered_map<std::string, Eigen::MatrixXcd> phaseGroup = {{"I", I}, {"V", V}, {"W", W}};
    const std::unordered_map<std::string, Eigen::MatrixXcd> pauliGroup = {{"I", I}, {"X", X}, {"Y", Y}, {"Z", Z}};

    std::unordered_map<std::string, Eigen::MatrixXcd> operators;

    for (const auto& [hOperation, hMatrix] : hadamardGroup) {
      for (const auto& [sOperation, sMatrix] : phaseGroup) {
        for (const auto& [pOperation, pMatrix] : pauliGroup) {
          std::string cliffordOperator = JoinStringsExcept({hOperation, sOperation, pOperation}, "I");
          if (cliffordOperator.empty()) {
            cliffordOperator = "I";
          }
          operators[cliffordOperator] = hMatrix * sMatrix * pMatrix;
        }
      }
    }

    if (operators.size() != SINGLE_QUBIT_CLIFFORD_COUNT) {
      throw std::runtime_error(
          "GetSingleQubitCliffordOperators: Clifford operator count is not correct. "
          "Expected 24, got " +
          std::to_string(operators.size()));
    }

    return operators;
  }();
  return singleQubitCliffordOperators;
}

const std::unordered_map<std::string, Eigen::MatrixXcd>& GetTwoQubitCliffordOperators() {
  ////////////////////////////////////////////////////////////
  /// @brief Shared two-qubit Clifford matrices keyed by canonical operation label.
  ////////////////////////////////////////////////////////////
  static const std::unordered_map<std::string, Eigen::MatrixXcd> twoQubitCliffordOperators = [] {
    const auto singleQubitCliffordOperators = GetSingleQubitCliffordOperators();
    std::unordered_map<std::string, Eigen::MatrixXcd> operators;

    const auto operatorCircuitLayouts = ConstructStabilizerChannelCircuitLayouts(2);
    for (const auto& [operatorLabel, circuitLayout] : operatorCircuitLayouts) {
      bool resetOperation = false;
      Eigen::MatrixXcd operatorMatrix = Eigen::MatrixXcd::Identity(4, 4);
      for (const auto& instructionCycle : circuitLayout) {
        for (const auto& [operationLabel, qubits] : instructionCycle) {
          if (operationLabel[0] == 'R') {
            resetOperation = true;
            break;
          }

          if (operationLabel == "CNOT") {
            if (qubits[0][0] == 0 && qubits[1][0] == 1) {
              operatorMatrix = CNOT_01 * operatorMatrix;
            } else if (qubits[0][0] == 1 && qubits[1][0] == 0) {
              operatorMatrix = CNOT_10 * operatorMatrix;
            }
          } else if (operationLabel == "SWAP") {
            operatorMatrix = SWAP * operatorMatrix;
          } else {
            const Eigen::MatrixXcd& singleQubitOperator = singleQubitCliffordOperators.at(operationLabel);
            for (const QubitCoordinates& qubit : qubits) {
              Eigen::MatrixXcd embeddedOperator;
              if (qubit[0] == 0) {
                embeddedOperator = Eigen::kroneckerProduct(singleQubitOperator, I).eval();
              } else if (qubit[0] == 1) {
                embeddedOperator = Eigen::kroneckerProduct(I, singleQubitOperator).eval();
              } else {
                throw std::invalid_argument("GetTwoQubitCliffordOperators: invalid qubit index.");
              }
              operatorMatrix = embeddedOperator * operatorMatrix;
            }
          }
        }
      }
      if (resetOperation) {
        continue;
      }
      operators[operatorLabel] = operatorMatrix;
    }

    if (operators.size() != TWO_QUBIT_CLIFFORD_COUNT) {
      throw std::runtime_error(
          "GetTwoQubitCliffordOperators: Clifford operator count is not correct. "
          "Expected 11520, got " +
          std::to_string(operators.size()));
    }

    return operators;
  }();
  return twoQubitCliffordOperators;
}

const std::unordered_map<std::string, Eigen::MatrixXcd>& GetCliffordOperators(std::size_t numQubits) {
  if (numQubits == 1) {
    return GetSingleQubitCliffordOperators();
  }
  if (numQubits == 2) {
    return GetTwoQubitCliffordOperators();
  }
  throw std::invalid_argument("GetCliffordOperators: Clifford operators are only supported for 1 or 2 qubits.");
}

std::unordered_map<std::string, CircuitLayout> ConstructStabilizerChannelCircuitLayouts(std::size_t numQubits) {
  std::unordered_map<std::string, CircuitLayout> stabilizerChannelCircuitLayouts;

  if (numQubits == 1) {
    for (const auto& stabilizerChannel : SINGLE_QUBIT_STABILIZER_CHANNELS) {
      stabilizerChannelCircuitLayouts[stabilizerChannel] = {{{stabilizerChannel, {{0}}}}};
    }
  } else if (numQubits == 2) {
    const std::vector<std::string> hadamardGroup = {"I", "H"};
    const std::vector<std::string> phaseGroup = {"I", "V", "W"};
    const std::vector<std::string> pauliGroup = {"I", "X", "Y", "Z"};

    for (const auto& hOperation0 : hadamardGroup) {
      for (const auto& hOperation1 : hadamardGroup) {
        for (const auto& sOperation0 : phaseGroup) {
          for (const auto& sOperation1 : phaseGroup) {
            for (const auto& pOperation0 : pauliGroup) {
              for (const auto& pOperation1 : pauliGroup) {
                // Class 1: 24^2 : Pairwise single qubit Clifford tensored together
                std::string cliffordOperator0 = JoinStringsExcept({hOperation0, sOperation0, pOperation0}, "I");
                std::string cliffordOperator1 = JoinStringsExcept({hOperation1, sOperation1, pOperation1}, "I");
                if (cliffordOperator0.empty()) {
                  cliffordOperator0 = "I";
                }
                if (cliffordOperator1.empty()) {
                  cliffordOperator1 = "I";
                }

                CircuitLayout class1Layout;
                if (cliffordOperator0 != "I") {
                  class1Layout.emplace_back();

                  class1Layout.back()[cliffordOperator0].push_back(QubitCoordinates{0});
                }
                if (cliffordOperator1 != "I") {
                  if (cliffordOperator0 == "I") {
                    class1Layout.emplace_back();
                  }

                  class1Layout.back()[cliffordOperator1].push_back(QubitCoordinates{1});
                }

                std::string class1Label = cliffordOperator0 + "|" + cliffordOperator1;
                if (class1Label == "I|I") {
                  class1Label = "I";
                }
                if (stabilizerChannelCircuitLayouts.contains(class1Label)) {
                  throw std::runtime_error(
                      "ConstructStabilizerChannelCircuitLayouts: Duplicate class1Label: " + class1Label);
                }
                stabilizerChannelCircuitLayouts[class1Label] = std::move(class1Layout);

                // Class 4: SWAP-Class : 24^2 : Pairwise single qubit Cliffords tensored together with a SWAP inserted
                // between them
                CircuitLayout class4Layout;
                std::string hsOperator0 = JoinStringsExcept({hOperation0, sOperation0}, "I");
                std::string hsOperator1 = JoinStringsExcept({hOperation1, sOperation1}, "I");
                if (hsOperator0.empty()) {
                  hsOperator0 = "I";
                }
                if (hsOperator1.empty()) {
                  hsOperator1 = "I";
                }

                if (hsOperator0 != "I") {
                  class4Layout.emplace_back();

                  class4Layout[0][hsOperator0].push_back(QubitCoordinates{0});
                }
                if (hsOperator1 != "I") {
                  if (hsOperator0 == "I") {
                    class4Layout.emplace_back();
                  }

                  class4Layout[0][hsOperator1].push_back(QubitCoordinates{1});
                }
                class4Layout.emplace_back();
                class4Layout.back()["SWAP"] = {{0}, {1}};
                if (pOperation0 != "I") {
                  class4Layout.emplace_back();

                  class4Layout.back()[pOperation0].push_back(QubitCoordinates{0});
                }
                if (pOperation1 != "I") {
                  if (pOperation0 == "I") {
                    class4Layout.emplace_back();
                  }

                  class4Layout.back()[pOperation1].push_back(QubitCoordinates{1});
                }

                std::string class4Label = hsOperator0 + "|" + hsOperator1 + "SWAP" + pOperation0 + "|" + pOperation1;
                if (stabilizerChannelCircuitLayouts.contains(class4Label)) {
                  throw std::runtime_error(
                      "ConstructStabilizerChannelCircuitLayouts: Duplicate class4Label: " + class4Label);
                }
                stabilizerChannelCircuitLayouts[class4Label] = std::move(class4Layout);

                for (const auto& sOperation0Prime : phaseGroup) {
                  for (const auto& sOperation1Prime : phaseGroup) {
                    std::string spOperator0 = JoinStringsExcept({sOperation0Prime, pOperation0}, "I");
                    std::string spOperator1 = JoinStringsExcept({sOperation1Prime, pOperation1}, "I");

                    if (spOperator0.empty()) {
                      spOperator0 = "I";
                    }
                    if (spOperator1.empty()) {
                      spOperator1 = "I";
                    }

                    // Class 2: CNOT-Class : 24^2 * 3^2 : Pairwise single qubit Cliffords tensored together with a CNOT
                    // inserted between them
                    // Class 3: iSWAP-Class : 24^2 * 3^2 : Pairwise single qubit Cliffords tensored together with a
                    // iSWAP inserted between them

                    CircuitLayout class2Layout;
                    CircuitLayout class3Layout;

                    if (hsOperator0 != "I") {
                      class2Layout.emplace_back();
                      class3Layout.emplace_back();

                      class2Layout[0][hsOperator0].push_back(QubitCoordinates{0});
                      class3Layout[0][hsOperator0].push_back(QubitCoordinates{0});
                    }
                    if (hsOperator1 != "I") {
                      if (hsOperator0 == "I") {
                        class2Layout.emplace_back();
                        class3Layout.emplace_back();
                      }

                      class2Layout[0][hsOperator1].push_back(QubitCoordinates{1});
                      class3Layout[0][hsOperator1].push_back(QubitCoordinates{1});
                    }

                    class2Layout.emplace_back();
                    class2Layout.back()["CNOT"] = {{0}, {1}};

                    class3Layout.emplace_back();
                    class3Layout.back()["CNOT"] = {{0}, {1}};
                    class3Layout.emplace_back();
                    class3Layout.back()["CNOT"] = {{1}, {0}};

                    if (spOperator0 != "I") {
                      class2Layout.emplace_back();
                      class3Layout.emplace_back();

                      class2Layout.back()[spOperator0].push_back(QubitCoordinates{0});
                      class3Layout.back()[spOperator0].push_back(QubitCoordinates{0});
                    }
                    if (spOperator1 != "I") {
                      if (spOperator0 == "I") {
                        class2Layout.emplace_back();
                        class3Layout.emplace_back();
                      }

                      class2Layout.back()[spOperator1].push_back(QubitCoordinates{1});
                      class3Layout.back()[spOperator1].push_back(QubitCoordinates{1});
                    }

                    std::string class2Label =
                        hsOperator0 + "|" + hsOperator1 + "CNOT" + spOperator0 + "|" + spOperator1;
                    if (stabilizerChannelCircuitLayouts.contains(class2Label)) {
                      throw std::runtime_error(
                          "ConstructStabilizerChannelCircuitLayouts: Duplicate class2Label: " + class2Label);
                    }
                    stabilizerChannelCircuitLayouts[class2Label] = std::move(class2Layout);

                    std::string class3Label =
                        hsOperator0 + "|" + hsOperator1 + "iSWAP" + spOperator0 + "|" + spOperator1;
                    if (stabilizerChannelCircuitLayouts.contains(class3Label)) {
                      throw std::runtime_error(
                          "ConstructStabilizerChannelCircuitLayouts: Duplicate class3Label: " + class3Label);
                    }
                    stabilizerChannelCircuitLayouts[class3Label] = std::move(class3Layout);
                  }
                }
              }
            }
          }
        }
      }
    }

    for (const auto& pauli0 : pauliGroup) {
      for (const auto& pauli1 : pauliGroup) {
        if (pauli0 == "I" && pauli1 == "I") {
          continue;
        }

        CircuitLayout resetOperatorPlusLayout(1);
        CircuitLayout resetOperatorMinusLayout(1);

        std::string reset0Operator;
        std::string reset1Operator;
        if (pauli0 == "I") {
          reset1Operator = "R" + pauli1;
          resetOperatorPlusLayout.back()[reset1Operator].push_back(QubitCoordinates{1});

          reset1Operator = "R_" + pauli1;
          resetOperatorMinusLayout.back()[reset1Operator].push_back(QubitCoordinates{1});
        } else if (pauli1 == "I") {
          reset0Operator = "R" + pauli0;
          resetOperatorPlusLayout.back()[reset0Operator].push_back(QubitCoordinates{0});

          reset0Operator = "R_" + pauli0;
          resetOperatorMinusLayout.back()[reset0Operator].push_back(QubitCoordinates{0});
        } else {
          reset0Operator = "R" + pauli0;

          reset1Operator = "R" + pauli1;
          resetOperatorPlusLayout.back()[reset0Operator].push_back(QubitCoordinates{0});
          resetOperatorPlusLayout.back()[reset1Operator].push_back(QubitCoordinates{1});

          reset1Operator = "R_" + pauli1;
          resetOperatorMinusLayout.back()[reset0Operator].push_back(QubitCoordinates{0});
          resetOperatorMinusLayout.back()[reset1Operator].push_back(QubitCoordinates{1});
        }

        std::string resetOperatorPlus = "R" + pauli0 + pauli1;
        std::string resetOperatorMinus = "R_" + pauli0 + pauli1;
        stabilizerChannelCircuitLayouts[resetOperatorPlus] = resetOperatorPlusLayout;
        stabilizerChannelCircuitLayouts[resetOperatorMinus] = resetOperatorMinusLayout;
      }
    }
  } else {
    throw std::invalid_argument("ConstructStabilizerChannelCircuitLayouts: numQubits must be 1 or 2.");
  }

  return stabilizerChannelCircuitLayouts;
}

Eigen::MatrixXcd ApplyChannel(const Eigen::MatrixXd& channelPTM, const Eigen::MatrixXcd& rho) {
  std::size_t dimension = rho.rows();
  if (!std::has_single_bit(dimension)) {
    throw std::invalid_argument("ApplyChannel: rho size is not a power of 2.");
  }
  const std::size_t numQubits = std::countr_zero(dimension);
  const auto pauliBasis = GetOrderedPauliBasis(numQubits);
  const std::size_t pauliBasisSize = pauliBasis.size();

  Eigen::VectorXd inputPauliVec(pauliBasisSize);
  {
    std::size_t i = 0;
    for (const auto& [_, pauliMatrix] : pauliBasis) {
      inputPauliVec[i] = (1.0 / dimension) * (pauliMatrix * rho).trace().real();
      ++i;
    }
  }

  Eigen::VectorXd outputPauliVec = channelPTM * inputPauliVec;

  Eigen::MatrixXcd rhoPrime = Eigen::MatrixXcd::Zero(dimension, dimension);
  {
    std::size_t i = 0;
    for (const auto& [_, pauliMatrix] : pauliBasis) {
      rhoPrime += outputPauliVec[i] * pauliMatrix;
      ++i;
    }
  }

  return rhoPrime;
}

Eigen::MatrixXcd ApplyChannel(const std::vector<Eigen::MatrixXcd>& krausOperators, const Eigen::MatrixXcd& rho) {
  const Eigen::Index dimension = rho.rows();
  Eigen::MatrixXcd result = Eigen::MatrixXcd::Zero(dimension, dimension);
  for (const auto& K : krausOperators) {
    result += K * rho * K.adjoint();
  }
  return result;
}

Eigen::MatrixXd ComputePauliTransferMatrix(const std::vector<Eigen::MatrixXcd>& krausOperators) {
  if (krausOperators.empty()) {
    throw std::invalid_argument("ComputePauliTransferMatrix: operator list cannot be empty.");
  }
  const Eigen::Index linearDimension = krausOperators[0].rows();
  if (krausOperators[0].cols() != linearDimension) {
    throw std::invalid_argument("ComputePauliTransferMatrix: operators must be square.");
  }
  if (linearDimension <= 0) {
    throw std::invalid_argument("ComputePauliTransferMatrix: operator dimension must be positive.");
  }
  const std::size_t dimension =
      CheckedIntegerCast<std::size_t>(linearDimension, "ComputePauliTransferMatrix operator dimension");
  if (!std::has_single_bit(dimension)) {
    throw std::invalid_argument("ComputePauliTransferMatrix: operator dimension must be a power of 2.");
  }
  for (std::size_t index = 0; index < krausOperators.size(); ++index) {
    const auto& op = krausOperators[index];
    if (op.rows() != linearDimension || op.cols() != linearDimension) {
      throw std::invalid_argument(
          "ComputePauliTransferMatrix: operator " + std::to_string(index) + " has inconsistent dimensions.");
    }
  }

  const std::size_t numQubits = std::countr_zero(dimension);
  const auto pauliBasis = GetOrderedPauliBasis(numQubits);
  const std::size_t pauliBasisSize = pauliBasis.size();

  Eigen::MatrixXd channelPTM = Eigen::MatrixXd::Zero(pauliBasisSize, pauliBasisSize);
  for (std::size_t col = 0; col < pauliBasisSize; ++col) {
    const Eigen::MatrixXcd& colMat = pauliBasis[col].second;
    Eigen::MatrixXcd transformed = ApplyChannel(krausOperators, colMat);
    for (std::size_t row = 0; row < pauliBasisSize; ++row) {
      const double elementSum = (pauliBasis[row].second * transformed).trace().real() / dimension;
      channelPTM(row, col) = elementSum;
    }
  }

  return channelPTM;
}

std::pair<std::unordered_map<std::string, std::complex<double>>, double> DecomposeOperatorInPauliBasis(
    const Eigen::MatrixXcd& quantumOperator,
    double coefficientTolerance) {
  if (quantumOperator.rows() != quantumOperator.cols()) {
    throw std::invalid_argument("DecomposeOperatorInPauliBasis: operator must be square.");
  }
  const Eigen::Index opDim = quantumOperator.rows();
  if (opDim <= 0) {
    throw std::invalid_argument("DecomposeOperatorInPauliBasis: operator dimension must be positive.");
  }
  const std::size_t dimension =
      CheckedIntegerCast<std::size_t>(opDim, "DecomposeOperatorInPauliBasis operator dimension");
  if (!std::has_single_bit(dimension)) {
    throw std::invalid_argument("DecomposeOperatorInPauliBasis: operator dimension must be a power of 2.");
  }
  const std::size_t numQubits = std::countr_zero(dimension);
  const double dimensionScale = quantumOperator.rows();
  const auto pauliOperators = GetPauliOperators(numQubits);

  double trace = (quantumOperator.adjoint() * quantumOperator).trace().real();
  double operatorWeight = trace / dimensionScale;
  auto normalizedOperator = quantumOperator / std::sqrt(operatorWeight);

  std::unordered_map<std::string, std::complex<double>> pauliDecomposition;
  for (const auto& [pauliLabel, pauliOperator] : pauliOperators) {
    const std::complex<double> coefficient = (pauliOperator * normalizedOperator).trace() / dimension;
    if (std::abs(coefficient) >= coefficientTolerance) {
      pauliDecomposition[pauliLabel] = coefficient;
    }
  }

  Eigen::MatrixXcd reconstructedOperator = Eigen::MatrixXcd::Zero(normalizedOperator.rows(), normalizedOperator.cols());
  for (const auto& [pauliLabel, coefficient] : pauliDecomposition) {
    reconstructedOperator += coefficient * pauliOperators.at(pauliLabel);
  }
  if (!reconstructedOperator.isApprox(
          normalizedOperator, coefficientTolerance * PAULI_RECONSTRUCTION_TOLERANCE_FACTOR)) {
    throw std::runtime_error("DecomposeOperatorInPauliBasis: Pauli reconstruction check failed.");
  }

  return {pauliDecomposition, operatorWeight};
}

std::pair<std::unordered_map<std::string, std::complex<double>>, double> DecomposeOperatorInCliffordBasis(
    const Eigen::MatrixXcd& quantumOperator,
    double coefficientTolerance,
    double solverTolerance) {
  if (quantumOperator.rows() != quantumOperator.cols()) {
    throw std::invalid_argument("DecomposeOperatorInCliffordBasis: operator must be square.");
  }
  const Eigen::Index opDim = quantumOperator.rows();
  if (opDim <= 0) {
    throw std::invalid_argument("DecomposeOperatorInCliffordBasis: operator dimension must be positive.");
  }
  const std::size_t dimensionSize =
      CheckedIntegerCast<std::size_t>(opDim, "DecomposeOperatorInCliffordBasis operator dimension");
  if (!std::has_single_bit(dimensionSize)) {
    throw std::invalid_argument("DecomposeOperatorInCliffordBasis: operator dimension must be a power of 2.");
  }
  const std::size_t numQubits = std::countr_zero(dimensionSize);

  double trace = (quantumOperator.adjoint() * quantumOperator).trace().real();
  double operatorWeight = trace / opDim;
  auto normalizedOperator = quantumOperator / std::sqrt(operatorWeight);

  const auto ToScsInt = [](Eigen::Index value) -> scs_int {
    return CheckedIntegerCast<scs_int>(value, "DecomposeOperatorInCliffordBasis SCS integer value");
  };
  const std::vector<std::pair<std::string, Eigen::MatrixXcd>>* sortedCliffordOperatorsPtr = nullptr;
  if (numQubits == 1) {
    ////////////////////////////////////////////////////////////
    /// @brief Single-qubit Clifford basis ordered by label for consistent decomposition columns.
    ////////////////////////////////////////////////////////////
    static const std::vector<std::pair<std::string, Eigen::MatrixXcd>> sortedCliffordOperators1Q = [] {
      std::vector<std::pair<std::string, Eigen::MatrixXcd>> sorted;
      sorted.reserve(GetSingleQubitCliffordOperators().size());
      for (const auto& cliffordEntry : GetSingleQubitCliffordOperators()) {
        sorted.push_back(cliffordEntry);
      }
      std::sort(
          sorted.begin(), sorted.end(), [](const auto& left, const auto& right) { return left.first < right.first; });
      return sorted;
    }();
    sortedCliffordOperatorsPtr = &sortedCliffordOperators1Q;
  } else if (numQubits == 2) {
    ////////////////////////////////////////////////////////////
    /// @brief Two-qubit Clifford basis ordered by label for consistent decomposition columns.
    ////////////////////////////////////////////////////////////
    static const std::vector<std::pair<std::string, Eigen::MatrixXcd>> sortedCliffordOperators2Q = [] {
      std::vector<std::pair<std::string, Eigen::MatrixXcd>> sorted;
      sorted.reserve(GetTwoQubitCliffordOperators().size());
      for (const auto& cliffordEntry : GetTwoQubitCliffordOperators()) {
        sorted.push_back(cliffordEntry);
      }
      std::sort(
          sorted.begin(), sorted.end(), [](const auto& left, const auto& right) { return left.first < right.first; });
      return sorted;
    }();
    sortedCliffordOperatorsPtr = &sortedCliffordOperators2Q;
  } else {
    throw std::invalid_argument(
        "DecomposeOperatorInCliffordBasis: Clifford operators are only supported for 1 or 2 qubits.");
  }
  const std::vector<std::pair<std::string, Eigen::MatrixXcd>>& sortedCliffordOperators = *sortedCliffordOperatorsPtr;
  const Eigen::Index dimension = normalizedOperator.rows();
  const Eigen::Index numMatrixEntries = dimension * dimension;
  const Eigen::Index numCoefficients = CheckedIntegerCast<Eigen::Index>(
      sortedCliffordOperators.size(), "DecomposeOperatorInCliffordBasis coefficient count");
  const Eigen::Index numVariables = 3 * numCoefficients;
  const Eigen::Index numEqualityConstraints = 2 * numMatrixEntries;
  const Eigen::Index numConstraints = numEqualityConstraints + 3 * numCoefficients;

  Eigen::VectorXd objectiveVector = Eigen::VectorXd::Zero(numVariables);
  objectiveVector.tail(numCoefficients).setOnes();

  Eigen::VectorXd constraintVector = Eigen::VectorXd::Zero(numConstraints);
  std::vector<Eigen::Triplet<double>> triplets;
  triplets.reserve(numCoefficients * (2 * numMatrixEntries + 3));

  Eigen::Index equalityRow = 0;
  for (Eigen::Index row = 0; row < dimension; ++row) {
    for (Eigen::Index col = 0; col < dimension; ++col) {
      const std::complex<double> targetEntry = normalizedOperator(row, col);
      constraintVector(equalityRow) = targetEntry.real();
      constraintVector(equalityRow + 1) = targetEntry.imag();

      for (Eigen::Index coefficientIndex = 0; coefficientIndex < numCoefficients; ++coefficientIndex) {
        const std::complex<double> basisEntry = sortedCliffordOperators[coefficientIndex].second(row, col);
        const double basisReal = basisEntry.real();
        const double basisImag = basisEntry.imag();

        if (std::abs(basisReal) >= CLIFFORD_BASIS_ENTRY_CUTOFF) {
          triplets.emplace_back(equalityRow, coefficientIndex, basisReal);
          triplets.emplace_back(equalityRow + 1, numCoefficients + coefficientIndex, basisReal);
        }
        if (std::abs(basisImag) >= CLIFFORD_BASIS_ENTRY_CUTOFF) {
          triplets.emplace_back(equalityRow, numCoefficients + coefficientIndex, -basisImag);
          triplets.emplace_back(equalityRow + 1, coefficientIndex, basisImag);
        }
      }

      equalityRow += 2;
    }
  }

  std::vector<scs_int> secondOrderConeSizes;
  secondOrderConeSizes.reserve(numCoefficients);
  for (Eigen::Index coefficientIndex = 0; coefficientIndex < numCoefficients; ++coefficientIndex) {
    const Eigen::Index socRow = numEqualityConstraints + 3 * coefficientIndex;
    const Eigen::Index xIndex = coefficientIndex;
    const Eigen::Index yIndex = numCoefficients + coefficientIndex;
    const Eigen::Index tIndex = 2 * numCoefficients + coefficientIndex;

    triplets.emplace_back(socRow, tIndex, -1.0);
    triplets.emplace_back(socRow + 1, xIndex, -1.0);
    triplets.emplace_back(socRow + 2, yIndex, -1.0);
    secondOrderConeSizes.push_back(3);
  }

  Eigen::SparseMatrix<double> constraintMatrix(numConstraints, numVariables);
  constraintMatrix.setFromTriplets(triplets.begin(), triplets.end());
  constraintMatrix.makeCompressed();

  const Eigen::VectorXd primalSolution = SolveConicProblemWithSCS(
      constraintMatrix,
      constraintVector,
      objectiveVector,
      ToScsInt(numEqualityConstraints),
      secondOrderConeSizes,
      solverTolerance,
      "DecomposeOperatorInCliffordBasis");

  std::unordered_map<std::string, std::complex<double>> cliffordDecomposition;
  Eigen::MatrixXcd reconstructedOperator = Eigen::MatrixXcd::Zero(normalizedOperator.rows(), normalizedOperator.cols());

  for (Eigen::Index coefficientIndex = 0; coefficientIndex < numCoefficients; ++coefficientIndex) {
    const std::complex<double> coefficient(
        primalSolution(coefficientIndex), primalSolution(numCoefficients + coefficientIndex));
    if (std::abs(coefficient) < coefficientTolerance) {
      continue;
    }
    const auto& [cliffordLabel, cliffordOperator] = sortedCliffordOperators[coefficientIndex];
    cliffordDecomposition[cliffordLabel] = coefficient;
    reconstructedOperator += coefficient * cliffordOperator;
  }

  if ((reconstructedOperator - normalizedOperator).norm() >
      solverTolerance * std::max(1.0, normalizedOperator.norm())) {
    throw std::runtime_error("DecomposeOperatorInCliffordBasis: Clifford reconstruction check failed.");
  }

  return {cliffordDecomposition, operatorWeight};
}

std::vector<std::pair<std::unordered_map<std::string, std::complex<double>>, double>> DecomposeKrausOperators(
    const std::vector<Eigen::MatrixXcd>& krausOperators,
    const std::string& basisType,
    double coefficientTolerance,
    double solverTolerance) {
  if (krausOperators.empty()) {
    throw std::invalid_argument("DecomposeKrausOperators: operator list cannot be empty.");
  }
  const Eigen::Index linearDimension = krausOperators[0].rows();
  if (krausOperators[0].cols() != linearDimension) {
    throw std::invalid_argument("DecomposeKrausOperators: operators must be square.");
  }
  if (linearDimension <= 0) {
    throw std::invalid_argument("DecomposeKrausOperators: operator dimension must be positive.");
  }
  const std::size_t dimensionSize =
      CheckedIntegerCast<std::size_t>(linearDimension, "DecomposeKrausOperators operator dimension");
  if (!std::has_single_bit(dimensionSize)) {
    throw std::invalid_argument("DecomposeKrausOperators: operator dimension must be a power of 2.");
  }
  for (std::size_t index = 0; index < krausOperators.size(); ++index) {
    const auto& op = krausOperators[index];
    if (op.rows() != linearDimension || op.cols() != linearDimension) {
      throw std::invalid_argument(
          "DecomposeKrausOperators: operator " + std::to_string(index) + " has inconsistent dimensions.");
    }
  }

  std::string normalizedBasisType = basisType;
  std::transform(
      normalizedBasisType.begin(), normalizedBasisType.end(), normalizedBasisType.begin(), [](unsigned char character) {
        return static_cast<char>(std::toupper(character));
      });
  if (normalizedBasisType != "PAULI" && normalizedBasisType != "CLIFFORD") {
    throw std::invalid_argument("DecomposeKrausOperators: basisType must be either 'Pauli' or 'Clifford'.");
  }

  const double dimension = linearDimension;
  std::vector<std::pair<std::unordered_map<std::string, std::complex<double>>, double>> results;
  results.reserve(krausOperators.size());

  for (const auto& krausOperator : krausOperators) {
    const double operatorWeight = krausOperator.squaredNorm() / dimension;
    if (operatorWeight <= coefficientTolerance) {
      results.emplace_back(std::unordered_map<std::string, std::complex<double>>{}, operatorWeight);
      continue;
    }

    if (normalizedBasisType == "PAULI") {
      results.push_back(DecomposeOperatorInPauliBasis(krausOperator, coefficientTolerance));
    } else {
      results.push_back(DecomposeOperatorInCliffordBasis(krausOperator, coefficientTolerance, solverTolerance));
    }
  }

  return results;
}

const std::unordered_map<std::string, Eigen::MatrixXd>& GetSingleQubitStabilizerChannelPTMs() {
  ////////////////////////////////////////////////////////////
  /// @brief Shared single-qubit stabilizer-channel Pauli transfer matrices keyed by label.
  ////////////////////////////////////////////////////////////
  static const std::unordered_map<std::string, Eigen::MatrixXd> singleQubitStabilizerChannelPTMs = [] {
    std::unordered_map<std::string, Eigen::MatrixXd> ptms;
    for (const auto& [cliffordLabel, cliffordOperator] : GetSingleQubitCliffordOperators()) {
      ptms[cliffordLabel] = ComputePauliTransferMatrix({cliffordOperator});
    }

    ptms["RX"] = ComputePauliTransferMatrix(RESET_X_PLUS);
    ptms["R_X"] = ComputePauliTransferMatrix(RESET_X_MINUS);
    ptms["RY"] = ComputePauliTransferMatrix(RESET_Y_PLUS);
    ptms["R_Y"] = ComputePauliTransferMatrix(RESET_Y_MINUS);
    ptms["RZ"] = ComputePauliTransferMatrix(RESET_Z_PLUS);
    ptms["R_Z"] = ComputePauliTransferMatrix(RESET_Z_MINUS);

    for (auto& [label, ptm] : ptms) {
      (void)label;
      ptm = ptm.unaryExpr([](double value) {
        return (std::abs(value) <= ROUNDOFF_EPSILON_MULTIPLE * std::numeric_limits<double>::epsilon()) ? 0.0 : value;
      });
    }

    if (ptms.size() != SINGLE_QUBIT_CLIFFORD_COUNT + SINGLE_QUBIT_RESET_CHANNEL_COUNT) {
      throw std::runtime_error(
          "GetSingleQubitStabilizerChannelPTMs: Single qubit stabilizer channel PTMs size is not correct. Expected 24 "
          "+ 6, got " +
          std::to_string(ptms.size()));
    }

    return ptms;
  }();
  return singleQubitStabilizerChannelPTMs;
}

const std::unordered_map<std::string, Eigen::MatrixXd>& GetTwoQubitStabilizerChannelPTMs() {
  ////////////////////////////////////////////////////////////
  /// @brief Shared two-qubit stabilizer-channel Pauli transfer matrices keyed by label.
  ////////////////////////////////////////////////////////////
  static const std::unordered_map<std::string, Eigen::MatrixXd> twoQubitStabilizerChannelPTMs = [] {
    std::unordered_map<std::string, Eigen::MatrixXd> ptms;
    for (const auto& [cliffordLabel, cliffordOperator] : GetTwoQubitCliffordOperators()) {
      ptms[cliffordLabel] = ComputePauliTransferMatrix({cliffordOperator});
    }

    const std::unordered_map<std::string, Eigen::MatrixXcd> pauliGroup = {{"I", I}, {"X", X}, {"Y", Y}, {"Z", Z}};
    for (const auto& [pauli0, _] : pauliGroup) {
      for (const auto& [pauli1, _] : pauliGroup) {
        if (pauli0 == "I" && pauli1 == "I") {
          continue;
        }
        std::string resetOperatorPlus = "R" + pauli0 + pauli1;
        std::string resetOperatorMinus = "R_" + pauli0 + pauli1;

        Eigen::MatrixXd resetPlus;
        Eigen::MatrixXd resetMinus;

        Eigen::MatrixXd resetPTM0;
        Eigen::MatrixXd resetPTM1;
        Eigen::MatrixXd identity = Eigen::MatrixXd::Identity(4, 4);
        if (pauli0 == "I") {
          resetPTM0 = identity;

          resetPTM1 = ComputePauliTransferMatrix(RESET_CHANNELS.at("+" + pauli1));
          resetPlus = Eigen::kroneckerProduct(resetPTM0, resetPTM1);

          resetPTM1 = ComputePauliTransferMatrix(RESET_CHANNELS.at("-" + pauli1));
          resetMinus = Eigen::kroneckerProduct(resetPTM0, resetPTM1);
        } else if (pauli1 == "I") {
          resetPTM1 = identity;

          resetPTM0 = ComputePauliTransferMatrix(RESET_CHANNELS.at("+" + pauli0));
          resetPlus = Eigen::kroneckerProduct(resetPTM0, resetPTM1);

          resetPTM0 = ComputePauliTransferMatrix(RESET_CHANNELS.at("-" + pauli0));
          resetMinus = Eigen::kroneckerProduct(resetPTM0, resetPTM1);
        } else {
          resetPTM0 = ComputePauliTransferMatrix(RESET_CHANNELS.at("+" + pauli0));

          resetPTM1 = ComputePauliTransferMatrix(RESET_CHANNELS.at("+" + pauli1));
          resetPlus = Eigen::kroneckerProduct(resetPTM0, resetPTM1);

          resetPTM1 = ComputePauliTransferMatrix(RESET_CHANNELS.at("-" + pauli1));
          resetMinus = Eigen::kroneckerProduct(resetPTM0, resetPTM1);
        }

        ptms[resetOperatorPlus] = resetPlus;
        ptms[resetOperatorMinus] = resetMinus;
      }
    }

    for (auto& [label, ptm] : ptms) {
      (void)label;
      ptm = ptm.unaryExpr([](double value) {
        return (std::abs(value) <= ROUNDOFF_EPSILON_MULTIPLE * std::numeric_limits<double>::epsilon()) ? 0.0 : value;
      });
    }

    if (ptms.size() != TWO_QUBIT_CLIFFORD_COUNT + TWO_QUBIT_RESET_CHANNEL_COUNT) {
      throw std::runtime_error(
          "GetTwoQubitStabilizerChannelPTMs: Two qubit stabilizer channel PTMs size is not correct. Expected 11520 + "
          "30, got " +
          std::to_string(ptms.size()));
    }

    return ptms;
  }();
  return twoQubitStabilizerChannelPTMs;
}

const std::unordered_map<std::string, Eigen::MatrixXd>& GetStabilizerChannelPTMs(std::size_t numQubits) {
  if (numQubits == 1) {
    return GetSingleQubitStabilizerChannelPTMs();
  } else if (numQubits == 2) {
    return GetTwoQubitStabilizerChannelPTMs();
  }
  throw std::invalid_argument("GetStabilizerChannelPTMs: Unsupported number of qubits.");
}

Eigen::MatrixXcd ConstructChoiFromKraus(const std::vector<Eigen::MatrixXcd>& krausOperators) {
  std::size_t dimension = krausOperators.front().rows();

  std::size_t choiDimension = dimension * dimension;
  Eigen::MatrixXcd choiMatrix = Eigen::MatrixXcd::Zero(choiDimension, choiDimension);

  for (const auto& krausOperator : krausOperators) {
    Eigen::VectorXcd krausVector(choiDimension);
    for (std::size_t col = 0; col < dimension; ++col) {
      for (std::size_t row = 0; row < dimension; ++row) {
        krausVector(row + (col * dimension)) = krausOperator(row, col);
      }
    }
    choiMatrix += krausVector * krausVector.adjoint();
  }
  return choiMatrix / dimension;
}

Eigen::MatrixXd ConstructPTMFromChoi(const Eigen::MatrixXcd& choi) {
  std::size_t choiDimension = choi.rows();
  if (!std::has_single_bit(choiDimension)) {
    throw std::invalid_argument("ConstructPTMFromChoi: Choi size is not a power of 2.");
  }

  const std::size_t numQubits = std::countr_zero(choiDimension) / 2;
  const auto pauliBasis = GetOrderedPauliBasis(numQubits);
  const std::size_t pauliBasisSize = pauliBasis.size();

  Eigen::MatrixXd channelPTM = Eigen::MatrixXd::Zero(pauliBasisSize, pauliBasisSize);
  for (std::size_t row = 0; row < pauliBasisSize; ++row) {
    for (std::size_t col = 0; col < pauliBasisSize; ++col) {
      const Eigen::MatrixXcd product =
          choi * Eigen::kroneckerProduct(pauliBasis[col].second.transpose(), pauliBasis[row].second).eval();
      channelPTM(row, col) = product.trace().real();
    }
  }

  return channelPTM;
}

Eigen::MatrixXcd ConstructChoiFromPTM(const Eigen::MatrixXd& channelPTM) {
  std::size_t PTMDimension = channelPTM.rows();
  if (!std::has_single_bit(PTMDimension)) {
    throw std::invalid_argument("ConstructChoiFromPTM: Channel PTM size is not a power of 2.");
  }
  const std::size_t numQubits = std::countr_zero(PTMDimension) / 2;
  const std::size_t dimension = std::size_t{1} << numQubits;
  const auto pauliBasis = GetOrderedPauliBasis(numQubits);

  Eigen::MatrixXcd choi = Eigen::MatrixXcd::Zero(PTMDimension, PTMDimension);
  for (std::size_t row = 0; row < pauliBasis.size(); ++row) {
    for (std::size_t col = 0; col < pauliBasis.size(); ++col) {
      choi += channelPTM(row, col) *
          Eigen::kroneckerProduct(pauliBasis[col].second.transpose(), pauliBasis[row].second).eval();
    }
  }
  return choi / (dimension * dimension);
}

std::vector<Eigen::MatrixXcd> ConstructKrausFromChoi(const Eigen::MatrixXcd& choi) {
  std::size_t choiDimension = choi.rows();
  const std::size_t choiColumnCount = choi.cols();
  if (choiDimension == 0 || choiDimension != choiColumnCount) {
    throw std::invalid_argument("ConstructKrausFromChoi: Choi must be a non-empty square matrix.");
  }
  if (!std::has_single_bit(choiDimension)) {
    throw std::invalid_argument("ConstructKrausFromChoi: Choi size is not a power of 2.");
  }
  const std::size_t numQubits = std::countr_zero(choiDimension) / 2;
  const std::size_t dimensionSize = std::size_t{1} << numQubits;
  const Eigen::Index dimension =
      CheckedIntegerCast<Eigen::Index>(dimensionSize, "ConstructKrausFromChoi Kraus operator dimension");

  const Eigen::MatrixXcd skewHermitian = choi - choi.adjoint();
  const double skewNorm = skewHermitian.norm();
  const double choiNorm = choi.norm();

  const double hermitianThreshold = std::max(
      CHOI_HERMITICITY_ABSOLUTE_TOLERANCE,
      CHOI_HERMITICITY_RELATIVE_TOLERANCE * std::max(choiNorm, CHOI_HERMITICITY_ABSOLUTE_TOLERANCE));
  if (skewNorm > hermitianThreshold) {
    throw std::invalid_argument(
        "ConstructKrausFromChoi: Choi matrix must be Hermitian within tolerance "
        "(invalid quantum channel Choi representation); ||J - J^dag||_F = " +
        std::to_string(skewNorm) + ", threshold " + std::to_string(hermitianThreshold) + ".");
  }

  const Eigen::MatrixXcd scaledChoi = dimension * choi;
  const Eigen::MatrixXcd hermitianScaled = 0.5 * (scaledChoi + scaledChoi.adjoint());

  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> ces;
  ces.compute(hermitianScaled);

  const Eigen::VectorXd eigenValues = ces.eigenvalues();
  const Eigen::MatrixXcd eigenVectors = ces.eigenvectors();

  const double maxAbsEigenvalue = eigenValues.cwiseAbs().maxCoeff();

  const double psdFloor = -std::max(
      CHOI_POSITIVITY_ABSOLUTE_TOLERANCE, CHOI_POSITIVITY_RELATIVE_TOLERANCE * std::max(1.0, maxAbsEigenvalue));
  const double minEigenvalue = eigenValues.minCoeff();
  if (minEigenvalue < psdFloor) {
    throw std::invalid_argument(
        "ConstructKrausFromChoi: Choi matrix must be positive semidefinite (CPTP); "
        "most negative eigenvalue of d*(J+J^dag)/2 is " +
        std::to_string(minEigenvalue) + ", tolerance floor " + std::to_string(psdFloor) + ".");
  }

  std::vector<Eigen::MatrixXcd> krausOperators;

  for (Eigen::Index i = 0; i < eigenValues.size(); ++i) {
    const double lambda = eigenValues(i);
    if (lambda < KRAUS_EIGENVALUE_CUTOFF) {
      continue;
    }
    double sqrtLambda = std::sqrt(lambda);
    Eigen::VectorXcd gamma = eigenVectors.col(i);
    Eigen::MatrixXcd krausOperator = Eigen::MatrixXcd::Zero(dimension, dimension);
    for (Eigen::Index col = 0; col < dimension; ++col) {
      for (Eigen::Index row = 0; row < dimension; ++row) {
        krausOperator(row, col) = gamma(row + (col * dimension));
      }
    }
    krausOperators.push_back(sqrtLambda * krausOperator);
  }

  if (krausOperators.empty()) {
    throw std::runtime_error("ConstructKrausFromChoi: No Kraus operators found.");
  }

  return krausOperators;
}

bool CheckChannelsFormBasis(const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs) {
  if (basisChannelPTMs.empty()) {
    return false;
  }

  auto firstPTM = basisChannelPTMs.begin()->second;
  const Eigen::Index PTMDimensionIndex = firstPTM.rows();
  if (PTMDimensionIndex <= 0 || firstPTM.cols() != PTMDimensionIndex) {
    throw std::invalid_argument("CheckChannelsFormBasis: Channel PTM must be square.");
  }
  const std::size_t PTMDimension =
      CheckedIntegerCast<std::size_t>(PTMDimensionIndex, "CheckChannelsFormBasis PTM dimension");
  if (!std::has_single_bit(PTMDimension) || (std::countr_zero(PTMDimension) % 2 != 0)) {
    throw std::invalid_argument("CheckChannelsFormBasis: Channel PTM size is not a power of 2.");
  }

  for (const auto& [channelLabel, channelPTM] : basisChannelPTMs) {
    if (channelPTM.rows() != PTMDimensionIndex || channelPTM.cols() != PTMDimensionIndex) {
      throw std::invalid_argument("CheckChannelsFormBasis: All PTMs must have the same dimension.");
    }

    if (std::abs(channelPTM(0, 0) - 1.0) > PTM_TRACE_PRESERVATION_TOLERANCE) {
      throw std::invalid_argument(
          "CheckChannelsFormBasis: Channel " + channelLabel + " is not trace-preserving (identity coefficient != 1).");
    }
    for (std::size_t j = 1; j < PTMDimension; ++j) {
      if (std::abs(channelPTM(0, j)) > PTM_TRACE_PRESERVATION_TOLERANCE) {
        throw std::invalid_argument(
            "CheckChannelsFormBasis: Channel " + channelLabel +
            " is not trace-preserving (non-identity coefficients in first row != 0).");
      }
    }
  }

  // For trace-preserving maps, the affine space has dimension d^2(d^2-1).
  // We flatten full PTMs and correct for the fixed affine offset by subtracting
  // one unit from the measured matrix rank.
  std::size_t expectedRank = PTMDimension * (PTMDimension - 1);

  if (basisChannelPTMs.size() < expectedRank) {
    return false;
  }

  Eigen::MatrixXd basisMatrix(PTMDimension * PTMDimension, basisChannelPTMs.size());

  std::size_t col = 0;
  for (const auto& [channelLabel, channelPTM] : basisChannelPTMs) {
    Eigen::VectorXd componentVector = channelPTM.reshaped(PTMDimension * PTMDimension, 1);
    basisMatrix.col(col++) = componentVector;
  }

  Eigen::FullPivLU<Eigen::MatrixXd> lu(basisMatrix);
  std::size_t rank = lu.rank() - 1;

  return rank == expectedRank;
}

bool CheckChannelsSpanChannel(
    const Eigen::MatrixXd& channelPTM,
    const std::unordered_map<std::string, Eigen::MatrixXd>& spanningChannelPTMs,
    double relativeTolerance) {
  if (spanningChannelPTMs.empty()) {
    return channelPTM.norm() <= relativeTolerance;
  }

  const Eigen::Index PTMDimension = channelPTM.rows();
  if (channelPTM.cols() != PTMDimension) {
    throw std::invalid_argument("CheckChannelsSpanChannel: channel PTM must be square.");
  }

  for (const auto& spanningEntry : spanningChannelPTMs) {
    const Eigen::MatrixXd& spanningPTM = spanningEntry.second;
    if (spanningPTM.rows() != PTMDimension || spanningPTM.cols() != PTMDimension) {
      throw std::invalid_argument(
          "CheckChannelsSpanChannel: All PTMs must match the dimensions of channelPTM (" + spanningEntry.first + ").");
    }
  }

  const Eigen::Index numFlattenedEntries = PTMDimension * PTMDimension;
  const Eigen::Index numSpanningPTMs =
      CheckedIntegerCast<Eigen::Index>(spanningChannelPTMs.size(), "CheckChannelsSpanChannel spanning channel count");
  Eigen::MatrixXd spanningColumnMatrix(numFlattenedEntries, numSpanningPTMs);
  Eigen::Index columnIndex = 0;
  for (const auto& spanningEntry : spanningChannelPTMs) {
    spanningColumnMatrix.col(columnIndex++) = spanningEntry.second.reshaped(numFlattenedEntries, 1);
  }

  const Eigen::VectorXd targetChannelVector = channelPTM.reshaped(numFlattenedEntries, 1);
  Eigen::ColPivHouseholderQR<Eigen::MatrixXd> columnSpaceQR(spanningColumnMatrix);
  columnSpaceQR.setThreshold(relativeTolerance);
  const Eigen::VectorXd spanningCombinationCoefficients = columnSpaceQR.solve(targetChannelVector);
  const double leastSquaresResidual =
      (spanningColumnMatrix * spanningCombinationCoefficients - targetChannelVector).norm();
  const double targetVectorNormScale = std::max(1.0, targetChannelVector.norm());
  return leastSquaresResidual <= relativeTolerance * targetVectorNormScale;
}

std::unordered_map<std::string, double> CalculateChannelDistribution(
    const Eigen::MatrixXd& channelPTM,
    const double targetInfidelity,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs,
    bool forceIdentityDominantChannel) {
  const double TOLERANCE =
      std::min(DECOMPOSITION_TOLERANCE_CEILING, targetInfidelity / DECOMPOSITION_TOLERANCE_INFIDELITY_DIVISOR);
  const double validationTolerance = std::max(TOLERANCE, DECOMPOSITION_VALIDATION_TOLERANCE_FLOOR);

  std::size_t PTMDimension = channelPTM.rows();
  if (!std::has_single_bit(PTMDimension)) {
    throw std::invalid_argument("CalculateChannelDistribution: Channel PTM size is not a power of 2.");
  }
  std::size_t numQubits = std::countr_zero(PTMDimension) / 2;

  if (std::fabs(channelPTM(0, 0) - 1.0) > PTM_TRACE_PRESERVATION_TOLERANCE) {
    throw std::invalid_argument(
        "CalculateChannelDistribution: Channel PTM is not trace-preserving. PTM(0,0) must be 1 : off by " +
        ToScientificString(std::fabs(channelPTM(0, 0) - 1.0)));
  }
  for (Eigen::Index col = 1; col < channelPTM.cols(); ++col) {
    if (std::fabs(channelPTM(0, col)) > PTM_TRACE_PRESERVATION_TOLERANCE) {
      throw std::invalid_argument(
          "CalculateChannelDistribution: Channel PTM is not trace-preserving. First row must be [1, 0, ..., 0].");
    }
  }

  const std::unordered_map<std::string, Eigen::MatrixXd>* relevantBasisChannelPTMsPtr = nullptr;
  if (basisChannelPTMs.empty()) {
    relevantBasisChannelPTMsPtr = &GetStabilizerChannelPTMs(numQubits);
  } else {
    std::size_t basisPTMDimension = basisChannelPTMs.begin()->second.rows();
    if (basisPTMDimension != PTMDimension) {
      throw std::invalid_argument(
          "CalculateChannelDistribution: Basis channel PTMs dimension is not the same as the channel PTM dimension.");
    }
    relevantBasisChannelPTMsPtr = &basisChannelPTMs;
  }
  const std::unordered_map<std::string, Eigen::MatrixXd>& relevantBasisChannelPTMs = *relevantBasisChannelPTMsPtr;
  const std::size_t numChannels = relevantBasisChannelPTMs.size();
  std::vector<std::string> channelLabels;
  channelLabels.reserve(numChannels);
  for (const auto& [channelLabel, _] : relevantBasisChannelPTMs) {
    channelLabels.push_back(channelLabel);
  }
  std::sort(channelLabels.begin(), channelLabels.end());
  const int solverNumChannels =
      CheckedIntegerCast<int>(numChannels, "CalculateChannelDistribution basis channel count");
  const Eigen::Index numPTMEntries = channelPTM.rows() * channelPTM.cols();
  const int solverNumPTMEntries =
      CheckedIntegerCast<int>(numPTMEntries, "CalculateChannelDistribution PTM entry count");

  std::string dominantChannelLabel;
  Eigen::MatrixXd dominantChannelPTM;
  if (forceIdentityDominantChannel && relevantBasisChannelPTMs.contains("I")) {
    dominantChannelLabel = "I";
    dominantChannelPTM = relevantBasisChannelPTMs.at(dominantChannelLabel);
  } else {
    double minNorm = std::numeric_limits<double>::max();
    for (const std::string& channelLabel : channelLabels) {
      const Eigen::MatrixXd& basisChannelPTM = relevantBasisChannelPTMs.at(channelLabel);
      double frobeniusNorm = (channelPTM - basisChannelPTM).array().square().sum();
      if (frobeniusNorm < minNorm) {
        minNorm = frobeniusNorm;
        dominantChannelLabel = channelLabel;
        dominantChannelPTM = basisChannelPTM;
      }
    }
  }

  Eigen::VectorXd dominantVector = dominantChannelPTM.reshaped(numPTMEntries, 1).eval();
  Eigen::VectorXd channelVector = channelPTM.reshaped(numPTMEntries, 1).eval();
  Eigen::VectorXd deltaVector = channelVector - dominantVector;
  const double dominantChannelDistance = deltaVector.norm() / std::max(1.0, dominantVector.norm());
  const double alphaScale = ((dominantChannelDistance > 0.0) ? dominantChannelDistance : 1.0);
  // Prevent sub-validation PTM roundoff from distorting the row scaling of CLP, the COIN-OR linear-programming
  // (LP) solver.
  Eigen::VectorXd solverDeltaVector = deltaVector;
  for (Eigen::Index entryIndex = 0; entryIndex < solverDeltaVector.size(); ++entryIndex) {
    if (std::abs(deltaVector(entryIndex)) <= validationTolerance) {
      solverDeltaVector(entryIndex) = 0.0;
    }
  }

  std::unordered_map<std::string, Eigen::MatrixXd> nonDominantBasisChannelPTMs;
  for (const std::string& channelLabel : channelLabels) {
    if (channelLabel != dominantChannelLabel) {
      nonDominantBasisChannelPTMs[channelLabel] = relevantBasisChannelPTMs.at(channelLabel);
    }
  }

  const bool includeDominantChannel =
      ((forceIdentityDominantChannel && dominantChannelLabel == "I")
           ? false
           : !CheckChannelsSpanChannel(dominantChannelPTM, nonDominantBasisChannelPTMs, TOLERANCE));
  const int numOptimizedChannels = (includeDominantChannel ? solverNumChannels : solverNumChannels - 1);

  const int numEqConst = solverNumPTMEntries + 1;  // +1 for normalization constraint
  const int numIneqConst = (includeDominantChannel ? 2 : 0);
  const int numVars = 2 * numOptimizedChannels + 1;  // 2 vars per optimized channel + 1 for alpha

  Eigen::MatrixXd eqA(numEqConst, numVars);
  Eigen::VectorXd eqB(numEqConst);
  eqB.head(numPTMEntries) = dominantVector;
  eqB(numPTMEntries) = 1.0;

  std::vector<double> obj(numVars, 1.0);
  obj[numVars - 1] = 0.0;

  eqA.setZero();
  int col = 0;
  for (const std::string& channelLabel : channelLabels) {
    if (!includeDominantChannel && channelLabel == dominantChannelLabel) {
      continue;
    }

    const Eigen::MatrixXd& basisChannelPTM = relevantBasisChannelPTMs.at(channelLabel);
    auto reshaped = basisChannelPTM.reshaped(numPTMEntries, 1).eval();
    eqA.col(col).head(numPTMEntries) = reshaped;
    eqA.col(col + 1).head(numPTMEntries) = -reshaped;
    eqA(numPTMEntries, col) = 1;
    eqA(numPTMEntries, col + 1) = -1;
    col += 2;
  }
  eqA.col(numVars - 1).head(numPTMEntries) = -solverDeltaVector / alphaScale;

  // When the dominant channel is part of the proxy map, constrain its final
  // distribution weight through the joint alpha-r_D relation.
  Eigen::MatrixXd ineqA(numIneqConst, numVars);
  ineqA.setZero();
  if (includeDominantChannel) {
    int varCol = 0;
    for (const std::string& channelLabel : channelLabels) {
      if (channelLabel == dominantChannelLabel) {
        ineqA(0, varCol) = 1.0;
        ineqA(0, varCol + 1) = -1.0;
        ineqA(1, varCol) = 1.0;
        ineqA(1, varCol + 1) = -1.0;
      }
      varCol += 2;
    }
    ineqA(0, numVars - 1) = dominantChannelDistance / (PTM_DISTANCE_BAND_FACTOR * alphaScale);
    ineqA(1, numVars - 1) = PTM_DISTANCE_BAND_FACTOR * dominantChannelDistance / alphaScale;
  }

  CoinPackedMatrix matrix(false, 0, 0);
  matrix.setDimensions(0, numVars);
  for (Eigen::Index i = 0; i < eqA.rows(); ++i) {
    CoinPackedVector rowVec;
    for (int j = 0; j < numVars; ++j) {
      double value = eqA(i, j);
      if (value != 0.0) {
        rowVec.insert(j, value);
      }
    }
    matrix.appendRow(rowVec);
  }
  for (Eigen::Index i = 0; i < ineqA.rows(); ++i) {
    CoinPackedVector rowVec;
    for (int j = 0; j < numVars; ++j) {
      double value = ineqA(i, j);
      if (value != 0.0) {
        rowVec.insert(j, value);
      }
    }
    matrix.appendRow(rowVec);
  }

  std::vector<double> rhs(eqB.data(), eqB.data() + eqB.size());
  std::vector<double> lowerBounds(numVars, 0.0);
  std::vector<double> upperBounds(numVars, COIN_DBL_MAX);
  lowerBounds[numVars - 1] = (1.0 + TOLERANCE) * alphaScale;
  if (!includeDominantChannel && dominantChannelDistance > 0.0) {
    lowerBounds[numVars - 1] =
        std::max((1.0 + TOLERANCE) * alphaScale, alphaScale / (PTM_DISTANCE_BAND_FACTOR * dominantChannelDistance));
    upperBounds[numVars - 1] = PTM_DISTANCE_BAND_FACTOR * alphaScale / dominantChannelDistance;
  }
  std::vector<double> rowLowerBounds = rhs;
  std::vector<double> rowUpperBounds = rhs;
  if (includeDominantChannel) {
    rowLowerBounds.push_back(-COIN_DBL_MAX);
    rowUpperBounds.push_back(1.0);
    rowLowerBounds.push_back(1.0);
    rowUpperBounds.push_back(COIN_DBL_MAX);
  }

  ClpSimplex model;
  model.setLogLevel(0);
  model.setPrimalTolerance(STANDARD_SOLVER_PRIMAL_TOLERANCE);
  model.loadProblem(
      matrix, lowerBounds.data(), upperBounds.data(), obj.data(), rowLowerBounds.data(), rowUpperBounds.data());

  std::string validationFailure;
  const auto ValidateSolution = [&]() {
    validationFailure.clear();
    const double* candidate = model.primalColumnSolution();
    if (candidate == nullptr) {
      validationFailure = "missing candidate";
      return false;
    }
    for (int variableIndex = 0; variableIndex < numVars; ++variableIndex) {
      const double boundValidationTolerance =
          ((variableIndex == numVars - 1) ? STANDARD_SOLVER_PRIMAL_TOLERANCE
                                          : PROXY_BOUND_VALIDATION_FACTOR * STANDARD_SOLVER_PRIMAL_TOLERANCE);
      if (!std::isfinite(candidate[variableIndex]) ||
          candidate[variableIndex] < lowerBounds[variableIndex] - boundValidationTolerance ||
          candidate[variableIndex] > upperBounds[variableIndex] + boundValidationTolerance) {
        validationFailure = "variable bound " + std::to_string(variableIndex) +
            " value=" + ToScientificString(candidate[variableIndex]);
        return false;
      }
    }

    const Eigen::Map<const Eigen::VectorXd> candidateSolution(candidate, numVars);
    const double equalityResidual = (eqA * candidateSolution - eqB).norm();
    const double candidateGamma = alphaScale / candidate[numVars - 1];
    const double reconstructedEqualityResidual = candidateGamma * equalityResidual;
    if (!std::isfinite(equalityResidual) || !std::isfinite(reconstructedEqualityResidual) ||
        reconstructedEqualityResidual > STANDARD_SOLVER_PRIMAL_TOLERANCE) {
      validationFailure = "equality residual=" + ToScientificString(equalityResidual) +
          " reconstructed=" + ToScientificString(reconstructedEqualityResidual);
      return false;
    }

    for (Eigen::Index rowIndex = 0; rowIndex < ineqA.rows(); ++rowIndex) {
      const double rowActivity = ineqA.row(rowIndex).dot(candidateSolution);
      const std::size_t constraintIndex =
          CheckedIntegerCast<std::size_t>(eqA.rows() + rowIndex, "CalculateChannelDistribution inequality row index");
      if (!std::isfinite(rowActivity) ||
          rowActivity < rowLowerBounds[constraintIndex] - STANDARD_SOLVER_PRIMAL_TOLERANCE ||
          rowActivity > rowUpperBounds[constraintIndex] + STANDARD_SOLVER_PRIMAL_TOLERANCE) {
        validationFailure =
            "inequality row=" + std::to_string(rowIndex) + " activity=" + ToScientificString(rowActivity);
        return false;
      }
    }
    return true;
  };

  const bool preferDualSimplex = (numChannels > DUAL_SIMPLEX_CHANNEL_THRESHOLD);
  if (preferDualSimplex) {
    model.dual();
  } else {
    model.primal();
  }
  bool validSolution = ValidateSolution();
  if (!(model.status() == 0 && model.problemStatus() == 0 && validSolution)) {
    if (preferDualSimplex) {
      model.primal();
    } else {
      model.dual();
    }
    validSolution = ValidateSolution();
  }
  for (const int scaling : {0, 1}) {
    if (validSolution &&
        (model.status() == 0 ||
         (!includeDominantChannel && dominantChannelDistance <= STANDARD_SOLVER_PRIMAL_TOLERANCE))) {
      break;
    }
    model.scaling(scaling);
    model.allSlackBasis(true);
    model.primal();
    validSolution = ValidateSolution();
  }
  const bool validatedWeakNoiseSolution =
      (!includeDominantChannel && dominantChannelDistance <= STANDARD_SOLVER_PRIMAL_TOLERANCE && validSolution);
  const bool solvedLinearProgram =
      ((model.status() == 0 && model.problemStatus() == 0 && validSolution) || validatedWeakNoiseSolution);
  std::unordered_map<std::string, double> distribution;
  if (!solvedLinearProgram && dominantChannelLabel == "I" && !includeDominantChannel && numChannels > 1 &&
      solverNumChannels - 1 <= numPTMEntries) {
    Eigen::MatrixXd residualBasis(numPTMEntries, solverNumChannels - 1);
    Eigen::Index index = 0;
    for (const auto& label : channelLabels) {
      if (label != "I") {
        residualBasis.col(index++) = (relevantBasisChannelPTMs.at(label) - dominantChannelPTM).reshaped();
      }
    }
    const auto decomposition = residualBasis.completeOrthogonalDecomposition();
    if (decomposition.rank() == residualBasis.cols()) {
      const Eigen::VectorXd coefficients = decomposition.solve(deltaVector);
      const double fallbackGamma = coefficients.sum();
      const double fallbackScaledAlpha = alphaScale / fallbackGamma;
      const Eigen::VectorXd normalizedTarget = (channelVector - (1.0 - fallbackGamma) * dominantVector) / fallbackGamma;
      const double reconstructionError = (residualBasis * coefficients - deltaVector).norm();
      const double normalizedError = reconstructionError / (fallbackGamma * std::max(1.0, normalizedTarget.norm()));
      bool finiteCoefficients = true;
      for (Eigen::Index coefficientIndex = 0; coefficientIndex < coefficients.size(); ++coefficientIndex) {
        finiteCoefficients = (finiteCoefficients && IsFiniteDistributionDouble(coefficients(coefficientIndex)));
      }
      if (finiteCoefficients && IsFiniteDistributionDouble(fallbackGamma) && fallbackGamma > 0.0 &&
          IsFiniteDistributionDouble(fallbackScaledAlpha) && IsFiniteDistributionDouble(normalizedError) &&
          reconstructionError <= STANDARD_SOLVER_PRIMAL_TOLERANCE &&
          normalizedError <= NORMALIZED_RECONSTRUCTION_TOLERANCE &&
          fallbackScaledAlpha >= lowerBounds.back() - STANDARD_SOLVER_PRIMAL_TOLERANCE &&
          fallbackScaledAlpha <= upperBounds.back() + STANDARD_SOLVER_PRIMAL_TOLERANCE) {
        distribution["I"] = 1.0 - fallbackGamma;
        index = 0;
        for (const auto& label : channelLabels) {
          if (label != "I") {
            distribution[label] = coefficients(index++);
          }
        }
      }
    }
  }
  if (!solvedLinearProgram && distribution.empty()) {
    throw std::runtime_error(
        "CalculateChannelDistribution: CLP did not return a feasible channel decomposition. "
        "status=" +
        std::to_string(model.status()) + ", problem_status=" + std::to_string(model.problemStatus()) +
        ", dominant_distance=" + ToScientificString(dominantChannelDistance) +
        ", validation_failure=" + validationFailure + ".");
  }

  if (solvedLinearProgram) {
    const double* solution = model.primalColumnSolution();

    const double scaledAlpha = solution[numVars - 1];
    const double alpha = scaledAlpha / alphaScale;
    double gamma = 1.0 / (alpha);

    int colIndex = 0;
    for (const std::string& channelLabel : channelLabels) {
      if (!includeDominantChannel && channelLabel == dominantChannelLabel) {
        distribution[channelLabel] = 1.0 - gamma;
        continue;
      }
      double proxyWeight = solution[colIndex] - solution[colIndex + 1];
      double quasiWeight = gamma * proxyWeight;
      if (includeDominantChannel && channelLabel == dominantChannelLabel) {
        quasiWeight += 1.0 - gamma;
      }
      distribution[channelLabel] = quasiWeight;
      colIndex += 2;
    }
  }
  PruneDistributionByThreshold(distribution, DISTRIBUTION_PRUNE_THRESHOLD);

  double weightSum = 0.0;
  for (const auto& [_, weight] : distribution) {
    weightSum += weight;
  }
  if (std::abs(weightSum - 1.0) > validationTolerance) {
    throw std::runtime_error(
        "CalculateChannelDistribution: Decomposition failed. "
        "1 - weight_sum=" +
        ToScientificString(1.0 - weightSum) + ".");
  }

  Eigen::MatrixXd distributionMatrix = Eigen::MatrixXd::Zero(PTMDimension, PTMDimension);
  for (const auto& [channelLabel, weight] : distribution) {
    distributionMatrix += weight * relevantBasisChannelPTMs.at(channelLabel);
  }
  double frobeniusNorm = (channelPTM - distributionMatrix).array().square().sum();
  if (frobeniusNorm > DECOMPOSITION_SQUARED_FROBENIUS_TOLERANCE) {
    throw std::runtime_error(
        "CalculateChannelDistribution: Decomposition failed. "
        "squared_frobenius_error=" +
        ToScientificString(frobeniusNorm) +
        ", allowed_threshold=" + ToScientificString(DECOMPOSITION_SQUARED_FROBENIUS_TOLERANCE) + ".");
  }
  return distribution;
}

std::unordered_map<std::string, double> CalculateSparseChannelDistribution(
    const Eigen::MatrixXd& channelPTM,
    const double targetInfidelity,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs,
    bool forceIdentityDominantChannel) {
  const double TOLERANCE =
      std::min(DECOMPOSITION_TOLERANCE_CEILING, targetInfidelity / DECOMPOSITION_TOLERANCE_INFIDELITY_DIVISOR);
  const double validationTolerance = std::max(TOLERANCE, DECOMPOSITION_VALIDATION_TOLERANCE_FLOOR);

  const std::size_t PTMDimension = channelPTM.rows();
  if (!std::has_single_bit(PTMDimension)) {
    throw std::invalid_argument("CalculateSparseChannelDistribution: Channel PTM size is not a power of 2.");
  }
  const std::size_t numQubits = std::countr_zero(PTMDimension) / 2;

  if (std::fabs(channelPTM(0, 0) - 1.0) > PTM_TRACE_PRESERVATION_TOLERANCE) {
    throw std::invalid_argument(
        "CalculateSparseChannelDistribution: Channel PTM is not trace-preserving. "
        "PTM(0,0) must be 1 : off by " +
        ToScientificString(std::fabs(channelPTM(0, 0) - 1.0)));
  }
  for (Eigen::Index col = 1; col < channelPTM.cols(); ++col) {
    if (std::fabs(channelPTM(0, col)) > PTM_TRACE_PRESERVATION_TOLERANCE) {
      throw std::invalid_argument(
          "CalculateSparseChannelDistribution: Channel PTM is not trace-preserving. "
          "First row must be [1, 0, ..., 0].");
    }
  }

  const std::unordered_map<std::string, Eigen::MatrixXd>* relevantBasisChannelPTMsPtr = nullptr;
  if (basisChannelPTMs.empty()) {
    relevantBasisChannelPTMsPtr = &GetStabilizerChannelPTMs(numQubits);
  } else {
    const std::size_t basisPTMDimension = basisChannelPTMs.begin()->second.rows();
    if (basisPTMDimension != PTMDimension) {
      throw std::invalid_argument(
          "CalculateSparseChannelDistribution: Basis channel PTMs dimension is not the same "
          "as the channel PTM dimension.");
    }
    relevantBasisChannelPTMsPtr = &basisChannelPTMs;
  }
  const std::unordered_map<std::string, Eigen::MatrixXd>& relevantBasisChannelPTMs = *relevantBasisChannelPTMsPtr;

  std::vector<std::string> channelLabels;
  channelLabels.reserve(relevantBasisChannelPTMs.size());
  for (const auto& [channelLabel, _] : relevantBasisChannelPTMs) {
    channelLabels.push_back(channelLabel);
  }
  std::sort(channelLabels.begin(), channelLabels.end());

  const Eigen::Index numPTMEntries = channelPTM.size();
  const int solverNumPTMEntries =
      CheckedIntegerCast<int>(numPTMEntries, "ComputeClosestProbabilisticMixture PTM entry count");
  const Eigen::VectorXd targetVector = channelPTM.reshaped(numPTMEntries, 1).eval();

  std::string nearestChannelLabel;
  Eigen::MatrixXd nearestChannelPTM;
  double minimumSquaredDistance = std::numeric_limits<double>::max();
  for (const std::string& channelLabel : channelLabels) {
    const Eigen::MatrixXd& basisChannelPTM = relevantBasisChannelPTMs.at(channelLabel);
    const double squaredDistance = (channelPTM - basisChannelPTM).array().square().sum();
    if (squaredDistance < minimumSquaredDistance) {
      minimumSquaredDistance = squaredDistance;
      nearestChannelLabel = channelLabel;
      nearestChannelPTM = basisChannelPTM;
    }
  }

  const double endpointRoundoffTolerance = ROUNDOFF_EPSILON_MULTIPLE * std::numeric_limits<double>::epsilon() *
      std::max(1.0, std::max(channelPTM.cwiseAbs().maxCoeff(), nearestChannelPTM.cwiseAbs().maxCoeff()));
  const double basisEndpointEntryTolerance =
      std::max(endpointRoundoffTolerance, targetInfidelity * STANDARD_SOLVER_PRIMAL_TOLERANCE);
  const double basisEndpointSquaredTolerance =
      basisEndpointEntryTolerance * basisEndpointEntryTolerance * static_cast<double>(numPTMEntries);
  const bool identityEndpointEligible = (nearestChannelLabel != "I" || targetInfidelity == 0.0);
  if (identityEndpointEligible && minimumSquaredDistance <= basisEndpointSquaredTolerance) {
    return {{nearestChannelLabel, 1.0}};
  }

  std::string dominantChannelLabel;
  Eigen::MatrixXd dominantChannelPTM;
  if (forceIdentityDominantChannel && relevantBasisChannelPTMs.contains("I")) {
    dominantChannelLabel = "I";
    dominantChannelPTM = relevantBasisChannelPTMs.at(dominantChannelLabel);
  } else {
    dominantChannelLabel = nearestChannelLabel;
    dominantChannelPTM = nearestChannelPTM;
  }

  const Eigen::VectorXd dominantVector = dominantChannelPTM.reshaped(numPTMEntries, 1).eval();
  const Eigen::VectorXd deltaVector = targetVector - dominantVector;
  const double dominantChannelDistance = deltaVector.norm() / std::max(1.0, dominantVector.norm());
  const double alphaScale = ((dominantChannelDistance > 0.0) ? dominantChannelDistance : 1.0);
  // Prevent sub-validation PTM roundoff from distorting CLP row scaling.
  Eigen::VectorXd solverDeltaVector = deltaVector;
  for (Eigen::Index entryIndex = 0; entryIndex < solverDeltaVector.size(); ++entryIndex) {
    if (std::abs(deltaVector(entryIndex)) <= validationTolerance) {
      solverDeltaVector(entryIndex) = 0.0;
    }
  }

  std::unordered_map<std::string, Eigen::MatrixXd> nonDominantBasisChannelPTMs;
  for (const std::string& channelLabel : channelLabels) {
    if (channelLabel != dominantChannelLabel) {
      nonDominantBasisChannelPTMs[channelLabel] = relevantBasisChannelPTMs.at(channelLabel);
    }
  }

  const bool includeDominantChannel =
      ((forceIdentityDominantChannel && dominantChannelLabel == "I")
           ? false
           : !CheckChannelsSpanChannel(dominantChannelPTM, nonDominantBasisChannelPTMs, TOLERANCE));

  std::vector<std::string> optimizedChannelLabels;
  optimizedChannelLabels.reserve(channelLabels.size());
  for (const std::string& channelLabel : channelLabels) {
    if (!includeDominantChannel && channelLabel == dominantChannelLabel) {
      continue;
    }
    optimizedChannelLabels.push_back(channelLabel);
  }
  const int numOptimizedChannels = CheckedIntegerCast<int>(
      optimizedChannelLabels.size(), "ComputeClosestProbabilisticMixture optimized channel count");
  int dominantChannelIndex = -1;
  if (includeDominantChannel) {
    const auto dominantChannelIterator =
        std::find(optimizedChannelLabels.begin(), optimizedChannelLabels.end(), dominantChannelLabel);
    if (dominantChannelIterator == optimizedChannelLabels.end()) {
      throw std::logic_error(
          "CalculateSparseChannelDistribution: dominant channel is missing from the optimized basis.");
    }
    dominantChannelIndex = CheckedIntegerCast<int>(
        std::distance(optimizedChannelLabels.begin(), dominantChannelIterator),
        "CalculateSparseChannelDistribution dominant channel index");
  }

  std::vector<Eigen::VectorXd> optimizedBasisVectors;
  optimizedBasisVectors.reserve(optimizedChannelLabels.size());
  for (const std::string& channelLabel : optimizedChannelLabels) {
    optimizedBasisVectors.push_back(relevantBasisChannelPTMs.at(channelLabel).reshaped(numPTMEntries, 1).eval());
  }

  const int standardNumEqConst = solverNumPTMEntries + 1;
  const int standardNumIneqConst = (includeDominantChannel ? 2 : 0);
  const int standardNumVars = 2 * numOptimizedChannels + 1;
  Eigen::MatrixXd standardEqA(standardNumEqConst, standardNumVars);
  Eigen::VectorXd standardEqB(standardNumEqConst);
  standardEqA.setZero();
  standardEqB.head(numPTMEntries) = dominantVector;
  standardEqB(numPTMEntries) = 1.0;

  std::vector<double> standardObjective(standardNumVars, 1.0);
  standardObjective[standardNumVars - 1] = 0.0;

  int standardCol = 0;
  for (const Eigen::VectorXd& basisVector : optimizedBasisVectors) {
    standardEqA.col(standardCol).head(numPTMEntries) = basisVector;
    standardEqA.col(standardCol + 1).head(numPTMEntries) = -basisVector;
    standardEqA(numPTMEntries, standardCol) = 1.0;
    standardEqA(numPTMEntries, standardCol + 1) = -1.0;
    standardCol += 2;
  }
  standardEqA.col(standardNumVars - 1).head(numPTMEntries) = -solverDeltaVector / alphaScale;

  Eigen::MatrixXd standardIneqA(standardNumIneqConst, standardNumVars);
  standardIneqA.setZero();
  if (includeDominantChannel) {
    standardIneqA(0, 2 * dominantChannelIndex) = 1.0;
    standardIneqA(0, 2 * dominantChannelIndex + 1) = -1.0;
    standardIneqA(1, 2 * dominantChannelIndex) = 1.0;
    standardIneqA(1, 2 * dominantChannelIndex + 1) = -1.0;
    standardIneqA(0, standardNumVars - 1) = dominantChannelDistance / (PTM_DISTANCE_BAND_FACTOR * alphaScale);
    standardIneqA(1, standardNumVars - 1) = PTM_DISTANCE_BAND_FACTOR * dominantChannelDistance / alphaScale;
  }

  CoinPackedMatrix standardMatrix(false, 0, 0);
  standardMatrix.setDimensions(0, standardNumVars);
  for (Eigen::Index rowIndex = 0; rowIndex < standardEqA.rows(); ++rowIndex) {
    CoinPackedVector rowVector;
    for (int columnIndex = 0; columnIndex < standardNumVars; ++columnIndex) {
      const double value = standardEqA(rowIndex, columnIndex);
      if (value != 0.0) {
        rowVector.insert(columnIndex, value);
      }
    }
    standardMatrix.appendRow(rowVector);
  }
  for (Eigen::Index rowIndex = 0; rowIndex < standardIneqA.rows(); ++rowIndex) {
    CoinPackedVector rowVector;
    for (int columnIndex = 0; columnIndex < standardNumVars; ++columnIndex) {
      const double value = standardIneqA(rowIndex, columnIndex);
      if (value != 0.0) {
        rowVector.insert(columnIndex, value);
      }
    }
    standardMatrix.appendRow(rowVector);
  }

  std::vector<double> standardLowerBounds(standardNumVars, 0.0);
  std::vector<double> standardUpperBounds(standardNumVars, COIN_DBL_MAX);
  standardLowerBounds[standardNumVars - 1] = (1.0 + TOLERANCE) * alphaScale;
  if (!includeDominantChannel && dominantChannelDistance > 0.0) {
    standardLowerBounds[standardNumVars - 1] =
        std::max((1.0 + TOLERANCE) * alphaScale, alphaScale / (PTM_DISTANCE_BAND_FACTOR * dominantChannelDistance));
    standardUpperBounds[standardNumVars - 1] = PTM_DISTANCE_BAND_FACTOR * alphaScale / dominantChannelDistance;
  }
  std::vector<double> standardRowLowerBounds(standardEqB.data(), standardEqB.data() + standardEqB.size());
  std::vector<double> standardRowUpperBounds = standardRowLowerBounds;
  if (includeDominantChannel) {
    standardRowLowerBounds.push_back(-COIN_DBL_MAX);
    standardRowUpperBounds.push_back(1.0);
    standardRowLowerBounds.push_back(1.0);
    standardRowUpperBounds.push_back(COIN_DBL_MAX);
  }

  ClpSimplex standardModel;
  standardModel.setLogLevel(0);
  standardModel.setPrimalTolerance(STANDARD_SOLVER_PRIMAL_TOLERANCE);
  standardModel.loadProblem(
      standardMatrix,
      standardLowerBounds.data(),
      standardUpperBounds.data(),
      standardObjective.data(),
      standardRowLowerBounds.data(),
      standardRowUpperBounds.data());

  const auto ValidateStandardSolution = [&]() {
    const double* candidate = standardModel.primalColumnSolution();
    if (candidate == nullptr) {
      return false;
    }
    for (int variableIndex = 0; variableIndex < standardNumVars; ++variableIndex) {
      if (!std::isfinite(candidate[variableIndex]) ||
          candidate[variableIndex] < standardLowerBounds[variableIndex] - STANDARD_SOLVER_PRIMAL_TOLERANCE ||
          candidate[variableIndex] > standardUpperBounds[variableIndex] + STANDARD_SOLVER_PRIMAL_TOLERANCE) {
        return false;
      }
    }

    const Eigen::Map<const Eigen::VectorXd> candidateSolution(candidate, standardNumVars);
    const double equalityResidual = (standardEqA * candidateSolution - standardEqB).norm();
    const double candidateGamma = alphaScale / candidate[standardNumVars - 1];
    const double reconstructedEqualityResidual = candidateGamma * equalityResidual;
    if (!std::isfinite(equalityResidual) || !std::isfinite(reconstructedEqualityResidual) ||
        reconstructedEqualityResidual > STANDARD_SOLVER_PRIMAL_TOLERANCE) {
      return false;
    }

    for (Eigen::Index rowIndex = 0; rowIndex < standardIneqA.rows(); ++rowIndex) {
      const double rowActivity = standardIneqA.row(rowIndex).dot(candidateSolution);
      const std::size_t constraintIndex = CheckedIntegerCast<std::size_t>(
          standardEqA.rows() + rowIndex, "CalculateSparseChannelDistribution inequality row index");
      if (!std::isfinite(rowActivity) ||
          rowActivity < standardRowLowerBounds[constraintIndex] - STANDARD_SOLVER_PRIMAL_TOLERANCE ||
          rowActivity > standardRowUpperBounds[constraintIndex] + STANDARD_SOLVER_PRIMAL_TOLERANCE) {
        return false;
      }
    }
    return true;
  };

  standardModel.primal();
  bool validStandardSolution = ValidateStandardSolution();
  if (!(standardModel.status() == 0 && standardModel.problemStatus() == 0 && validStandardSolution)) {
    standardModel.dual();
    validStandardSolution = ValidateStandardSolution();
  }
  const bool validatedWeakNoiseSolution =
      (!includeDominantChannel && dominantChannelDistance <= STANDARD_SOLVER_PRIMAL_TOLERANCE && validStandardSolution);
  if (!(standardModel.status() == 0 && standardModel.problemStatus() == 0 && validStandardSolution) &&
      !validatedWeakNoiseSolution) {
    throw std::runtime_error(
        "CalculateSparseChannelDistribution: CLP did not return a feasible dense decomposition. "
        "status=" +
        std::to_string(standardModel.status()) + ", problem_status=" + std::to_string(standardModel.problemStatus()) +
        ", dominant_distance=" + ToScientificString(dominantChannelDistance) + ".");
  }

  const double* standardSolution = standardModel.primalColumnSolution();
  double standardProxyL1 = 0.0;
  std::vector<double> standardPositiveProxyWeights(numOptimizedChannels, 0.0);
  std::vector<double> standardNegativeProxyWeights(numOptimizedChannels, 0.0);
  for (int channelIndex = 0; channelIndex < numOptimizedChannels; ++channelIndex) {
    standardPositiveProxyWeights[channelIndex] = standardSolution[2 * channelIndex];
    standardNegativeProxyWeights[channelIndex] = standardSolution[2 * channelIndex + 1];
    standardProxyL1 += standardPositiveProxyWeights[channelIndex] + standardNegativeProxyWeights[channelIndex];
  }
  const double standardScaledAlpha = standardSolution[standardNumVars - 1];
  const double sparseProxyL1UpperBound = 1.0 + SPARSE_SUPPORT_NEGATIVITY_FACTOR * std::max(0.0, standardProxyL1 - 1.0);

  SCIP* scip = nullptr;
  SCIP_VAR* alphaVar = nullptr;
  std::vector<SCIP_VAR*> positiveProxyWeightVars;
  std::vector<SCIP_VAR*> negativeProxyWeightVars;
  std::vector<SCIP_VAR*> supportVars;
  std::vector<SCIP_CONS*> constraints;

  const auto ReleaseScipState = [&]() {
    if (scip == nullptr) {
      return;
    }
    for (SCIP_CONS*& constraint : constraints) {
      if (constraint != nullptr) {
        SCIPreleaseCons(scip, &constraint);
      }
    }
    for (SCIP_VAR*& variable : supportVars) {
      if (variable != nullptr) {
        SCIPreleaseVar(scip, &variable);
      }
    }
    for (SCIP_VAR*& variable : negativeProxyWeightVars) {
      if (variable != nullptr) {
        SCIPreleaseVar(scip, &variable);
      }
    }
    for (SCIP_VAR*& variable : positiveProxyWeightVars) {
      if (variable != nullptr) {
        SCIPreleaseVar(scip, &variable);
      }
    }
    if (alphaVar != nullptr) {
      SCIPreleaseVar(scip, &alphaVar);
    }
    SCIPfree(&scip);
  };

  const auto RequireScipSuccess = [&](SCIP_RETCODE returnCode, const std::string& action) {
    if (returnCode != SCIP_OKAY) {
      throw std::runtime_error(
          "CalculateSparseChannelDistribution: SCIP failed while " + action + " (code " +
          std::to_string(static_cast<int>(returnCode)) + ").");
    }
  };

  try {
    RequireScipSuccess(SCIPcreate(&scip), "creating the solver");
    RequireScipSuccess(SCIPincludeDefaultPlugins(scip), "including default plugins");
    RequireScipSuccess(SCIPcreateProbBasic(scip, "sparse_channel_distribution"), "creating the MILP problem");
    RequireScipSuccess(SCIPsetObjsense(scip, SCIP_OBJSENSE_MINIMIZE), "setting the objective sense");
    RequireScipSuccess(SCIPsetIntParam(scip, "display/verblevel", 0), "silencing solver output");
    RequireScipSuccess(
        SCIPsetRealParam(scip, "numerics/feastol", TOLERANCE / SOLVER_FEASIBILITY_TOLERANCE_DIVISOR),
        "setting the feasibility tolerance");

    const double alphaLowerBound =
        ((!includeDominantChannel && dominantChannelDistance > 0.0)
             ? std::max(
                   (1.0 + TOLERANCE) * alphaScale, alphaScale / (PTM_DISTANCE_BAND_FACTOR * dominantChannelDistance))
             : (1.0 + TOLERANCE) * alphaScale);
    const double alphaUpperBound =
        ((!includeDominantChannel && dominantChannelDistance > 0.0)
             ? PTM_DISTANCE_BAND_FACTOR * alphaScale / dominantChannelDistance
             : SCIPinfinity(scip));
    RequireScipSuccess(
        SCIPcreateVarBasic(scip, &alphaVar, "alpha", alphaLowerBound, alphaUpperBound, 0.0, SCIP_VARTYPE_CONTINUOUS),
        "creating alpha variable");
    RequireScipSuccess(SCIPaddVar(scip, alphaVar), "adding alpha variable");

    positiveProxyWeightVars.reserve(numOptimizedChannels);
    negativeProxyWeightVars.reserve(numOptimizedChannels);
    supportVars.reserve(numOptimizedChannels);
    for (int channelIndex = 0; channelIndex < numOptimizedChannels; ++channelIndex) {
      SCIP_VAR* positiveProxyWeightVar = nullptr;
      SCIP_VAR* negativeProxyWeightVar = nullptr;
      SCIP_VAR* supportVar = nullptr;
      const std::string positiveProxyWeightName = "positiveProxyWeight" + optimizedChannelLabels[channelIndex];
      const std::string negativeProxyWeightName = "negativeProxyWeight" + optimizedChannelLabels[channelIndex];
      const std::string supportName = "support" + optimizedChannelLabels[channelIndex];

      RequireScipSuccess(
          SCIPcreateVarBasic(
              scip,
              &positiveProxyWeightVar,
              positiveProxyWeightName.c_str(),
              0.0,
              sparseProxyL1UpperBound,
              0.0,
              SCIP_VARTYPE_CONTINUOUS),
          "creating positive proxy-weight variable " + positiveProxyWeightName);
      RequireScipSuccess(
          SCIPcreateVarBasic(
              scip,
              &negativeProxyWeightVar,
              negativeProxyWeightName.c_str(),
              0.0,
              sparseProxyL1UpperBound,
              0.0,
              SCIP_VARTYPE_CONTINUOUS),
          "creating negative proxy-weight variable " + negativeProxyWeightName);
      RequireScipSuccess(
          SCIPcreateVarBasic(scip, &supportVar, supportName.c_str(), 0.0, 1.0, 1.0, SCIP_VARTYPE_BINARY),
          "creating support variable " + supportName);
      RequireScipSuccess(SCIPaddVar(scip, positiveProxyWeightVar), "adding variable " + positiveProxyWeightName);
      RequireScipSuccess(SCIPaddVar(scip, negativeProxyWeightVar), "adding variable " + negativeProxyWeightName);
      RequireScipSuccess(SCIPaddVar(scip, supportVar), "adding variable " + supportName);
      positiveProxyWeightVars.push_back(positiveProxyWeightVar);
      negativeProxyWeightVars.push_back(negativeProxyWeightVar);
      supportVars.push_back(supportVar);
    }

    if (includeDominantChannel) {
      SCIP_CONS* dominantWeightUpperBoundConstraint = nullptr;
      RequireScipSuccess(
          SCIPcreateConsBasicLinear(
              scip,
              &dominantWeightUpperBoundConstraint,
              "dominantWeightUpperBound",
              0,
              nullptr,
              nullptr,
              -SCIPinfinity(scip),
              1.0),
          "creating the dominant-weight upper-bound constraint");
      RequireScipSuccess(
          SCIPaddCoefLinear(
              scip, dominantWeightUpperBoundConstraint, positiveProxyWeightVars[dominantChannelIndex], 1.0),
          "adding the positive dominant proxy-weight upper-bound coefficient");
      RequireScipSuccess(
          SCIPaddCoefLinear(
              scip, dominantWeightUpperBoundConstraint, negativeProxyWeightVars[dominantChannelIndex], -1.0),
          "adding the negative dominant proxy-weight upper-bound coefficient");
      RequireScipSuccess(
          SCIPaddCoefLinear(
              scip,
              dominantWeightUpperBoundConstraint,
              alphaVar,
              dominantChannelDistance / (PTM_DISTANCE_BAND_FACTOR * alphaScale)),
          "adding the alpha dominant-weight upper-bound coefficient");
      RequireScipSuccess(
          SCIPaddCons(scip, dominantWeightUpperBoundConstraint), "adding the dominant-weight upper-bound constraint");
      constraints.push_back(dominantWeightUpperBoundConstraint);

      SCIP_CONS* dominantWeightLowerBoundConstraint = nullptr;
      RequireScipSuccess(
          SCIPcreateConsBasicLinear(
              scip,
              &dominantWeightLowerBoundConstraint,
              "dominantWeightLowerBound",
              0,
              nullptr,
              nullptr,
              1.0,
              SCIPinfinity(scip)),
          "creating the dominant-weight lower-bound constraint");
      RequireScipSuccess(
          SCIPaddCoefLinear(
              scip, dominantWeightLowerBoundConstraint, positiveProxyWeightVars[dominantChannelIndex], 1.0),
          "adding the positive dominant proxy-weight lower-bound coefficient");
      RequireScipSuccess(
          SCIPaddCoefLinear(
              scip, dominantWeightLowerBoundConstraint, negativeProxyWeightVars[dominantChannelIndex], -1.0),
          "adding the negative dominant proxy-weight lower-bound coefficient");
      RequireScipSuccess(
          SCIPaddCoefLinear(
              scip,
              dominantWeightLowerBoundConstraint,
              alphaVar,
              PTM_DISTANCE_BAND_FACTOR * dominantChannelDistance / alphaScale),
          "adding the alpha dominant-weight lower-bound coefficient");
      RequireScipSuccess(
          SCIPaddCons(scip, dominantWeightLowerBoundConstraint), "adding the dominant-weight lower-bound constraint");
      constraints.push_back(dominantWeightLowerBoundConstraint);
    }

    for (int channelIndex = 0; channelIndex < numOptimizedChannels; ++channelIndex) {
      SCIP_CONS* supportLinkConstraint = nullptr;
      const std::string& channelLabel = optimizedChannelLabels[channelIndex];
      RequireScipSuccess(
          SCIPcreateConsBasicLinear(
              scip,
              &supportLinkConstraint,
              ("supportLink" + channelLabel).c_str(),
              0,
              nullptr,
              nullptr,
              -SCIPinfinity(scip),
              0.0),
          "creating the support link constraint for " + channelLabel);
      RequireScipSuccess(
          SCIPaddCoefLinear(scip, supportLinkConstraint, positiveProxyWeightVars[channelIndex], 1.0),
          "adding a positive proxy-weight support-link coefficient");
      RequireScipSuccess(
          SCIPaddCoefLinear(scip, supportLinkConstraint, negativeProxyWeightVars[channelIndex], 1.0),
          "adding a negative proxy-weight support-link coefficient");
      RequireScipSuccess(
          SCIPaddCoefLinear(scip, supportLinkConstraint, supportVars[channelIndex], -sparseProxyL1UpperBound),
          "adding a support coefficient");
      RequireScipSuccess(
          SCIPaddCons(scip, supportLinkConstraint), "adding the support link constraint for " + channelLabel);
      constraints.push_back(supportLinkConstraint);
    }

    {
      SCIP_CONS* proxyL1BoundConstraint = nullptr;
      RequireScipSuccess(
          SCIPcreateConsBasicLinear(
              scip, &proxyL1BoundConstraint, "proxyL1Bound", 0, nullptr, nullptr, 0.0, sparseProxyL1UpperBound),
          "creating the proxy L1 bound constraint");
      for (SCIP_VAR* positiveProxyWeightVar : positiveProxyWeightVars) {
        RequireScipSuccess(
            SCIPaddCoefLinear(scip, proxyL1BoundConstraint, positiveProxyWeightVar, 1.0),
            "adding a positive proxy L1 coefficient");
      }
      for (SCIP_VAR* negativeProxyWeightVar : negativeProxyWeightVars) {
        RequireScipSuccess(
            SCIPaddCoefLinear(scip, proxyL1BoundConstraint, negativeProxyWeightVar, 1.0),
            "adding a negative proxy L1 coefficient");
      }
      RequireScipSuccess(SCIPaddCons(scip, proxyL1BoundConstraint), "adding the proxy L1 bound constraint");
      constraints.push_back(proxyL1BoundConstraint);
    }

    for (int entryIndex = 0; entryIndex < numPTMEntries; ++entryIndex) {
      SCIP_CONS* reconstructionConstraint = nullptr;
      const double dominantEntry = dominantVector(entryIndex);
      RequireScipSuccess(
          SCIPcreateConsBasicLinear(
              scip,
              &reconstructionConstraint,
              ("reconstruct_" + std::to_string(entryIndex)).c_str(),
              0,
              nullptr,
              nullptr,
              dominantEntry,
              dominantEntry),
          "creating reconstruction constraint " + std::to_string(entryIndex));

      for (int channelIndex = 0; channelIndex < numOptimizedChannels; ++channelIndex) {
        const double coefficient = optimizedBasisVectors[channelIndex](entryIndex);
        if (coefficient == 0.0) {
          continue;
        }
        RequireScipSuccess(
            SCIPaddCoefLinear(scip, reconstructionConstraint, positiveProxyWeightVars[channelIndex], coefficient),
            "adding positive reconstruction coefficient for " + optimizedChannelLabels[channelIndex]);
        RequireScipSuccess(
            SCIPaddCoefLinear(scip, reconstructionConstraint, negativeProxyWeightVars[channelIndex], -coefficient),
            "adding negative reconstruction coefficient for " + optimizedChannelLabels[channelIndex]);
      }
      const double alphaCoefficient = -solverDeltaVector(entryIndex) / alphaScale;
      if (alphaCoefficient != 0.0) {
        RequireScipSuccess(
            SCIPaddCoefLinear(scip, reconstructionConstraint, alphaVar, alphaCoefficient),
            "adding alpha reconstruction coefficient");
      }

      RequireScipSuccess(
          SCIPaddCons(scip, reconstructionConstraint),
          "adding reconstruction constraint " + std::to_string(entryIndex));
      constraints.push_back(reconstructionConstraint);
    }

    {
      SCIP_CONS* normalizationConstraint = nullptr;
      RequireScipSuccess(
          SCIPcreateConsBasicLinear(scip, &normalizationConstraint, "normalization", 0, nullptr, nullptr, 1.0, 1.0),
          "creating the normalization constraint");
      for (int channelIndex = 0; channelIndex < numOptimizedChannels; ++channelIndex) {
        RequireScipSuccess(
            SCIPaddCoefLinear(scip, normalizationConstraint, positiveProxyWeightVars[channelIndex], 1.0),
            "adding a positive normalization coefficient");
        RequireScipSuccess(
            SCIPaddCoefLinear(scip, normalizationConstraint, negativeProxyWeightVars[channelIndex], -1.0),
            "adding a negative normalization coefficient");
      }
      RequireScipSuccess(SCIPaddCons(scip, normalizationConstraint), "adding the normalization constraint");
      constraints.push_back(normalizationConstraint);
    }

    SCIP_SOL* warmStartSolution = nullptr;
    RequireScipSuccess(SCIPcreateSol(scip, &warmStartSolution, nullptr), "creating the warm-start solution");
    RequireScipSuccess(
        SCIPsetSolVal(scip, warmStartSolution, alphaVar, standardScaledAlpha), "setting a warm-start alpha value");
    for (int channelIndex = 0; channelIndex < numOptimizedChannels; ++channelIndex) {
      const double absProxyWeight =
          standardPositiveProxyWeights[channelIndex] + standardNegativeProxyWeights[channelIndex];
      const double support = ((absProxyWeight > DISTRIBUTION_PRUNE_THRESHOLD) ? 1.0 : 0.0);
      RequireScipSuccess(
          SCIPsetSolVal(
              scip,
              warmStartSolution,
              positiveProxyWeightVars[channelIndex],
              standardPositiveProxyWeights[channelIndex]),
          "setting a warm-start positive proxy-weight value");
      RequireScipSuccess(
          SCIPsetSolVal(
              scip,
              warmStartSolution,
              negativeProxyWeightVars[channelIndex],
              standardNegativeProxyWeights[channelIndex]),
          "setting a warm-start negative proxy-weight value");
      RequireScipSuccess(
          SCIPsetSolVal(scip, warmStartSolution, supportVars[channelIndex], support),
          "setting a warm-start support value");
    }
    SCIP_Bool warmStartStored = FALSE;
    RequireScipSuccess(SCIPaddSolFree(scip, &warmStartSolution, &warmStartStored), "adding the warm-start solution");

    RequireScipSuccess(SCIPsolve(scip), "solving the MILP");
    SCIP_SOL* bestSolution = SCIPgetBestSol(scip);
    if (bestSolution == nullptr) {
      throw std::runtime_error(
          "CalculateSparseChannelDistribution: SCIP did not return a feasible sparse decomposition.");
    }

    std::unordered_map<std::string, double> distribution;
    distribution.reserve(relevantBasisChannelPTMs.size());
    const double scaledAlpha = SCIPgetSolVal(scip, bestSolution, alphaVar);
    const double alpha = scaledAlpha / alphaScale;
    const double gamma = 1.0 / alpha;
    double proxyL1 = 0.0;
    if (!includeDominantChannel) {
      distribution[dominantChannelLabel] = 1.0 - gamma;
    }
    for (int channelIndex = 0; channelIndex < numOptimizedChannels; ++channelIndex) {
      const std::string& channelLabel = optimizedChannelLabels[channelIndex];
      const double supportValue = SCIPgetSolVal(scip, bestSolution, supportVars[channelIndex]);
      const double positiveProxyWeight = SCIPgetSolVal(scip, bestSolution, positiveProxyWeightVars[channelIndex]);
      const double negativeProxyWeight = SCIPgetSolVal(scip, bestSolution, negativeProxyWeightVars[channelIndex]);
      const double absProxyWeight = positiveProxyWeight + negativeProxyWeight;
      proxyL1 += absProxyWeight;
      if (channelLabel != dominantChannelLabel && supportValue < 0.5 &&
          absProxyWeight <= DISTRIBUTION_PRUNE_THRESHOLD) {
        continue;
      }
      const double proxyWeight = positiveProxyWeight - negativeProxyWeight;
      double quasiWeight = gamma * proxyWeight;
      if (channelLabel == dominantChannelLabel) {
        quasiWeight += 1.0 - gamma;
      }
      distribution[channelLabel] = quasiWeight;
    }
    PruneDistributionByThreshold(distribution, DISTRIBUTION_PRUNE_THRESHOLD);

    if (proxyL1 > sparseProxyL1UpperBound + SPARSE_PROXY_L1_ALLOWANCE) {
      throw std::runtime_error(
          "CalculateSparseChannelDistribution: MILP exceeded the proxy L1 bound. "
          "proxy_l1=" +
          ToScientificString(proxyL1) + ", allowed_threshold=" + ToScientificString(sparseProxyL1UpperBound) + ".");
    }

    double weightSum = 0.0;
    for (const auto& [_, weight] : distribution) {
      weightSum += weight;
    }
    if (std::abs(weightSum - 1.0) > validationTolerance) {
      throw std::runtime_error(
          "CalculateSparseChannelDistribution: Decomposition failed. "
          "1 - weight_sum=" +
          ToScientificString(1.0 - weightSum) + ".");
    }

    Eigen::MatrixXd distributionMatrix = Eigen::MatrixXd::Zero(PTMDimension, PTMDimension);
    for (const auto& [channelLabel, weight] : distribution) {
      distributionMatrix += weight * relevantBasisChannelPTMs.at(channelLabel);
    }
    const double frobeniusNorm = (channelPTM - distributionMatrix).array().square().sum();
    if (frobeniusNorm > DECOMPOSITION_SQUARED_FROBENIUS_TOLERANCE) {
      throw std::runtime_error(
          "CalculateSparseChannelDistribution: Decomposition failed. "
          "squared_frobenius_error=" +
          ToScientificString(frobeniusNorm) +
          ", allowed_threshold=" + ToScientificString(DECOMPOSITION_SQUARED_FROBENIUS_TOLERANCE) + ".");
    }

    ReleaseScipState();
    return distribution;
  } catch (...) {
    ReleaseScipState();
    throw;
  }
}

std::unordered_map<std::string, double> SolveApproximateChannelDistribution(
    const Eigen::MatrixXd& channelPTM,
    const double targetInfidelity,
    double approximationFraction,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs,
    const std::unordered_map<std::string, double>& standardDistribution,
    double maximumProxyNegativity,
    bool minimizeSupport) {
  const double TOLERANCE = std::max(
      ROUNDOFF_EPSILON_MULTIPLE * std::numeric_limits<double>::epsilon(),
      std::min(
          APPROXIMATE_DECOMPOSITION_TOLERANCE_CEILING,
          std::max(0.0, targetInfidelity) / DECOMPOSITION_TOLERANCE_INFIDELITY_DIVISOR));
  if (!IsFiniteDistributionDouble(approximationFraction) || approximationFraction < 0.0 ||
      approximationFraction > 1.0) {
    throw std::invalid_argument(
        "CalculateSparseApproximateChannelDistribution: approximationFraction must be finite and in [0, 1].");
  }

  const Eigen::Index PTMDimensionIndex = channelPTM.rows();
  if (channelPTM.cols() != PTMDimensionIndex) {
    throw std::invalid_argument("CalculateSparseApproximateChannelDistribution: Channel PTM must be square.");
  }
  const std::size_t PTMDimension =
      CheckedIntegerCast<std::size_t>(PTMDimensionIndex, "CalculateSparseApproximateChannelDistribution PTM dimension");
  if (!std::has_single_bit(PTMDimension)) {
    throw std::invalid_argument("CalculateSparseApproximateChannelDistribution: Channel PTM size is not a power of 2.");
  }
  const std::size_t numQubits = std::countr_zero(PTMDimension) / 2;

  if (std::fabs(channelPTM(0, 0) - 1.0) > PTM_TRACE_PRESERVATION_TOLERANCE) {
    throw std::invalid_argument(
        "CalculateSparseApproximateChannelDistribution: Channel PTM is not trace-preserving. "
        "PTM(0,0) must be 1 : off by " +
        ToScientificString(std::fabs(channelPTM(0, 0) - 1.0)));
  }
  for (Eigen::Index col = 1; col < channelPTM.cols(); ++col) {
    if (std::fabs(channelPTM(0, col)) > PTM_TRACE_PRESERVATION_TOLERANCE) {
      throw std::invalid_argument(
          "CalculateSparseApproximateChannelDistribution: Channel PTM is not trace-preserving. "
          "First row must be [1, 0, ..., 0].");
    }
  }

  const std::unordered_map<std::string, Eigen::MatrixXd>* relevantBasisChannelPTMsPtr = nullptr;
  if (basisChannelPTMs.empty()) {
    relevantBasisChannelPTMsPtr = &GetStabilizerChannelPTMs(numQubits);
  } else {
    const Eigen::Index basisPTMDimension = basisChannelPTMs.begin()->second.rows();
    if (basisPTMDimension != PTMDimensionIndex) {
      throw std::invalid_argument(
          "CalculateSparseApproximateChannelDistribution: Basis channel PTMs dimension is not "
          "the same as the channel PTM dimension.");
    }
    relevantBasisChannelPTMsPtr = &basisChannelPTMs;
  }
  const std::unordered_map<std::string, Eigen::MatrixXd>& relevantBasisChannelPTMs = *relevantBasisChannelPTMsPtr;

  std::vector<std::string> channelLabels;
  channelLabels.reserve(relevantBasisChannelPTMs.size());
  for (const auto& [channelLabel, _] : relevantBasisChannelPTMs) {
    channelLabels.push_back(channelLabel);
  }
  std::sort(channelLabels.begin(), channelLabels.end());

  const std::size_t numChannels = channelLabels.size();
  const Eigen::Index numPTMEntries = channelPTM.size();
  const int solverNumPTMEntries =
      CheckedIntegerCast<int>(numPTMEntries, "CalculateSparseApproximateChannelDistribution PTM entry count");
  const int solverPTMDimension =
      CheckedIntegerCast<int>(PTMDimension, "CalculateSparseApproximateChannelDistribution PTM dimension");
  const Eigen::VectorXd targetVector = channelPTM.reshaped(numPTMEntries, 1).eval();

  double standardL1Norm = 0.0;
  double maxStandardWeightMagnitude = 0.0;
  for (const auto& [_, weight] : standardDistribution) {
    standardL1Norm += std::abs(weight);
    maxStandardWeightMagnitude = std::max(maxStandardWeightMagnitude, std::abs(weight));
  }
  std::size_t standardNonidentitySupport = 0;
  for (const auto& [label, weight] : standardDistribution) {
    if (label != "I" && std::abs(weight) > DISTRIBUTION_PRUNE_THRESHOLD) {
      ++standardNonidentitySupport;
    }
  }
  const double bigM = std::max(1.0, 2.0 * standardL1Norm + maxStandardWeightMagnitude + 1.0);
  const double proxyL1UpperBound = 1.0 + 2.0 * maximumProxyNegativity;
  const double targetFrobeniusScale = std::max(1.0, channelPTM.norm());
  const int numRelaxedEntries = solverNumPTMEntries - solverPTMDimension;
  const double entryAllowance =
      std::max(TOLERANCE, approximationFraction * targetFrobeniusScale / std::sqrt(std::max(1, numRelaxedEntries)));
  const double allowedSquaredFrobeniusError = std::pow(approximationFraction * targetFrobeniusScale, 2);
  std::vector<Eigen::VectorXd> basisVectors;
  basisVectors.reserve(numChannels);
  for (const std::string& channelLabel : channelLabels) {
    basisVectors.push_back(relevantBasisChannelPTMs.at(channelLabel).reshaped(numPTMEntries, 1).eval());
  }
  std::vector<Eigen::MatrixXcd> basisChoiMatrices;
  basisChoiMatrices.reserve(numChannels);
  for (const std::string& channelLabel : channelLabels) {
    basisChoiMatrices.push_back(ConstructChoiFromPTM(relevantBasisChannelPTMs.at(channelLabel)));
  }

  SCIP* scip = nullptr;
  std::vector<SCIP_VAR*> weightVars;
  std::vector<SCIP_VAR*> absoluteWeightVars;
  std::vector<SCIP_VAR*> supportVars;
  std::vector<SCIP_CONS*> constraints;

  const auto ReleaseScipState = [&]() {
    if (scip == nullptr) {
      return;
    }
    for (SCIP_CONS*& constraint : constraints) {
      if (constraint != nullptr) {
        SCIPreleaseCons(scip, &constraint);
      }
    }
    for (SCIP_VAR*& variable : supportVars) {
      if (variable != nullptr) {
        SCIPreleaseVar(scip, &variable);
      }
    }
    for (SCIP_VAR*& variable : absoluteWeightVars) {
      if (variable != nullptr) {
        SCIPreleaseVar(scip, &variable);
      }
    }
    for (SCIP_VAR*& variable : weightVars) {
      if (variable != nullptr) {
        SCIPreleaseVar(scip, &variable);
      }
    }
    SCIPfree(&scip);
  };

  const auto RequireScipSuccess = [&](SCIP_RETCODE returnCode, const std::string& action) {
    if (returnCode != SCIP_OKAY) {
      throw std::runtime_error(
          "CalculateSparseApproximateChannelDistribution: SCIP failed while " + action + " (code " +
          std::to_string(static_cast<int>(returnCode)) + ").");
    }
  };

  try {
    RequireScipSuccess(SCIPcreate(&scip), "creating the solver");
    RequireScipSuccess(SCIPincludeDefaultPlugins(scip), "including default plugins");
    RequireScipSuccess(
        SCIPcreateProbBasic(scip, "sparse_approximate_channel_distribution"), "creating the MILP problem");
    RequireScipSuccess(SCIPsetObjsense(scip, SCIP_OBJSENSE_MINIMIZE), "setting the objective sense");
    RequireScipSuccess(SCIPsetIntParam(scip, "display/verblevel", 0), "silencing solver output");
    RequireScipSuccess(
        SCIPsetRealParam(scip, "numerics/feastol", TOLERANCE / SOLVER_FEASIBILITY_TOLERANCE_DIVISOR),
        "setting the feasibility tolerance");
    RequireScipSuccess(
        SCIPsetLongintParam(scip, "limits/totalnodes", SUPPORT_SEARCH_NODE_LIMIT), "setting the node limit");

    weightVars.reserve(numChannels);
    absoluteWeightVars.reserve(numChannels);
    supportVars.reserve(numChannels);
    for (std::size_t channelIndex = 0; channelIndex < numChannels; ++channelIndex) {
      SCIP_VAR* weightVar = nullptr;
      SCIP_VAR* absoluteWeightVar = nullptr;
      SCIP_VAR* supportVar = nullptr;
      const std::string weightName = "w_" + channelLabels[channelIndex];
      const std::string absoluteWeightName = "a_" + channelLabels[channelIndex];
      const std::string supportName = "z_" + channelLabels[channelIndex];

      RequireScipSuccess(
          SCIPcreateVarBasic(
              scip,
              &weightVar,
              weightName.c_str(),
              (channelLabels[channelIndex] == "I") ? 0.0 : -bigM,
              (channelLabels[channelIndex] == "I") ? 1.0 : bigM,
              0.0,
              SCIP_VARTYPE_CONTINUOUS),
          "creating weight variable " + weightName);
      RequireScipSuccess(
          SCIPcreateVarBasic(
              scip, &absoluteWeightVar, absoluteWeightName.c_str(), 0.0, bigM, 0.0, SCIP_VARTYPE_CONTINUOUS),
          "creating absolute-weight variable " + absoluteWeightName);
      if (minimizeSupport) {
        RequireScipSuccess(
            SCIPcreateVarBasic(
                scip,
                &supportVar,
                supportName.c_str(),
                0.0,
                1.0,
                (!minimizeSupport || channelLabels[channelIndex] == "I") ? 0.0 : 1.0,
                (minimizeSupport && numQubits == 1) ? SCIP_VARTYPE_BINARY : SCIP_VARTYPE_CONTINUOUS),
            "creating support variable " + supportName);
      }
      RequireScipSuccess(SCIPaddVar(scip, weightVar), "adding variable " + weightName);
      RequireScipSuccess(SCIPaddVar(scip, absoluteWeightVar), "adding variable " + absoluteWeightName);
      if (minimizeSupport) {
        RequireScipSuccess(SCIPaddVar(scip, supportVar), "adding variable " + supportName);
        supportVars.push_back(supportVar);
      }
      weightVars.push_back(weightVar);
      absoluteWeightVars.push_back(absoluteWeightVar);
    }

    if (minimizeSupport) {
      SCIP_CONS* supportBoundConstraint = nullptr;
      RequireScipSuccess(
          SCIPcreateConsBasicLinear(
              scip,
              &supportBoundConstraint,
              "support_bound",
              0,
              nullptr,
              nullptr,
              0.0,
              static_cast<SCIP_Real>(minimizeSupport ? standardNonidentitySupport : numChannels)),
          "creating the support bound constraint");
      for (std::size_t channelIndex = 0; channelIndex < numChannels; ++channelIndex) {
        if (channelLabels[channelIndex] == "I") {
          continue;
        }
        RequireScipSuccess(
            SCIPaddCoefLinear(scip, supportBoundConstraint, supportVars[channelIndex], 1.0),
            "adding a support coefficient");
      }
      RequireScipSuccess(SCIPaddCons(scip, supportBoundConstraint), "adding the support bound constraint");
      constraints.push_back(supportBoundConstraint);
    }

    for (std::size_t channelIndex = 0; channelIndex < numChannels; ++channelIndex) {
      SCIP_CONS* upperLinkConstraint = nullptr;
      SCIP_CONS* lowerLinkConstraint = nullptr;
      SCIP_CONS* absoluteUpperConstraint = nullptr;
      SCIP_CONS* absoluteLowerConstraint = nullptr;
      const std::string channelLabel = channelLabels[channelIndex];

      if (minimizeSupport) {
        RequireScipSuccess(
            SCIPcreateConsBasicLinear(
                scip,
                &upperLinkConstraint,
                ("link_pos_" + channelLabel).c_str(),
                0,
                nullptr,
                nullptr,
                -SCIPinfinity(scip),
                0.0),
            "creating the positive linking constraint for " + channelLabel);
        RequireScipSuccess(
            SCIPaddCoefLinear(scip, upperLinkConstraint, weightVars[channelIndex], 1.0),
            "adding a positive linking weight coefficient");
        RequireScipSuccess(
            SCIPaddCoefLinear(scip, upperLinkConstraint, supportVars[channelIndex], -bigM),
            "adding a positive linking support coefficient");
        RequireScipSuccess(
            SCIPaddCons(scip, upperLinkConstraint), "adding the positive linking constraint for " + channelLabel);
        constraints.push_back(upperLinkConstraint);

        RequireScipSuccess(
            SCIPcreateConsBasicLinear(
                scip,
                &lowerLinkConstraint,
                ("link_neg_" + channelLabel).c_str(),
                0,
                nullptr,
                nullptr,
                -SCIPinfinity(scip),
                0.0),
            "creating the negative linking constraint for " + channelLabel);
        RequireScipSuccess(
            SCIPaddCoefLinear(scip, lowerLinkConstraint, weightVars[channelIndex], -1.0),
            "adding a negative linking weight coefficient");
        RequireScipSuccess(
            SCIPaddCoefLinear(scip, lowerLinkConstraint, supportVars[channelIndex], -bigM),
            "adding a negative linking support coefficient");
        RequireScipSuccess(
            SCIPaddCons(scip, lowerLinkConstraint), "adding the negative linking constraint for " + channelLabel);
        constraints.push_back(lowerLinkConstraint);
      }
      RequireScipSuccess(
          SCIPcreateConsBasicLinear(
              scip,
              &absoluteUpperConstraint,
              ("abs_pos_" + channelLabel).c_str(),
              0,
              nullptr,
              nullptr,
              0.0,
              SCIPinfinity(scip)),
          "creating the positive absolute-value constraint for " + channelLabel);
      RequireScipSuccess(
          SCIPaddCoefLinear(scip, absoluteUpperConstraint, absoluteWeightVars[channelIndex], 1.0),
          "adding a positive absolute-value coefficient");
      RequireScipSuccess(
          SCIPaddCoefLinear(scip, absoluteUpperConstraint, weightVars[channelIndex], -1.0),
          "adding a positive absolute-value weight coefficient");
      RequireScipSuccess(
          SCIPaddCons(scip, absoluteUpperConstraint),
          "adding the positive absolute-value constraint for " + channelLabel);
      constraints.push_back(absoluteUpperConstraint);

      RequireScipSuccess(
          SCIPcreateConsBasicLinear(
              scip,
              &absoluteLowerConstraint,
              ("abs_neg_" + channelLabel).c_str(),
              0,
              nullptr,
              nullptr,
              0.0,
              SCIPinfinity(scip)),
          "creating the negative absolute-value constraint for " + channelLabel);
      RequireScipSuccess(
          SCIPaddCoefLinear(scip, absoluteLowerConstraint, absoluteWeightVars[channelIndex], 1.0),
          "adding a negative absolute-value coefficient");
      RequireScipSuccess(
          SCIPaddCoefLinear(scip, absoluteLowerConstraint, weightVars[channelIndex], 1.0),
          "adding a negative absolute-value weight coefficient");
      RequireScipSuccess(
          SCIPaddCons(scip, absoluteLowerConstraint),
          "adding the negative absolute-value constraint for " + channelLabel);
      constraints.push_back(absoluteLowerConstraint);
    }

    {
      SCIP_CONS* l1BoundConstraint = nullptr;
      RequireScipSuccess(
          SCIPcreateConsBasicLinear(
              scip, &l1BoundConstraint, "proxy_l1_bound", 0, nullptr, nullptr, 0.0, proxyL1UpperBound),
          "creating the proxy-L1 bound constraint");
      for (std::size_t channelIndex = 0; channelIndex < numChannels; ++channelIndex) {
        if (channelLabels[channelIndex] == "I") {
          RequireScipSuccess(
              SCIPaddCoefLinear(scip, l1BoundConstraint, weightVars[channelIndex], proxyL1UpperBound),
              "adding the identity proxy-L1 coefficient");
          continue;
        }
        RequireScipSuccess(
            SCIPaddCoefLinear(scip, l1BoundConstraint, absoluteWeightVars[channelIndex], 1.0),
            "adding a nonidentity proxy-L1 coefficient");
      }
      RequireScipSuccess(SCIPaddCons(scip, l1BoundConstraint), "adding the L1 bound constraint");
      constraints.push_back(l1BoundConstraint);
    }

    for (int entryIndex = 0; entryIndex < solverNumPTMEntries; ++entryIndex) {
      SCIP_CONS* reconstructionConstraint = nullptr;
      const bool isTracePreservationEntry = (entryIndex % solverPTMDimension == 0);
      const double targetEntry =
          (isTracePreservationEntry ? ((entryIndex == 0) ? 1.0 : 0.0) : targetVector(entryIndex));
      const bool isExactEntry = (isTracePreservationEntry || std::abs(targetEntry) <= TOLERANCE);
      const double lowerReconstructionBound = (isExactEntry ? targetEntry : targetEntry - entryAllowance);
      const double upperReconstructionBound = (isExactEntry ? targetEntry : targetEntry + entryAllowance);
      RequireScipSuccess(
          SCIPcreateConsBasicLinear(
              scip,
              &reconstructionConstraint,
              ("approx_reconstruct_" + std::to_string(entryIndex)).c_str(),
              0,
              nullptr,
              nullptr,
              lowerReconstructionBound,
              upperReconstructionBound),
          "creating approximate reconstruction constraint " + std::to_string(entryIndex));

      for (std::size_t channelIndex = 0; channelIndex < numChannels; ++channelIndex) {
        const double coefficient =
            (isTracePreservationEntry ? ((entryIndex == 0) ? 1.0 : 0.0) : basisVectors[channelIndex](entryIndex));
        if (coefficient == 0.0) {
          continue;
        }
        RequireScipSuccess(
            SCIPaddCoefLinear(scip, reconstructionConstraint, weightVars[channelIndex], coefficient),
            "adding approximate reconstruction coefficient for " + channelLabels[channelIndex]);
      }

      RequireScipSuccess(
          SCIPaddCons(scip, reconstructionConstraint),
          "adding approximate reconstruction constraint " + std::to_string(entryIndex));
      constraints.push_back(reconstructionConstraint);
    }

    {
      SCIP_CONS* normalizationConstraint = nullptr;
      RequireScipSuccess(
          SCIPcreateConsBasicLinear(scip, &normalizationConstraint, "normalization", 0, nullptr, nullptr, 1.0, 1.0),
          "creating the normalization constraint");
      for (std::size_t channelIndex = 0; channelIndex < numChannels; ++channelIndex) {
        RequireScipSuccess(
            SCIPaddCoefLinear(scip, normalizationConstraint, weightVars[channelIndex], 1.0),
            "adding a normalization coefficient");
      }
      RequireScipSuccess(SCIPaddCons(scip, normalizationConstraint), "adding the normalization constraint");
      constraints.push_back(normalizationConstraint);
    }

    SCIP_SOL* warmStartSolution = nullptr;
    RequireScipSuccess(SCIPcreateSol(scip, &warmStartSolution, nullptr), "creating the warm-start solution");
    for (std::size_t channelIndex = 0; channelIndex < numChannels; ++channelIndex) {
      const std::string& channelLabel = channelLabels[channelIndex];
      const auto standardWeightIterator = standardDistribution.find(channelLabel);
      const double weight =
          ((standardWeightIterator == standardDistribution.end()) ? 0.0 : standardWeightIterator->second);
      const double support = ((std::abs(weight) > DISTRIBUTION_PRUNE_THRESHOLD) ? 1.0 : 0.0);
      RequireScipSuccess(
          SCIPsetSolVal(scip, warmStartSolution, weightVars[channelIndex], weight),
          "setting a warm-start weight value");
      RequireScipSuccess(
          SCIPsetSolVal(scip, warmStartSolution, absoluteWeightVars[channelIndex], std::abs(weight)),
          "setting a warm-start absolute-weight value");
      if (minimizeSupport) {
        RequireScipSuccess(
            SCIPsetSolVal(scip, warmStartSolution, supportVars[channelIndex], support),
            "setting a warm-start support value");
      }
    }
    SCIP_Bool warmStartStored = FALSE;
    RequireScipSuccess(SCIPaddSolFree(scip, &warmStartSolution, &warmStartStored), "adding the warm-start solution");

    std::unique_ptr<ClpSimplex> continuousModel;
    std::vector<double> continuousOrigin;
    int reciprocalColumn = -1;
    const double continuousScale = std::max(
        CONTINUOUS_SCALE_FLOOR, 1.0 - (standardDistribution.contains("I") ? standardDistribution.at("I") : 0.0));
    if (!minimizeSupport) {
      const int variableCount = SCIPgetNOrigVars(scip);
      reciprocalColumn = variableCount;
      CoinPackedMatrix matrix(false, 0, 0);
      matrix.setDimensions(0, variableCount + 1);
      std::vector<double> lower(variableCount + 1, -COIN_DBL_MAX), upper(variableCount + 1, COIN_DBL_MAX),
          objective(variableCount + 1, 0.0);
      std::vector<double> rowLower;
      std::vector<double> rowUpper;
      continuousOrigin.assign(variableCount, 0.0);
      lower[reciprocalColumn] = continuousScale;
      for (const auto variable : absoluteWeightVars) {
        objective[SCIPvarGetProbindex(variable)] = 1.0;
      }
      for (std::size_t i = 0; i < numChannels; ++i) {
        if (channelLabels[i] == "I") {
          const auto identityColumn = SCIPvarGetProbindex(weightVars[i]);
          continuousOrigin[identityColumn] = 1.0;
          continuousOrigin[SCIPvarGetProbindex(absoluteWeightVars[i])] = 1.0;
          lower[identityColumn] = upper[identityColumn] = -1.0;
        }
      }
      const auto AddHomogeneousRow = [&](const CoinPackedVector& coefficients, double bound, bool isLower) {
        CoinPackedVector row = coefficients;
        if (bound != 0.0) {
          row.insert(reciprocalColumn, -bound);
        }
        matrix.appendRow(row);
        rowLower.push_back(isLower ? 0.0 : -COIN_DBL_MAX);
        rowUpper.push_back(isLower ? COIN_DBL_MAX : 0.0);
      };
      for (int i = 0; i < variableCount; ++i) {
        const auto variable = SCIPgetOrigVars(scip)[i];
        CoinPackedVector row;
        row.insert(i, 1.0);
        if (!SCIPisInfinity(scip, -SCIPvarGetLbOriginal(variable))) {
          AddHomogeneousRow(row, (SCIPvarGetLbOriginal(variable) - continuousOrigin[i]) / continuousScale, true);
        }
        if (!SCIPisInfinity(scip, SCIPvarGetUbOriginal(variable))) {
          AddHomogeneousRow(row, (SCIPvarGetUbOriginal(variable) - continuousOrigin[i]) / continuousScale, false);
        }
      }
      for (const auto constraint : constraints) {
        CoinPackedVector row;
        const int count = SCIPgetNVarsLinear(scip, constraint);
        auto variables = SCIPgetVarsLinear(scip, constraint);
        auto values = SCIPgetValsLinear(scip, constraint);
        double originActivity = 0.0;
        for (int i = 0; i < count; ++i) {
          const int column = SCIPvarGetProbindex(variables[i]);
          row.insert(column, values[i]);
          originActivity += values[i] * continuousOrigin[column];
        }
        const double lhs = SCIPgetLhsLinear(scip, constraint);
        const double rhs = SCIPgetRhsLinear(scip, constraint);
        if (lhs == rhs) {
          const double bound = (lhs - originActivity) / continuousScale;
          if (bound != 0.0) {
            row.insert(reciprocalColumn, -bound);
          }
          matrix.appendRow(row);
          rowLower.push_back(0.0);
          rowUpper.push_back(0.0);
        } else {
          if (!SCIPisInfinity(scip, -lhs)) {
            AddHomogeneousRow(row, (lhs - originActivity) / continuousScale, true);
          }
          if (!SCIPisInfinity(scip, rhs)) {
            AddHomogeneousRow(row, (rhs - originActivity) / continuousScale, false);
          }
        }
      }
      continuousModel = std::make_unique<ClpSimplex>();
      continuousModel->setLogLevel(0);
      continuousModel->setMaximumIterations(NEGATIVITY_SEARCH_ITERATION_LIMIT);
      continuousModel->setPrimalTolerance(
          std::max(CONTINUOUS_PRIMAL_TOLERANCE_FLOOR, TOLERANCE / SOLVER_FEASIBILITY_TOLERANCE_DIVISOR));
      continuousModel->loadProblem(
          matrix, lower.data(), upper.data(), objective.data(), rowLower.data(), rowUpper.data());
    }
    std::unordered_map<std::string, double> distribution;
    std::size_t activeSupportCount = 0;
    bool choiCertified = false;
    for (std::size_t cutWave = 0; cutWave <= MAXIMUM_CHOI_CUT_WAVES; ++cutWave) {
      SCIP_SOL* bestSolution = nullptr;
      if (continuousModel) {
        continuousModel->dual();
        if (!continuousModel->isProvenOptimal()) {
          break;
        }
      } else {
        RequireScipSuccess(SCIPsolve(scip), "solving the approximate MILP");
        bestSolution = SCIPgetBestSol(scip);
        if (bestSolution == nullptr) {
          break;
        }
      }

      distribution.clear();
      distribution.reserve(relevantBasisChannelPTMs.size());
      activeSupportCount = 0;
      for (std::size_t channelIndex = 0; channelIndex < numChannels; ++channelIndex) {
        const double weight =
            (continuousModel ? continuousOrigin[SCIPvarGetProbindex(weightVars[channelIndex])] +
                     continuousScale *
                         continuousModel->primalColumnSolution()[SCIPvarGetProbindex(weightVars[channelIndex])] /
                         continuousModel->primalColumnSolution()[reciprocalColumn]
                             : SCIPgetSolVal(scip, bestSolution, weightVars[channelIndex]));
        if (std::abs(weight) <= DISTRIBUTION_PRUNE_THRESHOLD) {
          continue;
        }
        distribution[channelLabels[channelIndex]] = weight;
        if (channelLabels[channelIndex] != "I") {
          ++activeSupportCount;
        }
      }

      const Eigen::MatrixXd candidatePTM =
          ReconstructDistributionPTM(distribution, relevantBasisChannelPTMs, PTMDimensionIndex);
      const Eigen::MatrixXcd candidateChoi = ConstructChoiFromPTM(candidatePTM);
      const Eigen::MatrixXcd hermitianCandidateChoi = 0.5 * (candidateChoi + candidateChoi.adjoint());
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> choiEigenSolver(hermitianCandidateChoi);
      if (choiEigenSolver.info() != Eigen::Success) {
        break;
      }
      const double choiCutTolerance = std::max(
          CHOI_POSITIVITY_ABSOLUTE_TOLERANCE, CHOI_POSITIVITY_RELATIVE_TOLERANCE * std::max(1.0, candidateChoi.norm()));
      Eigen::Index minimumEigenvalueIndex = 0;
      const double minimumEigenvalue = choiEigenSolver.eigenvalues().minCoeff(&minimumEigenvalueIndex);
      if (minimumEigenvalue >= -choiCutTolerance) {
        choiCertified = true;
        break;
      }
      if (cutWave == MAXIMUM_CHOI_CUT_WAVES) {
        break;
      }

      if (continuousModel) {
        for (Eigen::Index index = 0; index < choiEigenSolver.eigenvalues().size(); ++index) {
          if (choiEigenSolver.eigenvalues()(index) >= -choiCutTolerance) {
            continue;
          }
          const Eigen::VectorXcd witness = choiEigenSolver.eigenvectors().col(index);
          CoinPackedVector row;
          for (std::size_t channelIndex = 0; channelIndex < numChannels; ++channelIndex) {
            const double coefficient = (witness.adjoint() * basisChoiMatrices[channelIndex] * witness)(0, 0).real();
            if (std::abs(coefficient) > std::numeric_limits<double>::epsilon()) {
              row.insert(SCIPvarGetProbindex(weightVars[channelIndex]), coefficient);
            }
          }
          double originActivity = 0.0;
          for (int entry = 0; entry < row.getNumElements(); ++entry) {
            originActivity += row.getElements()[entry] * continuousOrigin[row.getIndices()[entry]];
          }
          row.insert(reciprocalColumn, originActivity / continuousScale);
          continuousModel->addRow(row.getNumElements(), row.getIndices(), row.getElements(), 0.0, COIN_DBL_MAX);
        }
      } else {
        const Eigen::VectorXcd witness = choiEigenSolver.eigenvectors().col(minimumEigenvalueIndex);
        RequireScipSuccess(SCIPfreeTransform(scip), "returning the approximate MILP to the problem stage");
        SCIP_CONS* choiCutConstraint = nullptr;
        RequireScipSuccess(
            SCIPcreateConsBasicLinear(
                scip,
                &choiCutConstraint,
                ("choi_cut_" + std::to_string(cutWave)).c_str(),
                0,
                nullptr,
                nullptr,
                -choiCutTolerance,
                SCIPinfinity(scip)),
            "creating a Choi negative-eigenvector cut");
        for (std::size_t channelIndex = 0; channelIndex < numChannels; ++channelIndex) {
          const double witnessCoefficient =
              (witness.adjoint() * basisChoiMatrices[channelIndex] * witness)(0, 0).real();
          if (std::abs(witnessCoefficient) <= std::numeric_limits<double>::epsilon()) {
            continue;
          }
          RequireScipSuccess(
              SCIPaddCoefLinear(scip, choiCutConstraint, weightVars[channelIndex], witnessCoefficient),
              "adding a Choi-cut coefficient");
        }
        RequireScipSuccess(SCIPaddCons(scip, choiCutConstraint), "adding a Choi negative-eigenvector cut");
        constraints.push_back(choiCutConstraint);
      }
    }
    if (!choiCertified) {
      ReleaseScipState();
      return standardDistribution;
    }
    PruneDistributionByThreshold(distribution, DISTRIBUTION_PRUNE_THRESHOLD);

    if (minimizeSupport &&
        (activeSupportCount > standardNonidentitySupport || distribution.size() > standardDistribution.size())) {
      throw std::runtime_error(
          "CalculateSparseApproximateChannelDistribution: MILP returned more nonzero terms than "
          "the standard decomposition.");
    }

    double weightSum = 0.0;
    for (const auto& [_, weight] : distribution) {
      weightSum += weight;
    }
    if (std::abs(weightSum - 1.0) > TOLERANCE) {
      ReleaseScipState();
      return standardDistribution;
    }

    Eigen::MatrixXd distributionMatrix = Eigen::MatrixXd::Zero(PTMDimension, PTMDimension);
    for (const auto& [channelLabel, weight] : distribution) {
      distributionMatrix += weight * relevantBasisChannelPTMs.at(channelLabel);
    }
    const double squaredFrobeniusError = (channelPTM - distributionMatrix).squaredNorm();
    if (squaredFrobeniusError > allowedSquaredFrobeniusError + std::pow(TOLERANCE, 2)) {
      ReleaseScipState();
      return standardDistribution;
    }

    if (!CertifyApproximateDistribution(
            distribution,
            maximumProxyNegativity,
            relevantBasisChannelPTMs,
            channelPTM,
            targetInfidelity,
            approximationFraction)) {
      auto calibratedDistribution = CalibrateApproximateDistributionInfidelity(
          distribution,
          maximumProxyNegativity,
          relevantBasisChannelPTMs,
          channelPTM,
          targetInfidelity,
          approximationFraction);
      if (!calibratedDistribution &&
          CertifyApproximateDistribution(
              standardDistribution,
              maximumProxyNegativity,
              relevantBasisChannelPTMs,
              channelPTM,
              targetInfidelity,
              approximationFraction)) {
        for (double fraction = 0.5; fraction >= MINIMUM_INCUMBENT_BLEND_FRACTION; fraction *= 0.5) {
          auto blended = standardDistribution;
          for (auto& [label, weight] : blended) {
            weight *= 1.0 - fraction;
          }
          for (const auto& [label, weight] : distribution) {
            blended[label] += fraction * weight;
          }
          if (CertifyApproximateDistribution(
                  blended,
                  maximumProxyNegativity,
                  relevantBasisChannelPTMs,
                  channelPTM,
                  targetInfidelity,
                  approximationFraction)) {
            calibratedDistribution = std::move(blended);
            break;
          }
        }
      }
      if (!calibratedDistribution) {
        ReleaseScipState();
        return standardDistribution;
      }
      distribution = *calibratedDistribution;
    }

    ReleaseScipState();
    return distribution;
  } catch (...) {
    ReleaseScipState();
    return standardDistribution;
  }
}

std::unordered_map<std::string, double> CalculateApproximateChannelDistribution(
    const Eigen::MatrixXd& channelPTM,
    double targetInfidelity,
    double approximationFraction,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs) {
  if (!IsFiniteDistributionDouble(approximationFraction) || approximationFraction < 0.0 ||
      approximationFraction > 1.0) {
    throw std::invalid_argument("CalculateApproximateChannelDistribution: approximation fraction must be in [0, 1].");
  }
  auto best = CalculateChannelDistribution(channelPTM, targetInfidelity, basisChannelPTMs);
  if (approximationFraction == 0.0 || targetInfidelity == 0.0) {
    return best;
  }
  const std::size_t numQubits = std::countr_zero(static_cast<std::size_t>(channelPTM.rows())) / 2;
  const auto& basis = (basisChannelPTMs.empty() ? GetStabilizerChannelPTMs(numQubits) : basisChannelPTMs);
  if (const auto stochastic = FindCertifiedStochasticApproximation(
          channelPTM, targetInfidelity, approximationFraction, numQubits, best, basis)) {
    return *stochastic;
  }
  const double bound = CalculateDistributionProxyNegativity(best);
  auto candidate = SolveApproximateChannelDistribution(
      channelPTM, targetInfidelity, approximationFraction, basis, best, bound, false);
  if (CertifyApproximateDistribution(candidate, bound, basis, channelPTM, targetInfidelity, approximationFraction)) {
    best = std::move(candidate);
  }
  return best;
}

std::unordered_map<std::string, double> CalculateRestrictedApproximateChannelDistribution(
    const Eigen::MatrixXd& channelPTM,
    double targetInfidelity,
    double approximationFraction,
    const std::unordered_map<std::string, double>& incumbent,
    double maximumProxyNegativity,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs) {
  if (!(approximationFraction > 0.0 && approximationFraction <= 1.0) ||
      !IsFiniteDistributionDouble(maximumProxyNegativity) || maximumProxyNegativity < 0.0 ||
      !basisChannelPTMs.contains("I")) {
    throw std::invalid_argument("CalculateRestrictedApproximateChannelDistribution: invalid allowance or basis.");
  }
  const std::size_t numQubits = std::countr_zero(static_cast<std::size_t>(channelPTM.rows())) / 2;
  if (const auto stochastic = FindCertifiedStochasticApproximation(
          channelPTM, targetInfidelity, approximationFraction, numQubits, incumbent, basisChannelPTMs)) {
    return *stochastic;
  }
  auto candidate = SolveApproximateChannelDistribution(
      channelPTM, targetInfidelity, approximationFraction, basisChannelPTMs, incumbent, maximumProxyNegativity, false);
  if (!CertifyApproximateDistribution(
          candidate, maximumProxyNegativity, basisChannelPTMs, channelPTM, targetInfidelity, approximationFraction)) {
    throw std::runtime_error(
        "CalculateRestrictedApproximateChannelDistribution: no certified solution on the allowed basis.");
  }
  return candidate;
}

std::unordered_map<std::string, double> CalculateSparseApproximateChannelDistribution(
    const Eigen::MatrixXd& channelPTM,
    double targetInfidelity,
    double approximationFraction,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs) {
  auto best =
      CalculateApproximateChannelDistribution(channelPTM, targetInfidelity, approximationFraction, basisChannelPTMs);
  if (approximationFraction == 0.0 || targetInfidelity == 0.0 || best.size() <= 2) {
    return best;
  }
  const auto exact = CalculateChannelDistribution(channelPTM, targetInfidelity, basisChannelPTMs);
  const double bound = std::min(
      CalculateDistributionProxyNegativity(exact),
      SPARSE_SUPPORT_NEGATIVITY_FACTOR * CalculateDistributionProxyNegativity(best));
  auto sparse = SolveApproximateChannelDistribution(
      channelPTM, targetInfidelity, approximationFraction, basisChannelPTMs, best, bound, true);
  const std::size_t numQubits = std::countr_zero(static_cast<std::size_t>(channelPTM.rows())) / 2;
  const auto& basis = (basisChannelPTMs.empty() ? GetStabilizerChannelPTMs(numQubits) : basisChannelPTMs);
  return CertifyApproximateDistribution(sparse, bound, basis, channelPTM, targetInfidelity, approximationFraction)
      ? sparse
      : best;
}

std::optional<std::unordered_map<std::string, double>> FitSamplingEnvelope(
    const Eigen::MatrixXd& channelPTM,
    const std::unordered_map<std::string, double>& minimumDistribution,
    const std::vector<std::unordered_map<std::string, double>>& distributions,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basis,
    double maximumNegativity,
    bool fitReference) {
  const double gamma = 1.0 - minimumDistribution.at("I");
  if (!(gamma > 0.0) || distributions.empty()) {
    return std::nullopt;
  }
  std::vector<std::string> labels;
  for (const auto& [label, ptm] : basis) {
    if (label != "I") {
      labels.push_back(label);
    }
  }
  std::sort(labels.begin(), labels.end());
  const int n = CheckedIntegerCast<int>(labels.size(), "sampling-envelope labels");
  if (n == 0) {
    return std::nullopt;
  }
  const int reciprocalIndex = n;
  const int envelopeIndex = n + 1;
  Eigen::VectorXd samplingEnvelope = Eigen::VectorXd::Zero(n);
  for (const auto& distribution : distributions) {
    std::vector<std::pair<std::string, double>> nonidentityMagnitudes;
    nonidentityMagnitudes.reserve(distribution.size());
    for (const auto& [label, weight] : distribution) {
      if (label != "I") {
        nonidentityMagnitudes.emplace_back(label, std::abs(weight));
      }
    }
    std::sort(nonidentityMagnitudes.begin(), nonidentityMagnitudes.end());
    double magnitudeSum = 0.0;
    for (const auto& entry : nonidentityMagnitudes) {
      magnitudeSum += entry.second;
    }
    if (!(magnitudeSum > 0.0)) {
      return std::nullopt;
    }
    for (int i = 0; i < n; ++i) {
      const auto entry = distribution.find(labels[i]);
      const double probability = ((entry == distribution.end()) ? 0.0 : std::abs(entry->second) / magnitudeSum);
      samplingEnvelope(i) = std::max(samplingEnvelope(i), probability);
    }
  }
  const Eigen::MatrixXd residual = channelPTM - basis.at("I");
  const Eigen::MatrixXd conditionalPTM = residual / gamma;
  const double distance = residual.norm() / std::sqrt(static_cast<double>(channelPTM.rows()));
  const double minimumGamma = distance / PTM_DISTANCE_BAND_FACTOR;
  const double maximumGamma = std::min(1.0, PTM_DISTANCE_BAND_FACTOR * distance);
  if (!(minimumGamma > 0.0 && maximumGamma >= minimumGamma)) {
    return std::nullopt;
  }
  std::vector<Eigen::VectorXd> signChoices;
  std::vector<std::unordered_map<std::string, double>> signSources = distributions;
  if (fitReference) {
    signSources.insert(signSources.begin(), minimumDistribution);
  } else {
    signSources.push_back(minimumDistribution);
  }
  for (const auto& source : signSources) {
    Eigen::VectorXd signs(n);
    for (int i = 0; i < n; ++i) {
      double coefficient = (source.contains(labels[i]) ? source.at(labels[i]) : 0.0);
      if (coefficient == 0.0) {
        for (const auto& fallback : signSources) {
          if (fallback.contains(labels[i]) && fallback.at(labels[i]) != 0.0) {
            coefficient = fallback.at(labels[i]);
            break;
          }
        }
      }
      signs(i) = ((coefficient < 0.0) ? -1.0 : 1.0);
    }
    if (signChoices.size() == MAXIMUM_SIGN_CHOICES) {
      break;
    }
    if (std::none_of(signChoices.begin(), signChoices.end(), [&](const auto& existing) { return existing == signs; })) {
      signChoices.push_back(std::move(signs));
    }
  }
  std::optional<std::unordered_map<std::string, double>> best;
  double bestEnvelope = std::numeric_limits<double>::infinity();
  double bestDistance = std::numeric_limits<double>::infinity();
  for (const auto& signs : signChoices) {
    Eigen::MatrixXd equations(channelPTM.size(), n + 1);
    for (int i = 0; i < n; ++i) {
      equations.col(i) = signs(i) * (basis.at(labels[i]) - basis.at("I")).reshaped();
    }
    equations.col(reciprocalIndex).head(channelPTM.size()) = -conditionalPTM.reshaped();
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(equations.leftCols(n).transpose());
    qr.setThreshold(ENVELOPE_RANK_THRESHOLD);
    const auto pivots = qr.colsPermutation().indices();
    CoinPackedMatrix matrix(false, 0, 0);
    matrix.setDimensions(0, n + 2);
    std::vector<double> rowLower;
    std::vector<double> rowUpper;
    const auto Append = [&](const CoinPackedVector& row, double lower, double upper) {
      matrix.appendRow(row);
      rowLower.push_back(lower);
      rowUpper.push_back(upper);
    };
    for (Eigen::Index k = 0; k < qr.rank(); ++k) {
      const Eigen::Index rowIndex = pivots(k);
      const double scale = std::max(1.0, equations.row(rowIndex).cwiseAbs().maxCoeff());
      CoinPackedVector row;
      for (int i = 0; i <= n; ++i) {
        if (equations(rowIndex, i) != 0.0) {
          row.insert(i, equations(rowIndex, i) / scale);
        }
      }
      Append(row, 0.0, 0.0);
    }
    CoinPackedVector normalization;
    for (int i = 0; i < n; ++i) {
      normalization.insert(i, 1.0);
    }
    Append(normalization, 1.0, 1.0);
    const double minimumSignedSum =
        ((maximumNegativity <= NONNEGATIVE_SIGNED_SUM_NEGATIVITY) ? 1.0 : 1.0 / (1.0 + 2.0 * maximumNegativity));
    CoinPackedVector signedSum;
    for (int i = 0; i < n; ++i) {
      signedSum.insert(i, signs(i));
    }
    Append(signedSum, minimumSignedSum, 1.0);
    CoinPackedVector lowerGamma = signedSum;
    CoinPackedVector upperGamma = signedSum;
    lowerGamma.insert(reciprocalIndex, -minimumGamma / gamma);
    upperGamma.insert(reciprocalIndex, -maximumGamma / gamma);
    Append(lowerGamma, 0.0, COIN_DBL_MAX);
    Append(upperGamma, -COIN_DBL_MAX, 0.0);
    for (int i = 0; i < n; ++i) {
      CoinPackedVector row;
      row.insert(i, 1.0);
      if (samplingEnvelope(i) > 0.0) {
        row.insert(envelopeIndex, -samplingEnvelope(i));
      }
      Append(row, fitReference ? 0.0 : -COIN_DBL_MAX, fitReference ? COIN_DBL_MAX : 0.0);
    }
    std::vector<double> lower(n + 2, 0.0);
    std::vector<double> upper(n + 2, 1.0);
    std::vector<double> objective(n + 2, 0.0);
    lower[reciprocalIndex] = gamma * minimumSignedSum / maximumGamma;
    upper[reciprocalIndex] = gamma / minimumGamma;
    upper[envelopeIndex] = (fitReference ? 1.0 : COIN_DBL_MAX);
    objective[envelopeIndex] = (fitReference ? -1.0 : 1.0);
    ClpSimplex model;
    model.setLogLevel(0);
    model.setPrimalTolerance(ENVELOPE_PRIMAL_TOLERANCE);
    model.loadProblem(matrix, lower.data(), upper.data(), objective.data(), rowLower.data(), rowUpper.data());
    model.dual();
    if (!model.isProvenOptimal()) {
      model.primal();
    }
    if (!model.isProvenOptimal() || model.primalColumnSolution() == nullptr) {
      continue;
    }
    Eigen::VectorXd solution = Eigen::Map<const Eigen::VectorXd>(model.primalColumnSolution(), n + 2);
    double supportMargin = 0.0;
    if (!fitReference) {
      const auto AttainedRatio = [&](const double* columns, bool maximum) {
        double ratio = (maximum ? 0.0 : 1.0);
        for (int i = 0; i < n; ++i) {
          if (samplingEnvelope(i) > 0.0) {
            const double value = std::max(0.0, columns[i]) / samplingEnvelope(i);
            ratio = (maximum ? std::max(ratio, value) : std::min(ratio, value));
          }
        }
        return ratio;
      };
      model.setObjectiveCoefficient(envelopeIndex, 0.0);
      const int marginIndex = model.numberColumns();
      model.addColumn(0, nullptr, nullptr, 0.0, 1.0, -1.0);
      for (int i = 0; i < n; ++i) {
        if (samplingEnvelope(i) <= 0.0) {
          continue;
        }
        const int columns[] = {i, marginIndex};
        const double coefficients[] = {1.0, -samplingEnvelope(i)};
        model.addRow(2, columns, coefficients, 0.0, COIN_DBL_MAX);
      }
      model.dual();
      if (!model.isProvenOptimal()) {
        model.primal();
      }
      if (model.isProvenOptimal()) {
        supportMargin =
            std::min(model.primalColumnSolution()[marginIndex], AttainedRatio(model.primalColumnSolution(), false));
      }
      model.setObjectiveCoefficient(marginIndex, 0.0);
      model.setObjectiveCoefficient(envelopeIndex, 1.0);
      bool envelopeSolved = false;
      for (const double marginBackoff : SUPPORT_MARGIN_BACKOFFS) {
        model.setColumnLower(marginIndex, std::max(0.0, supportMargin - marginBackoff));
        model.dual();
        if (!model.isProvenOptimal()) {
          model.primal();
        }
        if (model.isProvenOptimal()) {
          envelopeSolved = true;
          break;
        }
      }
      if (!envelopeSolved) {
        continue;
      }
      solution = Eigen::Map<const Eigen::VectorXd>(model.primalColumnSolution(), n + 2);
      const double optimalEnvelope =
          std::max(solution(envelopeIndex), AttainedRatio(model.primalColumnSolution(), true));
      model.setColumnUpper(
          envelopeIndex, optimalEnvelope + ENVELOPE_RETENTION_TOLERANCE * std::max(1.0, optimalEnvelope));
      model.setObjectiveCoefficient(envelopeIndex, 0.0);
      for (int i = 0; i < n; ++i) {
        const int deviationIndex = model.numberColumns();
        model.addColumn(
            0,
            nullptr,
            nullptr,
            0.0,
            COIN_DBL_MAX,
            1.0 / std::max(SAMPLING_ENVELOPE_WEIGHT_FLOOR, samplingEnvelope(i)));
        const int columns[] = {i, deviationIndex};
        const double positive[] = {1.0, -1.0};
        const double negative[] = {-1.0, -1.0};
        model.addRow(2, columns, positive, -COIN_DBL_MAX, samplingEnvelope(i));
        model.addRow(2, columns, negative, -COIN_DBL_MAX, -samplingEnvelope(i));
      }
      model.setPrimalTolerance(DISTANCE_FIT_PRIMAL_TOLERANCE);
      model.setDualTolerance(DISTANCE_FIT_DUAL_TOLERANCE);
      model.setMaximumIterations(DISTANCE_FIT_MAXIMUM_ITERATIONS);
      model.dual();
      if (!model.isProvenOptimal()) {
        model.primal();
      }
      if (model.isProvenOptimal()) {
        solution = Eigen::Map<const Eigen::VectorXd>(model.primalColumnSolution(), n + 2);
      }
    }
    const double reciprocal = solution(reciprocalIndex);
    if (!solution.allFinite() || !(reciprocal > 0.0)) {
      continue;
    }
    Eigen::VectorXd probabilities = solution.head(n).cwiseMax(0.0);
    for (int i = 0; i < n; ++i) {
      if (probabilities(i) < ENVELOPE_PROBABILITY_CUTOFF) {
        probabilities(i) = 0.0;
      }
    }
    Eigen::VectorXd proxy = signs.cwiseProduct(probabilities) / reciprocal;
    const double fittedGamma = gamma * proxy.sum();
    std::unordered_map<std::string, double> candidate{{"I", 1.0 - fittedGamma}};
    Eigen::MatrixXd reconstructed = (1.0 - fittedGamma) * basis.at("I");
    for (int i = 0; i < n; ++i) {
      candidate[labels[i]] = gamma * proxy(i);
      reconstructed += gamma * proxy(i) * basis.at(labels[i]);
    }
    if (!(fittedGamma > 0.0 && fittedGamma <= 1.0) ||
        fittedGamma < minimumGamma * (1.0 - ENVELOPE_GAMMA_RELATIVE_SLACK) ||
        fittedGamma > maximumGamma * (1.0 + ENVELOPE_GAMMA_RELATIVE_SLACK) ||
        CalculateDistributionProxyNegativity(candidate) > maximumNegativity + ENVELOPE_NEGATIVITY_SLACK ||
        (reconstructed - channelPTM).norm() / fittedGamma >
            NORMALIZED_RECONSTRUCTION_TOLERANCE * std::max(1.0, (basis.at("I") + residual / fittedGamma).norm())) {
      continue;
    }
    const double sum = probabilities.sum();
    if (!(sum > 0.0)) {
      continue;
    }
    probabilities /= sum;
    double envelope = 0.0;
    for (int i = 0; i < n; ++i) {
      const double numerator = (fitReference ? samplingEnvelope(i) : probabilities(i));
      const double denominator = (fitReference ? probabilities(i) : samplingEnvelope(i));
      if (numerator > 0.0) {
        envelope = std::max(envelope, (denominator > 0.0) ? numerator / denominator : COIN_DBL_MAX);
      }
    }
    const double distance = ((probabilities - samplingEnvelope).array().abs() /
                             samplingEnvelope.array().max(SAMPLING_ENVELOPE_WEIGHT_FLOOR))
                                .sum();
    const double tieTolerance = (best ? ENVELOPE_TIE_TOLERANCE * std::max(1.0, bestEnvelope) : 0.0);
    if (envelope < COIN_DBL_MAX &&
        (!best || envelope < bestEnvelope - tieTolerance ||
         (!fitReference && std::abs(envelope - bestEnvelope) <= tieTolerance && distance < bestDistance))) {
      bestEnvelope = envelope;
      bestDistance = distance;
      best = std::move(candidate);
      if (!fitReference) {
        return best;
      }
    }
  }
  return best;
}

std::unordered_map<std::string, double> ChannelCalculationsStabilizeRestrictedDistributionByContinuation(
    const Eigen::MatrixXd& channelPTM,
    const std::unordered_map<std::string, double>& minimumNegativityDistribution,
    const std::unordered_map<std::string, double>& referenceDistribution,
    const std::unordered_map<std::string, Eigen::MatrixXd>& restrictedBasis) {
  if (!minimumNegativityDistribution.contains("I") || !referenceDistribution.contains("I") ||
      !restrictedBasis.contains("I")) {
    throw std::runtime_error(
        "CalculateRestrictedChannelDistribution: continuation requires identity in both distributions and the basis.");
  }

  const double identityWeight = minimumNegativityDistribution.at("I");
  const double gamma = 1.0 - identityWeight;
  const double referenceGamma = 1.0 - referenceDistribution.at("I");
  if (!(gamma > 0.0) || !(referenceGamma > 0.0) || !std::isfinite(gamma) || !std::isfinite(referenceGamma)) {
    throw std::runtime_error("CalculateRestrictedChannelDistribution: invalid nonidentity scale for continuation.");
  }

  std::vector<std::string> labels;
  labels.reserve(referenceDistribution.size());
  for (const auto& [label, coefficient] : referenceDistribution) {
    if (label == "I") {
      continue;
    }
    if (!restrictedBasis.contains(label) || !std::isfinite(coefficient)) {
      throw std::runtime_error(
          "CalculateRestrictedChannelDistribution: invalid continuation reference label " + label + ".");
    }
    labels.push_back(label);
  }
  std::sort(labels.begin(), labels.end());
  if (labels.empty()) {
    throw std::runtime_error(
        "CalculateRestrictedChannelDistribution: continuation reference has no nonidentity support.");
  }

  const Eigen::Index entryCount = channelPTM.size();
  const Eigen::Index labelCount =
      CheckedIntegerCast<Eigen::Index>(labels.size(), "restricted continuation label count");
  Eigen::MatrixXd affineMatrix(entryCount + 1, labelCount);
  Eigen::VectorXd target(entryCount + 1);
  const Eigen::MatrixXd normalizedResidual = (channelPTM - identityWeight * restrictedBasis.at("I")) / gamma;
  target.head(entryCount) = normalizedResidual.reshaped(entryCount, 1);
  target(entryCount) = 1.0;

  Eigen::VectorXd referenceProxyWeights(labelCount);
  for (Eigen::Index labelIndex = 0; labelIndex < labelCount; ++labelIndex) {
    const std::string& label =
        labels[CheckedIntegerCast<std::size_t>(labelIndex, "restricted continuation label index")];
    affineMatrix.col(labelIndex).head(entryCount) = restrictedBasis.at(label).reshaped(entryCount, 1);
    affineMatrix(entryCount, labelIndex) = 1.0;
    referenceProxyWeights(labelIndex) = referenceDistribution.at(label) / referenceGamma;
  }
  const double minimumProxyNegativity = CalculateDistributionProxyNegativity(minimumNegativityDistribution);
  const double maximumProxyL1 =
      1.0 + 2.0 * STABLE_DISTRIBUTION_NEGATIVITY_FACTOR * minimumProxyNegativity + CONTINUATION_PROXY_L1_SLACK;
  if (auto fitted = FitSamplingEnvelope(
          channelPTM,
          minimumNegativityDistribution,
          {referenceDistribution},
          restrictedBasis,
          (maximumProxyL1 - 1.0) / 2.0,
          false)) {
    return *fitted;
  }

  Eigen::ColPivHouseholderQR<Eigen::MatrixXd> independentRowDecomposition(affineMatrix.transpose());
  independentRowDecomposition.setThreshold(STABLE_DISTRIBUTION_MINIMAX_PRIMAL_TOLERANCE);
  const Eigen::Index independentRowCount = independentRowDecomposition.rank();
  const Eigen::VectorXi pivotedRowIndices = independentRowDecomposition.colsPermutation().indices();
  std::vector<Eigen::Index> independentRows;
  independentRows.reserve(
      CheckedIntegerCast<std::size_t>(independentRowCount, "restricted continuation independent row count"));
  for (Eigen::Index rowIndex = 0; rowIndex < independentRowCount; ++rowIndex) {
    independentRows.push_back(pivotedRowIndices(rowIndex));
  }
  std::sort(independentRows.begin(), independentRows.end());

  const int numLabels = CheckedIntegerCast<int>(labels.size(), "restricted continuation LP label count");
  const int absoluteOffset = numLabels;
  const int maximumDeviationIndex = 2 * numLabels;
  const int variableCount = maximumDeviationIndex + 1;
  CoinPackedMatrix matrix(false, 0, 0);
  matrix.setDimensions(0, variableCount);
  std::vector<double> rowLowerBounds;
  std::vector<double> rowUpperBounds;

  const auto AppendRow = [&](const CoinPackedVector& row, double lowerBound, double upperBound) {
    matrix.appendRow(row);
    rowLowerBounds.push_back(lowerBound);
    rowUpperBounds.push_back(upperBound);
  };

  for (const Eigen::Index rowIndex : independentRows) {
    double rowScale = std::max(1.0, std::abs(target(rowIndex)));
    for (int labelIndex = 0; labelIndex < numLabels; ++labelIndex) {
      rowScale = std::max(rowScale, std::abs(affineMatrix(rowIndex, labelIndex)));
    }
    CoinPackedVector row;
    for (int labelIndex = 0; labelIndex < numLabels; ++labelIndex) {
      const double coefficient = affineMatrix(rowIndex, labelIndex) / rowScale;
      if (coefficient != 0.0) {
        row.insert(labelIndex, coefficient);
      }
    }
    const double scaledTarget = target(rowIndex) / rowScale;
    AppendRow(row, scaledTarget, scaledTarget);
  }

  for (int labelIndex = 0; labelIndex < numLabels; ++labelIndex) {
    CoinPackedVector positiveAbsoluteRow;
    positiveAbsoluteRow.insert(labelIndex, 1.0);
    positiveAbsoluteRow.insert(absoluteOffset + labelIndex, -1.0);
    AppendRow(positiveAbsoluteRow, -COIN_DBL_MAX, 0.0);

    CoinPackedVector negativeAbsoluteRow;
    negativeAbsoluteRow.insert(labelIndex, -1.0);
    negativeAbsoluteRow.insert(absoluteOffset + labelIndex, -1.0);
    AppendRow(negativeAbsoluteRow, -COIN_DBL_MAX, 0.0);

    const double referenceCoefficient = referenceProxyWeights(labelIndex);
    const double relativeScale = std::max(std::abs(referenceCoefficient), CONTINUATION_RELATIVE_SCALE_FLOOR);
    CoinPackedVector positiveDeviationRow;
    positiveDeviationRow.insert(labelIndex, 1.0);
    positiveDeviationRow.insert(maximumDeviationIndex, -relativeScale);
    AppendRow(positiveDeviationRow, -COIN_DBL_MAX, referenceCoefficient);

    CoinPackedVector negativeDeviationRow;
    negativeDeviationRow.insert(labelIndex, -1.0);
    negativeDeviationRow.insert(maximumDeviationIndex, -relativeScale);
    AppendRow(negativeDeviationRow, -COIN_DBL_MAX, -referenceCoefficient);
  }

  CoinPackedVector proxyL1Row;
  for (int labelIndex = 0; labelIndex < numLabels; ++labelIndex) {
    proxyL1Row.insert(absoluteOffset + labelIndex, 1.0);
  }
  AppendRow(proxyL1Row, -COIN_DBL_MAX, maximumProxyL1);

  std::vector<double> lowerBounds(
      CheckedIntegerCast<std::size_t>(variableCount, "restricted continuation lower bounds"), -COIN_DBL_MAX);
  std::vector<double> upperBounds(lowerBounds.size(), COIN_DBL_MAX);
  for (int labelIndex = 0; labelIndex < numLabels; ++labelIndex) {
    lowerBounds[CheckedIntegerCast<std::size_t>(
        absoluteOffset + labelIndex, "restricted continuation absolute bound")] = 0.0;
  }
  lowerBounds[CheckedIntegerCast<std::size_t>(
      maximumDeviationIndex, "restricted continuation maximum deviation bound")] = 0.0;
  std::vector<double> objective(lowerBounds.size(), 0.0);
  objective[CheckedIntegerCast<std::size_t>(
      maximumDeviationIndex, "restricted continuation maximum deviation objective")] = 1.0;

  std::vector<double> initialColumnSolution(
      CheckedIntegerCast<std::size_t>(variableCount, "restricted continuation initial solution size"), 0.0);
  for (int labelIndex = 0; labelIndex < numLabels; ++labelIndex) {
    const double referenceCoefficient = referenceProxyWeights(labelIndex);
    initialColumnSolution[CheckedIntegerCast<std::size_t>(
        labelIndex, "restricted continuation initial coefficient index")] = referenceCoefficient;
    initialColumnSolution[CheckedIntegerCast<std::size_t>(
        absoluteOffset + labelIndex, "restricted continuation initial absolute index")] =
        std::abs(referenceCoefficient);
  }

  std::vector<double> solvedColumns;
  const auto SolveContinuationModel = [&]() {
    auto modelLowerBounds = lowerBounds;
    auto modelUpperBounds = upperBounds;

    ClpSimplex model;
    model.setLogLevel(0);
    model.setPrimalTolerance(STABLE_DISTRIBUTION_MINIMAX_PRIMAL_TOLERANCE);
    model.loadProblem(
        matrix,
        modelLowerBounds.data(),
        modelUpperBounds.data(),
        objective.data(),
        rowLowerBounds.data(),
        rowUpperBounds.data());
    model.setColSolution(initialColumnSolution.data());
    model.dual();
    if (!model.isProvenOptimal()) {
      model.primal();
    }
    if (!model.isProvenOptimal() || model.primalColumnSolution() == nullptr) {
      return false;
    }
    solvedColumns.assign(model.primalColumnSolution(), model.primalColumnSolution() + variableCount);
    return true;
  };

  const auto IsValidProxyWeights = [&](const Eigen::VectorXd& proxyWeights) {
    const double equationResidual = (affineMatrix * proxyWeights - target).norm();
    return proxyWeights.allFinite() && std::isfinite(equationResidual) &&
        equationResidual <= STABLE_DISTRIBUTION_MINIMAX_RECONSTRUCTION_TOLERANCE * std::max(1.0, target.norm()) &&
        std::abs(proxyWeights.sum() - 1.0) <= STABLE_DISTRIBUTION_MINIMAX_VALIDATION_TOLERANCE &&
        proxyWeights.lpNorm<1>() <= maximumProxyL1 + STABLE_DISTRIBUTION_MINIMAX_VALIDATION_TOLERANCE;
  };

  Eigen::VectorXd proxyWeights(numLabels);
  bool validContinuation = false;
  if (independentRowCount == labelCount) {
    for (int labelIndex = 0; labelIndex < numLabels; ++labelIndex) {
      const auto entry = minimumNegativityDistribution.find(labels[labelIndex]);
      proxyWeights(labelIndex) = ((entry == minimumNegativityDistribution.end()) ? 0.0 : entry->second / gamma);
    }
    validContinuation = IsValidProxyWeights(proxyWeights);
  }
  if (!validContinuation && SolveContinuationModel()) {
    const Eigen::Map<const Eigen::VectorXd> solution(solvedColumns.data(), variableCount);
    proxyWeights = solution.head(numLabels);
    validContinuation = IsValidProxyWeights(proxyWeights);
  }
  if (!validContinuation) {
    for (int labelIndex = 0; labelIndex < numLabels; ++labelIndex) {
      const auto& label = labels[CheckedIntegerCast<std::size_t>(labelIndex, "restricted fallback label")];
      const auto entry = minimumNegativityDistribution.find(label);
      proxyWeights(labelIndex) = ((entry == minimumNegativityDistribution.end()) ? 0.0 : entry->second / gamma);
    }
    if (!IsValidProxyWeights(proxyWeights)) {
      throw std::runtime_error(
          "CalculateRestrictedChannelDistribution: neither continuation nor restricted minimum passed validation.");
    }
  }

  std::unordered_map<std::string, double> stabilized;
  stabilized.reserve(referenceDistribution.size());
  stabilized["I"] = identityWeight;
  for (int labelIndex = 0; labelIndex < numLabels; ++labelIndex) {
    stabilized[labels[CheckedIntegerCast<std::size_t>(labelIndex, "restricted continuation output label")]] =
        gamma * proxyWeights(labelIndex);
  }

  double coefficientSum = 0.0;
  Eigen::MatrixXd reconstructedPTM = Eigen::MatrixXd::Zero(channelPTM.rows(), channelPTM.cols());
  for (const auto& [label, coefficient] : stabilized) {
    coefficientSum += coefficient;
    reconstructedPTM += coefficient * restrictedBasis.at(label);
  }
  if (std::abs(coefficientSum - 1.0) > RESTRICTED_DISTRIBUTION_VALIDATION_TOLERANCE ||
      !reconstructedPTM.isApprox(channelPTM, RESTRICTED_DISTRIBUTION_VALIDATION_TOLERANCE)) {
    throw std::runtime_error(
        "CalculateRestrictedChannelDistribution: restricted distribution changed the represented channel.");
  }
  const auto samplingDistribution = CalculateSamplingDistribution(stabilized);
  double samplingSum = 0.0;
  for (const auto& [label, probability] : samplingDistribution) {
    (void)(label);
    if (!std::isfinite(probability) || probability < 0.0) {
      throw std::runtime_error(
          "CalculateRestrictedChannelDistribution: restricted distribution produced an invalid sampling distribution.");
    }
    samplingSum += probability;
  }
  if (std::abs(samplingSum - 1.0) > RESTRICTED_DISTRIBUTION_VALIDATION_TOLERANCE) {
    throw std::runtime_error(
        "CalculateRestrictedChannelDistribution: restricted sampling distribution is not normalized.");
  }
  return stabilized;
}

Eigen::MatrixXd ProjectNumericalChannelResidual(
    const Eigen::MatrixXd& channelPTM,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basis) {
  const auto& identity = basis.at("I");
  const Eigen::MatrixXd delta = channelPTM - identity;
  if (delta.norm() >= RESIDUAL_PROJECTION_DISTANCE_LIMIT * std::max(1.0, identity.norm()) || basis.size() <= 1) {
    return delta;
  }
  Eigen::MatrixXd columns(channelPTM.size(), basis.size() - 1);
  Eigen::Index index = 0;
  for (const auto& [label, ptm] : basis) {
    if (label != "I") {
      columns.col(index++) = (ptm - identity).reshaped();
    }
  }
  const Eigen::VectorXd projected = columns * columns.completeOrthogonalDecomposition().solve(delta.reshaped());
  if ((projected - delta.reshaped()).norm() > RESIDUAL_PROJECTION_ROUNDOFF_EPSILONS *
          std::numeric_limits<double>::epsilon() * std::max(1.0, channelPTM.norm())) {
    return delta;
  }
  return projected.reshaped(channelPTM.rows(), channelPTM.cols());
}

std::unordered_map<std::string, double> CalculateRestrictedReferenceChannelDistribution(
    const Eigen::MatrixXd& referencePTM,
    const std::unordered_map<std::string, double>& initialDistribution,
    const std::vector<std::unordered_map<std::string, double>>& targetDistributions,
    double maximumProxyNegativity,
    const std::unordered_map<std::string, Eigen::MatrixXd>& allowedBasis) {
  if (!IsFiniteDistributionDouble(maximumProxyNegativity) || maximumProxyNegativity < 0.0 ||
      !initialDistribution.contains("I") || !allowedBasis.contains("I") || targetDistributions.empty() ||
      !(initialDistribution.at("I") >= 0.0 && initialDistribution.at("I") < 1.0)) {
    throw std::invalid_argument("CalculateRestrictedReferenceChannelDistribution: invalid reference fit inputs.");
  }
  auto interior = initialDistribution;
  std::vector<std::string> labels;
  for (const auto& [label, ptm] : allowedBasis) {
    if (label != "I") {
      labels.push_back(label);
    }
  }
  std::sort(labels.begin(), labels.end());
  Eigen::MatrixXd residualBasis(referencePTM.size(), labels.size());
  Eigen::VectorXd direction(labels.size());
  for (std::size_t i = 0; i < labels.size(); ++i) {
    residualBasis.col(i) = (allowedBasis.at(labels[i]) - allowedBasis.at("I")).reshaped();
    direction(i) = std::sin(GOLDEN_RATIO * static_cast<double>(i + 1));
  }
  auto decomposition = residualBasis.completeOrthogonalDecomposition();
  decomposition.setThreshold(NULL_SPACE_RANK_THRESHOLD);
  direction -= decomposition.solve(residualBasis * direction).eval();
  const double directionNorm = direction.lpNorm<1>();
  if (directionNorm > MINIMUM_PERTURBATION_DIRECTION_NORM && maximumProxyNegativity > 0.0) {
    direction /= directionNorm;
    const double initialGamma = 1.0 - initialDistribution.at("I");
    const double distance = (referencePTM - allowedBasis.at("I")).norm() / std::max(1.0, allowedBasis.at("I").norm());
    const auto Perturb = [&](double step) {
      auto candidate = initialDistribution;
      double gamma = 0.0;
      for (std::size_t i = 0; i < labels.size(); ++i) {
        candidate[labels[i]] += initialGamma * step * direction(i);
        gamma += candidate.at(labels[i]);
      }
      candidate["I"] = 1.0 - gamma;
      return candidate;
    };
    double lower = 0.0;
    double upper = 1.0;
    for (std::size_t iteration = 0; iteration < PERTURBATION_BISECTION_ITERATIONS; ++iteration) {
      const double midpoint = 0.5 * (lower + upper);
      const auto candidate = Perturb(midpoint);
      const double gamma = 1.0 - candidate.at("I");
      if (gamma > 0.0 && gamma <= 1.0 && gamma >= distance / PTM_DISTANCE_BAND_FACTOR &&
          gamma <= PTM_DISTANCE_BAND_FACTOR * distance &&
          CalculateDistributionProxyNegativity(candidate) <= maximumProxyNegativity) {
        lower = midpoint;
      } else {
        upper = midpoint;
      }
    }
    if (lower > MINIMUM_PERTURBATION_STEP) {
      interior = Perturb(0.5 * lower);
    }
  }
  const double interiorGamma = 1.0 - interior.at("I");
  const auto reconstructed = ReconstructDistributionPTM(interior, allowedBasis, referencePTM.rows());
  if (!(interiorGamma > 0.0) ||
      (reconstructed - referencePTM).norm() > NORMALIZED_RECONSTRUCTION_TOLERANCE * interiorGamma *
              std::max(1.0, ((referencePTM - (1.0 - interiorGamma) * allowedBasis.at("I")) / interiorGamma).norm()) ||
      CalculateDistributionProxyNegativity(interior) > maximumProxyNegativity + PERTURBATION_NEGATIVITY_SLACK) {
    interior = initialDistribution;
  }
  if (auto fitted = FitSamplingEnvelope(
          referencePTM, interior, targetDistributions, allowedBasis, maximumProxyNegativity, true)) {
    const auto Envelope = [&](const auto& reference) {
      double referenceSum = 0.0;
      for (const auto& [label, weight] : reference) {
        if (label != "I") {
          referenceSum += std::abs(weight);
        }
      }
      double worst = 1.0;
      for (const auto& target : targetDistributions) {
        double targetSum = 0.0;
        for (const auto& [label, weight] : target) {
          if (label != "I") {
            targetSum += std::abs(weight);
          }
        }
        for (const auto& [label, weight] : target) {
          if (label != "I" && weight != 0.0) {
            if (!reference.contains(label) || reference.at(label) == 0.0) {
              return std::numeric_limits<double>::infinity();
            }
            worst = std::max(worst, std::abs(weight / reference.at(label)) * referenceSum / targetSum);
          }
        }
      }
      return worst;
    };
    if (Envelope(*fitted) <= Envelope(interior)) {
      return *fitted;
    }
  }
  return interior;
}

std::unordered_map<std::string, double> CalculateRestrictedChannelDistribution(
    const Eigen::MatrixXd& channelPTM,
    const double targetInfidelity,
    const std::unordered_map<std::string, double>& initialDistribution,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basisChannelPTMs) {
  std::size_t PTMDimension = channelPTM.rows();
  if (!std::has_single_bit(PTMDimension)) {
    throw std::invalid_argument("CalculateRestrictedChannelDistribution: Channel PTM size is not a power of 2.");
  }
  if (initialDistribution.empty()) {
    throw std::invalid_argument("CalculateRestrictedChannelDistribution: initial distribution is empty.");
  }
  std::size_t numQubits = std::countr_zero(PTMDimension) / 2;

  const std::unordered_map<std::string, Eigen::MatrixXd>* relevantBasisChannelPTMsPtr = nullptr;
  if (basisChannelPTMs.empty()) {
    relevantBasisChannelPTMsPtr = &GetStabilizerChannelPTMs(numQubits);
  } else {
    std::size_t basisPTMDimension = basisChannelPTMs.begin()->second.rows();
    if (basisPTMDimension != PTMDimension) {
      throw std::invalid_argument(
          "CalculateChannelDistribution: Basis channel PTMs dimension is not the same as the channel PTM dimension.");
    }
    relevantBasisChannelPTMsPtr = &basisChannelPTMs;
  }
  const std::unordered_map<std::string, Eigen::MatrixXd>& relevantBasisChannelPTMs = *relevantBasisChannelPTMsPtr;

  std::unordered_map<std::string, Eigen::MatrixXd> restrictedBasis;
  restrictedBasis.reserve(initialDistribution.size());
  for (const auto& [label, _] : initialDistribution) {
    if (!relevantBasisChannelPTMs.contains(label)) {
      throw std::invalid_argument(
          "CalculateRestrictedChannelDistribution: Basis channel " + label + " is not in the provided basis.");
    }
    restrictedBasis.emplace(label, relevantBasisChannelPTMs.at(label));
  }
  try {
    const Eigen::MatrixXd& identityPTM = restrictedBasis.at("I");
    const double relativeIdentityDistance = (channelPTM - identityPTM).norm() / std::max(1.0, identityPTM.norm());
    if (relativeIdentityDistance < WEAK_CHANNEL_AMPLIFICATION_DISTANCE && relativeIdentityDistance > 0.0) {
      const double residualScale = AMPLIFIED_IDENTITY_DISTANCE / relativeIdentityDistance;
      Eigen::MatrixXd amplifiedPTM =
          identityPTM + residualScale * ProjectNumericalChannelResidual(channelPTM, restrictedBasis);
      amplifiedPTM(0, 0) = 1.0;
      for (Eigen::Index columnIndex = 1; columnIndex < amplifiedPTM.cols(); ++columnIndex) {
        amplifiedPTM(0, columnIndex) = 0.0;
      }
      auto amplifiedMinimumDistribution =
          CalculateChannelDistribution(amplifiedPTM, AMPLIFIED_SOLVE_INFIDELITY, restrictedBasis, true);
      amplifiedMinimumDistribution.try_emplace("I", 0.0);
      auto amplifiedDistribution = ChannelCalculationsStabilizeRestrictedDistributionByContinuation(
          amplifiedPTM, amplifiedMinimumDistribution, initialDistribution, restrictedBasis);
      double nonidentityWeightSum = 0.0;
      for (auto& [label, coefficient] : amplifiedDistribution) {
        if (label != "I") {
          coefficient /= residualScale;
          nonidentityWeightSum += coefficient;
        }
      }
      amplifiedDistribution["I"] = 1.0 - nonidentityWeightSum;
      Eigen::MatrixXd reconstructedPTM = Eigen::MatrixXd::Zero(channelPTM.rows(), channelPTM.cols());
      for (const auto& [label, coefficient] : amplifiedDistribution) {
        reconstructedPTM += coefficient * restrictedBasis.at(label);
      }
      if (!reconstructedPTM.isApprox(channelPTM, RESTRICTED_DISTRIBUTION_VALIDATION_TOLERANCE)) {
        throw std::runtime_error(
            "CalculateRestrictedChannelDistribution: normalized weak-noise solve failed reconstruction.");
      }
      return amplifiedDistribution;
    }

    auto distribution = CalculateChannelDistribution(channelPTM, targetInfidelity, restrictedBasis);
    distribution.try_emplace("I", 0.0);
    return ChannelCalculationsStabilizeRestrictedDistributionByContinuation(
        channelPTM, distribution, initialDistribution, restrictedBasis);
  } catch (const std::runtime_error& error) {
    throw std::runtime_error(
        "CalculateRestrictedChannelDistribution: restricted solve failed for the supplied basis. " +
        std::string(error.what()));
  }
}

std::unordered_map<std::string, double> CalculateSamplingDistribution(
    const std::unordered_map<std::string, double>& quasiDistribution) {
  bool negative = false;
  for (const auto& [operation, weight] : quasiDistribution) {
    if (weight < 0) {
      negative = true;
      break;
    }
  }
  if (!negative) {
    return quasiDistribution;
  }

  std::unordered_map<std::string, double> samplingDistribution;
  double absoluteNonIdentityWeightSum = 0.0;
  double identityWeight = 0.0;
  for (const auto& [operation, weight] : quasiDistribution) {
    if (operation == "I") {
      identityWeight = std::abs(weight);
      samplingDistribution["I"] = identityWeight;
    } else {
      absoluteNonIdentityWeightSum += std::abs(weight);
    }
  }

  double alpha = (1 - identityWeight) / (absoluteNonIdentityWeightSum);
  for (const auto& [operation, weight] : quasiDistribution) {
    if (operation != "I") {
      samplingDistribution[operation] = alpha * std::abs(weight);
    }
  }

  return samplingDistribution;
}

Eigen::MatrixXd ExtendChannel(const Eigen::MatrixXd& singleQubitChannelPTM, std::size_t numQubits) {
  if (singleQubitChannelPTM.rows() != 4 || singleQubitChannelPTM.cols() != 4) {
    throw std::invalid_argument("ExtendChannel: singleQubitChannelPTM must be 4x4 for single-qubit channel.");
  }

  if (numQubits == 0) {
    throw std::invalid_argument("ExtendChannel: numQubits must be positive.");
  }

  if (numQubits == 1) {
    return singleQubitChannelPTM;
  }

  Eigen::MatrixXd extendedPTM = singleQubitChannelPTM;

  for (std::size_t i = 1; i < numQubits; ++i) {
    extendedPTM = Eigen::kroneckerProduct(extendedPTM, singleQubitChannelPTM).eval();
  }

  return extendedPTM;
}

std::vector<Eigen::MatrixXcd> ExtendChannel(
    const std::vector<Eigen::MatrixXcd>& singleQubitKrausOperators,
    std::size_t numQubits) {
  if (singleQubitKrausOperators.empty()) {
    throw std::invalid_argument("ExtendChannel: singleQubitKrausOperators cannot be empty.");
  }

  if (singleQubitKrausOperators[0].rows() != 2 || singleQubitKrausOperators[0].cols() != 2) {
    throw std::invalid_argument("ExtendChannel: singleQubitKrausOperators must be 2x2 for single-qubit channel.");
  }

  if (numQubits == 0) {
    throw std::invalid_argument("ExtendChannel: numQubits must be positive.");
  }

  if (numQubits == 1) {
    return singleQubitKrausOperators;
  }

  std::vector<Eigen::MatrixXcd> extendedKrausOperators = singleQubitKrausOperators;

  for (std::size_t i = 1; i < numQubits; ++i) {
    std::vector<Eigen::MatrixXcd> currentKrausOperators = std::move(extendedKrausOperators);
    extendedKrausOperators.clear();
    extendedKrausOperators.reserve(currentKrausOperators.size() * singleQubitKrausOperators.size());

    for (const auto& currentKraus : currentKrausOperators) {
      for (const auto& singleQubitKraus : singleQubitKrausOperators) {
        extendedKrausOperators.emplace_back(Eigen::kroneckerProduct(currentKraus, singleQubitKraus).eval());
      }
    }
  }

  return extendedKrausOperators;
}

double CalculateChannelInfidelity(const Eigen::MatrixXd& channelPTM) {
  std::size_t PTMDimension = channelPTM.rows();
  if (!std::has_single_bit(PTMDimension)) {
    throw std::invalid_argument("CalculateChannelInfidelity: channelPTM size is not a power of 2.");
  }

  auto choiMatrix = ConstructChoiFromPTM(channelPTM);
  auto krausOperators = ConstructKrausFromChoi(choiMatrix);

  return CalculateChannelInfidelity(krausOperators);
}

double CalculateChannelInfidelity(const std::vector<Eigen::MatrixXcd>& krausOperators) {
  if (krausOperators.empty()) {
    throw std::invalid_argument("CalculateChannelInfidelity: krausOperators cannot be empty.");
  }
  auto krausOps = krausOperators;
  const int dimension = krausOperators[0].rows();
  for (const auto& kraus : krausOps) {
    if (dimension < 1 || kraus.rows() != dimension || kraus.cols() != dimension || !kraus.allFinite()) {
      throw std::invalid_argument("CalculateChannelInfidelity: expected finite, equally sized square Kraus matrices.");
    }
  }
  if (dimension == 1) {
    double fidelity = 0.0;
    for (const auto& kraus : krausOps) {
      fidelity += std::norm(kraus(0, 0));
    }
    return std::clamp(1.0 - fidelity, 0.0, 1.0);
  }

  const int numAngles = 2 * (dimension - 1);
  std::vector<double> initialAngles(numAngles, M_PI);

  const std::vector<double> lowerBounds(initialAngles.size(), 0.0);
  const std::vector<double> upperBounds(initialAngles.size(), 2.0 * M_PI);

  double lowestFidelity = 1.0;
  double lowestConvergedFidelity = std::numeric_limits<double>::infinity();
  bool foundFiniteFidelity = false;
  std::vector<double> bestAngles = initialAngles;
  std::vector<double> unusedGradient;
  // Scaling keeps weak-noise gradients resolvable to the local solver; it does
  // not change the objective's minimizers or the returned physical fidelity.
  std::pair<std::vector<Eigen::MatrixXcd>*, double> objectiveData{&krausOps, 1.0};
  const auto RecordCandidate = [&](const std::vector<double>& angles) {
    const double fidelity = ObjectiveChannelFidelityKraus(angles, unusedGradient, &krausOps);
    if (std::isfinite(fidelity)) {
      if (!foundFiniteFidelity || fidelity < lowestFidelity) {
        lowestFidelity = fidelity;
        bestAngles = angles;
      }
      foundFiniteFidelity = true;
    }
    return fidelity;
  };

  const auto RunOptimizer = [&](nlopt::algorithm solver, std::vector<double> angles, int maximumEvaluations) {
    nlopt::result result = nlopt::FAILURE;
    try {
      nlopt::opt optimizer(solver, angles.size());
      optimizer.set_min_objective(
          [](const std::vector<double>& x, std::vector<double>& gradient, void* data) {
            const auto& context = *static_cast<std::pair<std::vector<Eigen::MatrixXcd>*, double>*>(data);
            const double fidelity = ObjectiveChannelFidelityKraus(x, gradient, context.first);
            for (double& derivative : gradient) {
              derivative /= context.second;
            }
            return (fidelity - 1.0) / context.second;
          },
          &objectiveData);
      if (solver == nlopt::GN_DIRECT_L) {
        optimizer.set_lower_bounds(lowerBounds);
        optimizer.set_upper_bounds(upperBounds);
      }
      // Local angles can cross periodic seams; the pure state stays normalized.
      optimizer.set_xtol_abs(WORST_CASE_FIDELITY_ANGLE_TOLERANCE);
      optimizer.set_ftol_abs(WORST_CASE_FIDELITY_OBJECTIVE_TOLERANCE);
      optimizer.set_maxeval(maximumEvaluations);
      double objective;
      result = optimizer.optimize(angles, objective);
    } catch (const nlopt::roundoff_limited&) {
      result = nlopt::ROUNDOFF_LIMITED;
    } catch (const std::runtime_error&) {
      result = nlopt::FAILURE;
    }
    // A budget stop or roundoff can leave a useful candidate without a
    // convergence certificate. Re-evaluate it independently of the NLopt optimization library's output.
    const double fidelity = RecordCandidate(angles);
    if (solver != nlopt::GN_DIRECT_L && result > 0 && result < nlopt::MAXEVAL_REACHED && std::isfinite(fidelity)) {
      lowestConvergedFidelity = std::min(lowestConvergedFidelity, fidelity);
    }
    return std::make_pair(std::move(angles), result);
  };

  std::vector<std::vector<double>> localStarts;

  const auto BuildAnglesFromState = [dimension](const Eigen::VectorXcd& inputState) {
    Eigen::VectorXcd state = inputState.normalized();
    std::vector<double> angles(2 * (dimension - 1), 0.0);

    double globalPhase = 0.0;
    for (int component = 0; component < dimension; ++component) {
      if (std::abs(state(component)) > NEGLIGIBLE_STATE_AMPLITUDE) {
        globalPhase = std::arg(state(component));
        break;
      }
    }

    for (int component = 0; component < dimension - 1; ++component) {
      double remainingNormSquared = 0.0;
      for (int remaining = component; remaining < dimension; ++remaining) {
        remainingNormSquared += std::norm(state(remaining));
      }
      if (remainingNormSquared > NEGLIGIBLE_REMAINING_NORM_SQUARED) {
        const double magnitudeRatio =
            std::clamp(std::abs(state(component)) / std::sqrt(remainingNormSquared), 0.0, 1.0);
        angles[component] = 4.0 * std::acos(magnitudeRatio);
      }

      const int phasedComponent = component + 1;
      if (std::abs(state(phasedComponent)) > NEGLIGIBLE_STATE_AMPLITUDE) {
        double phase = std::arg(state(phasedComponent)) - globalPhase;
        phase = std::fmod(phase, 2.0 * M_PI);
        if (phase < 0.0) {
          phase += 2.0 * M_PI;
        }
        angles[(dimension - 1) + component] = phase;
      }
    }
    return angles;
  };

  for (int basisIndex = 0; basisIndex < dimension; ++basisIndex) {
    Eigen::VectorXcd basisState = Eigen::VectorXcd::Zero(dimension);
    basisState(basisIndex) = 1.0;
    localStarts.push_back(BuildAnglesFromState(basisState));
  }

  if (dimension == 4) {
    const double inverseSqrtTwo = 1.0 / std::sqrt(2.0);
    for (const std::pair<int, int>& pair : {std::pair<int, int>{0, 3}, std::pair<int, int>{1, 2}}) {
      for (const std::complex<double>& phase :
           {std::complex<double>(1.0, 0.0),
            std::complex<double>(-1.0, 0.0),
            std::complex<double>(0.0, 1.0),
            std::complex<double>(0.0, -1.0)}) {
        Eigen::VectorXcd bellState = Eigen::VectorXcd::Zero(dimension);
        bellState(pair.first) = inverseSqrtTwo;
        bellState(pair.second) = phase * inverseSqrtTwo;
        localStarts.push_back(BuildAnglesFromState(bellState));
      }
    }
  }

  std::mt19937_64 engine(
      DeriveSeed(std::string(WORST_CASE_FIDELITY_START_IDENTITY) + "(" + std::to_string(dimension) + ")"));
  for (std::size_t sample = 0; sample < WORST_CASE_FIDELITY_RANDOM_STARTS; ++sample) {
    Eigen::VectorXcd generalState(dimension);
    for (int component = 0; component < dimension; ++component) {
      const double real = DrawStandardNormal(engine);
      const double imag = DrawStandardNormal(engine);
      generalState(component) = std::complex<double>(real, imag);
    }
    localStarts.push_back(BuildAnglesFromState(generalState));
  }

  for (const std::vector<double>& localStart : localStarts) {
    RecordCandidate(localStart);
  }
  objectiveData.second = std::max(WORST_CASE_FIDELITY_OBJECTIVE_SCALE_FLOOR, 1.0 - lowestFidelity);
  localStarts.push_back(RunOptimizer(nlopt::GN_DIRECT_L, initialAngles, WORST_CASE_FIDELITY_GLOBAL_EVALUATIONS).first);
  for (const auto& localStart : localStarts) {
    auto result = RunOptimizer(nlopt::LD_SLSQP, localStart, WORST_CASE_FIDELITY_LOCAL_EVALUATIONS);
    if (result.second == nlopt::MAXEVAL_REACHED) {
      result = RunOptimizer(nlopt::LD_SLSQP, result.first, WORST_CASE_FIDELITY_EXTENDED_LOCAL_EVALUATIONS);
    }
    if (result.second < 0 || result.second == nlopt::MAXEVAL_REACHED) {
      auto fallback = RunOptimizer(nlopt::LN_NELDERMEAD, result.first, WORST_CASE_FIDELITY_FALLBACK_EVALUATIONS);
      RunOptimizer(nlopt::LD_SLSQP, fallback.first, WORST_CASE_FIDELITY_FALLBACK_EVALUATIONS);
    }
  }
  const double beforePolish = lowestFidelity;
  auto polish = RunOptimizer(nlopt::LN_NELDERMEAD, bestAngles, WORST_CASE_FIDELITY_POLISH_EVALUATIONS);
  RunOptimizer(nlopt::LD_SLSQP, polish.first, WORST_CASE_FIDELITY_FALLBACK_EVALUATIONS);
  if (beforePolish - lowestFidelity > objectiveData.second * WORST_CASE_FIDELITY_POLISH_DISAGREEMENT) {
    // Disagreement between independent local methods warrants more exploration.
    auto global = RunOptimizer(nlopt::GN_DIRECT_L, initialAngles, WORST_CASE_FIDELITY_EXTENDED_GLOBAL_EVALUATIONS);
    RunOptimizer(nlopt::LD_SLSQP, global.first, WORST_CASE_FIDELITY_EXTENDED_LOCAL_EVALUATIONS);
    RunOptimizer(nlopt::LN_NELDERMEAD, bestAngles, WORST_CASE_FIDELITY_EXTENDED_POLISH_EVALUATIONS);
  }

  const double agreementTolerance = std::max(
      WORST_CASE_FIDELITY_AGREEMENT_ABSOLUTE_TOLERANCE,
      objectiveData.second * WORST_CASE_FIDELITY_AGREEMENT_RELATIVE_TOLERANCE);
  if (lowestConvergedFidelity - lowestFidelity > agreementTolerance) {
    RunOptimizer(nlopt::LD_SLSQP, bestAngles, WORST_CASE_FIDELITY_AGREEMENT_EVALUATIONS);
    RunOptimizer(nlopt::LN_NELDERMEAD, bestAngles, WORST_CASE_FIDELITY_EXTENDED_POLISH_EVALUATIONS);
  }

  if (!foundFiniteFidelity || lowestConvergedFidelity - lowestFidelity > agreementTolerance) {
    throw std::runtime_error(
        "CalculateChannelInfidelity: deterministic optimization failed to settle the best finite fidelity.");
  }
  return std::clamp(1.0 - lowestFidelity, 0.0, 1.0);
}

double CalculateAverageChannelInfidelity(const std::vector<Eigen::MatrixXcd>& krausOperators) {
  if (krausOperators.empty()) {
    throw std::invalid_argument("CalculateAverageChannelInfidelity: krausOperators cannot be empty.");
  }

  const Eigen::Index dimension = krausOperators.front().rows();
  if (dimension <= 0 || krausOperators.front().cols() != dimension) {
    throw std::invalid_argument("CalculateAverageChannelInfidelity: Kraus matrices must be non-empty and square.");
  }

  double traceNormSum = 0.0;
  for (const auto& kraus : krausOperators) {
    if (kraus.rows() != dimension || kraus.cols() != dimension) {
      throw std::invalid_argument(
          "CalculateAverageChannelInfidelity: all Kraus matrices must have the same square dimension.");
    }
    traceNormSum += std::norm(kraus.trace());
  }

  const double averageFidelity = (dimension + traceNormSum) / (dimension * (dimension + 1.0));

  const double averageInfidelity = 1.0 - averageFidelity;
  if (averageInfidelity < 0.0 && std::abs(averageInfidelity) < AVERAGE_INFIDELITY_ROUNDOFF) {
    return 0.0;
  }
  return averageInfidelity;
}

double ObjectiveChannelFidelityKraus(const std::vector<double>& angles, std::vector<double>& grad, void* data) {
  auto* krausOperators = static_cast<std::vector<Eigen::MatrixXcd>*>(data);
  const Eigen::Index dimension = krausOperators->at(0).rows();
  if (dimension < 1) {
    throw std::invalid_argument("ObjectiveChannelFidelityKraus: empty Kraus matrix.");
  }
  const Eigen::Index polarCount = dimension - 1;
  if (angles.size() != static_cast<std::size_t>(2 * polarCount)) {
    throw std::invalid_argument("ObjectiveChannelFidelityKraus: incorrect number of angles.");
  }
  Eigen::VectorXcd unitVec = Eigen::VectorXcd::Zero(dimension);
  Eigen::MatrixXcd derivatives;
  if (!grad.empty()) {
    grad.assign(angles.size(), 0.0);
    derivatives = Eigen::MatrixXcd::Zero(dimension, angles.size());
  }
  std::vector<double> sine(polarCount);
  std::vector<double> cosine(polarCount);
  std::vector<double> prefix(dimension, 1.0);
  for (Eigen::Index k = 0; k < polarCount; ++k) {
    sine[k] = std::sin(angles[k] / 4.0);
    cosine[k] = std::cos(angles[k] / 4.0);
    prefix[k + 1] = prefix[k] * sine[k];
  }
  for (Eigen::Index component = 0; component < dimension; ++component) {
    const std::complex<double> phase =
        ((component == 0) ? std::complex<double>(1.0, 0.0)
                          : std::exp(std::complex<double>(0.0, angles[polarCount + component - 1])));
    const double tail = ((component < polarCount) ? cosine[component] : 1.0);
    unitVec(component) = phase * prefix[component] * tail;
    if (!grad.empty()) {
      if (component < polarCount) {
        derivatives(component, component) = -0.25 * phase * prefix[component] * sine[component];
      }
      // Products remain valid at basis states, where division by sin(theta) can be undefined.
      double suffix = tail;
      for (Eigen::Index k = component; k-- > 0;) {
        derivatives(component, k) = 0.25 * phase * prefix[k] * cosine[k] * suffix;
        suffix *= sine[k];
      }
      if (component > 0) {
        derivatives(component, polarCount + component - 1) = std::complex<double>(0.0, 1.0) * unitVec(component);
      }
    }
  }
  double fidelity = 0.0;
  for (const Eigen::MatrixXcd& kraus : *krausOperators) {
    const Eigen::VectorXcd image = kraus * unitVec;
    const std::complex<double> overlap = unitVec.dot(image);
    fidelity += std::norm(overlap);
    if (!grad.empty()) {
      const Eigen::VectorXcd adjointImage = kraus.adjoint() * unitVec;
      for (Eigen::Index k = 0; k < derivatives.cols(); ++k) {
        const std::complex<double> derivative = derivatives.col(k).dot(image) + adjointImage.dot(derivatives.col(k));
        grad[k] += 2.0 * std::real(std::conj(overlap) * derivative);
      }
    }
  }
  return fidelity;
}

KrausMap ConvertEigenKrausOperatorsToQuestKrausMap(
    const std::vector<Eigen::MatrixXcd>& krausOperators,
    const std::size_t numQubits) {
  if (krausOperators.empty()) {
    throw std::invalid_argument("ConvertEigenKrausOperatorsToQuestKrausMap: no Kraus operators provided.");
  }
  if (numQubits == 0) {
    throw std::invalid_argument("ConvertEigenKrausOperatorsToQuestKrausMap: numQubits must be at least 1.");
  }

  constexpr std::size_t maxShiftQubits = std::numeric_limits<int>::digits;
  if (numQubits >= maxShiftQubits) {
    throw std::overflow_error(
        "ConvertEigenKrausOperatorsToQuestKrausMap: numQubits exceeds QuEST matrix integer range.");
  }
  const int questNumQubits =
      CheckedIntegerCast<int>(numQubits, "ConvertEigenKrausOperatorsToQuestKrausMap qubit count");
  const int matrixDimension = 1 << questNumQubits;
  const std::size_t numOperators = krausOperators.size();

  std::vector<std::vector<std::vector<qcomp>>> questKrausOperators(
      numOperators, std::vector<std::vector<qcomp>>(matrixDimension, std::vector<qcomp>(matrixDimension)));

  for (std::size_t krausIndex = 0; krausIndex < numOperators; ++krausIndex) {
    const Eigen::MatrixXcd& kraus = krausOperators[krausIndex];
    if (kraus.rows() != matrixDimension || kraus.cols() != matrixDimension) {
      throw std::invalid_argument(
          "ConvertEigenKrausOperatorsToQuestKrausMap: Kraus dimension mismatch for " + std::to_string(numQubits) +
          " qubits");
    }
    std::vector<std::vector<qcomp>>& questMatrix = questKrausOperators[krausIndex];
    for (int row = 0; row < matrixDimension; ++row) {
      qcomp* rowEntries = questMatrix[row].data();
      for (int col = 0; col < matrixDimension; ++col) {
        rowEntries[col] = kraus.coeff(row, col);
      }
    }
  }

  return createInlineKrausMap(questNumQubits, numOperators, questKrausOperators);
}
