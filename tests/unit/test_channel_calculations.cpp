////////////////////////////////////////////////////////////
/// @file test_channel_calculations.cpp
/// @brief Quantum channel conversions, infidelities and decompositions.
///
/// This test file checks the channel calculation functions including:
/// - Channel conversion functions (Kraus to Pauli transfer matrix (PTM) to Choi to Kraus to Choi to PTM to Choi)
/// - Pauli basis generation and manipulation
/// - Channel application and fidelity calculations
/// - Stabilizer channel PTM generation
/// - Channel distribution calculations
/// - Channel extension and infidelity calculations
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Noise/Channel/Channel.hpp>
#include <Simulation/Noise/Channel/ChannelCalculations.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <Eigen/Dense>
#include <cmath>
#include <complex>
#include <filesystem>
#include <gtest/gtest.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <test_paths.hpp>
#include <unordered_set>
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
/// @brief Magnitude at or below which a decomposition weight counts as zero.
////////////////////////////////////////////////////////////
constexpr double ZERO_WEIGHT_TOLERANCE = 1e-15;

////////////////////////////////////////////////////////////
/// @brief Magnitude above which an approximate-distribution weight counts toward the nonidentity support.
////////////////////////////////////////////////////////////
constexpr double NONZERO_WEIGHT_THRESHOLD = 1e-16;

////////////////////////////////////////////////////////////
/// @brief Coefficient magnitude below which the Clifford-basis operator decomposition drops a term.
////////////////////////////////////////////////////////////
constexpr double CLIFFORD_COEFFICIENT_CUTOFF = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Residual tolerance passed to the Clifford-basis operator decomposition, and the agreement expected where its
///        result is exact.
////////////////////////////////////////////////////////////
constexpr double CLIFFORD_SOLVER_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for operators, coefficients and weights recovered from a Clifford-basis decomposition.
////////////////////////////////////////////////////////////
constexpr double CLIFFORD_DECOMPOSITION_TOLERANCE = 1e-7;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance between the pure-state fidelity objective and its density-matrix reference.
////////////////////////////////////////////////////////////
constexpr double OBJECTIVE_AGREEMENT_TOLERANCE = 2e-14;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance between the analytic objective gradient and its central finite difference.
////////////////////////////////////////////////////////////
constexpr double FINITE_DIFFERENCE_GRADIENT_TOLERANCE = 3e-9;

////////////////////////////////////////////////////////////
/// @brief Absolute floor of the tolerance for known worst-case (WRST) infidelities.
////////////////////////////////////////////////////////////
constexpr double WORST_CASE_ABSOLUTE_TOLERANCE = 2e-12;

////////////////////////////////////////////////////////////
/// @brief Tolerance, relative to the channel strength, for known WRST infidelities.
////////////////////////////////////////////////////////////
constexpr double WORST_CASE_RELATIVE_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for PTMs, weights and ratios recovered from numerically solved channel distributions.
////////////////////////////////////////////////////////////
constexpr double DISTRIBUTION_RECONSTRUCTION_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for PTMs rebuilt from distributions of perturbed, two-qubit or swept targets.
////////////////////////////////////////////////////////////
constexpr double LOOSE_RECONSTRUCTION_TOLERANCE = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Root-mean-square entry error, relative to the target infidelity, allowed when a numerical Clifford transition
///        collapses to one basis element.
////////////////////////////////////////////////////////////
constexpr double BASIS_TRANSITION_RELATIVE_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for proxy L1 norms and proxy weight ratios of solved distributions.
////////////////////////////////////////////////////////////
constexpr double SOLVED_PROXY_TOLERANCE = 1e-7;

////////////////////////////////////////////////////////////
/// @brief Largest relative change of a solved proxy weight from its reference weight across a degenerate basis.
////////////////////////////////////////////////////////////
constexpr double REFERENCE_PROXY_RATIO_BOUND = 0.5002;

////////////////////////////////////////////////////////////
/// @brief Factor by which sparse and stable decompositions may exceed the negativity of the decomposition they refine.
////////////////////////////////////////////////////////////
constexpr double NEGATIVITY_CEILING_FACTOR = 1.05;

////////////////////////////////////////////////////////////
/// @brief Largest infidelity accepted for channels whose noise parameter is 1e-10.
////////////////////////////////////////////////////////////
constexpr double WEAK_NOISE_INFIDELITY_BOUND = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Tolerance, relative to the target, for the WRST infidelity of a generated channel PTM.
////////////////////////////////////////////////////////////
constexpr double GENERATED_INFIDELITY_RELATIVE_TOLERANCE = 2e-2;

////////////////////////////////////////////////////////////
/// @brief Slack on the factor-of-ten band between the nonidentity weight and the distance from the dominant channel.
////////////////////////////////////////////////////////////
constexpr double DOMINANT_WEIGHT_BAND_SLACK = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Slack added to the Frobenius-norm error allowed for an approximate sparse decomposition.
////////////////////////////////////////////////////////////
constexpr double FROBENIUS_ERROR_SLACK = 1e-5;

////////////////////////////////////////////////////////////
/// @brief Tolerance, relative to the target, for the WRST infidelity of Kraus operators rebuilt from an approximate
///        decomposition.
////////////////////////////////////////////////////////////
constexpr double APPROXIMATION_INFIDELITY_RELATIVE_TOLERANCE = 1e-3;

////////////////////////////////////////////////////////////
/// @brief Multiple of the machine epsilon used as the absolute infidelity tolerance for tiny targets.
////////////////////////////////////////////////////////////
constexpr double TINY_TARGET_EPSILON_MULTIPLE = 64.0;

////////////////////////////////////////////////////////////
/// @brief Absolute floor of the Hermiticity and eigenvalue tolerances for reconstructed Choi matrices.
////////////////////////////////////////////////////////////
constexpr double CHOI_ABSOLUTE_FLOOR = 1e-14;

////////////////////////////////////////////////////////////
/// @brief Hermiticity tolerance of a reconstructed Choi matrix per unit of its norm.
////////////////////////////////////////////////////////////
constexpr double CHOI_HERMITICITY_RELATIVE_FACTOR = 1e-11;

////////////////////////////////////////////////////////////
/// @brief Negative-eigenvalue tolerance of a reconstructed Choi matrix per unit of its norm.
////////////////////////////////////////////////////////////
constexpr double CHOI_EIGENVALUE_RELATIVE_FACTOR = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Smallest negativity reduction expected from approximation before sparsification.
////////////////////////////////////////////////////////////
constexpr double NEGATIVITY_IMPROVEMENT_MARGIN = 1e-4;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for the proxy negativity of weak distributions whose identity weight is near one.
////////////////////////////////////////////////////////////
constexpr double PROXY_NEGATIVITY_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for a second-order PTM entry of weak tensor damping.
////////////////////////////////////////////////////////////
constexpr double SECOND_ORDER_ENTRY_TOLERANCE = 5e-16;

////////////////////////////////////////////////////////////
/// @brief Relative tolerance for PTMs rebuilt from restricted or stable-region distributions.
////////////////////////////////////////////////////////////
constexpr double RELATIVE_RECONSTRUCTION_TOLERANCE = 1e-7;

////////////////////////////////////////////////////////////
/// @brief Multiple of the machine epsilon allowed after projecting a numerical channel residual.
////////////////////////////////////////////////////////////
constexpr double PROJECTION_EPSILON_MULTIPLE = 8.0;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for coefficients recovered by joint continuation.
////////////////////////////////////////////////////////////
constexpr double CONTINUATION_COEFFICIENT_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Largest rejection-sampling envelope allowed between nearby targets and their shared reference.
////////////////////////////////////////////////////////////
constexpr double NEARBY_ENVELOPE_BOUND = 1.05;

////////////////////////////////////////////////////////////
/// @brief Tolerance, relative to the target infidelity, for the normalization and reconstruction of one- and
///        two-qubit decompositions.
////////////////////////////////////////////////////////////
constexpr double NORMALIZATION_RELATIVE_TOLERANCE = 1e-3;

////////////////////////////////////////////////////////////
/// @brief Rebuilds a real matrix from a labeled Pauli (or basis) distribution.
///
/// Forms a linear combination of basis matrices weighted by `distribution` and returns
/// the sum; used in tests to verify round-trip consistency of channel representations.
///
/// @param shape Matrix whose dimensions define the output shape (typically zero-initialized).
/// @param distribution Map from basis label to scalar weight.
/// @param basis Map from label to the corresponding real basis matrix.
/// @return Weighted sum `Σ weight * basis[label]` with the same dimensions as `shape`.
/// @throws std::out_of_range If a distribution key is missing from `basis`.
////////////////////////////////////////////////////////////
static Eigen::MatrixXd TestChannelCalculationsReconstructFromDistribution(
    const Eigen::MatrixXd& shape,
    const std::unordered_map<std::string, double>& distribution,
    const std::unordered_map<std::string, Eigen::MatrixXd>& basis) {
  Eigen::MatrixXd reconstructed = Eigen::MatrixXd::Zero(shape.rows(), shape.cols());
  for (const auto& [label, weight] : distribution) {
    reconstructed += weight * basis.at(label);
  }
  return reconstructed;
}

////////////////////////////////////////////////////////////
/// @class ChannelCalculationsTest
/// @brief Fixture holding Kraus channels, test states and comparison helpers for channel calculations.
///
/// This fixture provides a controlled testing environment with:
/// - Standardized test channels and states
/// - Helper functions for channel validation
/// Channel and basis caches are not cleared by this fixture. Individual tests
/// that need isolated resources manage those paths themselves.
////////////////////////////////////////////////////////////
class ChannelCalculationsTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Sorts named Pauli matrices lexicographically by their labels.
    ///
    /// @param numQubits Number of qubits in the test register.
    /// @return Pauli matrices in deterministic label order.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GetOrderedPauliBasisFromOperators(int numQubits) {
      std::vector<std::pair<std::string, Eigen::MatrixXcd>> orderedOperators;
      for (const auto& pauliEntry : GetPauliOperators(numQubits)) {
        orderedOperators.push_back(pauliEntry);
      }
      std::sort(orderedOperators.begin(), orderedOperators.end(), [](const auto& left, const auto& right) {
        return left.first < right.first;
      });

      std::vector<Eigen::MatrixXcd> pauliBasis;
      for (const auto& [pauliLabel, pauliOperator] : orderedOperators) {
        pauliBasis.push_back(pauliOperator);
      }
      return pauliBasis;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Initializes the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      CreateTestChannels();
      CreateTestStates();
    }

    ////////////////////////////////////////////////////////////
    /// @brief No-op fixture hook; this fixture needs no shared cleanup.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Creates standardized test channels for validation
    ///
    /// This method generates various test channels including:
    /// - Identity channel
    /// - Depolarizing channel
    /// - Amplitude damping channel
    /// - Custom test channels
    ////////////////////////////////////////////////////////////
    void CreateTestChannels() {
      identityKraus = {I};

      double p = 0.1;
      depolarizingKraus = {std::sqrt(1 - p) * I, std::sqrt(p / 3) * X, std::sqrt(p / 3) * Y, std::sqrt(p / 3) * Z};

      double gamma = 0.1;
      amplitudeDampingKraus = {
          (Eigen::MatrixXcd(2, 2) << 1, 0, 0, std::sqrt(1 - gamma)).finished(),
          (Eigen::MatrixXcd(2, 2) << 0, std::sqrt(gamma), 0, 0).finished()};

      customKraus = {std::sqrt(0.9) * I, std::sqrt(0.07) * X, std::sqrt(0.03) * Y};
    }

    ////////////////////////////////////////////////////////////
    /// @brief Creates standardized test quantum states
    ///
    /// This method generates various test states including:
    /// - Computational basis states
    /// - Superposition states
    /// - Mixed states
    ////////////////////////////////////////////////////////////
    void CreateTestStates() {
      rho0 = (Eigen::MatrixXcd(2, 2) << 1, 0, 0, 0).finished();

      rho1 = (Eigen::MatrixXcd(2, 2) << 0, 0, 0, 1).finished();

      rhoPlus = (Eigen::MatrixXcd(2, 2) << 0.5, 0.5, 0.5, 0.5).finished();

      rhoPlusI =
          (Eigen::MatrixXcd(2, 2) << 0.5, -0.5 * std::complex<double>(0, 1), 0.5 * std::complex<double>(0, 1), 0.5)
              .finished();

      rhoMixed = 0.7 * rho0 + 0.3 * rho1;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Identity-channel Kraus fixture.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> identityKraus;

    ////////////////////////////////////////////////////////////
    /// @brief Depolarizing-channel Kraus fixture.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> depolarizingKraus;

    ////////////////////////////////////////////////////////////
    /// @brief Amplitude-damping Kraus fixture.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> amplitudeDampingKraus;

    ////////////////////////////////////////////////////////////
    /// @brief Custom Kraus fixture for reconstruction tests.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> customKraus;

    ////////////////////////////////////////////////////////////
    /// @brief Density matrix of the +Z state.
    ////////////////////////////////////////////////////////////
    Eigen::MatrixXcd rho0,

        ////////////////////////////////////////////////////////////
        /// @brief Density matrix of the -Z state.
        ////////////////////////////////////////////////////////////
        rho1,

        ////////////////////////////////////////////////////////////
        /// @brief Density matrix of the +X state.
        ////////////////////////////////////////////////////////////
        rhoPlus,

        ////////////////////////////////////////////////////////////
        /// @brief Density matrix of the +Y state.
        ////////////////////////////////////////////////////////////
        rhoPlusI,

        ////////////////////////////////////////////////////////////
        /// @brief Diagonal mixture with probabilities 0.7 for +Z and 0.3 for -Z.
        ////////////////////////////////////////////////////////////
        rhoMixed;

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
    /// @brief Compares complex values by absolute distance.
    ///
    /// @param a First comparison value.
    /// @param b Second comparison value.
    /// @param tolerance Comparison tolerance.
    /// @return True when the magnitude of their difference is below tolerance.
    ////////////////////////////////////////////////////////////
    bool ComplexApproximatelyEqual(
        const std::complex<double>& a,
        const std::complex<double>& b,
        double tolerance = ACCUMULATED_ROUNDING_TOLERANCE) {
      return std::abs(a - b) < tolerance;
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

    ////////////////////////////////////////////////////////////
    /// @brief Sums dictionary matrices weighted by complex decomposition coefficients.
    ///
    /// @param decomposition Operation labels mapped to complex coefficients.
    /// @param dictionary Operation labels mapped to basis matrices.
    /// @param dimension Matrix dimension.
    /// @return Reconstructed square matrix; missing dictionary labels throw.
    ////////////////////////////////////////////////////////////
    Eigen::MatrixXcd ReconstructOperator(
        const std::unordered_map<std::string, std::complex<double>>& decomposition,
        const std::unordered_map<std::string, Eigen::MatrixXcd>& dictionary,
        Eigen::Index dimension) {
      Eigen::MatrixXcd reconstructed = Eigen::MatrixXcd::Zero(dimension, dimension);
      for (const auto& [label, weight] : decomposition) {
        reconstructed += weight * dictionary.at(label);
      }
      return reconstructed;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Sums absolute values of decomposition coefficients.
    ///
    /// @param decomposition Operation labels mapped to complex coefficients.
    /// @return Coefficient L1 norm.
    ////////////////////////////////////////////////////////////
    double L1Magnitude(const std::unordered_map<std::string, std::complex<double>>& decomposition) {
      double total = 0.0;
      for (const auto& [_, weight] : decomposition) {
        total += std::abs(weight);
      }
      return total;
    }
};

////////////////////////////////////////////////////////////
/// @brief Pauli bases for one to three qubits have the expected sizes and selected ordered matrices.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, PauliBasisGeneration) {
  auto singleQubitBasis = GetOrderedPauliBasisFromOperators(1);
  EXPECT_EQ(singleQubitBasis.size(), 4) << "Single qubit basis should have 4 elements";

  EXPECT_TRUE(MatricesApproximatelyEqual(singleQubitBasis[0], I)) << "First element should be I";
  EXPECT_TRUE(MatricesApproximatelyEqual(singleQubitBasis[1], X)) << "Second element should be X";
  EXPECT_TRUE(MatricesApproximatelyEqual(singleQubitBasis[2], Y)) << "Third element should be Y";
  EXPECT_TRUE(MatricesApproximatelyEqual(singleQubitBasis[3], Z)) << "Fourth element should be Z";

  auto twoQubitBasis = GetOrderedPauliBasisFromOperators(2);
  EXPECT_EQ(twoQubitBasis.size(), 16) << "Two qubit basis should have 16 elements";

  EXPECT_TRUE(MatricesApproximatelyEqual(twoQubitBasis[0], Eigen::kroneckerProduct(I, I)))
      << "First element should be II";
  EXPECT_TRUE(MatricesApproximatelyEqual(twoQubitBasis[1], Eigen::kroneckerProduct(I, X)))
      << "Second element should be IX";
  EXPECT_TRUE(MatricesApproximatelyEqual(twoQubitBasis[4], Eigen::kroneckerProduct(X, I)))
      << "Fifth element should be XI";
  EXPECT_TRUE(MatricesApproximatelyEqual(twoQubitBasis[5], Eigen::kroneckerProduct(X, X)))
      << "Sixth element should be XX";

  auto threeQubitBasis = GetOrderedPauliBasisFromOperators(3);
  EXPECT_EQ(threeQubitBasis.size(), 64) << "Three qubit basis should have 64 elements";
}

////////////////////////////////////////////////////////////
/// @brief Named Pauli operators hold the four one-qubit and sixteen two-qubit Pauli matrices, a two-qubit label
///        `A|B` naming the Kronecker product of A and B.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, NamedPauliOperatorGeneration) {
  const auto& pauliOperators1Q = GetPauliOperators(1);
  EXPECT_EQ(pauliOperators1Q.size(), 4u);
  EXPECT_TRUE(MatricesApproximatelyEqual(pauliOperators1Q.at("I"), I));
  EXPECT_TRUE(MatricesApproximatelyEqual(pauliOperators1Q.at("X"), X));
  EXPECT_TRUE(MatricesApproximatelyEqual(pauliOperators1Q.at("Y"), Y));
  EXPECT_TRUE(MatricesApproximatelyEqual(pauliOperators1Q.at("Z"), Z));

  const auto& pauliOperators2Q = GetPauliOperators(2);
  EXPECT_EQ(pauliOperators2Q.size(), 16u);
  EXPECT_TRUE(MatricesApproximatelyEqual(pauliOperators2Q.at("I"), Eigen::kroneckerProduct(I, I)));
  EXPECT_TRUE(MatricesApproximatelyEqual(pauliOperators2Q.at("I|X"), Eigen::kroneckerProduct(I, X)));
  EXPECT_TRUE(MatricesApproximatelyEqual(pauliOperators2Q.at("Z|I"), Eigen::kroneckerProduct(Z, I)));
  EXPECT_TRUE(MatricesApproximatelyEqual(pauliOperators2Q.at("X|Y"), Eigen::kroneckerProduct(X, Y)));
}

////////////////////////////////////////////////////////////
/// @brief Each of the 24 one-qubit and 11520 two-qubit Clifford operators, none of them a reset, has the PTM stored
///        under its label in the stabilizer dictionary.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, CliffordOperatorGenerationMatchesStabilizerPTMs) {
  const auto& singleQubitCliffords = GetSingleQubitCliffordOperators();
  EXPECT_EQ(singleQubitCliffords.size(), 24u);
  EXPECT_EQ(singleQubitCliffords.count("RX"), 0u);
  EXPECT_EQ(singleQubitCliffords.count("R_X"), 0u);

  const auto& singleQubitStabilizerPTMs = GetSingleQubitStabilizerChannelPTMs();
  for (const auto& [label, cliffordOperator] : singleQubitCliffords) {
    ASSERT_TRUE(singleQubitStabilizerPTMs.count(label))
        << "Single-qubit stabilizer PTM dictionary should contain Clifford label " << label;
    EXPECT_TRUE(MatricesApproximatelyEqual(
        ComputePauliTransferMatrix({cliffordOperator}),
        singleQubitStabilizerPTMs.at(label),
        ACCUMULATED_ROUNDING_TOLERANCE))
        << "Single-qubit Clifford PTM should match stabilizer PTM for " << label;
  }

  const auto& twoQubitCliffords = GetTwoQubitCliffordOperators();
  EXPECT_EQ(twoQubitCliffords.size(), 11520u);
  EXPECT_EQ(twoQubitCliffords.count("RXX"), 0u);
  EXPECT_EQ(twoQubitCliffords.count("R_XX"), 0u);

  const auto& twoQubitStabilizerPTMs = GetTwoQubitStabilizerChannelPTMs();
  for (const auto& [label, cliffordOperator] : twoQubitCliffords) {
    ASSERT_TRUE(twoQubitStabilizerPTMs.count(label))
        << "Two-qubit stabilizer PTM dictionary should contain Clifford label " << label;
    EXPECT_TRUE(MatricesApproximatelyEqual(
        ComputePauliTransferMatrix({cliffordOperator}),
        twoQubitStabilizerPTMs.at(label),
        ACCUMULATED_ROUNDING_TOLERANCE))
        << "Two-qubit Clifford PTM should match stabilizer PTM for " << label;
  }
}

////////////////////////////////////////////////////////////
/// @brief The 11520 two-qubit Clifford PTMs are distinct matrices with entries in {-1, 0, 1}, H|H applies H to both
///        qubits, and the set is closed under conjugation by a Hadamard on one qubit.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, TwoQubitCliffordOperatorsAreUniqueAndClosedUnderLocalHadamard) {
  const auto& twoQubitCliffords = GetTwoQubitCliffordOperators();
  const auto& twoQubitStabilizerPTMs = GetTwoQubitStabilizerChannelPTMs();

  const Eigen::MatrixXcd expectedHH = Eigen::kroneckerProduct(H, H).eval();
  EXPECT_TRUE(MatricesApproximatelyEqual(
      twoQubitStabilizerPTMs.at("H|H"), ComputePauliTransferMatrix({expectedHH}), ACCUMULATED_ROUNDING_TOLERANCE))
      << "H|H must apply H to both targets.";

  const auto CanonicalizePTM = [](const Eigen::MatrixXd& ptm) {
    std::string key;
    key.resize(ptm.size());
    for (Eigen::Index index = 0; index < ptm.size(); ++index) {
      const long roundedEntry = std::lround(ptm(index));
      EXPECT_NEAR(ptm(index), static_cast<double>(roundedEntry), ACCUMULATED_ROUNDING_TOLERANCE);
      EXPECT_GE(roundedEntry, -1);
      EXPECT_LE(roundedEntry, 1);
      key[index] = static_cast<char>(roundedEntry + 1);
    }
    return key;
  };

  std::unordered_set<std::string> uniqueCliffordPTMs;
  uniqueCliffordPTMs.reserve(twoQubitCliffords.size());
  for (const auto& [label, _] : twoQubitCliffords) {
    uniqueCliffordPTMs.insert(CanonicalizePTM(twoQubitStabilizerPTMs.at(label)));
  }
  EXPECT_EQ(uniqueCliffordPTMs.size(), 11520u) << "Every two-qubit Clifford label must identify a distinct channel.";

  const Eigen::MatrixXd localHadamardPTM = ComputePauliTransferMatrix({Eigen::kroneckerProduct(I, H).eval()});
  for (const auto& [label, _] : twoQubitCliffords) {
    const Eigen::MatrixXd& cliffordPTM = twoQubitStabilizerPTMs.at(label);
    const Eigen::MatrixXd conjugatedPTM = localHadamardPTM * cliffordPTM * localHadamardPTM.transpose();
    EXPECT_TRUE(uniqueCliffordPTMs.contains(CanonicalizePTM(conjugatedPTM)))
        << "Two-qubit Clifford dictionary is not closed under local-H conjugation for " << label;
  }
}

////////////////////////////////////////////////////////////
/// @brief The scaled lowering operator decomposes exactly into (X + iY)/sqrt(2) with unit Pauli weight and is rebuilt
///        from those coefficients.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, PauliOperatorDecompositionIsExact) {
  Eigen::MatrixXcd lowering = std::sqrt(2.0) * (Eigen::MatrixXcd(2, 2) << 0.0, 1.0, 0.0, 0.0).finished();
  const auto [pauliDecomposition, operatorWeight] = DecomposeOperatorInPauliBasis(lowering);

  EXPECT_NEAR(operatorWeight, 1.0, ROUNDING_TOLERANCE)
      << "Tr(A^dagger A)/d for this operator should be unity (Frobenius norm squared equals d).";
  EXPECT_EQ(pauliDecomposition.size(), 2u);
  ASSERT_TRUE(pauliDecomposition.count("X"));
  ASSERT_TRUE(pauliDecomposition.count("Y"));
  EXPECT_TRUE(
      ComplexApproximatelyEqual(pauliDecomposition.at("X"), 1.0 / std::sqrt(2.0), ACCUMULATED_ROUNDING_TOLERANCE));
  EXPECT_TRUE(ComplexApproximatelyEqual(
      pauliDecomposition.at("Y"), std::complex<double>(0.0, 1.0 / std::sqrt(2.0)), ACCUMULATED_ROUNDING_TOLERANCE));

  auto reconstructed = ReconstructOperator(pauliDecomposition, GetPauliOperators(1), 2);
  EXPECT_TRUE(MatricesApproximatelyEqual(reconstructed, lowering, ACCUMULATED_ROUNDING_TOLERANCE))
      << "Pauli decomposition should reconstruct the target operator exactly";
}

////////////////////////////////////////////////////////////
/// @brief The Clifford-basis decomposition of the non-Clifford lowering operator has unit weight and rebuilds the
///        operator.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, CliffordOperatorDecompositionReconstructsNonCliffordOperator) {
  Eigen::MatrixXcd lowering = std::sqrt(2.0) * (Eigen::MatrixXcd(2, 2) << 0.0, 1.0, 0.0, 0.0).finished();
  const auto [cliffordDecomposition, operatorWeight] =
      DecomposeOperatorInCliffordBasis(lowering, CLIFFORD_COEFFICIENT_CUTOFF, CLIFFORD_SOLVER_TOLERANCE);
  EXPECT_NEAR(operatorWeight, 1.0, ACCUMULATED_ROUNDING_TOLERANCE);
  const auto& cliffordDictionary = GetSingleQubitCliffordOperators();

  EXPECT_FALSE(cliffordDecomposition.empty()) << "Clifford decomposition should contain nonzero coefficients";
  auto reconstructed = ReconstructOperator(cliffordDecomposition, cliffordDictionary, 2);
  EXPECT_TRUE(MatricesApproximatelyEqual(reconstructed, lowering, CLIFFORD_DECOMPOSITION_TOLERANCE))
      << "Clifford decomposition should reconstruct a non-Clifford operator";
}

////////////////////////////////////////////////////////////
/// @brief The Clifford-basis decomposition of H is H itself, with coefficient one and unit L1 norm.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, CliffordOperatorDecompositionPrefersExistingDictionaryElement) {
  const auto [cliffordDecomposition, operatorWeight] =
      DecomposeOperatorInCliffordBasis(H, CLIFFORD_COEFFICIENT_CUTOFF, CLIFFORD_SOLVER_TOLERANCE);
  EXPECT_NEAR(operatorWeight, 1.0, ROUNDING_TOLERANCE);
  auto reconstructed = ReconstructOperator(cliffordDecomposition, GetSingleQubitCliffordOperators(), 2);

  EXPECT_TRUE(MatricesApproximatelyEqual(reconstructed, H, CLIFFORD_SOLVER_TOLERANCE));
  EXPECT_NEAR(L1Magnitude(cliffordDecomposition), 1.0, CLIFFORD_DECOMPOSITION_TOLERANCE)
      << "A Clifford basis element should admit a unit L1 decomposition";
  ASSERT_TRUE(cliffordDecomposition.count("H"));
  EXPECT_TRUE(ComplexApproximatelyEqual(cliffordDecomposition.at("H"), 1.0, CLIFFORD_DECOMPOSITION_TOLERANCE));
}

////////////////////////////////////////////////////////////
/// @brief The Pauli-basis and Clifford-basis weights of each fixture channel's Kraus operators sum to one.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, KrausOperatorWeightsFromDecompositionSumToUnity) {
  auto SumPauliWeights = [](const std::vector<Eigen::MatrixXcd>& krausOperators) {
    double total = 0.0;
    for (const auto& krausOperator : krausOperators) {
      total += DecomposeOperatorInPauliBasis(krausOperator).second;
    }
    return total;
  };
  auto SumCliffordWeights = [](const std::vector<Eigen::MatrixXcd>& krausOperators) {
    double total = 0.0;
    for (const auto& krausOperator : krausOperators) {
      total += DecomposeOperatorInCliffordBasis(krausOperator, CLIFFORD_COEFFICIENT_CUTOFF, CLIFFORD_SOLVER_TOLERANCE)
                   .second;
    }
    return total;
  };

  EXPECT_NEAR(SumPauliWeights(identityKraus), 1.0, ROUNDING_TOLERANCE);
  EXPECT_NEAR(SumPauliWeights(depolarizingKraus), 1.0, ROUNDING_TOLERANCE);
  EXPECT_NEAR(SumPauliWeights(amplitudeDampingKraus), 1.0, ROUNDING_TOLERANCE);
  EXPECT_NEAR(SumPauliWeights(customKraus), 1.0, ROUNDING_TOLERANCE);

  EXPECT_NEAR(SumCliffordWeights(identityKraus), 1.0, CLIFFORD_SOLVER_TOLERANCE);
  EXPECT_NEAR(SumCliffordWeights(depolarizingKraus), 1.0, CLIFFORD_DECOMPOSITION_TOLERANCE);
  EXPECT_NEAR(SumCliffordWeights(amplitudeDampingKraus), 1.0, CLIFFORD_DECOMPOSITION_TOLERANCE);
  EXPECT_NEAR(SumCliffordWeights(customKraus), 1.0, CLIFFORD_DECOMPOSITION_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Kraus decompositions in the Pauli and Clifford bases keep the operator order, give each operator a unit
///        coefficient on its basis element with weights 1 - p, 0 and p, and map the zero operator to an empty
///        decomposition.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, KrausOperatorDecompositionNormalizesAndPreservesOrder) {
  const double p = 0.2;
  std::vector<Eigen::MatrixXcd> krausOperators = {
      std::sqrt(1.0 - p) * I, Eigen::MatrixXcd::Zero(2, 2), std::sqrt(p) * X};

  auto pauliDecompositions = DecomposeKrausOperators(krausOperators, "Pauli");
  ASSERT_EQ(pauliDecompositions.size(), krausOperators.size());
  ASSERT_TRUE(pauliDecompositions[0].first.count("I"));
  ASSERT_TRUE(pauliDecompositions[2].first.count("X"));
  EXPECT_TRUE(ComplexApproximatelyEqual(pauliDecompositions[0].first.at("I"), 1.0, ACCUMULATED_ROUNDING_TOLERANCE));
  EXPECT_TRUE(ComplexApproximatelyEqual(pauliDecompositions[2].first.at("X"), 1.0, ACCUMULATED_ROUNDING_TOLERANCE));
  EXPECT_NEAR(pauliDecompositions[0].second, 1.0 - p, ROUNDING_TOLERANCE);
  EXPECT_NEAR(pauliDecompositions[1].second, 0.0, ZERO_WEIGHT_TOLERANCE);
  EXPECT_NEAR(pauliDecompositions[2].second, p, ROUNDING_TOLERANCE);
  EXPECT_NEAR(
      pauliDecompositions[0].second + pauliDecompositions[1].second + pauliDecompositions[2].second,
      1.0,
      ROUNDING_TOLERANCE);
  EXPECT_TRUE(pauliDecompositions[1].first.empty()) << "Zero Kraus operators should map to empty decompositions";

  auto cliffordDecompositions = DecomposeKrausOperators(krausOperators, "Clifford");
  ASSERT_EQ(cliffordDecompositions.size(), krausOperators.size());
  ASSERT_TRUE(cliffordDecompositions[0].first.count("I"));
  ASSERT_TRUE(cliffordDecompositions[2].first.count("X"));
  EXPECT_TRUE(
      ComplexApproximatelyEqual(cliffordDecompositions[0].first.at("I"), 1.0, CLIFFORD_DECOMPOSITION_TOLERANCE));
  EXPECT_TRUE(
      ComplexApproximatelyEqual(cliffordDecompositions[2].first.at("X"), 1.0, CLIFFORD_DECOMPOSITION_TOLERANCE));
  EXPECT_NEAR(cliffordDecompositions[0].second, 1.0 - p, ROUNDING_TOLERANCE);
  EXPECT_NEAR(cliffordDecompositions[1].second, 0.0, ZERO_WEIGHT_TOLERANCE);
  EXPECT_NEAR(cliffordDecompositions[2].second, p, ROUNDING_TOLERANCE);
  EXPECT_TRUE(cliffordDecompositions[1].first.empty());
}

////////////////////////////////////////////////////////////
/// @brief Each amplitude-damping Kraus operator divided by the square root of its weight Tr(K^dagger K)/2 is rebuilt
///        from its Clifford-basis decomposition, which reports that weight.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, KrausOperatorCliffordDecompositionReconstructsAmplitudeDampingFactors) {
  auto cliffordDecompositions = DecomposeKrausOperators(
      amplitudeDampingKraus, "Clifford", CLIFFORD_COEFFICIENT_CUTOFF, CLIFFORD_SOLVER_TOLERANCE);
  const auto& cliffordDictionary = GetSingleQubitCliffordOperators();
  ASSERT_EQ(cliffordDecompositions.size(), amplitudeDampingKraus.size());

  for (std::size_t i = 0; i < amplitudeDampingKraus.size(); ++i) {
    const double normalizedWeight = amplitudeDampingKraus[i].squaredNorm() / 2.0;
    ASSERT_GT(normalizedWeight, 0.0);
    EXPECT_NEAR(cliffordDecompositions[i].second, normalizedWeight, ROUNDING_TOLERANCE)
        << "Returned Kraus weight should match Tr(K^dagger K)/d.";
    auto reconstructed = ReconstructOperator(cliffordDecompositions[i].first, cliffordDictionary, 2);
    auto normalizedOperator = amplitudeDampingKraus[i] / std::sqrt(normalizedWeight);
    EXPECT_TRUE(MatricesApproximatelyEqual(reconstructed, normalizedOperator, CLIFFORD_DECOMPOSITION_TOLERANCE))
        << "Normalized amplitude damping Kraus operator " << i
        << " should be reconstructed from its Clifford decomposition";
  }
}

////////////////////////////////////////////////////////////
/// @brief Kraus decomposition rejects an unknown basis name.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, KrausOperatorDecompositionRejectsInvalidBasisType) {
  EXPECT_THROW(DecomposeKrausOperators(identityKraus, "NotABasis"), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Applying a channel through its Kraus operators or through its PTM gives the same result for several
/// one- and two-qubit channels and input states.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ChannelApplicationConsistency) {
  auto identityPTM = ComputePauliTransferMatrix(identityKraus);
  auto depolarizingPTM = ComputePauliTransferMatrix(depolarizingKraus);
  auto amplitudeDampingPTM = ComputePauliTransferMatrix(amplitudeDampingKraus);

  std::vector<Eigen::MatrixXcd> singleQubitStates = {rho0, rho1, rhoPlus, rhoPlusI, rhoMixed};
  std::vector<std::string> stateNames = {"|0⟩", "|1⟩", "|+⟩", "|+i⟩", "mixed"};

  for (std::size_t i = 0; i < singleQubitStates.size(); ++i) {
    auto krausResult = ApplyChannel(identityKraus, singleQubitStates[i]);
    auto ptmResult = ApplyChannel(identityPTM, singleQubitStates[i]);
    EXPECT_TRUE(MatricesApproximatelyEqual(krausResult, ptmResult, ACCUMULATED_ROUNDING_TOLERANCE))
        << "Identity channel should produce identical results for " << stateNames[i];
  }

  for (std::size_t i = 0; i < singleQubitStates.size(); ++i) {
    auto krausResult = ApplyChannel(depolarizingKraus, singleQubitStates[i]);
    auto ptmResult = ApplyChannel(depolarizingPTM, singleQubitStates[i]);
    EXPECT_TRUE(MatricesApproximatelyEqual(krausResult, ptmResult, ACCUMULATED_ROUNDING_TOLERANCE))
        << "Depolarizing channel should produce identical results for " << stateNames[i];
  }

  for (std::size_t i = 0; i < singleQubitStates.size(); ++i) {
    auto krausResult = ApplyChannel(amplitudeDampingKraus, singleQubitStates[i]);
    auto ptmResult = ApplyChannel(amplitudeDampingPTM, singleQubitStates[i]);
    EXPECT_TRUE(MatricesApproximatelyEqual(krausResult, ptmResult, ACCUMULATED_ROUNDING_TOLERANCE))
        << "Amplitude damping channel should produce identical results for " << stateNames[i];
  }

  auto identityKraus2Qubit = ExtendChannel(identityKraus, 2);
  auto depolarizingKraus2Qubit = ExtendChannel(depolarizingKraus, 2);
  auto amplitudeDampingKraus2Qubit = ExtendChannel(amplitudeDampingKraus, 2);

  auto identityPTM2Qubit = ExtendChannel(identityPTM, 2);
  auto depolarizingPTM2Qubit = ExtendChannel(depolarizingPTM, 2);
  auto amplitudeDampingPTM2Qubit = ExtendChannel(amplitudeDampingPTM, 2);

  Eigen::MatrixXcd rho00 = Eigen::MatrixXcd::Zero(4, 4);
  rho00(0, 0) = 1.0;

  Eigen::MatrixXcd rho01 = Eigen::MatrixXcd::Zero(4, 4);
  rho01(1, 1) = 1.0;

  Eigen::MatrixXcd rho10 = Eigen::MatrixXcd::Zero(4, 4);
  rho10(2, 2) = 1.0;

  Eigen::MatrixXcd rho11 = Eigen::MatrixXcd::Zero(4, 4);
  rho11(3, 3) = 1.0;

  Eigen::MatrixXcd rhoPlusPlus = Eigen::MatrixXcd::Zero(4, 4);
  rhoPlusPlus(0, 0) = 0.25;
  rhoPlusPlus(0, 1) = 0.25;
  rhoPlusPlus(0, 2) = 0.25;
  rhoPlusPlus(0, 3) = 0.25;
  rhoPlusPlus(1, 0) = 0.25;
  rhoPlusPlus(1, 1) = 0.25;
  rhoPlusPlus(1, 2) = 0.25;
  rhoPlusPlus(1, 3) = 0.25;
  rhoPlusPlus(2, 0) = 0.25;
  rhoPlusPlus(2, 1) = 0.25;
  rhoPlusPlus(2, 2) = 0.25;
  rhoPlusPlus(2, 3) = 0.25;
  rhoPlusPlus(3, 0) = 0.25;
  rhoPlusPlus(3, 1) = 0.25;
  rhoPlusPlus(3, 2) = 0.25;
  rhoPlusPlus(3, 3) = 0.25;

  std::vector<Eigen::MatrixXcd> twoQubitStates = {rho00, rho01, rho10, rho11, rhoPlusPlus};
  std::vector<std::string> twoQubitStateNames = {"|00⟩", "|01⟩", "|10⟩", "|11⟩", "|+⟩|+⟩"};

  for (std::size_t i = 0; i < twoQubitStates.size(); ++i) {
    auto krausResult = ApplyChannel(identityKraus2Qubit, twoQubitStates[i]);
    auto ptmResult = ApplyChannel(identityPTM2Qubit, twoQubitStates[i]);
    EXPECT_TRUE(MatricesApproximatelyEqual(krausResult, ptmResult, ACCUMULATED_ROUNDING_TOLERANCE))
        << "2-qubit identity channel should produce identical results for " << twoQubitStateNames[i];
  }

  for (std::size_t i = 0; i < twoQubitStates.size(); ++i) {
    auto krausResult = ApplyChannel(depolarizingKraus2Qubit, twoQubitStates[i]);
    auto ptmResult = ApplyChannel(depolarizingPTM2Qubit, twoQubitStates[i]);
    EXPECT_TRUE(MatricesApproximatelyEqual(krausResult, ptmResult, ACCUMULATED_ROUNDING_TOLERANCE))
        << "2-qubit depolarizing channel should produce identical results for " << twoQubitStateNames[i];
  }

  for (std::size_t i = 0; i < twoQubitStates.size(); ++i) {
    auto krausResult = ApplyChannel(amplitudeDampingKraus2Qubit, twoQubitStates[i]);
    auto ptmResult = ApplyChannel(amplitudeDampingPTM2Qubit, twoQubitStates[i]);
    EXPECT_TRUE(MatricesApproximatelyEqual(krausResult, ptmResult, ACCUMULATED_ROUNDING_TOLERANCE))
        << "2-qubit amplitude damping channel should produce identical results for " << twoQubitStateNames[i];
  }

  auto result1Kraus = ApplyChannel(depolarizingKraus, rho0);
  auto result2Kraus = ApplyChannel(depolarizingKraus, rho1);
  auto resultMixedKraus = ApplyChannel(depolarizingKraus, rhoMixed);
  auto expectedMixedKraus = 0.7 * result1Kraus + 0.3 * result2Kraus;
  EXPECT_TRUE(MatricesApproximatelyEqual(resultMixedKraus, expectedMixedKraus, ACCUMULATED_ROUNDING_TOLERANCE))
      << "Kraus channel application should be linear";

  auto result1PTM = ApplyChannel(depolarizingPTM, rho0);
  auto result2PTM = ApplyChannel(depolarizingPTM, rho1);
  auto resultMixedPTM = ApplyChannel(depolarizingPTM, rhoMixed);
  auto expectedMixedPTM = 0.7 * result1PTM + 0.3 * result2PTM;
  EXPECT_TRUE(MatricesApproximatelyEqual(resultMixedPTM, expectedMixedPTM, ACCUMULATED_ROUNDING_TOLERANCE))
      << "PTM channel application should be linear";

  EXPECT_TRUE(MatricesApproximatelyEqual(resultMixedKraus, resultMixedPTM, ACCUMULATED_ROUNDING_TOLERANCE))
      << "Both Kraus and PTM should give identical linear results";
}

////////////////////////////////////////////////////////////
/// @brief Extended identity, depolarizing and damping channels have two-qubit sizes, the identity also a three-qubit
/// size, and the extended damping Kraus operators and PTM agree.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ChannelExtension) {
  auto identityPTM = ComputePauliTransferMatrix(identityKraus);
  auto extendedPTM = ExtendChannel(identityPTM, 2);
  EXPECT_EQ(extendedPTM.rows(), 16) << "Extended PTM should be 16x16 for 2 qubits";
  EXPECT_EQ(extendedPTM.cols(), 16) << "Extended PTM should be 16x16 for 2 qubits";

  auto depolarizingPTM = ComputePauliTransferMatrix(depolarizingKraus);
  auto extendedDepolarizingPTM = ExtendChannel(depolarizingPTM, 2);
  EXPECT_EQ(extendedDepolarizingPTM.rows(), 16) << "Extended depolarizing PTM should be 16x16 for 2 qubits";
  EXPECT_EQ(extendedDepolarizingPTM.cols(), 16) << "Extended depolarizing PTM should be 16x16 for 2 qubits";

  auto extended3QubitPTM = ExtendChannel(identityPTM, 3);
  EXPECT_EQ(extended3QubitPTM.rows(), 64) << "Extended PTM should be 64x64 for 3 qubits";
  EXPECT_EQ(extended3QubitPTM.cols(), 64) << "Extended PTM should be 64x64 for 3 qubits";

  auto extendedKraus = ExtendChannel(identityKraus, 2);
  EXPECT_EQ(extendedKraus.size(), 1) << "Extended identity Kraus should have 1 operator";
  EXPECT_EQ(extendedKraus[0].rows(), 4) << "Extended Kraus operator should be 4x4 for 2 qubits";
  EXPECT_EQ(extendedKraus[0].cols(), 4) << "Extended Kraus operator should be 4x4 for 2 qubits";

  auto amplitudeDampingPTM = ComputePauliTransferMatrix(amplitudeDampingKraus);
  auto extendedAmplitudeDampingPTM = ExtendChannel(amplitudeDampingPTM, 2);
  EXPECT_EQ(extendedAmplitudeDampingPTM.rows(), 16) << "Extended amplitude damping PTM should be 16x16 for 2 qubits";
  EXPECT_EQ(extendedAmplitudeDampingPTM.cols(), 16) << "Extended amplitude damping PTM should be 16x16 for 2 qubits";

  auto extendedAmplitudeDampingKraus = ExtendChannel(amplitudeDampingKraus, 2);
  EXPECT_EQ(extendedAmplitudeDampingKraus.size(), amplitudeDampingKraus.size() * amplitudeDampingKraus.size())
      << "Extended amplitude damping Kraus should have correct number of operators for 2 qubits";

  auto extendedAmplitudeDampingKrausPTM = ComputePauliTransferMatrix(extendedAmplitudeDampingKraus);
  EXPECT_TRUE(MatricesApproximatelyEqual(extendedAmplitudeDampingPTM, extendedAmplitudeDampingKrausPTM))
      << "Extended amplitude damping PTM and Kraus PTM should match";
}

////////////////////////////////////////////////////////////
/// @brief The identity PTM is the identity matrix; depolarizing and damping PTMs are 4x4 and the depolarizing entries
/// are finite.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, PTMComputationFromKraus) {
  auto identityPTM = ComputePauliTransferMatrix(identityKraus);
  Eigen::MatrixXd expectedIdentity = Eigen::MatrixXd::Identity(4, 4);
  EXPECT_TRUE(MatricesApproximatelyEqual(identityPTM, expectedIdentity))
      << "Identity channel PTM should be identity matrix";

  auto depolarizingPTM = ComputePauliTransferMatrix(depolarizingKraus);
  EXPECT_EQ(depolarizingPTM.rows(), 4) << "Depolarizing PTM should be 4x4";
  EXPECT_EQ(depolarizingPTM.cols(), 4) << "Depolarizing PTM should be 4x4";

  for (Eigen::Index i = 0; i < depolarizingPTM.rows(); ++i) {
    for (Eigen::Index j = 0; j < depolarizingPTM.cols(); ++j) {
      EXPECT_TRUE(std::isfinite(depolarizingPTM(i, j))) << "PTM elements should be finite";
    }
  }

  auto amplitudeDampingPTM = ComputePauliTransferMatrix(amplitudeDampingKraus);
  EXPECT_EQ(amplitudeDampingPTM.rows(), 4) << "Amplitude damping PTM should be 4x4";
  EXPECT_EQ(amplitudeDampingPTM.cols(), 4) << "Amplitude damping PTM should be 4x4";
}

////////////////////////////////////////////////////////////
/// @brief Identity and depolarizing Choi matrices have the expected size and no negative eigenvalues; identity Choi
/// matrices have unit trace.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ChoiConstructionFromKraus) {
  auto identityChoi = ConstructChoiFromKraus(identityKraus);
  EXPECT_EQ(identityChoi.rows(), 4) << "Single qubit Choi matrix should be 4x4";
  EXPECT_EQ(identityChoi.cols(), 4) << "Single qubit Choi matrix should be 4x4";
  EXPECT_EQ(identityChoi.trace().real(), 1.0) << "Single qubit Choi matrix should be normalized";

  auto identity2QubitChoi = ConstructChoiFromKraus(ExtendChannel(identityKraus, 2));
  EXPECT_EQ(identity2QubitChoi.rows(), 16) << "2-qubit Choi matrix should be 16x16";
  EXPECT_EQ(identity2QubitChoi.cols(), 16) << "2-qubit Choi matrix should be 16x16";
  EXPECT_EQ(identity2QubitChoi.trace().real(), 1.0) << "2-qubit Choi matrix should be normalized";

  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> solver(identityChoi);
  for (Eigen::Index i = 0; i < solver.eigenvalues().size(); ++i) {
    EXPECT_GE(solver.eigenvalues()(i), -ACCUMULATED_ROUNDING_TOLERANCE)
        << "Choi matrix should be positive semidefinite";
  }

  auto depolarizingChoi = ConstructChoiFromKraus(depolarizingKraus);
  EXPECT_EQ(depolarizingChoi.rows(), 4) << "Depolarizing Choi matrix should be 4x4";
  EXPECT_EQ(depolarizingChoi.cols(), 4) << "Depolarizing Choi matrix should be 4x4";

  solver.compute(depolarizingChoi);
  for (Eigen::Index i = 0; i < solver.eigenvalues().size(); ++i) {
    EXPECT_GE(solver.eigenvalues()(i), -ACCUMULATED_ROUNDING_TOLERANCE)
        << "Choi matrix should be positive semidefinite";
  }
}

////////////////////////////////////////////////////////////
/// @brief Choi matrices built from PTMs match those built from Kraus operators for the one- and two-qubit identity and
/// the one-qubit depolarizing channel.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ChoiConstructionFromPTM) {
  auto identityPTM = ComputePauliTransferMatrix(identityKraus);
  auto identityChoiFromPTM = ConstructChoiFromPTM(identityPTM);
  auto identityChoiFromKraus = ConstructChoiFromKraus(identityKraus);

  EXPECT_TRUE(MatricesApproximatelyEqual(identityChoiFromPTM, identityChoiFromKraus))
      << "Choi matrices from PTM and Kraus should match for identity channel";
  EXPECT_EQ(identityChoiFromPTM.trace().real(), 1.0) << "Identity Choi matrix should be normalized";

  auto identity2QubitChoiFromPTM = ConstructChoiFromPTM(ExtendChannel(identityPTM, 2));
  auto identity2QubitChoiFromKraus = ConstructChoiFromKraus(ExtendChannel(identityKraus, 2));
  EXPECT_TRUE(MatricesApproximatelyEqual(identity2QubitChoiFromPTM, identity2QubitChoiFromKraus))
      << "Choi matrices from PTM and Kraus should match for 2-qubit identity channel";
  EXPECT_EQ(identity2QubitChoiFromPTM.trace().real(), 1.0) << "2-qubit Identity Choi matrix should be normalized";

  auto depolarizingPTM = ComputePauliTransferMatrix(depolarizingKraus);
  auto depolarizingChoiFromPTM = ConstructChoiFromPTM(depolarizingPTM);
  auto depolarizingChoiFromKraus = ConstructChoiFromKraus(depolarizingKraus);

  EXPECT_TRUE(MatricesApproximatelyEqual(depolarizingChoiFromPTM, depolarizingChoiFromKraus))
      << "Choi matrices from PTM and Kraus should match for depolarizing channel";
}

////////////////////////////////////////////////////////////
/// @brief PTMs built from Choi matrices match Kraus-derived PTMs for identity and depolarizing channels.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, PTMConstructionFromChoi) {
  auto identityChoi = ConstructChoiFromKraus(identityKraus);
  auto identityPTMFromChoi = ConstructPTMFromChoi(identityChoi);
  auto identityPTMFromKraus = ComputePauliTransferMatrix(identityKraus);

  EXPECT_TRUE(MatricesApproximatelyEqual(identityPTMFromChoi, identityPTMFromKraus))
      << "PTMs from Choi and Kraus should match for identity channel";

  auto depolarizingChoi = ConstructChoiFromKraus(depolarizingKraus);
  auto depolarizingPTMFromChoi = ConstructPTMFromChoi(depolarizingChoi);
  auto depolarizingPTMFromKraus = ComputePauliTransferMatrix(depolarizingKraus);

  EXPECT_TRUE(MatricesApproximatelyEqual(depolarizingPTMFromChoi, depolarizingPTMFromKraus))
      << "PTMs from Choi and Kraus should match for depolarizing channel";
}

////////////////////////////////////////////////////////////
/// @brief Kraus operators rebuilt from Choi matrices reproduce the identity, depolarizing and damping action on |0⟩.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, KrausReconstructionFromChoi) {
  auto identityChoi = ConstructChoiFromKraus(identityKraus);
  auto reconstructedKraus = ConstructKrausFromChoi(identityChoi);

  auto originalResult = ApplyChannel(identityKraus, rho0);
  auto reconstructedResult = ApplyChannel(reconstructedKraus, rho0);
  EXPECT_TRUE(MatricesApproximatelyEqual(originalResult, reconstructedResult))
      << "Reconstructed Kraus operators should reproduce the same channel";

  auto depolarizingChoi = ConstructChoiFromKraus(depolarizingKraus);
  auto reconstructedDepolarizingKraus = ConstructKrausFromChoi(depolarizingChoi);

  originalResult = ApplyChannel(depolarizingKraus, rho0);
  reconstructedResult = ApplyChannel(reconstructedDepolarizingKraus, rho0);
  EXPECT_TRUE(MatricesApproximatelyEqual(originalResult, reconstructedResult))
      << "Reconstructed Kraus operators should reproduce the same channel";

  auto amplitudeDampingChoi = ConstructChoiFromKraus(amplitudeDampingKraus);
  auto reconstructedAmplitudeDampingKraus = ConstructKrausFromChoi(amplitudeDampingChoi);

  originalResult = ApplyChannel(amplitudeDampingKraus, rho0);
  reconstructedResult = ApplyChannel(reconstructedAmplitudeDampingKraus, rho0);
  EXPECT_TRUE(MatricesApproximatelyEqual(originalResult, reconstructedResult))
      << "Reconstructed Kraus operators should reproduce the same channel";
}

////////////////////////////////////////////////////////////
/// @brief Converting Kraus to PTM to Choi to Kraus to Choi to PTM to Choi preserves the channel.
///
/// The PTMs agree and the Choi matrices agree; the Kraus lists may differ, because a channel has many Kraus
/// representations.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ChannelConversionSequence) {
  auto originalKraus = depolarizingKraus;

  auto ptm1 = ComputePauliTransferMatrix(originalKraus);

  auto choi1 = ConstructChoiFromPTM(ptm1);

  auto kraus2 = ConstructKrausFromChoi(choi1);

  auto choi2 = ConstructChoiFromKraus(kraus2);

  auto ptm2 = ConstructPTMFromChoi(choi2);

  auto choi3 = ConstructChoiFromPTM(ptm2);

  EXPECT_TRUE(MatricesApproximatelyEqual(ptm1, ptm2)) << "PTM matrices should be the same after conversion sequence";

  EXPECT_TRUE(MatricesApproximatelyEqual(choi1, choi2)) << "Choi matrices should be the same after conversion sequence";
  EXPECT_TRUE(MatricesApproximatelyEqual(choi1, choi3)) << "Choi matrices should be the same after conversion sequence";

  auto originalResult = ApplyChannel(originalKraus, rho0);
  auto convertedResult = ApplyChannel(ptm2, rho0);
  EXPECT_TRUE(MatricesApproximatelyEqual(originalResult, convertedResult))
      << "Channel action should be preserved through conversion sequence";

  originalResult = ApplyChannel(originalKraus, rhoPlus);
  convertedResult = ApplyChannel(ptm2, rhoPlus);
  EXPECT_TRUE(MatricesApproximatelyEqual(originalResult, convertedResult))
      << "Channel action should be preserved through conversion sequence for different states";
}

////////////////////////////////////////////////////////////
/// @brief Stabilizer PTM dictionaries hold 30 one-qubit and 11550 two-qubit entries of the right size.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, StabilizerChannelPTMGeneration) {
  const auto& singleQubitPTMs = GetSingleQubitStabilizerChannelPTMs();
  EXPECT_EQ(singleQubitPTMs.size(), 24 + 6)
      << "Should have 24 clifford and 6 reset channels in the single qubit stabilizer channels";

  for (const auto& [name, ptm] : singleQubitPTMs) {
    EXPECT_EQ(ptm.rows(), 4) << "Single qubit PTM should be 4x4 for channel: " << name;
    EXPECT_EQ(ptm.cols(), 4) << "Single qubit PTM should be 4x4 for channel: " << name;
  }

  const auto& twoQubitPTMs = GetTwoQubitStabilizerChannelPTMs();
  EXPECT_EQ(twoQubitPTMs.size(), 11520 + 30)
      << "Should have 11520 clifford and 30 reset channels in the two qubit stabilizer channels";

  for (const auto& [name, ptm] : twoQubitPTMs) {
    EXPECT_EQ(ptm.rows(), 16) << "Two qubit PTM should be 16x16 for channel: " << name;
    EXPECT_EQ(ptm.cols(), 16) << "Two qubit PTM should be 16x16 for channel: " << name;
  }

  const auto& singleQubitPTMsGeneral = GetStabilizerChannelPTMs(1);
  const auto& twoQubitPTMsGeneral = GetStabilizerChannelPTMs(2);

  EXPECT_EQ(singleQubitPTMs.size(), singleQubitPTMsGeneral.size())
      << "General function should return same number of single qubit channels";
  EXPECT_EQ(twoQubitPTMs.size(), twoQubitPTMsGeneral.size())
      << "General function should return same number of two qubit channels";
}

////////////////////////////////////////////////////////////
/// @brief PTM and Kraus worst-case infidelities agree for identity, depolarizing and two-qubit damping channels.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ChannelInfidelityCalculations) {
  auto identityPTM = ComputePauliTransferMatrix(identityKraus);
  auto identityInfidelityPTM = CalculateChannelInfidelity(identityPTM);
  auto identityInfidelityKraus = CalculateChannelInfidelity(identityKraus);
  EXPECT_NEAR(identityInfidelityPTM, identityInfidelityKraus, ACCUMULATED_ROUNDING_TOLERANCE)
      << "Identity channel infidelity should be the same for PTM and Kraus";
  EXPECT_NEAR(identityInfidelityPTM, 0.0, ACCUMULATED_ROUNDING_TOLERANCE)
      << "Identity channel should have zero infidelity";

  auto depolarizingPTM = ComputePauliTransferMatrix(depolarizingKraus);
  auto depolarizingInfidelityPTM = CalculateChannelInfidelity(depolarizingPTM);
  auto depolarizingInfidelityKraus = CalculateChannelInfidelity(depolarizingKraus);
  EXPECT_NEAR(depolarizingInfidelityPTM, depolarizingInfidelityKraus, ACCUMULATED_ROUNDING_TOLERANCE)
      << "Depolarizing channel infidelity should be the same for PTM and Kraus";
  EXPECT_GT(depolarizingInfidelityPTM, 0.0) << "Depolarizing channel should have positive infidelity";
  EXPECT_LT(depolarizingInfidelityPTM, 1.0) << "Depolarizing channel infidelity should be less than 1";

  auto ampDampInfidelity2QubitKraus = CalculateChannelInfidelity(ExtendChannel(amplitudeDampingKraus, 2));
  auto amplitudeDampingPTM = ComputePauliTransferMatrix(amplitudeDampingKraus);
  auto ampDampInfidelity2QubitPTM = CalculateChannelInfidelity(ExtendChannel(amplitudeDampingPTM, 2));
  EXPECT_NEAR(ampDampInfidelity2QubitPTM, ampDampInfidelity2QubitKraus, ACCUMULATED_ROUNDING_TOLERANCE)
      << "Amplitude damping 2-qubit channel infidelity should be the same for PTM and Kraus";
  EXPECT_GT(ampDampInfidelity2QubitPTM, 0.0) << "Amplitude damping 2-qubit channel should have positive infidelity";
  EXPECT_LT(ampDampInfidelity2QubitPTM, 1.0) << "Amplitude damping 2-qubit channel infidelity should be less than 1";
}

////////////////////////////////////////////////////////////
/// @brief Compares the pure-state objective and analytic gradient with independent density-matrix calculations.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, PureStateFidelityObjectiveAndGradient) {
  for (const std::size_t qubits : {1U, 2U}) {
    auto kraus = ExtendChannel(amplitudeDampingKraus, qubits);
    const Eigen::Index dimension = kraus.front().rows();
    Eigen::MatrixXcd fourier(dimension, dimension);
    for (Eigen::Index row = 0; row < dimension; ++row) {
      for (Eigen::Index col = 0; col < dimension; ++col) {
        fourier(row, col) =
            std::exp(std::complex<double>(0.0, 2.0 * M_PI * row * col / dimension)) / std::sqrt(dimension);
      }
    }
    for (auto& op : kraus) {
      op = (fourier * op).eval();
    }
    const auto DensityObjective = [&](const std::vector<double>& angles) {
      Eigen::VectorXcd state(dimension);
      double product = 1.0;
      for (Eigen::Index i = 0; i < dimension; ++i) {
        state(i) = product * ((i + 1 < dimension) ? std::cos(angles[i] / 4.0) : 1.0);
        if (i > 0) {
          state(i) *= std::exp(std::complex<double>(0.0, angles[dimension + i - 2]));
        }
        if (i + 1 < dimension) {
          product *= std::sin(angles[i] / 4.0);
        }
      }
      const Eigen::MatrixXcd density = state * state.adjoint();
      return (density * ApplyChannel(kraus, density)).trace().real();
    };
    for (const double origin : {0.0, 0.73, 2.0 * M_PI, -1.4, 4.0 * M_PI}) {
      std::vector<double> angles(2 * (dimension - 1), origin);
      if (origin == 0.73) {
        for (std::size_t i = 0; i < angles.size(); ++i) {
          angles[i] += 0.29 * i;
        }
      }
      std::vector<double> gradient(angles.size()), unused;
      const double value = ObjectiveChannelFidelityKraus(angles, gradient, &kraus);
      EXPECT_NEAR(value, DensityObjective(angles), OBJECTIVE_AGREEMENT_TOLERANCE);
      EXPECT_DOUBLE_EQ(value, ObjectiveChannelFidelityKraus(angles, unused, &kraus));
      constexpr double step = 1e-5;
      for (std::size_t coordinate = 0; coordinate < angles.size(); ++coordinate) {
        SCOPED_TRACE(
            ::testing::Message() << "qubits=" << qubits << " origin=" << origin << " coordinate=" << coordinate);
        auto plus = angles;
        auto minus = angles;
        plus[coordinate] += step;
        minus[coordinate] -= step;
        const double difference = (DensityObjective(plus) - DensityObjective(minus)) / (2.0 * step);
        EXPECT_TRUE(std::isfinite(gradient[coordinate]));
        EXPECT_NEAR(gradient[coordinate], difference, FINITE_DIFFERENCE_GRADIENT_TOLERANCE);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Rotations and damping of known strength from zero to 0.2 on one and two qubits have their analytic WRST
///        infidelity, also when computed from the PTM or from a reordered, phase-shifted Kraus list.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, WorstCaseInfidelityKnownChannelsAndWeakNoise) {
  const Eigen::MatrixXcd x = (Eigen::MatrixXcd(2, 2) << 0.0, 1.0, 1.0, 0.0).finished();
  const Eigen::MatrixXcd y =
      (Eigen::MatrixXcd(2, 2) << 0.0, std::complex<double>(0, -1), std::complex<double>(0, 1), 0.0).finished();
  const Eigen::MatrixXcd z = (Eigen::MatrixXcd(2, 2) << 1.0, 0.0, 0.0, -1.0).finished();
  const Eigen::MatrixXcd axis = (x + 2.0 * y + 3.0 * z) / std::sqrt(14.0);
  for (const double strength : {0.0, 1e-8, 1e-5, 1e-3, 0.2}) {
    for (const std::size_t qubits : {1U, 2U}) {
      SCOPED_TRACE(::testing::Message() << "strength=" << strength << " qubits=" << qubits);
      const Eigen::Index dimension = Eigen::Index{1} << qubits;
      const Eigen::MatrixXcd identity = Eigen::MatrixXcd::Identity(dimension, dimension);
      Eigen::MatrixXcd generator = axis;
      if (qubits == 2) {
        generator = Eigen::kroneckerProduct(axis, x).eval();
      }
      const std::vector<Eigen::MatrixXcd> rotation = {
          std::sqrt(1.0 - strength) * identity + std::complex<double>(0.0, std::sqrt(strength)) * generator};
      const double tolerance = std::max(WORST_CASE_ABSOLUTE_TOLERANCE, strength * WORST_CASE_RELATIVE_TOLERANCE);
      EXPECT_NEAR(CalculateChannelInfidelity(rotation), strength, tolerance);
      const std::vector<Eigen::MatrixXcd> damping = {
          (Eigen::MatrixXcd(2, 2) << 1.0, 0.0, 0.0, std::sqrt(1.0 - strength)).finished(),
          (Eigen::MatrixXcd(2, 2) << 0.0, std::sqrt(strength), 0.0, 0.0).finished()};
      auto extended = ExtendChannel(damping, qubits);
      const double expected = 1.0 - std::pow(1.0 - strength, qubits);
      const double calculated = CalculateChannelInfidelity(extended);
      EXPECT_NEAR(calculated, expected, tolerance);
      EXPECT_NEAR(CalculateChannelInfidelity(ComputePauliTransferMatrix(extended)), calculated, tolerance);
      std::reverse(extended.begin(), extended.end());
      for (auto& op : extended) {
        op *= std::complex<double>(0.0, 1.0);
      }
      EXPECT_NEAR(CalculateChannelInfidelity(extended), calculated, tolerance);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Rejects malformed inputs to the worst-case (WRST) infidelity calculation before the numerical search.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, WorstCaseInfidelityRejectsInvalidInputs) {
  EXPECT_THROW(CalculateChannelInfidelity(std::vector<Eigen::MatrixXcd>{}), std::invalid_argument);
  EXPECT_THROW(
      CalculateChannelInfidelity(std::vector<Eigen::MatrixXcd>{Eigen::MatrixXcd(0, 0)}), std::invalid_argument);
  EXPECT_THROW(
      CalculateChannelInfidelity(std::vector<Eigen::MatrixXcd>{Eigen::MatrixXcd::Zero(2, 3)}), std::invalid_argument);
  auto invalid = identityKraus;
  invalid.push_back(Eigen::MatrixXcd::Identity(4, 4));
  EXPECT_THROW(CalculateChannelInfidelity(invalid), std::invalid_argument);
  invalid = identityKraus;
  invalid.front()(0, 0) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(CalculateChannelInfidelity(invalid), std::invalid_argument);
  std::vector<double> wrongAngles(1);
  std::vector<double> unused;
  EXPECT_THROW(ObjectiveChannelFidelityKraus(wrongAngles, unused, &identityKraus), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief The identity channel has zero average infidelity.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, AverageChannelInfidelityIdentityIsZero) {
  EXPECT_DOUBLE_EQ(CalculateAverageChannelInfidelity(identityKraus), 0.0);
}

////////////////////////////////////////////////////////////
/// @brief The amplitude-damping average infidelity equals 1 - (d + sum_k |Tr K_k|^2) / (d (d + 1)) with d = 2.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, AverageChannelInfidelityMatchesKrausTraceFormula) {
  const double gamma = 0.1;
  const double traceNormSum =
      std::norm(std::complex<double>(1.0 + std::sqrt(1.0 - gamma), 0.0)) + std::norm(std::complex<double>(0.0, 0.0));
  const double expectedAverageInfidelity = 1.0 - ((2.0 + traceNormSum) / (2.0 * 3.0));

  EXPECT_NEAR(CalculateAverageChannelInfidelity(amplitudeDampingKraus), expectedAverageInfidelity, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Decomposition accepts first-row roundoff below 1e-10 and rejects larger deviations.
///
/// Covers both signs in every first-row entry for standard, sparse and approximate
/// decompositions. Accepted results must still reconstruct the input and normalize.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ChannelDistributionTracePreservationTolerance) {
  const auto& basis = GetStabilizerChannelPTMs(1);
  const Eigen::MatrixXd target = ComputePauliTransferMatrix(depolarizingKraus);
  const double infidelity = CalculateChannelInfidelity(target);
  for (int solver = 0; solver < 3; ++solver) {
    const auto Decompose = [&](const Eigen::MatrixXd& ptm) {
      if (solver == 0) {
        return CalculateChannelDistribution(ptm, infidelity, basis);
      }
      if (solver == 1) {
        return CalculateSparseChannelDistribution(ptm, infidelity, basis);
      }
      return CalculateSparseApproximateChannelDistribution(ptm, infidelity, 0.0, basis);
    };
    for (Eigen::Index column = 0; column < target.cols(); ++column) {
      for (const double sign : {-1.0, 1.0}) {
        SCOPED_TRACE(
            "solver=" + std::to_string(solver) + " column=" + std::to_string(column) + " sign=" + std::to_string(sign));
        Eigen::MatrixXd perturbed = target;
        perturbed(0, column) += sign * 5e-11;
        std::unordered_map<std::string, double> distribution;
        ASSERT_NO_THROW(distribution = Decompose(perturbed));
        double weightSum = 0.0;
        Eigen::MatrixXd reconstructed = Eigen::MatrixXd::Zero(4, 4);
        for (const auto& [label, weight] : distribution) {
          weightSum += weight;
          reconstructed += weight * basis.at(label);
        }
        EXPECT_NEAR(weightSum, 1.0, ACCUMULATED_ROUNDING_TOLERANCE);
        EXPECT_LT((reconstructed - perturbed).norm(), LOOSE_RECONSTRUCTION_TOLERANCE);
        perturbed = target;
        perturbed(0, column) += sign * 2e-10;
        EXPECT_THROW(Decompose(perturbed), std::invalid_argument);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Identity, depolarizing and two-qubit damping distributions sum to one and reconstruct their PTMs; the
/// depolarizing and damping sampling distributions also sum to one.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ChannelDistributionCalculations) {
  const auto& stabilizerPTMs1Q = GetStabilizerChannelPTMs(1);
  const auto& stabilizerPTMs2Q = GetStabilizerChannelPTMs(2);
  auto ReconstructPtmFromDistribution =
      [&](const Eigen::MatrixXd& expectedShape,
          const std::unordered_map<std::string, double>& dist,
          const std::unordered_map<std::string, Eigen::MatrixXd>& stabilizerPtms) -> Eigen::MatrixXd {
    Eigen::MatrixXd out = Eigen::MatrixXd::Zero(expectedShape.rows(), expectedShape.cols());
    for (const auto& [label, weight] : dist) {
      out += weight * stabilizerPtms.at(label);
    }
    return out;
  };

  auto identityPTM = ComputePauliTransferMatrix(identityKraus);
  auto distribution = CalculateChannelDistribution(identityPTM, 0.0);

  double identitySum = 0.0;
  for (const auto& [operation, weight] : distribution) {
    identitySum += weight;
  }
  EXPECT_NEAR(identitySum, 1.0, ACCUMULATED_ROUNDING_TOLERANCE) << "Identity-channel distribution should sum to 1";
  EXPECT_TRUE(MatricesApproximatelyEqual(
      identityPTM,
      ReconstructPtmFromDistribution(identityPTM, distribution, stabilizerPTMs1Q),
      DISTRIBUTION_RECONSTRUCTION_TOLERANCE))
      << "Reconstructed PTM from stabilizer distribution should match identity channel PTM";

  auto depolarizingPTM = ComputePauliTransferMatrix(depolarizingKraus);
  auto depolarizingInfidelity = CalculateChannelInfidelity(depolarizingPTM);
  auto depolarizingDistribution = CalculateChannelDistribution(depolarizingPTM, depolarizingInfidelity);

  double sum = 0.0;
  for (const auto& [operation, weight] : depolarizingDistribution) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, ACCUMULATED_ROUNDING_TOLERANCE) << "Distribution should sum to 1";
  EXPECT_TRUE(MatricesApproximatelyEqual(
      depolarizingPTM,
      ReconstructPtmFromDistribution(depolarizingPTM, depolarizingDistribution, stabilizerPTMs1Q),
      DISTRIBUTION_RECONSTRUCTION_TOLERANCE))
      << "Reconstructed PTM from stabilizer distribution should match depolarizing channel PTM";

  auto samplingDistribution = CalculateSamplingDistribution(depolarizingDistribution);

  sum = 0.0;
  for (const auto& [operation, weight] : samplingDistribution) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, ACCUMULATED_ROUNDING_TOLERANCE) << "Sampling distribution should sum to 1";

  auto amplitudeDampingPTM = ComputePauliTransferMatrix(amplitudeDampingKraus);
  auto amplitudeDamping2QubitPTM = ExtendChannel(amplitudeDampingPTM, 2);
  auto amplitudeDamping2QubitInfidelity = CalculateChannelInfidelity(amplitudeDamping2QubitPTM);
  auto amplitudeDamping2QubitDistribution =
      CalculateChannelDistribution(amplitudeDamping2QubitPTM, amplitudeDamping2QubitInfidelity);

  sum = 0.0;
  for (const auto& [operation, weight] : amplitudeDamping2QubitDistribution) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, ACCUMULATED_ROUNDING_TOLERANCE) << "Two-qubit amplitude damping distribution should sum to 1";
  EXPECT_TRUE(MatricesApproximatelyEqual(
      amplitudeDamping2QubitPTM,
      ReconstructPtmFromDistribution(amplitudeDamping2QubitPTM, amplitudeDamping2QubitDistribution, stabilizerPTMs2Q),
      LOOSE_RECONSTRUCTION_TOLERANCE))
      << "Reconstructed 2-qubit PTM from stabilizer distribution should match extended amplitude damping PTM";
  ASSERT_TRUE(amplitudeDamping2QubitDistribution.contains("I"));
  const double amplitudeDamping2QubitDistance =
      (amplitudeDamping2QubitPTM - stabilizerPTMs2Q.at("I")).norm() / std::max(1.0, stabilizerPTMs2Q.at("I").norm());
  const double amplitudeDamping2QubitNonidentityWeight = 1.0 - amplitudeDamping2QubitDistribution.at("I");
  EXPECT_GE(
      amplitudeDamping2QubitNonidentityWeight, amplitudeDamping2QubitDistance / 10.0 - ACCUMULATED_ROUNDING_TOLERANCE);
  EXPECT_LE(
      amplitudeDamping2QubitNonidentityWeight, 10.0 * amplitudeDamping2QubitDistance + ACCUMULATED_ROUNDING_TOLERANCE);

  auto amplitudeDamping2QubitSamplingDistribution = CalculateSamplingDistribution(amplitudeDamping2QubitDistribution);
  sum = 0.0;
  for (const auto& [operation, weight] : amplitudeDamping2QubitSamplingDistribution) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, ACCUMULATED_ROUNDING_TOLERANCE) << "Sampling distribution should sum to 1";
}

////////////////////////////////////////////////////////////
/// @brief The standard decomposition of a non-Clifford rotation anchors on the identity: it rebuilds the PTM, keeps
///        the identity weight below one, and puts the nonidentity weight within a factor of ten of the normalized
///        distance from the identity.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ChannelDistributionDefaultsToIdentityDominantAnchor) {
  const auto& stabilizerPTMs1Q = GetStabilizerChannelPTMs(1);
  const double rotationAngle = 0.7;
  const Eigen::MatrixXcd rotationAxis = (X + 2.0 * Y + 3.0 * Z) / std::sqrt(14.0);
  const Eigen::MatrixXcd unitary =
      std::cos(rotationAngle / 2.0) * I - std::complex<double>(0.0, 1.0) * std::sin(rotationAngle / 2.0) * rotationAxis;
  const Eigen::MatrixXd targetPTM = ComputePauliTransferMatrix({unitary});
  const double targetInfidelity = CalculateChannelInfidelity(targetPTM);

  const auto distribution = CalculateChannelDistribution(targetPTM, targetInfidelity, stabilizerPTMs1Q);
  const Eigen::MatrixXd reconstruction =
      TestChannelCalculationsReconstructFromDistribution(targetPTM, distribution, stabilizerPTMs1Q);

  EXPECT_TRUE(MatricesApproximatelyEqual(reconstruction, targetPTM, DISTRIBUTION_RECONSTRUCTION_TOLERANCE))
      << "Identity-anchored standard distribution should reconstruct the unitary channel.";
  ASSERT_TRUE(distribution.contains("I"));
  ASSERT_LT(distribution.at("I"), 1.0 - ROUNDING_TOLERANCE);

  const double dominantChannelDistance =
      (targetPTM - stabilizerPTMs1Q.at("I")).norm() / std::max(1.0, stabilizerPTMs1Q.at("I").norm());
  const double nonidentityWeight = 1.0 - distribution.at("I");
  EXPECT_GE(nonidentityWeight, dominantChannelDistance / 10.0 - ACCUMULATED_ROUNDING_TOLERANCE);
  EXPECT_LE(nonidentityWeight, 10.0 * dominantChannelDistance + ACCUMULATED_ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief The sparse decomposition of a non-Clifford rotation anchors on the identity: it rebuilds the PTM, keeps the
///        identity weight below one, and puts the nonidentity weight within a factor of ten of the normalized distance
///        from the identity.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, SparseChannelDistributionDefaultsToIdentityDominantAnchor) {
  const auto& stabilizerPTMs1Q = GetStabilizerChannelPTMs(1);
  const double rotationAngle = 0.7;
  const Eigen::MatrixXcd rotationAxis = (X + 2.0 * Y + 3.0 * Z) / std::sqrt(14.0);
  const Eigen::MatrixXcd unitary =
      std::cos(rotationAngle / 2.0) * I - std::complex<double>(0.0, 1.0) * std::sin(rotationAngle / 2.0) * rotationAxis;
  const Eigen::MatrixXd targetPTM = ComputePauliTransferMatrix({unitary});
  const double targetInfidelity = CalculateChannelInfidelity(targetPTM);

  const auto sparseDistribution = CalculateSparseChannelDistribution(targetPTM, targetInfidelity, stabilizerPTMs1Q);
  const Eigen::MatrixXd reconstruction =
      TestChannelCalculationsReconstructFromDistribution(targetPTM, sparseDistribution, stabilizerPTMs1Q);

  EXPECT_TRUE(MatricesApproximatelyEqual(reconstruction, targetPTM, DISTRIBUTION_RECONSTRUCTION_TOLERANCE))
      << "Identity-anchored sparse distribution should reconstruct the unitary channel.";
  ASSERT_TRUE(sparseDistribution.contains("I"));
  ASSERT_LT(sparseDistribution.at("I"), 1.0 - ROUNDING_TOLERANCE);

  const double dominantChannelDistance =
      (targetPTM - stabilizerPTMs1Q.at("I")).norm() / std::max(1.0, stabilizerPTMs1Q.at("I").norm());
  const double nonidentityWeight = 1.0 - sparseDistribution.at("I");
  EXPECT_GE(nonidentityWeight, dominantChannelDistance / 10.0 - ACCUMULATED_ROUNDING_TOLERANCE);
  EXPECT_LE(nonidentityWeight, 10.0 * dominantChannelDistance + ACCUMULATED_ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Exact basis endpoints bypass optimization even when identity anchoring is requested.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, SparseChannelDistributionReturnsExactBasisEndpoints) {
  const std::unordered_map<std::string, Eigen::MatrixXd> oneQubitBasis = {
      {"I", ComputePauliTransferMatrix({I})},
      {"X", ComputePauliTransferMatrix({X})},
      {"Y", ComputePauliTransferMatrix({Y})},
      {"Z", ComputePauliTransferMatrix({Z})}};

  for (const bool forceIdentityDominantChannel : {false, true}) {
    for (const std::string channelLabel : {"I", "X", "Y", "Z"}) {
      SCOPED_TRACE("label=" + channelLabel + " force_identity=" + std::to_string(forceIdentityDominantChannel));
      const double targetInfidelity = ((channelLabel == "I") ? 0.0 : 1.0);
      const auto distribution = CalculateSparseChannelDistribution(
          oneQubitBasis.at(channelLabel), targetInfidelity, oneQubitBasis, forceIdentityDominantChannel);

      ASSERT_EQ(distribution.size(), 1u);
      ASSERT_TRUE(distribution.contains(channelLabel));
      EXPECT_DOUBLE_EQ(distribution.at(channelLabel), 1.0);
    }
  }

  const Eigen::MatrixXcd identity2 = Eigen::kroneckerProduct(I, I).eval();
  const Eigen::MatrixXcd correlatedX = Eigen::kroneckerProduct(X, X).eval();
  const std::unordered_map<std::string, Eigen::MatrixXd> twoQubitBasis = {
      {"I", ComputePauliTransferMatrix({identity2})}, {"XX", ComputePauliTransferMatrix({correlatedX})}};
  const auto twoQubitDistribution =
      CalculateSparseChannelDistribution(twoQubitBasis.at("XX"), 1.0, twoQubitBasis, true);

  ASSERT_EQ(twoQubitDistribution.size(), 1u);
  ASSERT_TRUE(twoQubitDistribution.contains("XX"));
  EXPECT_DOUBLE_EQ(twoQubitDistribution.at("XX"), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief A nearby channel takes the decomposition path.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, SparseChannelDistributionDoesNotCollapseNearBasisChannel) {
  const std::unordered_map<std::string, Eigen::MatrixXd> basis = {
      {"I", ComputePauliTransferMatrix({I})},
      {"X", ComputePauliTransferMatrix({X})},
      {"Y", ComputePauliTransferMatrix({Y})},
      {"Z", ComputePauliTransferMatrix({Z})}};
  for (const double xProbability : {1e-4, 1e-9, 1e-12}) {
    SCOPED_TRACE("x_probability=" + ToScientificString(xProbability));
    const Eigen::MatrixXd targetPTM = (1.0 - xProbability) * basis.at("I") + xProbability * basis.at("X");
    const auto distribution = CalculateSparseChannelDistribution(targetPTM, xProbability, basis, true);

    EXPECT_GT(distribution.size(), 1u);
    EXPECT_TRUE(MatricesApproximatelyEqual(
        TestChannelCalculationsReconstructFromDistribution(targetPTM, distribution, basis),
        targetPTM,
        DISTRIBUTION_RECONSTRUCTION_TOLERANCE));
  }
}

////////////////////////////////////////////////////////////
/// @brief A target-relative tolerance recognizes a numerical Clifford transition.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, SparseChannelDistributionRecognizesNumericalBasisTransition) {
  const auto& basis = GetStabilizerChannelPTMs(1);
  constexpr double targetInfidelity = 0.49999999495000003;
  const double rotationAngle = 2.0 * std::asin(std::sqrt(targetInfidelity));
  const Eigen::MatrixXcd unitary =
      std::cos(rotationAngle / 2.0) * I - std::complex<double>(0.0, 1.0) * std::sin(rotationAngle / 2.0) * X;
  const Eigen::MatrixXd targetPTM = ComputePauliTransferMatrix({unitary});
  const auto distribution = CalculateSparseChannelDistribution(targetPTM, targetInfidelity, basis, true);

  ASSERT_EQ(distribution.size(), 1u);
  const Eigen::MatrixXd reconstructed =
      TestChannelCalculationsReconstructFromDistribution(targetPTM, distribution, basis);
  const double rootMeanSquaredEntryDifference =
      (targetPTM - reconstructed).norm() / std::sqrt(static_cast<double>(targetPTM.size()));
  EXPECT_LE(rootMeanSquaredEntryDifference, targetInfidelity * BASIS_TRANSITION_RELATIVE_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Standard and sparse decompositions of a 1% bit flip in an identity and X basis rebuild the PTM, sum to one,
///        and put the final nonidentity weight within a factor of ten of the distance from the identity.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, DominantProxyTermUsesFinalWeightDistanceBand) {
  std::unordered_map<std::string, Eigen::MatrixXd> basis;
  basis["I"] = ComputePauliTransferMatrix({I});
  basis["X"] = ComputePauliTransferMatrix({X});
  ASSERT_FALSE(CheckChannelsSpanChannel(basis.at("I"), {{"X", basis.at("X")}}, ACCUMULATED_ROUNDING_TOLERANCE));

  const double nonidentityWeight = 0.01;
  const Eigen::MatrixXd targetPTM = (1.0 - nonidentityWeight) * basis.at("I") + nonidentityWeight * basis.at("X");
  const double dominantChannelDistance = (targetPTM - basis.at("I")).norm() / std::max(1.0, basis.at("I").norm());

  const auto standardDistribution = CalculateChannelDistribution(targetPTM, nonidentityWeight, basis, false);
  const auto sparseDistribution = CalculateSparseChannelDistribution(targetPTM, nonidentityWeight, basis, false);

  for (const auto* distribution : {&standardDistribution, &sparseDistribution}) {
    const Eigen::MatrixXd reconstruction =
        TestChannelCalculationsReconstructFromDistribution(targetPTM, *distribution, basis);
    EXPECT_TRUE(MatricesApproximatelyEqual(reconstruction, targetPTM, DISTRIBUTION_RECONSTRUCTION_TOLERANCE));
    ASSERT_TRUE(distribution->contains("I"));
    const double finalNonidentityWeight = 1.0 - distribution->at("I");
    EXPECT_GE(finalNonidentityWeight, dominantChannelDistance / 10.0 - ACCUMULATED_ROUNDING_TOLERANCE);
    EXPECT_LE(finalNonidentityWeight, 10.0 * dominantChannelDistance + ACCUMULATED_ROUNDING_TOLERANCE);

    double weightSum = 0.0;
    for (const auto& [_, weight] : *distribution) {
      weightSum += weight;
    }
    EXPECT_NEAR(weightSum, 1.0, ACCUMULATED_ROUNDING_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief Solver recovery rejects a target outside an independent restricted basis.
///
/// An I/X basis cannot represent a Z-error component, even with signed coefficients.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, RestrictedDistributionRecoveryRejectsUnrepresentableTarget) {
  const Eigen::MatrixXd identity = ComputePauliTransferMatrix({I});
  const std::unordered_map<std::string, Eigen::MatrixXd> basis{{"I", identity}, {"X", ComputePauliTransferMatrix({X})}};
  const Eigen::MatrixXd target = 0.99 * identity + 0.01 * ComputePauliTransferMatrix({Z});
  EXPECT_THROW(CalculateChannelDistribution(target, 0.01, basis), std::runtime_error);
  EXPECT_THROW(
      CalculateRestrictedChannelDistribution(target, 0.01, {{"I", 0.99}, {"X", 0.01}}, basis), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief The standard decomposition rebuilds a signed target with gamma 0.01 and proxy L1 norm 3.2 and recovers both
///        values.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ChannelDistributionReconstructsLargeProxyL1) {
  std::unordered_map<std::string, Eigen::MatrixXd> signedBasis;
  signedBasis["I"] = ComputePauliTransferMatrix({I});
  signedBasis["X"] = ComputePauliTransferMatrix({X});
  signedBasis["Y"] = ComputePauliTransferMatrix({Y});
  const double gamma = 0.01;
  const Eigen::MatrixXd targetPTM =
      (1.0 - gamma) * signedBasis.at("I") + gamma * (2.1 * signedBasis.at("X") - 1.1 * signedBasis.at("Y"));

  const auto distribution = CalculateChannelDistribution(targetPTM, 1e-3, signedBasis);
  const Eigen::MatrixXd reconstruction =
      TestChannelCalculationsReconstructFromDistribution(targetPTM, distribution, signedBasis);

  EXPECT_TRUE(MatricesApproximatelyEqual(reconstruction, targetPTM, DISTRIBUTION_RECONSTRUCTION_TOLERANCE))
      << "Distribution should reconstruct a channel whose proxy L1 is 3.2.";
  ASSERT_TRUE(distribution.contains("I"));
  ASSERT_TRUE(distribution.contains("X"));
  ASSERT_TRUE(distribution.contains("Y"));

  const double solvedGamma = 1.0 - distribution.at("I");
  double proxyL1 = 0.0;
  for (const auto& [label, weight] : distribution) {
    if (label != "I") {
      proxyL1 += std::abs(weight) / solvedGamma;
    }
  }
  EXPECT_NEAR(solvedGamma, gamma, DISTRIBUTION_RECONSTRUCTION_TOLERANCE);
  EXPECT_NEAR(proxyL1, 3.2, SOLVED_PROXY_TOLERANCE);
  EXPECT_GT(proxyL1, 3.1);
}

////////////////////////////////////////////////////////////
/// @brief In a basis with duplicated X and Y elements, the restricted minimax decomposition rebuilds the target, gives
///        the summed proxy weights 1.3 and -0.3, keeps each weight within about half of its reference, repeats
///        exactly, and keeps the negativity under the ceiling.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, RestrictedDistributionMinimaxTracksStableReferenceAcrossDegenerateBasis) {
  std::unordered_map<std::string, Eigen::MatrixXd> basis;
  basis["I"] = ComputePauliTransferMatrix({I});
  basis["XA"] = ComputePauliTransferMatrix({X});
  basis["XB"] = basis.at("XA");
  basis["YA"] = ComputePauliTransferMatrix({Y});
  basis["YB"] = basis.at("YA");

  const double gamma = 0.01;
  const std::unordered_map<std::string, double> referenceDistribution = {
      {"I", 1.0 - gamma}, {"XA", gamma * 0.75}, {"XB", gamma * 0.45}, {"YA", -gamma * 0.12}, {"YB", -gamma * 0.08}};
  const Eigen::MatrixXd targetPTM =
      (1.0 - gamma) * basis.at("I") + gamma * (1.3 * basis.at("XA") - 0.3 * basis.at("YA"));

  const auto firstDistribution = CalculateRestrictedChannelDistribution(targetPTM, gamma, referenceDistribution, basis);
  const auto secondDistribution =
      CalculateRestrictedChannelDistribution(targetPTM, gamma, referenceDistribution, basis);

  ASSERT_EQ(firstDistribution.size(), referenceDistribution.size());
  ASSERT_EQ(secondDistribution.size(), referenceDistribution.size());
  EXPECT_TRUE(targetPTM.isApprox(
      TestChannelCalculationsReconstructFromDistribution(targetPTM, firstDistribution, basis),
      DISTRIBUTION_RECONSTRUCTION_TOLERANCE));

  const double solvedGamma = 1.0 - firstDistribution.at("I");
  EXPECT_NEAR((firstDistribution.at("XA") + firstDistribution.at("XB")) / solvedGamma, 1.3, SOLVED_PROXY_TOLERANCE);
  EXPECT_NEAR((firstDistribution.at("YA") + firstDistribution.at("YB")) / solvedGamma, -0.3, SOLVED_PROXY_TOLERANCE);
  for (const std::string label : {"XA", "XB", "YA", "YB"}) {
    const double referenceProxyWeight = referenceDistribution.at(label) / gamma;
    const double solvedProxyWeight = firstDistribution.at(label) / solvedGamma;
    EXPECT_LE(std::abs(solvedProxyWeight / referenceProxyWeight - 1.0), REFERENCE_PROXY_RATIO_BOUND);
  }

  double proxyL1 = 0.0;
  for (const auto& [label, weight] : firstDistribution) {
    EXPECT_NEAR(weight, secondDistribution.at(label), ROUNDING_TOLERANCE);
    if (label != "I") {
      proxyL1 += std::abs(weight) / solvedGamma;
    }
  }
  const double proxyNegativity = std::max(0.0, 0.5 * (proxyL1 - 1.0));
  EXPECT_LE(proxyNegativity, NEGATIVITY_CEILING_FACTOR * 0.3 + DISTRIBUTION_RECONSTRUCTION_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief The restricted minimax decomposition keeps a tiny reference Y weight nonzero and matches the target's proxy
///        ratios.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, RestrictedDistributionMinimaxPreservesTinyReferenceCoefficientRatios) {
  std::unordered_map<std::string, Eigen::MatrixXd> basis;
  basis["I"] = ComputePauliTransferMatrix({I});
  basis["X"] = ComputePauliTransferMatrix({X});
  basis["Y"] = ComputePauliTransferMatrix({Y});

  const double gamma = 0.01;
  constexpr double tinyProxyWeight = 5e-9;
  constexpr double targetTinyProxyWeight = 5e-7;
  const std::unordered_map<std::string, double> referenceDistribution = {
      {"I", 1.0 - gamma}, {"X", gamma * (1.0 - tinyProxyWeight)}, {"Y", gamma * tinyProxyWeight}};
  const Eigen::MatrixXd targetPTM = (1.0 - gamma) * basis.at("I") +
      gamma * ((1.0 - targetTinyProxyWeight) * basis.at("X") + targetTinyProxyWeight * basis.at("Y"));

  const auto distribution = CalculateRestrictedChannelDistribution(targetPTM, gamma, referenceDistribution, basis);

  ASSERT_EQ(distribution.size(), referenceDistribution.size());
  const double solvedGamma = 1.0 - distribution.at("I");
  EXPECT_GT(std::abs(distribution.at("Y")), ZERO_WEIGHT_TOLERANCE);
  EXPECT_NEAR(distribution.at("X") / solvedGamma, 1.0 - targetTinyProxyWeight, DISTRIBUTION_RECONSTRUCTION_TOLERANCE);
  EXPECT_NEAR(distribution.at("Y") / solvedGamma, targetTinyProxyWeight, DISTRIBUTION_RECONSTRUCTION_TOLERANCE);
  EXPECT_TRUE(targetPTM.isApprox(
      TestChannelCalculationsReconstructFromDistribution(targetPTM, distribution, basis),
      DISTRIBUTION_RECONSTRUCTION_TOLERANCE));
}

////////////////////////////////////////////////////////////
/// @brief The restricted minimax decomposition follows a target whose Y weight has the opposite sign from the
///        reference.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, RestrictedDistributionMinimaxAllowsTargetSignChange) {
  std::unordered_map<std::string, Eigen::MatrixXd> basis;
  basis["I"] = ComputePauliTransferMatrix({I});
  basis["X"] = ComputePauliTransferMatrix({X});
  basis["Y"] = ComputePauliTransferMatrix({Y});

  const double gamma = 0.01;
  const std::unordered_map<std::string, double> referenceDistribution = {
      {"I", 1.0 - gamma}, {"X", gamma * 1.2}, {"Y", -gamma * 0.2}};
  const Eigen::MatrixXd incompatibleTarget =
      (1.0 - gamma) * basis.at("I") + gamma * (0.8 * basis.at("X") + 0.2 * basis.at("Y"));

  const auto distribution =
      CalculateRestrictedChannelDistribution(incompatibleTarget, gamma, referenceDistribution, basis);

  const double solvedGamma = 1.0 - distribution.at("I");
  EXPECT_NEAR(distribution.at("X") / solvedGamma, 0.8, DISTRIBUTION_RECONSTRUCTION_TOLERANCE);
  EXPECT_NEAR(distribution.at("Y") / solvedGamma, 0.2, DISTRIBUTION_RECONSTRUCTION_TOLERANCE);
  EXPECT_TRUE(incompatibleTarget.isApprox(
      TestChannelCalculationsReconstructFromDistribution(incompatibleTarget, distribution, basis),
      DISTRIBUTION_RECONSTRUCTION_TOLERANCE));
}

////////////////////////////////////////////////////////////
/// @brief The sparse decomposition of a signed target keeps the identity and both signed terms, and its proxy L1 norm
///        exceeds one by at most 1.05 times the excess of the standard norm 3.2.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, SparseChannelDistributionUsesRelativeNegativityBound) {
  std::unordered_map<std::string, Eigen::MatrixXd> signedBasis;
  signedBasis["I"] = ComputePauliTransferMatrix({I});
  signedBasis["X"] = ComputePauliTransferMatrix({X});
  signedBasis["Y"] = ComputePauliTransferMatrix({Y});
  const double gamma = 0.01;
  const Eigen::MatrixXd targetPTM =
      (1.0 - gamma) * signedBasis.at("I") + gamma * (2.1 * signedBasis.at("X") - 1.1 * signedBasis.at("Y"));

  const auto standardDistribution = CalculateChannelDistribution(targetPTM, 1e-3, signedBasis);
  const auto sparseDistribution = CalculateSparseChannelDistribution(targetPTM, 1e-3, signedBasis);
  const Eigen::MatrixXd sparseReconstruction =
      TestChannelCalculationsReconstructFromDistribution(targetPTM, sparseDistribution, signedBasis);

  EXPECT_TRUE(MatricesApproximatelyEqual(sparseReconstruction, targetPTM, DISTRIBUTION_RECONSTRUCTION_TOLERANCE))
      << "Sparse proxy formulation should reconstruct the target exactly.";
  ASSERT_TRUE(sparseDistribution.contains("I"));
  ASSERT_TRUE(sparseDistribution.contains("X"));
  ASSERT_TRUE(sparseDistribution.contains("Y"));
  EXPECT_EQ(sparseDistribution.size(), 3u) << "The identity anchor and both signed proxy terms are required.";

  const auto CalculateProxyL1 = [](const std::unordered_map<std::string, double>& distribution) {
    const double solvedGamma = 1.0 - distribution.at("I");
    double proxyL1 = 0.0;
    for (const auto& [label, weight] : distribution) {
      if (label != "I") {
        proxyL1 += std::abs(weight) / solvedGamma;
      }
    }
    return proxyL1;
  };
  const double standardProxyL1 = CalculateProxyL1(standardDistribution);
  const double sparseProxyL1 = CalculateProxyL1(sparseDistribution);
  EXPECT_NEAR(standardProxyL1, 3.2, SOLVED_PROXY_TOLERANCE);
  EXPECT_GT(sparseProxyL1, 3.1);
  EXPECT_LE(sparseProxyL1, 1.0 + NEGATIVITY_CEILING_FACTOR * (standardProxyL1 - 1.0) + SOLVED_PROXY_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief PTMs, infidelities, distributions and Choi round trips stay finite and consistent at very weak and strong
/// noise.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, NumericalStability) {
  double smallP = 1e-10;
  std::vector<Eigen::MatrixXcd> smallNoiseKraus = {
      std::sqrt(1 - 3 * smallP / 4) * I,
      std::sqrt(smallP / 4) * X,
      std::sqrt(smallP / 4) * Y,
      std::sqrt(smallP / 4) * Z};

  auto smallNoisePTM = ComputePauliTransferMatrix(smallNoiseKraus);
  EXPECT_TRUE(smallNoisePTM.allFinite()) << "PTM should be finite for small noise values";

  auto smallDepolarizingInfidelity = CalculateChannelInfidelity(smallNoisePTM);
  EXPECT_GE(smallDepolarizingInfidelity, 0.0) << "Infidelity should be non-negative for small noise";
  EXPECT_LE(smallDepolarizingInfidelity, 1.0) << "Infidelity should be at most 1 for small noise";
  EXPECT_NEAR(smallDepolarizingInfidelity, 0.0, WEAK_NOISE_INFIDELITY_BOUND)
      << "Infidelity should be very small for very small noise";

  auto smallNoiseDistribution = CalculateChannelDistribution(smallNoisePTM, smallP);
  double smallNoiseSum = 0.0;
  for (const auto& [operation, weight] : smallNoiseDistribution) {
    smallNoiseSum += weight;
  }
  EXPECT_NEAR(smallNoiseSum, 1.0, ACCUMULATED_ROUNDING_TOLERANCE)
      << "Stabilizer distribution should sum to 1 for very small noise";

  double smallGamma = 1e-10;
  std::vector<Eigen::MatrixXcd> smallAmplitudeDampingKraus = {
      (Eigen::MatrixXcd(2, 2) << 1, 0, 0, std::sqrt(1 - smallGamma)).finished(),
      (Eigen::MatrixXcd(2, 2) << 0, std::sqrt(smallGamma), 0, 0).finished()};

  auto smallAmplitudeDampingPTM = ComputePauliTransferMatrix(smallAmplitudeDampingKraus);
  EXPECT_TRUE(smallAmplitudeDampingPTM.allFinite()) << "PTM should be finite for small amplitude damping";

  auto smallAmplitudeDampingInfidelity = CalculateChannelInfidelity(smallAmplitudeDampingPTM);
  EXPECT_GE(smallAmplitudeDampingInfidelity, 0.0) << "Infidelity should be non-negative for small amplitude damping";
  EXPECT_LE(smallAmplitudeDampingInfidelity, 1.0) << "Infidelity should be at most 1 for small amplitude damping";
  EXPECT_NEAR(smallAmplitudeDampingInfidelity, 0.0, WEAK_NOISE_INFIDELITY_BOUND)
      << "Infidelity should be very small for very small amplitude damping";

  auto smallAmplitudeDampingDistribution = CalculateChannelDistribution(smallAmplitudeDampingPTM, smallGamma);
  double smallAmplitudeDampingSum = 0.0;
  for (const auto& [operation, weight] : smallAmplitudeDampingDistribution) {
    smallAmplitudeDampingSum += weight;
  }
  EXPECT_NEAR(smallAmplitudeDampingSum, 1.0, ACCUMULATED_ROUNDING_TOLERANCE)
      << "Stabilizer distribution should sum to 1 for very small amplitude damping";

  double largeP = 0.99;
  std::vector<Eigen::MatrixXcd> largeNoiseKraus = {
      std::sqrt(1 - 3 * largeP / 4) * I,
      std::sqrt(largeP / 4) * X,
      std::sqrt(largeP / 4) * Y,
      std::sqrt(largeP / 4) * Z};

  auto largeNoisePTM = ComputePauliTransferMatrix(largeNoiseKraus);
  EXPECT_TRUE(largeNoisePTM.allFinite()) << "PTM should be finite for large noise values";

  auto largeNoiseInfidelity = CalculateChannelInfidelity(largeNoisePTM);
  EXPECT_GE(largeNoiseInfidelity, 0.0) << "Infidelity should be non-negative for large noise";
  EXPECT_LE(largeNoiseInfidelity, 1.0) << "Infidelity should be at most 1 for large noise";
  EXPECT_GT(largeNoiseInfidelity, 0.4) << "Infidelity should be significant for large noise";

  auto largeNoiseDistribution = CalculateChannelDistribution(largeNoisePTM, largeP);
  double largeNoiseSum = 0.0;
  for (const auto& [operation, weight] : largeNoiseDistribution) {
    largeNoiseSum += weight;
  }
  EXPECT_NEAR(largeNoiseSum, 1.0, ACCUMULATED_ROUNDING_TOLERANCE)
      << "Stabilizer distribution should sum to 1 for large noise";

  auto smallNoiseChoi = ConstructChoiFromPTM(smallNoisePTM);
  auto reconstructedSmallNoiseKraus = ConstructKrausFromChoi(smallNoiseChoi);
  auto reconstructedSmallNoisePTM = ComputePauliTransferMatrix(reconstructedSmallNoiseKraus);

  EXPECT_TRUE(
      MatricesApproximatelyEqual(smallNoisePTM, reconstructedSmallNoisePTM, DISTRIBUTION_RECONSTRUCTION_TOLERANCE))
      << "Channel conversion should be stable for small noise values";

  auto smallAmplitudeDampingChoi = ConstructChoiFromPTM(smallAmplitudeDampingPTM);
  auto reconstructedSmallAmplitudeDampingKraus = ConstructKrausFromChoi(smallAmplitudeDampingChoi);
  auto reconstructedSmallAmplitudeDampingPTM = ComputePauliTransferMatrix(reconstructedSmallAmplitudeDampingKraus);

  EXPECT_TRUE(MatricesApproximatelyEqual(
      smallAmplitudeDampingPTM, reconstructedSmallAmplitudeDampingPTM, DISTRIBUTION_RECONSTRUCTION_TOLERANCE))
      << "Channel conversion should be stable for small amplitude damping";

  double extremeSmallP = 1e-15;
  std::vector<Eigen::MatrixXcd> extremeSmallNoiseKraus = {
      std::sqrt(1 - 3 * extremeSmallP / 4) * I,
      std::sqrt(extremeSmallP / 4) * X,
      std::sqrt(extremeSmallP / 4) * Y,
      std::sqrt(extremeSmallP / 4) * Z};

  auto extremeSmallNoisePTM = ComputePauliTransferMatrix(extremeSmallNoiseKraus);
  EXPECT_TRUE(extremeSmallNoisePTM.allFinite()) << "PTM should be finite for extremely small noise values";

  auto extremeSmallNoiseInfidelity = CalculateChannelInfidelity(extremeSmallNoisePTM);
  EXPECT_GE(extremeSmallNoiseInfidelity, 0.0) << "Infidelity should be non-negative for extremely small noise";
  EXPECT_LE(extremeSmallNoiseInfidelity, ACCUMULATED_ROUNDING_TOLERANCE)
      << "Infidelity should be extremely small for extremely small noise";
}

////////////////////////////////////////////////////////////
/// @brief The stabilizer circuit layouts hold 30 one-qubit entries (24 Clifford, 6 reset) and 11550 two-qubit entries
///        (11520 Clifford, 30 reset).
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, StabilizerCircuitLayoutConstructionSizes) {
  auto oneQLayouts = ConstructStabilizerChannelCircuitLayouts(1);
  EXPECT_EQ(oneQLayouts.size(), 24 + 6) << "Single-qubit stabilizer circuit layout map should have 30 entries";

  auto twoQLayouts = ConstructStabilizerChannelCircuitLayouts(2);
  EXPECT_EQ(twoQLayouts.size(), 11520 + 30) << "Two-qubit stabilizer circuit layout map should have 11550 entries";
}

////////////////////////////////////////////////////////////
/// @brief Two-qubit Clifford matrices follow the execution order of their layouts.
///
/// Uses noncommuting local and entangling layers so reversing the circuit-product
/// order cannot pass through a coincidental commutation or global phase.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, TwoQubitCliffordMatricesFollowCircuitExecutionOrder) {
  const auto& twoQubitCliffords = GetTwoQubitCliffordOperators();
  const std::string label = "HW|HCNOTI|W";
  ASSERT_TRUE(twoQubitCliffords.contains(label));

  const Eigen::MatrixXcd beforeCnot = Eigen::kroneckerProduct(S, H).eval();
  const Eigen::MatrixXcd afterCnot = Eigen::kroneckerProduct(I, W).eval();
  const Eigen::MatrixXcd expectedOperator = afterCnot * CNOT_01 * beforeCnot;

  EXPECT_TRUE(MatricesApproximatelyEqual(
      ComputePauliTransferMatrix({twoQubitCliffords.at(label)}),
      ComputePauliTransferMatrix({expectedOperator}),
      ACCUMULATED_ROUNDING_TOLERANCE));
}

////////////////////////////////////////////////////////////
/// @brief Two-qubit layouts that apply one operation to both qubits keep both targets, qubit 0 then qubit 1, in one
///        entry of the expected cycle.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, TwoQubitLayoutsPreserveSameLabelTargets) {
  const auto layouts = ConstructStabilizerChannelCircuitLayouts(2);
  const std::vector<std::tuple<std::string, std::size_t, std::string>> repeatedLabelCases = {
      {"H|H", 0, "H"},
      {"H|HSWAPI|I", 0, "H"},
      {"I|ISWAPX|X", 1, "X"},
      {"H|HCNOTI|I", 0, "H"},
      {"I|ICNOTX|X", 1, "X"},
      {"H|HiSWAPI|I", 0, "H"},
      {"I|IiSWAPX|X", 2, "X"},
      {"RXX", 0, "RX"},
  };

  for (const auto& [layoutLabel, cycleIndex, operationLabel] : repeatedLabelCases) {
    ASSERT_TRUE(layouts.contains(layoutLabel)) << layoutLabel;
    const CircuitLayout& layout = layouts.at(layoutLabel);
    ASSERT_LT(cycleIndex, layout.size()) << layoutLabel;
    ASSERT_TRUE(layout[cycleIndex].contains(operationLabel)) << layoutLabel;
    const auto& targets = layout[cycleIndex].at(operationLabel);
    ASSERT_EQ(targets.size(), 2u) << layoutLabel;
    EXPECT_EQ(targets[0], QubitCoordinates{0}) << layoutLabel;
    EXPECT_EQ(targets[1], QubitCoordinates{1}) << layoutLabel;
  }
}

////////////////////////////////////////////////////////////
/// @brief Every stabilizer channel layout key is in the serialized fault-operation label table.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, SerializedFaultOperationLabelsCoverStabilizerCircuitLayouts) {
  const auto& labelIndexMap = GetSerializedFaultOperationLabelIndexMap();

  for (const auto& [label, layout] : GetStabilizerChannelCircuitLayouts(1)) {
    (void)(layout);
    EXPECT_TRUE(labelIndexMap.contains(label)) << "Missing 1-qubit stabilizer label in serialized table: " << label;
  }

  for (const auto& [label, layout] : GetStabilizerChannelCircuitLayouts(2)) {
    (void)(layout);
    EXPECT_TRUE(labelIndexMap.contains(label)) << "Missing 2-qubit stabilizer label in serialized table: " << label;
  }
}

////////////////////////////////////////////////////////////
/// @brief Stabilizer channel layouts place X and RZ on qubit 0, the RX of RIX on qubit 1 and the RZ of RZI on qubit 0,
///        include the two-qubit identity, and reject arity 3.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, GetStabilizerChannelCircuitLayoutsBasics) {
  {
    const CircuitLayout& layout = GetStabilizerChannelCircuitLayouts(1).at("X");
    ASSERT_FALSE(layout.empty());
    bool found = false;
    for (const auto& instr : layout) {
      if (instr.find("X") != instr.end()) {
        const auto& qubits = instr.at("X");
        ASSERT_FALSE(qubits.empty());
        EXPECT_EQ(qubits.front().size(), 1);
        EXPECT_EQ(qubits.front()[0], 0);
        found = true;
        break;
      }
    }
    EXPECT_TRUE(found) << "Expected to find X operation on qubit 0";
  }

  // Single-qubit reset op: RZ (reset to +Z)
  {
    const CircuitLayout& layout = GetStabilizerChannelCircuitLayouts(1).at("RZ");
    ASSERT_FALSE(layout.empty());
    bool found = false;
    for (const auto& instr : layout) {
      if (instr.find("RZ") != instr.end()) {
        const auto& qubits = instr.at("RZ");
        ASSERT_FALSE(qubits.empty());
        EXPECT_EQ(qubits.front().size(), 1);
        EXPECT_EQ(qubits.front()[0], 0);
        found = true;
        break;
      }
    }
    EXPECT_TRUE(found) << "Expected to find RZ reset on qubit 0";
  }

  // Two-qubit identity Clifford: "I" (may be empty or minimal; retrieval must not throw)
  EXPECT_NO_THROW({ (void)GetStabilizerChannelCircuitLayouts(2).at("I"); });

  // Two-qubit reset with identity on first and X on second: key "RIX"; op token "RX" on qubit {1}
  {
    const CircuitLayout& layout = GetStabilizerChannelCircuitLayouts(2).at("RIX");
    ASSERT_FALSE(layout.empty());
    bool found = false;
    for (const auto& instr : layout) {
      if (instr.find("RX") != instr.end()) {
        const auto& qubits = instr.at("RX");
        ASSERT_FALSE(qubits.empty());
        EXPECT_EQ(qubits.front().size(), 1);
        EXPECT_EQ(qubits.front()[0], 1);
        found = true;
        break;
      }
    }
    EXPECT_TRUE(found) << "Expected to find RX on qubit 1 for RIX";
  }

  // Two-qubit reset with Z on first and identity on second: key "RZI"; op token "RZ" on qubit {0}
  {
    const CircuitLayout& layout = GetStabilizerChannelCircuitLayouts(2).at("RZI");
    ASSERT_FALSE(layout.empty());
    bool found = false;
    for (const auto& instr : layout) {
      if (instr.find("RZ") != instr.end()) {
        const auto& qubits = instr.at("RZ");
        ASSERT_FALSE(qubits.empty());
        EXPECT_EQ(qubits.front().size(), 1);
        EXPECT_EQ(qubits.front()[0], 0);
        found = true;
        break;
      }
    }
    EXPECT_TRUE(found) << "Expected to find RZ on qubit 0 for RZI";
  }

  EXPECT_THROW({ (void)GetStabilizerChannelCircuitLayouts(3); }, std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Greenberger-Horne-Zeilinger (GHZ) preparation layouts for three and four qubits apply H to qubit 0 and then
///        doubling CNOT rounds, and qubit counts 1 and 10 are rejected.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, GetGhzCircuitLayoutStructure) {
  {
    const CircuitLayout& layout3 = GetGhzCircuitLayout(3);
    ASSERT_EQ(layout3.size(), 3u);
    EXPECT_TRUE(layout3[0].contains("H"));
    EXPECT_EQ(layout3[0].at("H").front()[0], 0);
    EXPECT_TRUE(layout3[1].contains("CNOT"));
    EXPECT_EQ(layout3[1].at("CNOT").size(), 2u);
    EXPECT_TRUE(layout3[2].contains("CNOT"));
    EXPECT_EQ(layout3[2].at("CNOT").size(), 2u);
    EXPECT_EQ(layout3[2].at("CNOT")[0][0], 0);
    EXPECT_EQ(layout3[2].at("CNOT")[1][0], 2);
  }

  {
    const CircuitLayout& layout4 = GetGhzCircuitLayout(4);
    ASSERT_EQ(layout4.size(), 3u);
    EXPECT_TRUE(layout4[2].contains("CNOT"));
    const auto& cnots = layout4[2].at("CNOT");
    ASSERT_EQ(cnots.size(), 4u);
    EXPECT_EQ(cnots[0][0], 0);
    EXPECT_EQ(cnots[1][0], 2);
    EXPECT_EQ(cnots[2][0], 1);
    EXPECT_EQ(cnots[3][0], 3);
  }

  EXPECT_THROW({ (void)GetGhzCircuitLayout(1); }, std::invalid_argument);
  EXPECT_THROW({ (void)GetGhzCircuitLayout(10); }, std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief CheckChannelsFormBasis reports whether channels span the trace-preserving PTM space; a spanning family
/// may contain linearly dependent elements.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, CheckChannelsFormBasis) {
  std::unordered_map<std::string, Eigen::MatrixXd> emptyBasis;
  EXPECT_FALSE(CheckChannelsFormBasis(emptyBasis)) << "Empty basis should not form a basis";

  const auto& singleQubitStabilizerPTMs = GetSingleQubitStabilizerChannelPTMs();
  EXPECT_TRUE(CheckChannelsFormBasis(singleQubitStabilizerPTMs))
      << "Single-qubit stabilizer channels should form a basis";

  const auto& twoQubitStabilizerPTMs = GetTwoQubitStabilizerChannelPTMs();
  EXPECT_TRUE(CheckChannelsFormBasis(twoQubitStabilizerPTMs)) << "Two-qubit stabilizer channels should form a basis";

  std::unordered_map<std::string, Eigen::MatrixXd> insufficientBasis;
  auto it = singleQubitStabilizerPTMs.begin();
  for (std::size_t i = 0; i < 3 && it != singleQubitStabilizerPTMs.end(); ++i, ++it) {
    insufficientBasis[it->first] = it->second;
  }
  EXPECT_FALSE(CheckChannelsFormBasis(insufficientBasis)) << "Insufficient number of channels should not form a basis";

  // This duplicated Pauli subset does not span the trace-preserving PTM space.
  std::unordered_map<std::string, Eigen::MatrixXd> duplicateBasis;
  duplicateBasis["I1"] = singleQubitStabilizerPTMs.at("I");
  duplicateBasis["I2"] = singleQubitStabilizerPTMs.at("I");
  duplicateBasis["X1"] = singleQubitStabilizerPTMs.at("X");
  duplicateBasis["X2"] = singleQubitStabilizerPTMs.at("X");
  duplicateBasis["Y"] = singleQubitStabilizerPTMs.at("Y");
  duplicateBasis["Z"] = singleQubitStabilizerPTMs.at("Z");
  EXPECT_FALSE(CheckChannelsFormBasis(duplicateBasis)) << "Duplicate channels should not form a basis";

  std::unordered_map<std::string, Eigen::MatrixXd> mismatchedBasis;
  mismatchedBasis["single"] = singleQubitStabilizerPTMs.at("I");
  mismatchedBasis["double"] = twoQubitStabilizerPTMs.at("I");
  EXPECT_THROW(
      { CheckChannelsFormBasis(mismatchedBasis); }, std::invalid_argument)
      << "Mismatched dimensions should throw exception";

  std::unordered_map<std::string, Eigen::MatrixXd> invalidBasis;
  invalidBasis["invalid"] = Eigen::MatrixXd::Random(3, 3);
  EXPECT_THROW(
      { CheckChannelsFormBasis(invalidBasis); }, std::invalid_argument)
      << "Non-power-of-2 dimension should throw exception";

  std::unordered_map<std::string, Eigen::MatrixXd> nonTPBasis;
  Eigen::MatrixXd nonTPChannel = singleQubitStabilizerPTMs.at("I");
  nonTPChannel(0, 0) = 0.5;  // This makes it not trace-preserving (TP)
  nonTPBasis["nonTP"] = nonTPChannel;
  EXPECT_THROW(
      { CheckChannelsFormBasis(nonTPBasis); }, std::invalid_argument)
      << "Non-trace-preserving channel should throw exception";

  // Test with another non-TP channel (non-zero off-diagonal in first row)
  std::unordered_map<std::string, Eigen::MatrixXd> nonTPBasis2;
  Eigen::MatrixXd nonTPChannel2 = singleQubitStabilizerPTMs.at("I");
  nonTPChannel2(0, 1) = 0.1;  // This makes it non-TP
  nonTPBasis2["nonTP2"] = nonTPChannel2;
  EXPECT_THROW(
      { CheckChannelsFormBasis(nonTPBasis2); }, std::invalid_argument)
      << "Non-trace-preserving channel with non-zero off-diagonal should throw exception";
}

////////////////////////////////////////////////////////////
/// @brief CheckChannelsSpanChannel accepts targets in the linear span of the given matrices, including the zero matrix
///        for an empty set and a scalar multiple of one matrix, rejects targets outside the span, and rejects
///        mismatched shapes.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, CheckChannelsSpanChannel) {
  const double tol = 1e-10;

  // Empty spanning set: only the zero matrix is spanned.
  Eigen::MatrixXd zero2 = Eigen::MatrixXd::Zero(2, 2);
  Eigen::MatrixXd eye2 = Eigen::MatrixXd::Identity(2, 2);
  std::unordered_map<std::string, Eigen::MatrixXd> empty;
  EXPECT_TRUE(CheckChannelsSpanChannel(zero2, empty, tol));
  EXPECT_FALSE(CheckChannelsSpanChannel(eye2, empty, tol));

  // 2×2 diagonal span: generators |0⟩⟨0| and |1⟩⟨1| as matrix units.
  Eigen::MatrixXd e00(2, 2);
  e00 << 1, 0, 0, 0;
  Eigen::MatrixXd e11(2, 2);
  e11 << 0, 0, 0, 1;
  std::unordered_map<std::string, Eigen::MatrixXd> diag;
  diag["e00"] = e00;
  diag["e11"] = e11;

  Eigen::MatrixXd sum = e00 + e11;
  EXPECT_TRUE(CheckChannelsSpanChannel(sum, diag, tol));

  Eigen::MatrixXd off(2, 2);
  off << 0, 1, 0, 0;
  EXPECT_FALSE(CheckChannelsSpanChannel(off, diag, tol));

  // Scalar multiple of a single generator.
  std::unordered_map<std::string, Eigen::MatrixXd> oneGen;
  oneGen["g"] = e00;
  Eigen::MatrixXd scaled = 2.7 * e00;
  EXPECT_TRUE(CheckChannelsSpanChannel(scaled, oneGen, tol));

  // Mismatched dimension between channelPTM and spanningChannelPTMs.
  std::unordered_map<std::string, Eigen::MatrixXd> mixed;
  mixed["two"] = zero2;
  mixed["four"] = Eigen::MatrixXd::Zero(4, 4);
  EXPECT_THROW({ (void)CheckChannelsSpanChannel(zero2, mixed, tol); }, std::invalid_argument);

  Eigen::MatrixXd wide(2, 3);
  wide.setZero();
  EXPECT_THROW({ (void)CheckChannelsSpanChannel(wide, diag, tol); }, std::invalid_argument);

  // Real PTM-sized case: identity channel in span of single-qubit stabilizer I and X PTMs
  // (I is in the span; use library PTMs for integration-style check).
  const auto& sq = GetSingleQubitStabilizerChannelPTMs();
  Eigen::MatrixXd iPtm = sq.at("I");
  std::unordered_map<std::string, Eigen::MatrixXd> ix;
  ix["I"] = sq.at("I");
  ix["X"] = sq.at("X");
  EXPECT_TRUE(CheckChannelsSpanChannel(iPtm, ix, tol));
}

////////////////////////////////////////////////////////////
/// @brief Validates standard full-basis decompositions over weak-noise channel families.
///
/// For representative one- and two-qubit unitary,
/// fixed-ratio nonunitary, and amplitude-damping channels, verifies:
/// - the generated PTM remains near the requested worst-case infidelity, except
///   fixed-ratio nonunitary channels, for which only finiteness is checked,
/// - identity remains the closest stabilizer channel,
/// - the standard linear program (LP) converges and reconstructs the target PTM,
/// - exact and sampling distributions are finite and normalized,
/// - the final nonidentity weight remains within a factor of ten of the
///   normalized PTM distance from the dominant channel.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, StandardChannelDistributionAcrossChannelFamiliesAndInfidelities) {
  const auto& stabilizerPTMs1Q = GetStabilizerChannelPTMs(1);
  const auto& stabilizerPTMs2Q = GetStabilizerChannelPTMs(2);
  ASSERT_EQ(stabilizerPTMs1Q.size(), 30u);
  ASSERT_EQ(stabilizerPTMs2Q.size(), 11550u);

  const std::vector<double> targetInfidelities = {1e-5, 1e-4, 1e-3, 1e-2, 1e-1};
  const std::tuple<double, double, std::size_t> noiseRange{
      targetInfidelities.front(), targetInfidelities.back(), targetInfidelities.size()};
  const std::vector<std::string> singleQubitChannelSchemes = {
      "AmplitudeDamping",
      "Unitary(X)",
      "Unitary(Y)",
      "Unitary(Z)",
      "NonunitaryWithFixedRatios(3|0)",
      "NonunitaryWithFixedRatios(3|1)",
      "NonunitaryWithFixedRatios(3|2)",
      "NonunitaryWithFixedRatios(4|3)",
      "NonunitaryWithFixedRatios(10|0)",
      "NonunitaryWithFixedRatios(10|1)"};
  const std::vector<std::string> twoQubitChannelSchemes = {
      "AmplitudeDamping",
      "AmplitudeDamping(0)",
      "AmplitudeDamping(0.25)",
      "AmplitudeDamping(0.5)",
      "AmplitudeDamping(1|0|0|0|0)",
      "AmplitudeDamping(0|1|0|0|0)",
      "AmplitudeDamping(0|0|1|0|0)",
      "AmplitudeDamping(0|0|0|1|0)",
      "AmplitudeDamping(0|0|0|0|1)",
      "AmplitudeDamping(1|1|1|1|1)",
      "AmplitudeDamping(1|2|3|4|5)",
      "Unitary(X)",
      "Unitary(Y)",
      "Unitary(Z)",
      "Unitary(X|1|0|0)",
      "Unitary(Y|0|1|0)",
      "Unitary(Z|1|1|1)",
      "NonunitaryWithFixedRatios(3|0)",
      "NonunitaryWithFixedRatios(3|1)",
      "NonunitaryWithFixedRatios(3|2)",
      "NonunitaryWithFixedRatios(4|3)",
      "NonunitaryWithFixedRatios(10|0)",
      "NonunitaryWithFixedRatios(10|1)"};

  const auto VerifyChannelSchemes = [&](const std::vector<std::string>& channelSchemes,
                                        std::size_t numQubits,
                                        const std::unordered_map<std::string, Eigen::MatrixXd>& stabilizerPTMs) {
    for (const std::string& channelScheme : channelSchemes) {
      Channel channel(channelScheme, noiseRange);
      for (const double targetInfidelity : targetInfidelities) {
        SCOPED_TRACE(
            channelScheme + ", qubits=" + std::to_string(numQubits) +
            ", infidelity=" + ToScientificString(targetInfidelity));

        const Eigen::MatrixXd channelPTM = channel().GetPauliTransferMatrix(targetInfidelity, numQubits);
        const double achievedInfidelity = CalculateChannelInfidelity(channelPTM);
        EXPECT_TRUE(std::isfinite(achievedInfidelity));
        if (!channelScheme.starts_with("NonunitaryWithFixedRatios")) {
          EXPECT_NEAR(
              achievedInfidelity,
              targetInfidelity,
              std::max(ACCUMULATED_ROUNDING_TOLERANCE, GENERATED_INFIDELITY_RELATIVE_TOLERANCE * targetInfidelity));
        }

        std::string dominantChannelLabel;
        double dominantSquaredDistance = std::numeric_limits<double>::max();
        for (const auto& [channelLabel, stabilizerPTM] : stabilizerPTMs) {
          const double squaredDistance = (channelPTM - stabilizerPTM).squaredNorm();
          if (squaredDistance < dominantSquaredDistance) {
            dominantSquaredDistance = squaredDistance;
            dominantChannelLabel = channelLabel;
          }
        }
        ASSERT_EQ(dominantChannelLabel, "I");

        std::unordered_map<std::string, double> distribution;
        try {
          distribution = CalculateChannelDistribution(channelPTM, targetInfidelity, stabilizerPTMs);
        } catch (const std::exception& error) {
          FAIL() << "Standard decomposition failed for " << channelScheme << " on " << numQubits
                 << " qubits at infidelity " << ToScientificString(targetInfidelity) << ": " << error.what();
        }
        const Eigen::MatrixXd reconstruction =
            TestChannelCalculationsReconstructFromDistribution(channelPTM, distribution, stabilizerPTMs);
        EXPECT_TRUE(MatricesApproximatelyEqual(reconstruction, channelPTM, LOOSE_RECONSTRUCTION_TOLERANCE));
        ASSERT_TRUE(distribution.contains(dominantChannelLabel));

        double distributionSum = 0.0;
        for (const auto& [_, weight] : distribution) {
          EXPECT_TRUE(std::isfinite(weight));
          distributionSum += weight;
        }
        EXPECT_NEAR(distributionSum, 1.0, DISTRIBUTION_RECONSTRUCTION_TOLERANCE);

        const double dominantChannelDistance =
            std::sqrt(dominantSquaredDistance) / std::max(1.0, stabilizerPTMs.at(dominantChannelLabel).norm());
        const double nonDominantWeight = 1.0 - distribution.at(dominantChannelLabel);
        EXPECT_GE(nonDominantWeight, dominantChannelDistance / 10.0 - DOMINANT_WEIGHT_BAND_SLACK);
        EXPECT_LE(nonDominantWeight, 10.0 * dominantChannelDistance + DOMINANT_WEIGHT_BAND_SLACK);

        const auto samplingDistribution = CalculateSamplingDistribution(distribution);
        double samplingDistributionSum = 0.0;
        for (const auto& [_, probability] : samplingDistribution) {
          EXPECT_TRUE(std::isfinite(probability));
          EXPECT_GE(probability, 0.0);
          samplingDistributionSum += probability;
        }
        EXPECT_NEAR(samplingDistributionSum, 1.0, DISTRIBUTION_RECONSTRUCTION_TOLERANCE);
      }
      std::cout << "[Passed] Standard full-basis sweep for " << channelScheme << " on " << numQubits << " qubit(s)\n";
    }
  };

  const std::filesystem::path priorResourcesPath = RESOURCES_PATH;
  const std::filesystem::path testResourcesPath =
      GetTestScratchPath() / "FaultSimStandardChannelDistributionAcrossFamilies";
  std::error_code cleanupError;
  std::filesystem::remove_all(testResourcesPath, cleanupError);
  std::filesystem::create_directories(testResourcesPath);
  RESOURCES_PATH = testResourcesPath;
  try {
    VerifyChannelSchemes(singleQubitChannelSchemes, 1, stabilizerPTMs1Q);
    VerifyChannelSchemes(twoQubitChannelSchemes, 2, stabilizerPTMs2Q);
  } catch (...) {
    RESOURCES_PATH = priorResourcesPath;
    std::filesystem::remove_all(testResourcesPath, cleanupError);
    throw;
  }
  RESOURCES_PATH = priorResourcesPath;
  std::filesystem::remove_all(testResourcesPath, cleanupError);
}

////////////////////////////////////////////////////////////
/// @brief For representative one-qubit channels, the standard and the sparse mixed-integer linear program (MILP)
///        decompositions rebuild the target PTM and sum to one, and the sparse one uses no more terms.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, SparseChannelDistributionSingleQubit) {
  const auto& stabilizerPTMs1Q = GetStabilizerChannelPTMs(1);
  const std::tuple<double, double, std::size_t> noiseRange{0.001, 0.2, 12};
  const double targetInfidelity = 1e-3;
  const double reconstructionTolerance = targetInfidelity * NORMALIZATION_RELATIVE_TOLERANCE;
  const std::vector<std::string> channelSchemes = {"AmplitudeDamping", "Depolarizing(X:1|Y:1|Z:1)", "Unitary(Z)"};

  for (const std::string& channelScheme : channelSchemes) {
    Channel channel(channelScheme, noiseRange);
    const Eigen::MatrixXd targetPTM = channel().GetPauliTransferMatrix(targetInfidelity, 1);

    const auto standardDistribution = CalculateChannelDistribution(targetPTM, targetInfidelity, stabilizerPTMs1Q);
    const Eigen::MatrixXd standardReconstruction =
        TestChannelCalculationsReconstructFromDistribution(targetPTM, standardDistribution, stabilizerPTMs1Q);
    EXPECT_TRUE(MatricesApproximatelyEqual(standardReconstruction, targetPTM, reconstructionTolerance))
        << "Standard 1-qubit decomposition should reconstruct PTM for channel " << channel().GetChannelIdentifier();
    double standardWeightSum = 0.0;
    for (const auto& [_, weight] : standardDistribution) {
      standardWeightSum += weight;
    }
    EXPECT_NEAR(standardWeightSum, 1.0, reconstructionTolerance);

    const auto sparseDistribution = CalculateSparseChannelDistribution(targetPTM, targetInfidelity, stabilizerPTMs1Q);
    const Eigen::MatrixXd sparseReconstruction =
        TestChannelCalculationsReconstructFromDistribution(targetPTM, sparseDistribution, stabilizerPTMs1Q);
    EXPECT_TRUE(MatricesApproximatelyEqual(sparseReconstruction, targetPTM, reconstructionTolerance))
        << "Sparse 1-qubit decomposition should reconstruct PTM for channel " << channel().GetChannelIdentifier();
    double sparseWeightSum = 0.0;
    for (const auto& [_, weight] : sparseDistribution) {
      sparseWeightSum += weight;
    }
    EXPECT_NEAR(sparseWeightSum, 1.0, reconstructionTolerance);

    EXPECT_LE(sparseDistribution.size(), standardDistribution.size())
        << "Sparse 1-qubit decomposition should not use more terms than standard for channel "
        << channel().GetChannelIdentifier();
  }
}

////////////////////////////////////////////////////////////
/// @brief For representative one-qubit channels, the approximate sparse MILP decomposition sums to one, stays within
///        its Frobenius-error allowance, gives trace-preserving Kraus operators at the target infidelity, has unit L1
///        norm and at most two nonidentity terms, and uses no more terms than the standard decomposition.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, SparseApproximateChannelDistributionSingleQubit) {
  const auto& stabilizerPTMs1Q = GetStabilizerChannelPTMs(1);
  const std::tuple<double, double, std::size_t> noiseRange{0.001, 0.2, 12};
  const double targetInfidelity = 1e-3;
  const double approximationFraction = 0.05;
  const std::vector<std::string> channelSchemes = {"AmplitudeDamping", "Depolarizing(X:1|Y:1|Z:1)", "Unitary(Z)"};

  for (const std::string& channelScheme : channelSchemes) {
    Channel channel(channelScheme, noiseRange);
    const Eigen::MatrixXd targetPTM = channel().GetPauliTransferMatrix(targetInfidelity, 1);

    const auto standardDistribution = CalculateChannelDistribution(targetPTM, targetInfidelity, stabilizerPTMs1Q);
    const auto sparseDistribution = CalculateSparseChannelDistribution(targetPTM, targetInfidelity, stabilizerPTMs1Q);
    const auto approximateDistribution = CalculateSparseApproximateChannelDistribution(
        targetPTM, targetInfidelity, approximationFraction, stabilizerPTMs1Q);

    double standardWeightSum = 0.0;
    for (const auto& [_, weight] : standardDistribution) {
      standardWeightSum += weight;
    }
    EXPECT_NEAR(standardWeightSum, 1.0, targetInfidelity * NORMALIZATION_RELATIVE_TOLERANCE);

    double sparseWeightSum = 0.0;
    for (const auto& [_, weight] : sparseDistribution) {
      sparseWeightSum += weight;
    }
    EXPECT_NEAR(sparseWeightSum, 1.0, targetInfidelity * NORMALIZATION_RELATIVE_TOLERANCE);

    double approximateWeightSum = 0.0;
    double approximateL1Norm = 0.0;
    std::size_t approximateNonidentitySupport = 0;
    for (const auto& [_, weight] : approximateDistribution) {
      approximateWeightSum += weight;
      approximateL1Norm += std::abs(weight);
    }
    for (const auto& [label, weight] : approximateDistribution) {
      if (label != "I" && std::abs(weight) > NONZERO_WEIGHT_THRESHOLD) {
        ++approximateNonidentitySupport;
      }
    }
    EXPECT_NEAR(approximateWeightSum, 1.0, targetInfidelity * NORMALIZATION_RELATIVE_TOLERANCE);

    const Eigen::MatrixXd approximateReconstruction =
        TestChannelCalculationsReconstructFromDistribution(targetPTM, approximateDistribution, stabilizerPTMs1Q);
    const double allowedFrobeniusError =
        approximationFraction * std::max(1.0, targetPTM.norm()) + FROBENIUS_ERROR_SLACK;
    EXPECT_LE((targetPTM - approximateReconstruction).norm(), allowedFrobeniusError)
        << "Approximate sparse 1-qubit decomposition should remain close to channel "
        << channel().GetChannelIdentifier();
    const auto approximateKraus = ConstructKrausFromChoi(ConstructChoiFromPTM(approximateReconstruction));
    Eigen::MatrixXcd completeness = Eigen::MatrixXcd::Zero(2, 2);
    for (const auto& krausOperator : approximateKraus) {
      completeness += krausOperator.adjoint() * krausOperator;
    }
    EXPECT_LE((completeness - Eigen::MatrixXcd::Identity(2, 2)).norm(), ACCUMULATED_ROUNDING_TOLERANCE);
    EXPECT_NEAR(
        CalculateChannelInfidelity(approximateKraus),
        targetInfidelity,
        targetInfidelity * APPROXIMATION_INFIDELITY_RELATIVE_TOLERANCE);
    EXPECT_LE(approximateDistribution.size(), standardDistribution.size())
        << "Approximate sparse 1-qubit decomposition should not use more terms than standard for channel "
        << channel().GetChannelIdentifier();
    EXPECT_LE(approximateNonidentitySupport, 2u);
    EXPECT_NEAR(approximateL1Norm, 1.0, ROUNDING_TOLERANCE)
        << "A certified stochastic candidate should attain the global zero-negativity endpoint for "
        << channel().GetChannelIdentifier();
  }
}

////////////////////////////////////////////////////////////
/// @brief Tight and tiny-target approximations retain the completely positive and trace-preserving (CPTP) property
///        and target-relative WRST accuracy.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, SparseApproximationPreservesWrstAcrossScales) {
  const auto& basis = GetStabilizerChannelPTMs(1);
  const std::tuple<double, double, std::size_t> noiseRange{1e-12, 1e-1, 12};
  const std::vector<std::tuple<std::string, double, double>> cases = {
      {"AmplitudeDamping", 1e-12, 0.1}, {"Unitary(Z)", 1e-5, 0.01}, {"Unitary(Z)", 1e-1, 0.001}};

  for (const auto& [channelIdentifier, targetInfidelity, approximationTolerance] : cases) {
    SCOPED_TRACE(channelIdentifier + " target=" + ToScientificString(targetInfidelity));
    Channel channel(channelIdentifier, noiseRange);
    const Eigen::MatrixXd targetPTM = channel().GetPauliTransferMatrix(targetInfidelity, 1);
    const auto approximate =
        CalculateSparseApproximateChannelDistribution(targetPTM, targetInfidelity, approximationTolerance, basis);
    const Eigen::MatrixXd reconstructed =
        TestChannelCalculationsReconstructFromDistribution(targetPTM, approximate, basis);
    EXPECT_LE(
        (reconstructed - targetPTM).norm() / std::max(1.0, targetPTM.norm()),
        approximationTolerance + ROUNDING_TOLERANCE);
    const auto kraus = ConstructKrausFromChoi(ConstructChoiFromPTM(reconstructed));
    Eigen::MatrixXcd completeness = Eigen::MatrixXcd::Zero(2, 2);
    for (const auto& krausOperator : kraus) {
      completeness += krausOperator.adjoint() * krausOperator;
    }
    EXPECT_LE((completeness - Eigen::MatrixXcd::Identity(2, 2)).norm(), ACCUMULATED_ROUNDING_TOLERANCE);
    EXPECT_NEAR(
        CalculateChannelInfidelity(kraus),
        targetInfidelity,
        std::max(
            TINY_TARGET_EPSILON_MULTIPLE * std::numeric_limits<double>::epsilon(),
            targetInfidelity * APPROXIMATION_INFIDELITY_RELATIVE_TOLERANCE));
  }

  Channel validationChannel("AmplitudeDamping", noiseRange);
  const Eigen::MatrixXd validationPTM = validationChannel().GetPauliTransferMatrix(1e-3, 1);
  for (const double invalidTolerance :
       {-0.01, 1.01, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    EXPECT_THROW(
        CalculateSparseApproximateChannelDistribution(validationPTM, 1e-3, invalidTolerance, basis),
        std::invalid_argument);
  }
}

////////////////////////////////////////////////////////////
/// @brief For two-qubit damping and depolarizing channels in the full stabilizer-channel basis, the certified sparse
///        approximate decomposition sums to one, stays within its Frobenius-error allowance, gives trace-preserving
///        Kraus operators at the target infidelity, and has unit L1 norm and at most two nonidentity terms.
///
/// The test does not prove that the support is minimal.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, SparseApproximateChannelDistributionTwoQubit) {
  const auto& stabilizerPTMs2Q = GetStabilizerChannelPTMs(2);
  const std::tuple<double, double, std::size_t> noiseRange{0.001, 0.2, 12};
  const std::size_t numQubits = 2;
  const double targetInfidelity = 1e-3;
  const double approximationFraction = 0.05;
  const std::vector<std::string> channelSchemes = {"AmplitudeDamping", "Depolarizing(X:1|Y:1|Z:1)"};

  for (const std::string& channelScheme : channelSchemes) {
    Channel channel(channelScheme, noiseRange);
    const Eigen::MatrixXd targetPTM = channel().GetPauliTransferMatrix(targetInfidelity, numQubits);
    const auto standardDistribution = CalculateChannelDistribution(targetPTM, targetInfidelity, stabilizerPTMs2Q);

    double standardWeightSum = 0.0;
    for (const auto& [_, weight] : standardDistribution) {
      standardWeightSum += weight;
    }
    EXPECT_NEAR(standardWeightSum, 1.0, targetInfidelity * NORMALIZATION_RELATIVE_TOLERANCE);

    const auto approximateDistribution = CalculateSparseApproximateChannelDistribution(
        targetPTM, targetInfidelity, approximationFraction, stabilizerPTMs2Q);

    double approximateWeightSum = 0.0;
    double approximateL1Norm = 0.0;
    std::size_t approximateNonidentitySupport = 0;
    for (const auto& [label, weight] : approximateDistribution) {
      approximateWeightSum += weight;
      approximateL1Norm += std::abs(weight);
      if (label != "I" && std::abs(weight) > NONZERO_WEIGHT_THRESHOLD) {
        ++approximateNonidentitySupport;
      }
    }
    EXPECT_NEAR(approximateWeightSum, 1.0, targetInfidelity * NORMALIZATION_RELATIVE_TOLERANCE);

    const Eigen::MatrixXd approximateReconstruction =
        TestChannelCalculationsReconstructFromDistribution(targetPTM, approximateDistribution, stabilizerPTMs2Q);
    const double allowedFrobeniusError =
        approximationFraction * std::max(1.0, targetPTM.norm()) + FROBENIUS_ERROR_SLACK;
    EXPECT_LE((targetPTM - approximateReconstruction).norm(), allowedFrobeniusError)
        << "Approximate sparse two-qubit decomposition should remain within the requested "
        << "tolerance for channel " << channel().GetChannelIdentifier();
    const auto kraus = ConstructKrausFromChoi(ConstructChoiFromPTM(approximateReconstruction));
    Eigen::MatrixXcd completeness = Eigen::MatrixXcd::Zero(4, 4);
    for (const auto& krausOperator : kraus) {
      completeness += krausOperator.adjoint() * krausOperator;
    }
    EXPECT_LE((completeness - Eigen::MatrixXcd::Identity(4, 4)).norm(), ACCUMULATED_ROUNDING_TOLERANCE);
    EXPECT_NEAR(
        CalculateChannelInfidelity(kraus),
        targetInfidelity,
        targetInfidelity * APPROXIMATION_INFIDELITY_RELATIVE_TOLERANCE);
    EXPECT_LE(approximateNonidentitySupport, 2u);
    EXPECT_NEAR(approximateL1Norm, 1.0, ROUNDING_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief Symmetric two-qubit approximation ties retain deterministic support across nearby targets.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, SymmetricTwoQubitApproximationSupportIsStableAcrossRoundoffTies) {
  const auto& stabilizerPTMs2Q = GetStabilizerChannelPTMs(2);
  const std::tuple<double, double, std::size_t> noiseRange{1e-3, 1e-2, 3};
  Channel channel("AmplitudeDamping", noiseRange);

  for (const double targetInfidelity : {1e-3, 1.0001e-3, 1.0003e-3}) {
    SCOPED_TRACE(ToScientificString(targetInfidelity));
    const Eigen::MatrixXd targetPTM = channel().GetPauliTransferMatrix(targetInfidelity, 2);
    const auto approximation =
        CalculateSparseApproximateChannelDistribution(targetPTM, targetInfidelity, 0.1, stabilizerPTMs2Q);

    ASSERT_EQ(approximation.size(), 2u);
    EXPECT_TRUE(approximation.contains("I"));
    EXPECT_TRUE(approximation.contains("RIZ"));
    EXPECT_FALSE(approximation.contains("RZI"));
  }
}

////////////////////////////////////////////////////////////
/// @brief Approximate non-stabilizer reconstructions have positive-semidefinite Choi matrices.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ApproximateNonstabilizerReconstructionsAreCptp) {
  const std::tuple<double, double, std::size_t> noiseRange{1e-5, 1e-1, 8};
  const double approximationTolerance = 0.05;
  const std::vector<std::string> channelIdentifiers = {
      "AmplitudeDamping",
      "Unitary(Z)",
      "Nonunitary(2|0)",
      "NonunitaryWithFixedRatios(3|92004|2|1|5)",
      "NonunitaryWithUnitaryKraus(2|73001|0.9)",
      "NonunitaryWithDilutedUnitaryKraus(2|74012|PI/4)",
      "Mixture(1|AmplitudeDamping|1|Unitary(Z))"};
  std::ostringstream certificationReport;
  certificationReport << std::scientific << std::setprecision(6);

  for (const std::string& channelIdentifier : channelIdentifiers) {
    const double targetInfidelity = ((channelIdentifier == "Unitary(Z)") ? 0.03 : 1e-3);
    Channel channel(channelIdentifier, noiseRange);
    for (const std::size_t numQubits : {1u, 2u}) {
      SCOPED_TRACE(channelIdentifier + " arity=" + std::to_string(numQubits));
      const auto& basis = GetStabilizerChannelPTMs(numQubits);
      const Eigen::MatrixXd targetPTM = channel().GetPauliTransferMatrix(targetInfidelity, numQubits);
      const auto approximate =
          CalculateApproximateChannelDistribution(targetPTM, targetInfidelity, approximationTolerance, basis);
      const Eigen::MatrixXd reconstructedPTM =
          TestChannelCalculationsReconstructFromDistribution(targetPTM, approximate, basis);
      const double relativePTMError = (reconstructedPTM - targetPTM).norm() / std::max(1.0, targetPTM.norm());
      EXPECT_LE(relativePTMError, approximationTolerance + ROUNDING_TOLERANCE);

      const Eigen::MatrixXcd choi = ConstructChoiFromPTM(reconstructedPTM);
      EXPECT_LE(
          (choi - choi.adjoint()).norm(),
          std::max(CHOI_ABSOLUTE_FLOOR, CHOI_HERMITICITY_RELATIVE_FACTOR * std::max(1.0, choi.norm())));
      const Eigen::MatrixXcd hermitianChoi = 0.5 * (choi + choi.adjoint());
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> eigenSolver(hermitianChoi);
      ASSERT_EQ(eigenSolver.info(), Eigen::Success);
      const double choiTolerance =
          std::max(CHOI_ABSOLUTE_FLOOR, CHOI_EIGENVALUE_RELATIVE_FACTOR * std::max(1.0, choi.norm()));
      const double minimumChoiEigenvalue = eigenSolver.eigenvalues().minCoeff();
      EXPECT_GE(minimumChoiEigenvalue, -choiTolerance);

      const Eigen::Index dimension = static_cast<Eigen::Index>(1u << numQubits);
      Eigen::MatrixXcd partialTrace = Eigen::MatrixXcd::Zero(dimension, dimension);
      for (Eigen::Index inputRow = 0; inputRow < dimension; ++inputRow) {
        for (Eigen::Index inputColumn = 0; inputColumn < dimension; ++inputColumn) {
          for (Eigen::Index output = 0; output < dimension; ++output) {
            partialTrace(inputRow, inputColumn) +=
                choi(output + dimension * inputRow, output + dimension * inputColumn);
          }
        }
      }
      EXPECT_LE(
          (partialTrace - Eigen::MatrixXcd::Identity(dimension, dimension) / static_cast<double>(dimension)).norm(),
          ACCUMULATED_ROUNDING_TOLERANCE);

      const auto kraus = ConstructKrausFromChoi(choi);
      Eigen::MatrixXcd completeness = Eigen::MatrixXcd::Zero(dimension, dimension);
      for (const auto& krausOperator : kraus) {
        completeness += krausOperator.adjoint() * krausOperator;
      }
      const double completenessResidual = (completeness - Eigen::MatrixXcd::Identity(dimension, dimension)).norm();
      EXPECT_LE(completenessResidual, ACCUMULATED_ROUNDING_TOLERANCE);
      const double achievedInfidelity = CalculateChannelInfidelity(kraus);
      EXPECT_NEAR(achievedInfidelity, targetInfidelity, targetInfidelity * APPROXIMATION_INFIDELITY_RELATIVE_TOLERANCE);
      certificationReport << channelIdentifier << " [" << numQubits << "Q]"
                          << " min_choi=" << minimumChoiEigenvalue << " ptm_error=" << relativePTMError
                          << " kraus_residual=" << completenessResidual << " wrst=" << achievedInfidelity << '\n';
    }
  }
  RecordProperty("cptp_certification_report", certificationReport.str());
}

////////////////////////////////////////////////////////////
/// @brief Recovers a known correlated Pauli mixture using a bounded two-qubit basis.
///
/// The three independently constructed diagonal PTMs are linearly independent,
/// so their mixture has unique coefficients. The interior target exercises the
/// sparse solver, bypassing its exact-basis endpoint shortcut.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, SparseTwoQubitDistributionRecoversKnownPauliMixture) {
  const Eigen::MatrixXd identityPTM = Eigen::MatrixXd::Identity(16, 16);
  Eigen::MatrixXd xxPTM = Eigen::MatrixXd::Zero(16, 16);
  Eigen::MatrixXd zzPTM = Eigen::MatrixXd::Zero(16, 16);
  const int xSigns[] = {1, 1, -1, -1};
  const int zSigns[] = {1, -1, -1, 1};
  for (int first = 0; first < 4; ++first) {
    for (int second = 0; second < 4; ++second) {
      const int index = 4 * first + second;
      xxPTM(index, index) = xSigns[first] * xSigns[second];
      zzPTM(index, index) = zSigns[first] * zSigns[second];
    }
  }

  const std::unordered_map<std::string, Eigen::MatrixXd> basis = {{"I", identityPTM}, {"XX", xxPTM}, {"ZZ", zzPTM}};
  const Eigen::MatrixXd targetPTM = 0.97 * identityPTM + 0.01 * xxPTM + 0.02 * zzPTM;
  const auto distribution = CalculateSparseChannelDistribution(targetPTM, 0.03, basis);

  ASSERT_EQ(distribution.size(), 3u);
  ASSERT_TRUE(distribution.contains("I"));
  ASSERT_TRUE(distribution.contains("XX"));
  ASSERT_TRUE(distribution.contains("ZZ"));
  EXPECT_NEAR(distribution.at("I"), 0.97, ACCUMULATED_ROUNDING_TOLERANCE);
  EXPECT_NEAR(distribution.at("XX"), 0.01, ACCUMULATED_ROUNDING_TOLERANCE);
  EXPECT_NEAR(distribution.at("ZZ"), 0.02, ACCUMULATED_ROUNDING_TOLERANCE);
  double weightSum = 0.0;
  Eigen::MatrixXd reconstruction = Eigen::MatrixXd::Zero(16, 16);
  for (const auto& [label, weight] : distribution) {
    weightSum += weight;
    reconstruction += weight * basis.at(label);
  }
  EXPECT_NEAR(weightSum, 1.0, ACCUMULATED_ROUNDING_TOLERANCE);
  EXPECT_LT((reconstruction - targetPTM).cwiseAbs().maxCoeff(), ACCUMULATED_ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Approximation improves negativity before sparsification and retains the tighter ceiling.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ApproximateNegativityPrecedesSupportReduction) {
  const double infidelity = 1e-3;
  const double tolerance = 1e-5;
  const std::vector<Eigen::MatrixXcd> kraus = {
      (Eigen::MatrixXcd(2, 2) << 1.0, 0.0, 0.0, std::sqrt(1.0 - infidelity)).finished(),
      (Eigen::MatrixXcd(2, 2) << 0.0, std::sqrt(infidelity), 0.0, 0.0).finished()};
  const auto target = ComputePauliTransferMatrix(kraus);
  const auto& basis = GetStabilizerChannelPTMs(1);
  const auto exact = CalculateChannelDistribution(target, infidelity, basis);
  const auto approximate = CalculateApproximateChannelDistribution(target, infidelity, tolerance, basis);
  const double exactNegativity = CalculateDistributionProxyNegativity(exact);
  const double approximateNegativity = CalculateDistributionProxyNegativity(approximate);
  EXPECT_LT(approximateNegativity, exactNegativity - NEGATIVITY_IMPROVEMENT_MARGIN);
  EXPECT_TRUE(CertifyApproximateDistribution(approximate, approximateNegativity, basis, target, infidelity, tolerance));
  const auto sparse = CalculateSparseApproximateChannelDistribution(target, infidelity, tolerance, basis);
  const double ceiling = std::min(exactNegativity, NEGATIVITY_CEILING_FACTOR * approximateNegativity);
  EXPECT_TRUE(CertifyApproximateDistribution(sparse, ceiling, basis, target, infidelity, tolerance));
  EXPECT_LE(sparse.size(), approximate.size());
}

////////////////////////////////////////////////////////////
/// @brief An approximate region basis need not exactly span the original physical channel.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, RestrictedApproximationDoesNotRequireExactRepresentation) {
  Channel channel("AmplitudeDamping", {1e-3, 1e-3, 1});
  const auto ptm = channel().GetPauliTransferMatrix(1e-3, 1);
  const auto& basis = GetStabilizerChannelPTMs(1);
  const auto exact = CalculateChannelDistribution(ptm, 1e-3, basis);
  const std::unordered_map<std::string, Eigen::MatrixXd> allowed{{"I", basis.at("I")}, {"X", basis.at("X")}};
  EXPECT_THROW(CalculateChannelDistribution(ptm, 1e-3, allowed), std::runtime_error);
  const auto approximate = CalculateRestrictedApproximateChannelDistribution(ptm, 1e-3, 0.05, exact, 0.0, allowed);
  EXPECT_TRUE(CertifyApproximateDistribution(approximate, 0.0, allowed, ptm, 1e-3, 0.05));
  EXPECT_EQ(approximate.size(), 2u);
}

////////////////////////////////////////////////////////////
/// @brief Identity subtraction roundoff cannot give a stochastic channel positive negativity.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, WeakStochasticDistributionHasZeroProxyNegativity) {
  for (double gamma : {1e-3, 1e-5, 1e-7, 1e-9}) {
    EXPECT_DOUBLE_EQ(CalculateDistributionProxyNegativity({{"I", 1.0 - gamma}, {"X", gamma}}), 0.0);
    EXPECT_NEAR(
        CalculateDistributionProxyNegativity({{"I", 1.0 - gamma}, {"X", 1.1 * gamma}, {"Y", -0.1 * gamma}}),
        0.1,
        PROXY_NEGATIVITY_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief Tensor damping keeps second-order PTM entries at weak noise.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, WeakTensorDampingPreservesSecondOrderPtmEntries) {
  for (const double strength : {3e-6, 5e-6, 1.1e-5}) {
    const std::vector<Eigen::MatrixXcd> kraus = {
        (Eigen::MatrixXcd(2, 2) << 1.0, 0.0, 0.0, std::sqrt(1.0 - strength)).finished(),
        (Eigen::MatrixXcd(2, 2) << 0.0, std::sqrt(strength), 0.0, 0.0).finished()};
    const auto tensorPtm = ComputePauliTransferMatrix(ExtendChannel(kraus, 2));
    EXPECT_NEAR(tensorPtm(15, 0), strength * strength, SECOND_ORDER_ENTRY_TOLERANCE);
    EXPECT_GT(tensorPtm(15, 0), 0.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Symmetric reset approximations keep a deterministic support through numerical ties.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, StochasticApproximationKeepsSupportAcrossNumericalTies) {
  Channel channel("AmplitudeDamping", {1e-9, 1e-8, 7});
  const auto& allBasis = GetStabilizerChannelPTMs(2);
  const std::unordered_map<std::string, Eigen::MatrixXd> basis = {
      {"RZI", allBasis.at("RZI")}, {"I", allBasis.at("I")}, {"RIZ", allBasis.at("RIZ")}};
  for (const double infidelity : {1e-9, 1.0193734859388716e-9, 1.7782794100388792e-9, 3e-9, 7e-9, 1e-8}) {
    const auto [kraus, strength] = channel().ComputeKrausOperators(infidelity, 2);
    (void)strength;
    const auto ptm = ComputePauliTransferMatrix(kraus);
    const std::unordered_map<std::string, double> incumbent = {
        {"I", 1.0 - infidelity}, {"RZI", infidelity / 2.0}, {"RIZ", infidelity / 2.0}};
    const auto candidate = FindCertifiedStochasticApproximation(ptm, infidelity, 0.1, 2, incumbent, basis);
    ASSERT_TRUE(candidate.has_value());
    EXPECT_TRUE(candidate->contains("RIZ"));
    EXPECT_FALSE(candidate->contains("RZI"));
    EXPECT_TRUE(CertifyApproximateDistribution(*candidate, 0.0, basis, ptm, infidelity, 0.1));
    const Eigen::MatrixXd distinguishable = (1.0 - infidelity) * basis.at("I") + infidelity * basis.at("RZI");
    const auto better = FindCertifiedStochasticApproximation(distinguishable, infidelity, 0.1, 2, incumbent, basis);
    ASSERT_TRUE(better.has_value());
    EXPECT_TRUE(better->contains("RZI"));
  }
}

////////////////////////////////////////////////////////////
/// @brief A physical damping basis covers the weak-noise range without a gap.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, RestrictedTensorDampingCoversWeakNoiseRange) {
  Channel channel("AmplitudeDamping", {1e-8, 1e-3, 7});
  const auto [referenceKraus, referenceStrength] = channel().ComputeKrausOperators(1e-3, 2);
  (void)referenceStrength;
  const auto reference = CalculateChannelDistribution(ComputePauliTransferMatrix(referenceKraus), 1e-3);
  const auto& basis = GetStabilizerChannelPTMs(2);
  for (const double infidelity : {1e-8, 1e-6, 5.1e-6, 1e-5, 1.9e-5, 1.9999798910701231e-5, 2.01e-5, 1e-4}) {
    SCOPED_TRACE(infidelity);
    const auto [kraus, strength] = channel().ComputeKrausOperators(infidelity, 2);
    (void)strength;
    const auto ptm = ComputePauliTransferMatrix(kraus);
    const auto distribution = CalculateRestrictedChannelDistribution(ptm, infidelity, reference);
    const double gamma = 1.0 - distribution.at("I");
    const auto reconstructed = ReconstructDistributionPTM(distribution, basis, ptm.rows());
    const Eigen::MatrixXd normalizedTarget = (ptm - distribution.at("I") * basis.at("I")) / gamma;
    EXPECT_LE(
        (reconstructed - ptm).norm() / gamma / std::max(1.0, normalizedTarget.norm()),
        RELATIVE_RECONSTRUCTION_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief Reference fitting covers disjoint physical reset decompositions without negativity.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ReferenceFitCoversTargetUnionWithZeroTargetCoefficients) {
  const auto& allBasis = GetStabilizerChannelPTMs(1);
  std::unordered_map<std::string, Eigen::MatrixXd> basis;
  for (const auto& label : {"I", "RX", "R_X", "RY", "R_Y"}) {
    basis.emplace(label, allBasis.at(label));
  }
  const double gamma = 0.01;
  const std::unordered_map<std::string, double> first{
      {"I", 1.0 - gamma}, {"RX", gamma / 2}, {"R_X", gamma / 2}, {"RY", 0.0}, {"R_Y", 0.0}};
  const std::unordered_map<std::string, double> second{
      {"I", 1.0 - gamma}, {"RX", 0.0}, {"R_X", 0.0}, {"RY", gamma / 2}, {"R_Y", gamma / 2}};
  const auto target = ReconstructDistributionPTM(first, basis, 4);
  ASSERT_TRUE(target.isApprox(ReconstructDistributionPTM(second, basis, 4), ROUNDING_TOLERANCE));
  const auto reference = CalculateRestrictedReferenceChannelDistribution(target, first, {first, second}, 0.0, basis);
  EXPECT_TRUE(target.isApprox(ReconstructDistributionPTM(reference, basis, 4), ROUNDING_TOLERANCE));
  EXPECT_NEAR(CalculateDistributionProxyNegativity(reference), 0.0, ROUNDING_TOLERANCE);
  for (const auto& label : {"RX", "R_X", "RY", "R_Y"}) {
    EXPECT_NEAR(reference.at(label), gamma / 4, ACCUMULATED_ROUNDING_TOLERANCE);
  }
  const auto continued =
      ChannelCalculationsStabilizeRestrictedDistributionByContinuation(target, first, reference, basis);
  EXPECT_TRUE(target.isApprox(ReconstructDistributionPTM(continued, basis, 4), ROUNDING_TOLERANCE));
  for (const auto& label : {"RX", "R_X", "RY", "R_Y"}) {
    EXPECT_NEAR(continued.at(label), gamma / 4, ACCUMULATED_ROUNDING_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief Stable exact regions extend to the requested lower strength and keep the regions found above it.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, StableExactRegionsIncludeRequestedLowerStrength) {
  std::filesystem::remove_all(RESOURCES_PATH / "Noise" / "Channels" / "Unitary_Z_");
  Channel channel("Unitary(Z)", {1e-10, 1e-3, 7});
  const auto originalRegions = channel().GetStableChannelDistributionRegions(1, 0.1, 0.0, 1e-9);
  const auto& regions = channel().GetStableChannelDistributionRegions(1, 0.1, 0.0, 1e-10);
  for (const auto& original : originalRegions) {
    const auto retained = std::find_if(regions.begin(), regions.end(), [&](const auto& region) {
      return region.referenceChannelInfidelityLane == original.referenceChannelInfidelityLane;
    });
    ASSERT_NE(retained, regions.end());
    EXPECT_EQ(retained->referenceDistribution, original.referenceDistribution);
    EXPECT_EQ(retained->maximumChannelInfidelityLaneExclusive, original.maximumChannelInfidelityLaneExclusive);
  }
  ASSERT_FALSE(regions.empty());
  EXPECT_LE(regions.front().minimumChannelInfidelityLane, QuantizeDouble(1e-10));
  const auto beforeUpperExtension = regions;
  const auto& extended = channel().GetStableChannelDistributionRegions(1, 0.2, 0.0, 1e-10);
  ASSERT_GT(extended.back().maximumChannelInfidelityLaneExclusive, QuantizeDouble(0.2));
  ASSERT_GE(extended.size(), beforeUpperExtension.size());
  for (std::size_t index = 0; index < beforeUpperExtension.size(); ++index) {
    EXPECT_EQ(extended[index].referenceDistribution, beforeUpperExtension[index].referenceDistribution);
    EXPECT_EQ(
        extended[index].referenceChannelInfidelityLane, beforeUpperExtension[index].referenceChannelInfidelityLane);
    EXPECT_EQ(
        extended[index].maximumChannelInfidelityLaneExclusive,
        beforeUpperExtension[index].maximumChannelInfidelityLaneExclusive);
  }
  const auto reference = channel().GetQuasiDistribution(1e-8, 1);
  for (const double infidelity : {1e-10, 1e-9, 1.000001e-9, 1.000002e-9, 1e-8}) {
    SCOPED_TRACE(infidelity);
    const auto target = channel().GetPauliTransferMatrix(infidelity, 1);
    const auto distribution = channel().GetQuasiDistribution(infidelity, 1);
    EXPECT_EQ(distribution.size(), reference.size());
    for (const auto& [label, weight] : distribution) {
      EXPECT_TRUE(reference.contains(label));
    }
    const auto reconstructed = ReconstructDistributionPTM(distribution, GetStabilizerChannelPTMs(1), 4);
    EXPECT_LE(
        (reconstructed - target).norm() / (target - Eigen::MatrixXd::Identity(4, 4)).norm(),
        RELATIVE_RECONSTRUCTION_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief Weak-channel projection removes roundoff but retains genuine missing components.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, WeakResidualProjectionPreservesPhysicalComponents) {
  const auto& fullBasis = GetStabilizerChannelPTMs(1);
  std::unordered_map<std::string, Eigen::MatrixXd> basis;
  for (const auto& label : {"I", "RZ", "Z"}) {
    basis.emplace(label, fullBasis.at(label));
  }
  const Eigen::MatrixXd target = (1.0 - 7.5e-11) * basis.at("I") + 1e-10 * basis.at("RZ") - 2.5e-11 * basis.at("Z");
  Eigen::MatrixXd rounded = target;
  rounded(1, 1) += 2.0 * std::numeric_limits<double>::epsilon();
  const auto projected = ProjectNumericalChannelResidual(rounded, basis);
  EXPECT_LE(
      (projected - (target - basis.at("I"))).norm(),
      PROJECTION_EPSILON_MULTIPLE * std::numeric_limits<double>::epsilon());
  Eigen::MatrixXd distinct = target;
  distinct(1, 2) += 1e-11;
  EXPECT_EQ(ProjectNumericalChannelResidual(distinct, basis), distinct - basis.at("I"));
}

////////////////////////////////////////////////////////////
/// @brief An envelope tie retains feasible labels instead of choosing a sparse LP vertex.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, SamplingEnvelopeTiePreservesAvailableReferenceLabels) {
  const auto& allBasis = GetStabilizerChannelPTMs(1);
  std::unordered_map<std::string, Eigen::MatrixXd> basis;
  for (const auto& label : {"I", "X", "RX", "R_X", "RY", "R_Y"}) {
    basis.emplace(label, allBasis.at(label));
  }
  const double gamma = 0.01;
  const std::unordered_map<std::string, double> reference{
      {"I", 1.0 - gamma},
      {"X", gamma * 0.1},
      {"RX", gamma * 0.225},
      {"R_X", gamma * 0.225},
      {"RY", gamma * 0.225},
      {"R_Y", gamma * 0.225}};
  const std::unordered_map<std::string, double> minimum{
      {"I", 1.0 - gamma}, {"X", gamma * 0.2}, {"RX", gamma * 0.4}, {"R_X", gamma * 0.4}, {"RY", 0.0}, {"R_Y", 0.0}};
  const auto ptm = ReconstructDistributionPTM(minimum, basis, 4);
  const auto continued =
      ChannelCalculationsStabilizeRestrictedDistributionByContinuation(ptm, minimum, reference, basis);
  EXPECT_TRUE(ptm.isApprox(ReconstructDistributionPTM(continued, basis, 4), ROUNDING_TOLERANCE));
  EXPECT_NEAR(CalculateDistributionProxyNegativity(continued), 0.0, ROUNDING_TOLERANCE);
  EXPECT_NEAR(1.0 - continued.at("I"), gamma, ROUNDING_TOLERANCE);
  double maximumRatio = 0.0;
  double probabilityDistance = 0.0;
  for (const auto& [label, coefficient] : reference) {
    if (label == "I") {
      continue;
    }
    EXPECT_GT(continued.at(label), 0.0);
    maximumRatio = std::max(maximumRatio, continued.at(label) / coefficient);
    probabilityDistance += std::abs(continued.at(label) - coefficient) / gamma;
  }
  EXPECT_NEAR(maximumRatio, 2.0, DISTRIBUTION_RECONSTRUCTION_TOLERANCE);
  EXPECT_NEAR(probabilityDistance, 0.2, DISTRIBUTION_RECONSTRUCTION_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Joint continuation recovers the reference profile when another minimum chose a different gamma.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, SamplingEnvelopeFitCanAdjustGammaWithinPhysicalBounds) {
  const auto& all = GetStabilizerChannelPTMs(1);
  const std::unordered_map<std::string, Eigen::MatrixXd> basis{
      {"I", all.at("I")},
      {"X", all.at("X")},
      {"Y", all.at("Y")},
      {"Z", all.at("Z")},
      {"RZ", all.at("RZ")},
      {"R_Z", all.at("R_Z")}};
  const std::unordered_map<std::string, double> minimum{
      {"I", 0.97}, {"X", 0.01}, {"Y", 0.01}, {"Z", 0.01}, {"RZ", 0.0}, {"R_Z", 0.0}};
  const std::unordered_map<std::string, double> reference{
      {"I", 0.96}, {"X", 0.0}, {"Y", 0.0}, {"Z", 0.0}, {"RZ", 0.02}, {"R_Z", 0.02}};
  const auto target = ReconstructDistributionPTM(minimum, basis, 4);
  ASSERT_TRUE(target.isApprox(ReconstructDistributionPTM(reference, basis, 4), ROUNDING_TOLERANCE));
  const auto continued =
      ChannelCalculationsStabilizeRestrictedDistributionByContinuation(target, minimum, reference, basis);
  EXPECT_TRUE(target.isApprox(ReconstructDistributionPTM(continued, basis, 4), ROUNDING_TOLERANCE));
  EXPECT_NEAR(CalculateDistributionProxyNegativity(continued), 0.0, ROUNDING_TOLERANCE);
  for (const auto& [label, coefficient] : reference) {
    EXPECT_NEAR(continued.at(label), coefficient, CONTINUATION_COEFFICIENT_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @class TestChannelCalculationsFixedAxisUnitary
/// @brief Unitary rotation about a fixed Bloch axis with the two-qubit generator sigma tensor sigma.
///
/// Reproduces the default `Unitary` channel for an axis given by its polar and azimuthal angles, including the exact
/// strength for a worst-case infidelity, so a recorded random axis can be tested directly.
////////////////////////////////////////////////////////////
class TestChannelCalculationsFixedAxisUnitary : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs the channel under a test-only identifier.
    ///
    /// @param polarAngle Polar angle of the rotation axis.
    /// @param azimuthalAngle Azimuthal angle of the rotation axis.
    /// @param noiseRange Configured physical noise-parameter range.
    ////////////////////////////////////////////////////////////
    TestChannelCalculationsFixedAxisUnitary(
        double polarAngle,
        double azimuthalAngle,
        const std::tuple<double, double, std::size_t>& noiseRange)
        : ChannelBase("TestFixedAxisUnitary", noiseRange), polarAngle(polarAngle), azimuthalAngle(azimuthalAngle) {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Reports the single unitary Kraus operator.
    ///
    /// @return True.
    ////////////////////////////////////////////////////////////
    bool IsUnitary() const override {
      return true;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Inverts the worst-case infidelity sin^2(s/2) of a generator with eigenvalues plus and minus one.
    ///
    /// @param targetInfidelity Target worst-case channel infidelity.
    /// @param numQubits Channel arity; one and two give the same spectrum.
    /// @return Rotation strength reaching @p targetInfidelity.
    ////////////////////////////////////////////////////////////
    double ComputeChannelStrengthAtTargetInfidelity(double targetInfidelity, std::size_t numQubits) const override {
      (void)numQubits;
      return 2.0 * std::asin(std::sqrt(targetInfidelity));
    }

    ////////////////////////////////////////////////////////////
    /// @brief Builds the rotation exp(-i s G / 2) with G the axis Pauli for one qubit and its square tensor otherwise.
    ///
    /// @param channelStrength Rotation strength s.
    /// @param numQubits Channel arity, one or two.
    /// @return The single unitary Kraus operator.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(double channelStrength, std::size_t numQubits) const override {
      const Eigen::MatrixXcd sigma = std::sin(polarAngle) * std::cos(azimuthalAngle) * X +
          std::sin(polarAngle) * std::sin(azimuthalAngle) * Y + std::cos(polarAngle) * Z;
      const Eigen::MatrixXcd generator = ((numQubits == 1) ? sigma : Eigen::kroneckerProduct(sigma, sigma).eval());
      return {(-std::complex<double>(0.0, channelStrength) * generator / 2.0).exp()};
    }

    ////////////////////////////////////////////////////////////
    /// @brief Copies the channel.
    ///
    /// @return Owned copy.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> Clone() const override {
      return std::make_unique<TestChannelCalculationsFixedAxisUnitary>(*this);
    }

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Polar angle of the rotation axis.
    ////////////////////////////////////////////////////////////
    double polarAngle;

    ////////////////////////////////////////////////////////////
    /// @brief Azimuthal angle of the rotation axis.
    ////////////////////////////////////////////////////////////
    double azimuthalAngle;
};

////////////////////////////////////////////////////////////
/// @brief Nearby points of a recorded random unitary axis preserve active labels and conditional probabilities.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, NearbyRandomUnitarySharesActiveReferenceSupport) {
  std::filesystem::remove_all(RESOURCES_PATH / "Noise" / "Channels" / "TestFixedAxisUnitary");
  const TestChannelCalculationsFixedAxisUnitary channel(2.4715994315323484, 8.5559419014956077, {1e-9, 1e-2, 19});
  const double referenceInfidelity = 0.0006812920690579615;
  const auto reference = channel.GetQuasiDistribution(referenceInfidelity, 2);
  const auto Magnitude = [](const auto& distribution) {
    double total = 0.0;
    for (const auto& [label, weight] : distribution) {
      if (label != "I") {
        total += std::abs(weight);
      }
    }
    return total;
  };
  const double referenceMagnitude = Magnitude(reference);
  ASSERT_GT(referenceMagnitude, 0.0);
  for (const double targetInfidelity : {0.0006809055763175729, 0.0006813622092332863}) {
    const auto target = channel.GetQuasiDistribution(targetInfidelity, 2);
    const double targetMagnitude = Magnitude(target);
    ASSERT_GT(targetMagnitude, 0.0);
    double envelope = 1.0;
    for (const auto& [label, weight] : target) {
      if (label == "I" || weight == 0.0) {
        continue;
      }
      ASSERT_TRUE(reference.contains(label));
      ASSERT_GT(std::abs(reference.at(label)), 0.0) << label;
      envelope = std::max(envelope, std::abs(weight / reference.at(label)) * referenceMagnitude / targetMagnitude);
    }
    EXPECT_LT(envelope, NEARBY_ENVELOPE_BOUND);
  }
}
