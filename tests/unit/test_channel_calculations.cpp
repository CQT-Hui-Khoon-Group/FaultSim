////////////////////////////////////////////////////////////
/// @file test_channel_calculations.cpp
/// @brief Tests for quantum channel calculations in FaultSim
///
/// This test file checks the channel calculation functions including:
/// - Channel conversion functions (Kraus to PTM to Choi to Kraus to Choi to PTM to Choi)
/// - Pauli basis generation and manipulation
/// - Channel application and fidelity calculations
/// - Stabilizer channel PTM generation
/// - Channel distribution calculations
/// - Channel extension and infidelity calculations
///
/// The tests are designed to check quantum channel behavior for quantum error correction
/// research, covering both theoretical correctness and practical implementation details.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Noise/Channel/Channel.hpp>
#include <Simulation/Noise/Channel/ChannelCalculations.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <Eigen/Dense>
#include <chrono>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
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
/// @brief Test fixture for channel calculation tests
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
    /// @brief Sort named Pauli matrices lexicographically by their labels.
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
    /// @brief Initialize the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      // Create test channels
      CreateTestChannels();
      CreateTestStates();
    }

    ////////////////////////////////////////////////////////////
    /// @brief No-op fixture hook; this fixture needs no shared cleanup.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      // Clean up any test resources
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
      // Identity channel
      identityKraus = {I};

      // Depolarizing channel with p=0.1
      double p = 0.1;
      depolarizingKraus = {std::sqrt(1 - p) * I, std::sqrt(p / 3) * X, std::sqrt(p / 3) * Y, std::sqrt(p / 3) * Z};

      // Amplitude damping channel with γ=0.1
      double gamma = 0.1;
      amplitudeDampingKraus = {
          (Eigen::MatrixXcd(2, 2) << 1, 0, 0, std::sqrt(1 - gamma)).finished(),
          (Eigen::MatrixXcd(2, 2) << 0, std::sqrt(gamma), 0, 0).finished()};

      // Custom test channel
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
      // |0⟩ state
      rho0 = (Eigen::MatrixXcd(2, 2) << 1, 0, 0, 0).finished();

      // |1⟩ state
      rho1 = (Eigen::MatrixXcd(2, 2) << 0, 0, 0, 1).finished();

      // |+⟩ state
      rhoPlus = (Eigen::MatrixXcd(2, 2) << 0.5, 0.5, 0.5, 0.5).finished();

      // |+i⟩ state
      rhoPlusI =
          (Eigen::MatrixXcd(2, 2) << 0.5, -0.5 * std::complex<double>(0, 1), 0.5 * std::complex<double>(0, 1), 0.5)
              .finished();

      // Mixed state
      rhoMixed = 0.7 * rho0 + 0.3 * rho1;
    }

    // Test channels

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

    // Test states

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
    /// @brief Compare matrices using Eigen's isApprox tolerance.
    ///
    /// @param A First matrix.
    /// @param B Second matrix.
    /// @param tolerance Comparison tolerance.
    /// @return True when Eigen reports approximate equality.
    ////////////////////////////////////////////////////////////
    bool MatricesApproximatelyEqual(const Eigen::MatrixXcd& A, const Eigen::MatrixXcd& B, double tolerance = 1e-10) {
      return A.isApprox(B, tolerance);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Compare matrices using Eigen's isApprox tolerance.
    ///
    /// @param A First matrix.
    /// @param B Second matrix.
    /// @param tolerance Comparison tolerance.
    /// @return True when Eigen reports approximate equality.
    ////////////////////////////////////////////////////////////
    bool MatricesApproximatelyEqual(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B, double tolerance = 1e-10) {
      return A.isApprox(B, tolerance);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Compare complex values by absolute distance.
    ///
    /// @param a First comparison value.
    /// @param b Second comparison value.
    /// @param tolerance Comparison tolerance.
    /// @return True when the magnitude of their difference is below tolerance.
    ////////////////////////////////////////////////////////////
    bool ComplexApproximatelyEqual(
        const std::complex<double>& a,
        const std::complex<double>& b,
        double tolerance = 1e-10) {
      return std::abs(a - b) < tolerance;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Compare equally sized ordered Kraus lists using Eigen's isApprox tolerance.
    ///
    /// @param A First ordered Kraus list.
    /// @param B Second ordered Kraus list.
    /// @param tolerance Comparison tolerance.
    /// @return True when list sizes and every corresponding matrix match.
    ////////////////////////////////////////////////////////////
    bool KrausOperatorsApproximatelyEqual(
        const std::vector<Eigen::MatrixXcd>& A,
        const std::vector<Eigen::MatrixXcd>& B,
        double tolerance = 1e-10) {
      if (A.size() != B.size())
        return false;
      for (std::size_t i = 0; i < A.size(); ++i) {
        if (!A[i].isApprox(B[i], tolerance))
          return false;
      }
      return true;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Sum dictionary matrices weighted by complex decomposition coefficients.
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
    /// @brief Sum absolute values of decomposition coefficients.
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
/// @brief Test for Pauli basis generation
///
/// This test checks that the Pauli basis is generated correctly
/// for one through three qubits, checking counts and selected ordered matrices.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, PauliBasisGeneration) {
  // Test single qubit basis
  auto singleQubitBasis = GetOrderedPauliBasisFromOperators(1);
  EXPECT_EQ(singleQubitBasis.size(), 4) << "Single qubit basis should have 4 elements";

  // Check that the basis contains I, X, Y, Z
  EXPECT_TRUE(MatricesApproximatelyEqual(singleQubitBasis[0], I)) << "First element should be I";
  EXPECT_TRUE(MatricesApproximatelyEqual(singleQubitBasis[1], X)) << "Second element should be X";
  EXPECT_TRUE(MatricesApproximatelyEqual(singleQubitBasis[2], Y)) << "Third element should be Y";
  EXPECT_TRUE(MatricesApproximatelyEqual(singleQubitBasis[3], Z)) << "Fourth element should be Z";

  // Test two qubit basis
  auto twoQubitBasis = GetOrderedPauliBasisFromOperators(2);
  EXPECT_EQ(twoQubitBasis.size(), 16) << "Two qubit basis should have 16 elements";

  // Check that the basis contains II, IX, IY, IZ, XI, XX, XY, XZ, etc.
  EXPECT_TRUE(MatricesApproximatelyEqual(twoQubitBasis[0], Eigen::kroneckerProduct(I, I)))
      << "First element should be II";
  EXPECT_TRUE(MatricesApproximatelyEqual(twoQubitBasis[1], Eigen::kroneckerProduct(I, X)))
      << "Second element should be IX";
  EXPECT_TRUE(MatricesApproximatelyEqual(twoQubitBasis[4], Eigen::kroneckerProduct(X, I)))
      << "Fifth element should be XI";
  EXPECT_TRUE(MatricesApproximatelyEqual(twoQubitBasis[5], Eigen::kroneckerProduct(X, X)))
      << "Sixth element should be XX";

  // Test three qubit basis
  auto threeQubitBasis = GetOrderedPauliBasisFromOperators(3);
  EXPECT_EQ(threeQubitBasis.size(), 64) << "Three qubit basis should have 64 elements";
}

////////////////////////////////////////////////////////////
/// @brief Verify named Pauli operator generation.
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
/// @brief Verify Clifford operator generation matches the corresponding stabilizer PTMs.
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
        ComputePauliTransferMatrix({cliffordOperator}), singleQubitStabilizerPTMs.at(label), 1e-10))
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
        ComputePauliTransferMatrix({cliffordOperator}), twoQubitStabilizerPTMs.at(label), 1e-10))
        << "Two-qubit Clifford PTM should match stabilizer PTM for " << label;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify two qubit Clifford operators are unique and closed under local hadamard.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, TwoQubitCliffordOperatorsAreUniqueAndClosedUnderLocalHadamard) {
  const auto& twoQubitCliffords = GetTwoQubitCliffordOperators();
  const auto& twoQubitStabilizerPTMs = GetTwoQubitStabilizerChannelPTMs();

  const Eigen::MatrixXcd expectedHH = Eigen::kroneckerProduct(H, H).eval();
  EXPECT_TRUE(
      MatricesApproximatelyEqual(twoQubitStabilizerPTMs.at("H|H"), ComputePauliTransferMatrix({expectedHH}), 1e-10))
      << "H|H must apply H to both targets.";

  const auto canonicalizePTM = [](const Eigen::MatrixXd& ptm) {
    std::string key;
    key.resize(ptm.size());
    for (Eigen::Index index = 0; index < ptm.size(); ++index) {
      const long roundedEntry = std::lround(ptm(index));
      EXPECT_NEAR(ptm(index), static_cast<double>(roundedEntry), 1e-10);
      EXPECT_GE(roundedEntry, -1);
      EXPECT_LE(roundedEntry, 1);
      key[index] = static_cast<char>(roundedEntry + 1);
    }
    return key;
  };

  std::unordered_set<std::string> uniqueCliffordPTMs;
  uniqueCliffordPTMs.reserve(twoQubitCliffords.size());
  for (const auto& [label, _] : twoQubitCliffords) {
    uniqueCliffordPTMs.insert(canonicalizePTM(twoQubitStabilizerPTMs.at(label)));
  }
  EXPECT_EQ(uniqueCliffordPTMs.size(), 11520u) << "Every two-qubit Clifford label must identify a distinct channel.";

  const Eigen::MatrixXd localHadamardPTM = ComputePauliTransferMatrix({Eigen::kroneckerProduct(I, H).eval()});
  for (const auto& [label, _] : twoQubitCliffords) {
    const Eigen::MatrixXd& cliffordPTM = twoQubitStabilizerPTMs.at(label);
    const Eigen::MatrixXd conjugatedPTM = localHadamardPTM * cliffordPTM * localHadamardPTM.transpose();
    EXPECT_TRUE(uniqueCliffordPTMs.contains(canonicalizePTM(conjugatedPTM)))
        << "Two-qubit Clifford dictionary is not closed under local-H conjugation for " << label;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify Pauli operator decomposition is exact.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, PauliOperatorDecompositionIsExact) {
  Eigen::MatrixXcd lowering = std::sqrt(2.0) * (Eigen::MatrixXcd(2, 2) << 0.0, 1.0, 0.0, 0.0).finished();
  const auto [pauliDecomposition, operatorWeight] = DecomposeOperatorInPauliBasis(lowering);

  EXPECT_NEAR(operatorWeight, 1.0, 1e-12)
      << "Tr(A^dagger A)/d for this operator should be unity (Frobenius norm squared equals d).";
  EXPECT_EQ(pauliDecomposition.size(), 2u);
  ASSERT_TRUE(pauliDecomposition.count("X"));
  ASSERT_TRUE(pauliDecomposition.count("Y"));
  EXPECT_TRUE(ComplexApproximatelyEqual(pauliDecomposition.at("X"), 1.0 / std::sqrt(2.0), 1e-10));
  EXPECT_TRUE(
      ComplexApproximatelyEqual(pauliDecomposition.at("Y"), std::complex<double>(0.0, 1.0 / std::sqrt(2.0)), 1e-10));

  auto reconstructed = ReconstructOperator(pauliDecomposition, GetPauliOperators(1), 2);
  EXPECT_TRUE(MatricesApproximatelyEqual(reconstructed, lowering, 1e-10))
      << "Pauli decomposition should reconstruct the target operator exactly";
}

////////////////////////////////////////////////////////////
/// @brief Verify Clifford operator decomposition reconstructs non Clifford operator.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, CliffordOperatorDecompositionReconstructsNonCliffordOperator) {
  Eigen::MatrixXcd lowering = std::sqrt(2.0) * (Eigen::MatrixXcd(2, 2) << 0.0, 1.0, 0.0, 0.0).finished();
  const auto [cliffordDecomposition, operatorWeight] = DecomposeOperatorInCliffordBasis(lowering, 1e-10, 1e-8);
  EXPECT_NEAR(operatorWeight, 1.0, 1e-10);
  const auto& cliffordDictionary = GetSingleQubitCliffordOperators();

  EXPECT_FALSE(cliffordDecomposition.empty()) << "Clifford decomposition should contain nonzero coefficients";
  auto reconstructed = ReconstructOperator(cliffordDecomposition, cliffordDictionary, 2);
  EXPECT_TRUE(MatricesApproximatelyEqual(reconstructed, lowering, 1e-7))
      << "Clifford decomposition should reconstruct a non-Clifford operator";
}

////////////////////////////////////////////////////////////
/// @brief Verify Clifford operator decomposition prefers existing dictionary element.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, CliffordOperatorDecompositionPrefersExistingDictionaryElement) {
  const auto [cliffordDecomposition, operatorWeight] = DecomposeOperatorInCliffordBasis(H, 1e-10, 1e-8);
  EXPECT_NEAR(operatorWeight, 1.0, 1e-12);
  auto reconstructed = ReconstructOperator(cliffordDecomposition, GetSingleQubitCliffordOperators(), 2);

  EXPECT_TRUE(MatricesApproximatelyEqual(reconstructed, H, 1e-8));
  EXPECT_NEAR(L1Magnitude(cliffordDecomposition), 1.0, 1e-7)
      << "A Clifford basis element should admit a unit L1 decomposition";
  ASSERT_TRUE(cliffordDecomposition.count("H"));
  EXPECT_TRUE(ComplexApproximatelyEqual(cliffordDecomposition.at("H"), 1.0, 1e-7));
}

////////////////////////////////////////////////////////////
/// @brief Verify Kraus operator weights from decomposition sum to unity.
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
      total += DecomposeOperatorInCliffordBasis(krausOperator, 1e-10, 1e-8).second;
    }
    return total;
  };

  EXPECT_NEAR(SumPauliWeights(identityKraus), 1.0, 1e-12);
  EXPECT_NEAR(SumPauliWeights(depolarizingKraus), 1.0, 1e-12);
  EXPECT_NEAR(SumPauliWeights(amplitudeDampingKraus), 1.0, 1e-12);
  EXPECT_NEAR(SumPauliWeights(customKraus), 1.0, 1e-12);

  EXPECT_NEAR(SumCliffordWeights(identityKraus), 1.0, 1e-8);
  EXPECT_NEAR(SumCliffordWeights(depolarizingKraus), 1.0, 1e-7);
  EXPECT_NEAR(SumCliffordWeights(amplitudeDampingKraus), 1.0, 1e-7);
  EXPECT_NEAR(SumCliffordWeights(customKraus), 1.0, 1e-7);
}

////////////////////////////////////////////////////////////
/// @brief Verify Kraus operator decomposition normalizes and preserves order.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, KrausOperatorDecompositionNormalizesAndPreservesOrder) {
  const double p = 0.2;
  std::vector<Eigen::MatrixXcd> krausOperators = {
      std::sqrt(1.0 - p) * I, Eigen::MatrixXcd::Zero(2, 2), std::sqrt(p) * X};

  auto pauliDecompositions = DecomposeKrausOperators(krausOperators, "Pauli");
  ASSERT_EQ(pauliDecompositions.size(), krausOperators.size());
  ASSERT_TRUE(pauliDecompositions[0].first.count("I"));
  ASSERT_TRUE(pauliDecompositions[2].first.count("X"));
  EXPECT_TRUE(ComplexApproximatelyEqual(pauliDecompositions[0].first.at("I"), 1.0, 1e-10));
  EXPECT_TRUE(ComplexApproximatelyEqual(pauliDecompositions[2].first.at("X"), 1.0, 1e-10));
  EXPECT_NEAR(pauliDecompositions[0].second, 1.0 - p, 1e-12);
  EXPECT_NEAR(pauliDecompositions[1].second, 0.0, 1e-15);
  EXPECT_NEAR(pauliDecompositions[2].second, p, 1e-12);
  EXPECT_NEAR(
      pauliDecompositions[0].second + pauliDecompositions[1].second + pauliDecompositions[2].second, 1.0, 1e-12);
  EXPECT_TRUE(pauliDecompositions[1].first.empty()) << "Zero Kraus operators should map to empty decompositions";

  auto cliffordDecompositions = DecomposeKrausOperators(krausOperators, "Clifford");
  ASSERT_EQ(cliffordDecompositions.size(), krausOperators.size());
  ASSERT_TRUE(cliffordDecompositions[0].first.count("I"));
  ASSERT_TRUE(cliffordDecompositions[2].first.count("X"));
  EXPECT_TRUE(ComplexApproximatelyEqual(cliffordDecompositions[0].first.at("I"), 1.0, 1e-7));
  EXPECT_TRUE(ComplexApproximatelyEqual(cliffordDecompositions[2].first.at("X"), 1.0, 1e-7));
  EXPECT_NEAR(cliffordDecompositions[0].second, 1.0 - p, 1e-12);
  EXPECT_NEAR(cliffordDecompositions[1].second, 0.0, 1e-15);
  EXPECT_NEAR(cliffordDecompositions[2].second, p, 1e-12);
  EXPECT_TRUE(cliffordDecompositions[1].first.empty());
}

////////////////////////////////////////////////////////////
/// @brief Verify Kraus operator Clifford decomposition reconstructs amplitude damping factors.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, KrausOperatorCliffordDecompositionReconstructsAmplitudeDampingFactors) {
  auto cliffordDecompositions = DecomposeKrausOperators(amplitudeDampingKraus, "Clifford", 1e-10, 1e-8);
  const auto& cliffordDictionary = GetSingleQubitCliffordOperators();
  ASSERT_EQ(cliffordDecompositions.size(), amplitudeDampingKraus.size());

  for (std::size_t i = 0; i < amplitudeDampingKraus.size(); ++i) {
    const double normalizedWeight = amplitudeDampingKraus[i].squaredNorm() / 2.0;
    ASSERT_GT(normalizedWeight, 0.0);
    EXPECT_NEAR(cliffordDecompositions[i].second, normalizedWeight, 1e-12)
        << "Returned Kraus weight should match Tr(K^dagger K)/d.";
    auto reconstructed = ReconstructOperator(cliffordDecompositions[i].first, cliffordDictionary, 2);
    auto normalizedOperator = amplitudeDampingKraus[i] / std::sqrt(normalizedWeight);
    EXPECT_TRUE(MatricesApproximatelyEqual(reconstructed, normalizedOperator, 1e-7))
        << "Normalized amplitude damping Kraus operator " << i
        << " should be reconstructed from its Clifford decomposition";
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify Kraus operator decomposition rejects invalid basis type.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, KrausOperatorDecompositionRejectsInvalidBasisType) {
  EXPECT_THROW(DecomposeKrausOperators(identityKraus, "NotABasis"), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Test for channel application consistency between Kraus and PTM
///
/// This test checks that channels applied using Kraus operators and PTMs
/// produce identical results for various input states and channel types.
/// Tests both single-qubit and two-qubit cases.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ChannelApplicationConsistency) {
  // Test single-qubit channels
  auto identityPTM = ComputePauliTransferMatrix(identityKraus);
  auto depolarizingPTM = ComputePauliTransferMatrix(depolarizingKraus);
  auto amplitudeDampingPTM = ComputePauliTransferMatrix(amplitudeDampingKraus);

  // Test various single-qubit input states
  std::vector<Eigen::MatrixXcd> singleQubitStates = {rho0, rho1, rhoPlus, rhoPlusI, rhoMixed};
  std::vector<std::string> stateNames = {"|0⟩", "|1⟩", "|+⟩", "|+i⟩", "mixed"};

  // Test identity channel
  for (std::size_t i = 0; i < singleQubitStates.size(); ++i) {
    auto krausResult = ApplyChannel(identityKraus, singleQubitStates[i]);
    auto ptmResult = ApplyChannel(identityPTM, singleQubitStates[i]);
    EXPECT_TRUE(MatricesApproximatelyEqual(krausResult, ptmResult, 1e-10))
        << "Identity channel should produce identical results for " << stateNames[i];
  }

  // Test depolarizing channel
  for (std::size_t i = 0; i < singleQubitStates.size(); ++i) {
    auto krausResult = ApplyChannel(depolarizingKraus, singleQubitStates[i]);
    auto ptmResult = ApplyChannel(depolarizingPTM, singleQubitStates[i]);
    EXPECT_TRUE(MatricesApproximatelyEqual(krausResult, ptmResult, 1e-10))
        << "Depolarizing channel should produce identical results for " << stateNames[i];
  }

  // Test amplitude damping channel
  for (std::size_t i = 0; i < singleQubitStates.size(); ++i) {
    auto krausResult = ApplyChannel(amplitudeDampingKraus, singleQubitStates[i]);
    auto ptmResult = ApplyChannel(amplitudeDampingPTM, singleQubitStates[i]);
    EXPECT_TRUE(MatricesApproximatelyEqual(krausResult, ptmResult, 1e-10))
        << "Amplitude damping channel should produce identical results for " << stateNames[i];
  }

  // Test two-qubit channels by extending single-qubit channels
  auto identityKraus2Qubit = ExtendChannel(identityKraus, 2);
  auto depolarizingKraus2Qubit = ExtendChannel(depolarizingKraus, 2);
  auto amplitudeDampingKraus2Qubit = ExtendChannel(amplitudeDampingKraus, 2);

  auto identityPTM2Qubit = ExtendChannel(identityPTM, 2);
  auto depolarizingPTM2Qubit = ExtendChannel(depolarizingPTM, 2);
  auto amplitudeDampingPTM2Qubit = ExtendChannel(amplitudeDampingPTM, 2);

  // Create two-qubit test states
  Eigen::MatrixXcd rho00 = Eigen::MatrixXcd::Zero(4, 4);
  rho00(0, 0) = 1.0;  // |00⟩⟨00|

  Eigen::MatrixXcd rho01 = Eigen::MatrixXcd::Zero(4, 4);
  rho01(1, 1) = 1.0;  // |01⟩⟨01|

  Eigen::MatrixXcd rho10 = Eigen::MatrixXcd::Zero(4, 4);
  rho10(2, 2) = 1.0;  // |10⟩⟨10|

  Eigen::MatrixXcd rho11 = Eigen::MatrixXcd::Zero(4, 4);
  rho11(3, 3) = 1.0;  // |11⟩⟨11|

  // Create |+⟩|+⟩ state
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

  // Test two-qubit identity channel
  for (std::size_t i = 0; i < twoQubitStates.size(); ++i) {
    auto krausResult = ApplyChannel(identityKraus2Qubit, twoQubitStates[i]);
    auto ptmResult = ApplyChannel(identityPTM2Qubit, twoQubitStates[i]);
    EXPECT_TRUE(MatricesApproximatelyEqual(krausResult, ptmResult, 1e-10))
        << "2-qubit identity channel should produce identical results for " << twoQubitStateNames[i];
  }

  // Test two-qubit depolarizing channel
  for (std::size_t i = 0; i < twoQubitStates.size(); ++i) {
    auto krausResult = ApplyChannel(depolarizingKraus2Qubit, twoQubitStates[i]);
    auto ptmResult = ApplyChannel(depolarizingPTM2Qubit, twoQubitStates[i]);
    EXPECT_TRUE(MatricesApproximatelyEqual(krausResult, ptmResult, 1e-10))
        << "2-qubit depolarizing channel should produce identical results for " << twoQubitStateNames[i];
  }

  // Test two-qubit amplitude damping channel
  for (std::size_t i = 0; i < twoQubitStates.size(); ++i) {
    auto krausResult = ApplyChannel(amplitudeDampingKraus2Qubit, twoQubitStates[i]);
    auto ptmResult = ApplyChannel(amplitudeDampingPTM2Qubit, twoQubitStates[i]);
    EXPECT_TRUE(MatricesApproximatelyEqual(krausResult, ptmResult, 1e-10))
        << "2-qubit amplitude damping channel should produce identical results for " << twoQubitStateNames[i];
  }

  // Test linearity property for both representations
  auto result1Kraus = ApplyChannel(depolarizingKraus, rho0);
  auto result2Kraus = ApplyChannel(depolarizingKraus, rho1);
  auto resultMixedKraus = ApplyChannel(depolarizingKraus, rhoMixed);
  auto expectedMixedKraus = 0.7 * result1Kraus + 0.3 * result2Kraus;
  EXPECT_TRUE(MatricesApproximatelyEqual(resultMixedKraus, expectedMixedKraus, 1e-10))
      << "Kraus channel application should be linear";

  auto result1PTM = ApplyChannel(depolarizingPTM, rho0);
  auto result2PTM = ApplyChannel(depolarizingPTM, rho1);
  auto resultMixedPTM = ApplyChannel(depolarizingPTM, rhoMixed);
  auto expectedMixedPTM = 0.7 * result1PTM + 0.3 * result2PTM;
  EXPECT_TRUE(MatricesApproximatelyEqual(resultMixedPTM, expectedMixedPTM, 1e-10))
      << "PTM channel application should be linear";

  // Verify that both representations give the same linear result
  EXPECT_TRUE(MatricesApproximatelyEqual(resultMixedKraus, resultMixedPTM, 1e-10))
      << "Both Kraus and PTM should give identical linear results";
}

////////////////////////////////////////////////////////////
/// @brief Test for channel extension
///
/// This test checks that single-qubit channels are extended correctly
/// to multi-qubit channels using tensor products.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ChannelExtension) {
  // Test extending identity channel to 2 qubits
  auto identityPTM = ComputePauliTransferMatrix(identityKraus);
  auto extendedPTM = ExtendChannel(identityPTM, 2);
  EXPECT_EQ(extendedPTM.rows(), 16) << "Extended PTM should be 16x16 for 2 qubits";
  EXPECT_EQ(extendedPTM.cols(), 16) << "Extended PTM should be 16x16 for 2 qubits";

  // Test extending depolarizing channel to 2 qubits
  auto depolarizingPTM = ComputePauliTransferMatrix(depolarizingKraus);
  auto extendedDepolarizingPTM = ExtendChannel(depolarizingPTM, 2);
  EXPECT_EQ(extendedDepolarizingPTM.rows(), 16) << "Extended depolarizing PTM should be 16x16 for 2 qubits";
  EXPECT_EQ(extendedDepolarizingPTM.cols(), 16) << "Extended depolarizing PTM should be 16x16 for 2 qubits";

  // Test extending to 3 qubits
  auto extended3QubitPTM = ExtendChannel(identityPTM, 3);
  EXPECT_EQ(extended3QubitPTM.rows(), 64) << "Extended PTM should be 64x64 for 3 qubits";
  EXPECT_EQ(extended3QubitPTM.cols(), 64) << "Extended PTM should be 64x64 for 3 qubits";

  // Test Kraus operator extension
  auto extendedKraus = ExtendChannel(identityKraus, 2);
  EXPECT_EQ(extendedKraus.size(), 1) << "Extended identity Kraus should have 1 operator";
  EXPECT_EQ(extendedKraus[0].rows(), 4) << "Extended Kraus operator should be 4x4 for 2 qubits";
  EXPECT_EQ(extendedKraus[0].cols(), 4) << "Extended Kraus operator should be 4x4 for 2 qubits";

  // Test extending amplitude damping channel to 2 qubits
  auto amplitudeDampingPTM = ComputePauliTransferMatrix(amplitudeDampingKraus);
  auto extendedAmplitudeDampingPTM = ExtendChannel(amplitudeDampingPTM, 2);
  EXPECT_EQ(extendedAmplitudeDampingPTM.rows(), 16) << "Extended amplitude damping PTM should be 16x16 for 2 qubits";
  EXPECT_EQ(extendedAmplitudeDampingPTM.cols(), 16) << "Extended amplitude damping PTM should be 16x16 for 2 qubits";

  // Test Kraus operator extension for amplitude damping
  auto extendedAmplitudeDampingKraus = ExtendChannel(amplitudeDampingKraus, 2);
  EXPECT_EQ(extendedAmplitudeDampingKraus.size(), amplitudeDampingKraus.size() * amplitudeDampingKraus.size())
      << "Extended amplitude damping Kraus should have correct number of operators for 2 qubits";

  auto extendedAmplitudeDampingKrausPTM = ComputePauliTransferMatrix(extendedAmplitudeDampingKraus);
  EXPECT_TRUE(MatricesApproximatelyEqual(extendedAmplitudeDampingPTM, extendedAmplitudeDampingKrausPTM))
      << "Extended amplitude damping PTM and Kraus PTM should match";
}

////////////////////////////////////////////////////////////
/// @brief Test for PTM computation from Kraus operators
///
/// This test checks that Pauli Transfer Matrices are computed
/// correctly from Kraus operators, checking the conversion is accurate.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, PTMComputationFromKraus) {
  // Test identity channel PTM
  auto identityPTM = ComputePauliTransferMatrix(identityKraus);
  Eigen::MatrixXd expectedIdentity = Eigen::MatrixXd::Identity(4, 4);
  EXPECT_TRUE(MatricesApproximatelyEqual(identityPTM, expectedIdentity))
      << "Identity channel PTM should be identity matrix";

  // Test depolarizing channel PTM
  auto depolarizingPTM = ComputePauliTransferMatrix(depolarizingKraus);
  EXPECT_EQ(depolarizingPTM.rows(), 4) << "Depolarizing PTM should be 4x4";
  EXPECT_EQ(depolarizingPTM.cols(), 4) << "Depolarizing PTM should be 4x4";

  // Check that PTM is real
  for (Eigen::Index i = 0; i < depolarizingPTM.rows(); ++i) {
    for (Eigen::Index j = 0; j < depolarizingPTM.cols(); ++j) {
      EXPECT_TRUE(std::isfinite(depolarizingPTM(i, j))) << "PTM elements should be finite";
    }
  }

  // Test amplitude damping channel PTM
  auto amplitudeDampingPTM = ComputePauliTransferMatrix(amplitudeDampingKraus);
  EXPECT_EQ(amplitudeDampingPTM.rows(), 4) << "Amplitude damping PTM should be 4x4";
  EXPECT_EQ(amplitudeDampingPTM.cols(), 4) << "Amplitude damping PTM should be 4x4";
}

////////////////////////////////////////////////////////////
/// @brief Test for Choi matrix construction from Kraus operators
///
/// This test checks that Choi matrices are constructed correctly
/// from Kraus operators, checking the conversion is accurate.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ChoiConstructionFromKraus) {
  // Test identity channel Choi matrix
  auto identityChoi = ConstructChoiFromKraus(identityKraus);
  EXPECT_EQ(identityChoi.rows(), 4) << "Single qubit Choi matrix should be 4x4";
  EXPECT_EQ(identityChoi.cols(), 4) << "Single qubit Choi matrix should be 4x4";
  EXPECT_EQ(identityChoi.trace().real(), 1.0) << "Single qubit Choi matrix should be normalized";

  // Test 2-qubit identity channel Choi matrix
  auto identity2QubitChoi = ConstructChoiFromKraus(ExtendChannel(identityKraus, 2));
  EXPECT_EQ(identity2QubitChoi.rows(), 16) << "2-qubit Choi matrix should be 16x16";
  EXPECT_EQ(identity2QubitChoi.cols(), 16) << "2-qubit Choi matrix should be 16x16";
  EXPECT_EQ(identity2QubitChoi.trace().real(), 1.0) << "2-qubit Choi matrix should be normalized";

  // Check that Choi matrix is positive semidefinite
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> solver(identityChoi);
  for (Eigen::Index i = 0; i < solver.eigenvalues().size(); ++i) {
    EXPECT_GE(solver.eigenvalues()(i), -1e-10) << "Choi matrix should be positive semidefinite";
  }

  // Test depolarizing channel Choi matrix
  auto depolarizingChoi = ConstructChoiFromKraus(depolarizingKraus);
  EXPECT_EQ(depolarizingChoi.rows(), 4) << "Depolarizing Choi matrix should be 4x4";
  EXPECT_EQ(depolarizingChoi.cols(), 4) << "Depolarizing Choi matrix should be 4x4";

  // Check that Choi matrix is positive semidefinite
  solver.compute(depolarizingChoi);
  for (Eigen::Index i = 0; i < solver.eigenvalues().size(); ++i) {
    EXPECT_GE(solver.eigenvalues()(i), -1e-10) << "Choi matrix should be positive semidefinite";
  }
}

////////////////////////////////////////////////////////////
/// @brief Test for Choi matrix construction from PTM
///
/// This test checks that Choi matrices are constructed correctly
/// from Pauli Transfer Matrices, checking the conversion is accurate.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ChoiConstructionFromPTM) {
  // Test identity channel
  auto identityPTM = ComputePauliTransferMatrix(identityKraus);
  auto identityChoiFromPTM = ConstructChoiFromPTM(identityPTM);
  auto identityChoiFromKraus = ConstructChoiFromKraus(identityKraus);

  EXPECT_TRUE(MatricesApproximatelyEqual(identityChoiFromPTM, identityChoiFromKraus))
      << "Choi matrices from PTM and Kraus should match for identity channel";
  EXPECT_EQ(identityChoiFromPTM.trace().real(), 1.0) << "Identity Choi matrix should be normalized";

  // Test 2-qubit identity channel Choi matrix
  auto identity2QubitChoiFromPTM = ConstructChoiFromPTM(ExtendChannel(identityPTM, 2));
  auto identity2QubitChoiFromKraus = ConstructChoiFromKraus(ExtendChannel(identityKraus, 2));
  EXPECT_TRUE(MatricesApproximatelyEqual(identity2QubitChoiFromPTM, identity2QubitChoiFromKraus))
      << "Choi matrices from PTM and Kraus should match for 2-qubit identity channel";
  EXPECT_EQ(identity2QubitChoiFromPTM.trace().real(), 1.0) << "2-qubit Identity Choi matrix should be normalized";

  // Test depolarizing channel
  auto depolarizingPTM = ComputePauliTransferMatrix(depolarizingKraus);
  auto depolarizingChoiFromPTM = ConstructChoiFromPTM(depolarizingPTM);
  auto depolarizingChoiFromKraus = ConstructChoiFromKraus(depolarizingKraus);

  EXPECT_TRUE(MatricesApproximatelyEqual(depolarizingChoiFromPTM, depolarizingChoiFromKraus))
      << "Choi matrices from PTM and Kraus should match for depolarizing channel";
}

////////////////////////////////////////////////////////////
/// @brief Test for PTM construction from Choi matrix
///
/// This test checks that Pauli Transfer Matrices are constructed correctly
/// from Choi matrices, checking the conversion is accurate.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, PTMConstructionFromChoi) {
  // Test identity channel
  auto identityChoi = ConstructChoiFromKraus(identityKraus);
  auto identityPTMFromChoi = ConstructPTMFromChoi(identityChoi);
  auto identityPTMFromKraus = ComputePauliTransferMatrix(identityKraus);

  EXPECT_TRUE(MatricesApproximatelyEqual(identityPTMFromChoi, identityPTMFromKraus))
      << "PTMs from Choi and Kraus should match for identity channel";

  // Test depolarizing channel
  auto depolarizingChoi = ConstructChoiFromKraus(depolarizingKraus);
  auto depolarizingPTMFromChoi = ConstructPTMFromChoi(depolarizingChoi);
  auto depolarizingPTMFromKraus = ComputePauliTransferMatrix(depolarizingKraus);

  EXPECT_TRUE(MatricesApproximatelyEqual(depolarizingPTMFromChoi, depolarizingPTMFromKraus))
      << "PTMs from Choi and Kraus should match for depolarizing channel";
}

////////////////////////////////////////////////////////////
/// @brief Test for Kraus operator reconstruction from Choi matrix
///
/// This test checks that Kraus operators are reconstructed correctly
/// from Choi matrices, checking the conversion is accurate.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, KrausReconstructionFromChoi) {
  // Test identity channel
  auto identityChoi = ConstructChoiFromKraus(identityKraus);
  auto reconstructedKraus = ConstructKrausFromChoi(identityChoi);

  // The reconstructed Kraus operators should reproduce the same channel
  auto originalResult = ApplyChannel(identityKraus, rho0);
  auto reconstructedResult = ApplyChannel(reconstructedKraus, rho0);
  EXPECT_TRUE(MatricesApproximatelyEqual(originalResult, reconstructedResult))
      << "Reconstructed Kraus operators should reproduce the same channel";

  // Test depolarizing channel
  auto depolarizingChoi = ConstructChoiFromKraus(depolarizingKraus);
  auto reconstructedDepolarizingKraus = ConstructKrausFromChoi(depolarizingChoi);

  originalResult = ApplyChannel(depolarizingKraus, rho0);
  reconstructedResult = ApplyChannel(reconstructedDepolarizingKraus, rho0);
  EXPECT_TRUE(MatricesApproximatelyEqual(originalResult, reconstructedResult))
      << "Reconstructed Kraus operators should reproduce the same channel";

  // Test amplitude damping channel
  auto amplitudeDampingChoi = ConstructChoiFromKraus(amplitudeDampingKraus);
  auto reconstructedAmplitudeDampingKraus = ConstructKrausFromChoi(amplitudeDampingChoi);

  originalResult = ApplyChannel(amplitudeDampingKraus, rho0);
  reconstructedResult = ApplyChannel(reconstructedAmplitudeDampingKraus, rho0);
  EXPECT_TRUE(MatricesApproximatelyEqual(originalResult, reconstructedResult))
      << "Reconstructed Kraus operators should reproduce the same channel";
}

////////////////////////////////////////////////////////////
/// @brief Test for channel conversion sequence: Kraus to PTM to Choi to Kraus to Choi to PTM to Choi
///
/// This test checks that successive representation conversions preserve the channel.
/// The PTM matrices should be the same and the Choi matrices should be the same.
/// Kraus lists need not match because a channel can have multiple Kraus representations.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ChannelConversionSequence) {
  // Start with depolarizing channel
  auto originalKraus = depolarizingKraus;

  // Step 1: Kraus to PTM
  auto ptm1 = ComputePauliTransferMatrix(originalKraus);

  // Step 2: PTM to Choi
  auto choi1 = ConstructChoiFromPTM(ptm1);

  // Step 3: Choi to Kraus
  auto kraus2 = ConstructKrausFromChoi(choi1);

  // Step 4: Kraus to Choi
  auto choi2 = ConstructChoiFromKraus(kraus2);

  // Step 5: Choi to PTM
  auto ptm2 = ConstructPTMFromChoi(choi2);

  // Step 6: PTM to Choi
  auto choi3 = ConstructChoiFromPTM(ptm2);

  // The PTM matrices should be the same
  EXPECT_TRUE(MatricesApproximatelyEqual(ptm1, ptm2)) << "PTM matrices should be the same after conversion sequence";

  // The Choi matrices should be the same
  EXPECT_TRUE(MatricesApproximatelyEqual(choi1, choi2)) << "Choi matrices should be the same after conversion sequence";
  EXPECT_TRUE(MatricesApproximatelyEqual(choi1, choi3)) << "Choi matrices should be the same after conversion sequence";

  // Test that the channel action is preserved
  auto originalResult = ApplyChannel(originalKraus, rho0);
  auto convertedResult = ApplyChannel(ptm2, rho0);
  EXPECT_TRUE(MatricesApproximatelyEqual(originalResult, convertedResult))
      << "Channel action should be preserved through conversion sequence";

  // Test with different input states
  originalResult = ApplyChannel(originalKraus, rhoPlus);
  convertedResult = ApplyChannel(ptm2, rhoPlus);
  EXPECT_TRUE(MatricesApproximatelyEqual(originalResult, convertedResult))
      << "Channel action should be preserved through conversion sequence for different states";
}

////////////////////////////////////////////////////////////
/// @brief Test for stabilizer channel PTM generation
///
/// This test checks that stabilizer channel PTMs are generated correctly
/// for both single and two-qubit channels.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, StabilizerChannelPTMGeneration) {
  // Test single qubit stabilizer channels
  const auto& singleQubitPTMs = GetSingleQubitStabilizerChannelPTMs();
  EXPECT_EQ(singleQubitPTMs.size(), 24 + 6)
      << "Should have 24 clifford and 6 reset channels in the single qubit stabilizer channels";

  // Check that all PTMs are 4x4
  for (const auto& [name, ptm] : singleQubitPTMs) {
    EXPECT_EQ(ptm.rows(), 4) << "Single qubit PTM should be 4x4 for channel: " << name;
    EXPECT_EQ(ptm.cols(), 4) << "Single qubit PTM should be 4x4 for channel: " << name;
  }

  // Test two qubit stabilizer channels
  const auto& twoQubitPTMs = GetTwoQubitStabilizerChannelPTMs();
  EXPECT_EQ(twoQubitPTMs.size(), 11520 + 30)
      << "Should have 11520 clifford and 30 reset channels in the two qubit stabilizer channels";

  // Check that all PTMs are 16x16
  for (const auto& [name, ptm] : twoQubitPTMs) {
    EXPECT_EQ(ptm.rows(), 16) << "Two qubit PTM should be 16x16 for channel: " << name;
    EXPECT_EQ(ptm.cols(), 16) << "Two qubit PTM should be 16x16 for channel: " << name;
  }

  // Test general stabilizer channel function
  const auto& singleQubitPTMsGeneral = GetStabilizerChannelPTMs(1);
  const auto& twoQubitPTMsGeneral = GetStabilizerChannelPTMs(2);

  EXPECT_EQ(singleQubitPTMs.size(), singleQubitPTMsGeneral.size())
      << "General function should return same number of single qubit channels";
  EXPECT_EQ(twoQubitPTMs.size(), twoQubitPTMsGeneral.size())
      << "General function should return same number of two qubit channels";
}

////////////////////////////////////////////////////////////
/// @brief Test for channel infidelity calculations
///
/// This test checks that channel infidelity is calculated correctly
/// for both PTM and Kraus operator representations.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ChannelInfidelityCalculations) {
  // Test identity channel (should have zero infidelity)
  auto identityPTM = ComputePauliTransferMatrix(identityKraus);
  auto identityInfidelityPTM = CalculateChannelInfidelity(identityPTM);
  auto identityInfidelityKraus = CalculateChannelInfidelity(identityKraus);
  EXPECT_NEAR(identityInfidelityPTM, identityInfidelityKraus, 1e-10)
      << "Identity channel infidelity should be the same for PTM and Kraus";
  EXPECT_NEAR(identityInfidelityPTM, 0.0, 1e-10) << "Identity channel should have zero infidelity";

  // Test depolarizing channel infidelity
  auto depolarizingPTM = ComputePauliTransferMatrix(depolarizingKraus);
  auto depolarizingInfidelityPTM = CalculateChannelInfidelity(depolarizingPTM);
  auto depolarizingInfidelityKraus = CalculateChannelInfidelity(depolarizingKraus);
  EXPECT_NEAR(depolarizingInfidelityPTM, depolarizingInfidelityKraus, 1e-10)
      << "Depolarizing channel infidelity should be the same for PTM and Kraus";
  EXPECT_GT(depolarizingInfidelityPTM, 0.0) << "Depolarizing channel should have positive infidelity";
  EXPECT_LT(depolarizingInfidelityPTM, 1.0) << "Depolarizing channel infidelity should be less than 1";

  // Test amplitude damping channel for two qubits
  auto ampDampInfidelity2QubitKraus = CalculateChannelInfidelity(ExtendChannel(amplitudeDampingKraus, 2));
  auto amplitudeDampingPTM = ComputePauliTransferMatrix(amplitudeDampingKraus);
  auto ampDampInfidelity2QubitPTM = CalculateChannelInfidelity(ExtendChannel(amplitudeDampingPTM, 2));
  EXPECT_NEAR(ampDampInfidelity2QubitPTM, ampDampInfidelity2QubitKraus, 1e-10)
      << "Amplitude damping 2-qubit channel infidelity should be the same for PTM and Kraus";
  EXPECT_GT(ampDampInfidelity2QubitPTM, 0.0) << "Amplitude damping 2-qubit channel should have positive infidelity";
  EXPECT_LT(ampDampInfidelity2QubitPTM, 1.0) << "Amplitude damping 2-qubit channel infidelity should be less than 1";
}

////////////////////////////////////////////////////////////
/// @brief Compare the pure-state objective and analytic gradient with independent density-matrix calculations.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, PureStateFidelityObjectiveAndGradient) {
  for (const std::size_t qubits : {1U, 2U}) {
    auto kraus = ExtendChannel(amplitudeDampingKraus, qubits);
    const Eigen::Index dimension = kraus.front().rows();
    Eigen::MatrixXcd fourier(dimension, dimension);
    for (Eigen::Index row = 0; row < dimension; ++row) {
      for (Eigen::Index col = 0; col < dimension; ++col) {
        fourier(row, col) = std::exp(std::complex<double>(0.0, 2.0 * M_PI * row * col / dimension)) / std::sqrt(dimension);
      }
    }
    for (auto& op : kraus) op = (fourier * op).eval();
    const auto DensityObjective = [&](const std::vector<double>& angles) {
      Eigen::VectorXcd state(dimension);
      double product = 1.0;
      for (Eigen::Index i = 0; i < dimension; ++i) {
        state(i) = product * (i + 1 < dimension ? std::cos(angles[i] / 4.0) : 1.0);
        if (i > 0) state(i) *= std::exp(std::complex<double>(0.0, angles[dimension + i - 2]));
        if (i + 1 < dimension) product *= std::sin(angles[i] / 4.0);
      }
      const Eigen::MatrixXcd density = state * state.adjoint();
      return (density * ApplyChannel(kraus, density)).trace().real();
    };
    for (const double origin : {0.0, 0.73, 2.0 * M_PI, -1.4, 4.0 * M_PI}) {
      std::vector<double> angles(2 * (dimension - 1), origin);
      if (origin == 0.73) {
        for (std::size_t i = 0; i < angles.size(); ++i) angles[i] += 0.29 * i;
      }
      std::vector<double> gradient(angles.size()), unused;
      const double value = ObjectiveChannelFidelityKraus(angles, gradient, &kraus);
      EXPECT_NEAR(value, DensityObjective(angles), 2e-14);
      EXPECT_DOUBLE_EQ(value, ObjectiveChannelFidelityKraus(angles, unused, &kraus));
      constexpr double step = 1e-5;
      for (std::size_t coordinate = 0; coordinate < angles.size(); ++coordinate) {
        SCOPED_TRACE(::testing::Message() << "qubits=" << qubits << " origin=" << origin << " coordinate=" << coordinate);
        auto plus = angles, minus = angles;
        plus[coordinate] += step;
        minus[coordinate] -= step;
        const double difference = (DensityObjective(plus) - DensityObjective(minus)) / (2.0 * step);
        EXPECT_TRUE(std::isfinite(gradient[coordinate]));
        EXPECT_NEAR(gradient[coordinate], difference, 3e-9);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Check known worst-case values across weak noise, arities, and equivalent channel representations.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, WorstCaseInfidelityKnownChannelsAndWeakNoise) {
  const Eigen::MatrixXcd x = (Eigen::MatrixXcd(2, 2) << 0.0, 1.0, 1.0, 0.0).finished();
  const Eigen::MatrixXcd y = (Eigen::MatrixXcd(2, 2) << 0.0, std::complex<double>(0, -1),
      std::complex<double>(0, 1), 0.0).finished();
  const Eigen::MatrixXcd z = (Eigen::MatrixXcd(2, 2) << 1.0, 0.0, 0.0, -1.0).finished();
  const Eigen::MatrixXcd axis = (x + 2.0 * y + 3.0 * z) / std::sqrt(14.0);
  for (const double strength : {0.0, 1e-8, 1e-5, 1e-3, 0.2}) {
    for (const std::size_t qubits : {1U, 2U}) {
      SCOPED_TRACE(::testing::Message() << "strength=" << strength << " qubits=" << qubits);
      const Eigen::Index dimension = Eigen::Index{1} << qubits;
      const Eigen::MatrixXcd identity = Eigen::MatrixXcd::Identity(dimension, dimension);
      Eigen::MatrixXcd generator = axis;
      if (qubits == 2) generator = Eigen::kroneckerProduct(axis, x).eval();
      const std::vector<Eigen::MatrixXcd> rotation = {
          std::sqrt(1.0 - strength) * identity + std::complex<double>(0.0, std::sqrt(strength)) * generator};
      const double tolerance = std::max(2e-12, strength * 1e-8);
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
      for (auto& op : extended) op *= std::complex<double>(0.0, 1.0);
      EXPECT_NEAR(CalculateChannelInfidelity(extended), calculated, tolerance);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Reject malformed WRST inputs before invoking the numerical search.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, WorstCaseInfidelityRejectsInvalidInputs) {
  EXPECT_THROW(CalculateChannelInfidelity(std::vector<Eigen::MatrixXcd>{}), std::invalid_argument);
  EXPECT_THROW(CalculateChannelInfidelity(std::vector<Eigen::MatrixXcd>{Eigen::MatrixXcd(0, 0)}), std::invalid_argument);
  EXPECT_THROW(CalculateChannelInfidelity(std::vector<Eigen::MatrixXcd>{Eigen::MatrixXcd::Zero(2, 3)}), std::invalid_argument);
  auto invalid = identityKraus;
  invalid.push_back(Eigen::MatrixXcd::Identity(4, 4));
  EXPECT_THROW(CalculateChannelInfidelity(invalid), std::invalid_argument);
  invalid = identityKraus;
  invalid.front()(0, 0) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(CalculateChannelInfidelity(invalid), std::invalid_argument);
  std::vector<double> wrongAngles(1), unused;
  EXPECT_THROW(ObjectiveChannelFidelityKraus(wrongAngles, unused, &identityKraus), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Verify average channel infidelity identity is zero.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, AverageChannelInfidelityIdentityIsZero) {
  EXPECT_DOUBLE_EQ(CalculateAverageChannelInfidelity(identityKraus), 0.0);
}

////////////////////////////////////////////////////////////
/// @brief Verify average channel infidelity matches Kraus trace formula.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, AverageChannelInfidelityMatchesKrausTraceFormula) {
  const double gamma = 0.1;
  const double traceNormSum =
      std::norm(std::complex<double>(1.0 + std::sqrt(1.0 - gamma), 0.0)) + std::norm(std::complex<double>(0.0, 0.0));
  const double expectedAverageInfidelity = 1.0 - ((2.0 + traceNormSum) / (2.0 * 3.0));

  EXPECT_NEAR(CalculateAverageChannelInfidelity(amplitudeDampingKraus), expectedAverageInfidelity, 1e-12);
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
    const auto decompose = [&](const Eigen::MatrixXd& ptm) {
      if (solver == 0)
        return CalculateChannelDistribution(ptm, infidelity, basis);
      if (solver == 1)
        return CalculateSparseChannelDistribution(ptm, infidelity, basis);
      return CalculateSparseApproximateChannelDistribution(ptm, infidelity, 0.0, basis);
    };
    for (Eigen::Index column = 0; column < target.cols(); ++column) {
      for (const double sign : {-1.0, 1.0}) {
        SCOPED_TRACE("solver=" + std::to_string(solver) + " column=" + std::to_string(column) +
                     " sign=" + std::to_string(sign));
        Eigen::MatrixXd perturbed = target;
        perturbed(0, column) += sign * 5e-11;
        std::unordered_map<std::string, double> distribution;
        ASSERT_NO_THROW(distribution = decompose(perturbed));
        double weightSum = 0.0;
        Eigen::MatrixXd reconstructed = Eigen::MatrixXd::Zero(4, 4);
        for (const auto& [label, weight] : distribution) {
          weightSum += weight;
          reconstructed += weight * basis.at(label);
        }
        EXPECT_NEAR(weightSum, 1.0, 1e-10);
        EXPECT_LT((reconstructed - perturbed).norm(), 1e-6);
        perturbed = target;
        perturbed(0, column) += sign * 2e-10;
        EXPECT_THROW(decompose(perturbed), std::invalid_argument);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Test for channel distribution calculations
///
/// This test checks that channel distributions are calculated correctly
/// for both exact and sampling distributions.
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

  // Test with identity channel
  auto identityPTM = ComputePauliTransferMatrix(identityKraus);
  auto distribution = CalculateChannelDistribution(identityPTM, 0.0);

  double identitySum = 0.0;
  for (const auto& [operation, weight] : distribution) {
    identitySum += weight;
  }
  EXPECT_NEAR(identitySum, 1.0, 1e-10) << "Identity-channel distribution should sum to 1";
  EXPECT_TRUE(MatricesApproximatelyEqual(
      identityPTM, ReconstructPtmFromDistribution(identityPTM, distribution, stabilizerPTMs1Q), 1e-8))
      << "Reconstructed PTM from stabilizer distribution should match identity channel PTM";

  // Test with depolarizing channel
  auto depolarizingPTM = ComputePauliTransferMatrix(depolarizingKraus);
  auto depolarizingInfidelity = CalculateChannelInfidelity(depolarizingPTM);
  auto depolarizingDistribution = CalculateChannelDistribution(depolarizingPTM, depolarizingInfidelity);

  // Check that distribution sums to 1
  double sum = 0.0;
  for (const auto& [operation, weight] : depolarizingDistribution) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, 1e-10) << "Distribution should sum to 1";
  EXPECT_TRUE(MatricesApproximatelyEqual(
      depolarizingPTM,
      ReconstructPtmFromDistribution(depolarizingPTM, depolarizingDistribution, stabilizerPTMs1Q),
      1e-8))
      << "Reconstructed PTM from stabilizer distribution should match depolarizing channel PTM";

  // Test sampling distribution calculation
  auto samplingDistribution = CalculateSamplingDistribution(depolarizingDistribution);

  // Check that sampling distribution sums to 1
  sum = 0.0;
  for (const auto& [operation, weight] : samplingDistribution) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, 1e-10) << "Sampling distribution should sum to 1";

  auto amplitudeDampingPTM = ComputePauliTransferMatrix(amplitudeDampingKraus);
  auto amplitudeDamping2QubitPTM = ExtendChannel(amplitudeDampingPTM, 2);
  auto amplitudeDamping2QubitInfidelity = CalculateChannelInfidelity(amplitudeDamping2QubitPTM);
  auto amplitudeDamping2QubitDistribution =
      CalculateChannelDistribution(amplitudeDamping2QubitPTM, amplitudeDamping2QubitInfidelity);

  // Check that distribution sums to 1
  sum = 0.0;
  for (const auto& [operation, weight] : amplitudeDamping2QubitDistribution) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, 1e-10) << "Two-qubit amplitude damping distribution should sum to 1";
  EXPECT_TRUE(MatricesApproximatelyEqual(
      amplitudeDamping2QubitPTM,
      ReconstructPtmFromDistribution(amplitudeDamping2QubitPTM, amplitudeDamping2QubitDistribution, stabilizerPTMs2Q),
      1e-6))
      << "Reconstructed 2-qubit PTM from stabilizer distribution should match extended amplitude damping PTM";
  ASSERT_TRUE(amplitudeDamping2QubitDistribution.contains("I"));
  const double amplitudeDamping2QubitDistance =
      (amplitudeDamping2QubitPTM - stabilizerPTMs2Q.at("I")).norm() / std::max(1.0, stabilizerPTMs2Q.at("I").norm());
  const double amplitudeDamping2QubitNonidentityWeight = 1.0 - amplitudeDamping2QubitDistribution.at("I");
  EXPECT_GE(amplitudeDamping2QubitNonidentityWeight, amplitudeDamping2QubitDistance / 10.0 - 1e-10);
  EXPECT_LE(amplitudeDamping2QubitNonidentityWeight, 10.0 * amplitudeDamping2QubitDistance + 1e-10);

  auto amplitudeDamping2QubitSamplingDistribution = CalculateSamplingDistribution(amplitudeDamping2QubitDistribution);
  sum = 0.0;
  for (const auto& [operation, weight] : amplitudeDamping2QubitSamplingDistribution) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, 1e-10) << "Sampling distribution should sum to 1";
}

////////////////////////////////////////////////////////////
/// @brief Verify channel distribution defaults to identity dominant anchor.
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

  EXPECT_TRUE(MatricesApproximatelyEqual(reconstruction, targetPTM, 1e-8))
      << "Identity-anchored standard distribution should reconstruct the unitary channel.";
  ASSERT_TRUE(distribution.contains("I"));
  ASSERT_LT(distribution.at("I"), 1.0 - 1e-12);

  const double dominantChannelDistance =
      (targetPTM - stabilizerPTMs1Q.at("I")).norm() / std::max(1.0, stabilizerPTMs1Q.at("I").norm());
  const double nonidentityWeight = 1.0 - distribution.at("I");
  EXPECT_GE(nonidentityWeight, dominantChannelDistance / 10.0 - 1e-10);
  EXPECT_LE(nonidentityWeight, 10.0 * dominantChannelDistance + 1e-10);
}

////////////////////////////////////////////////////////////
/// @brief Verify sparse channel distribution defaults to identity dominant anchor.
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

  EXPECT_TRUE(MatricesApproximatelyEqual(reconstruction, targetPTM, 1e-8))
      << "Identity-anchored sparse distribution should reconstruct the unitary channel.";
  ASSERT_TRUE(sparseDistribution.contains("I"));
  ASSERT_LT(sparseDistribution.at("I"), 1.0 - 1e-12);

  const double dominantChannelDistance =
      (targetPTM - stabilizerPTMs1Q.at("I")).norm() / std::max(1.0, stabilizerPTMs1Q.at("I").norm());
  const double nonidentityWeight = 1.0 - sparseDistribution.at("I");
  EXPECT_GE(nonidentityWeight, dominantChannelDistance / 10.0 - 1e-10);
  EXPECT_LE(nonidentityWeight, 10.0 * dominantChannelDistance + 1e-10);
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
        TestChannelCalculationsReconstructFromDistribution(targetPTM, distribution, basis), targetPTM, 1e-8));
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
  EXPECT_LE(rootMeanSquaredEntryDifference, targetInfidelity * 1e-8);
}

////////////////////////////////////////////////////////////
/// @brief Verify dominant proxy term uses final weight distance band.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, DominantProxyTermUsesFinalWeightDistanceBand) {
  std::unordered_map<std::string, Eigen::MatrixXd> basis;
  basis["I"] = ComputePauliTransferMatrix({I});
  basis["X"] = ComputePauliTransferMatrix({X});
  ASSERT_FALSE(CheckChannelsSpanChannel(basis.at("I"), {{"X", basis.at("X")}}, 1e-10));

  const double nonidentityWeight = 0.01;
  const Eigen::MatrixXd targetPTM = (1.0 - nonidentityWeight) * basis.at("I") + nonidentityWeight * basis.at("X");
  const double dominantChannelDistance = (targetPTM - basis.at("I")).norm() / std::max(1.0, basis.at("I").norm());

  const auto standardDistribution = CalculateChannelDistribution(targetPTM, nonidentityWeight, basis, false);
  const auto sparseDistribution = CalculateSparseChannelDistribution(targetPTM, nonidentityWeight, basis, false);

  for (const auto* distribution : {&standardDistribution, &sparseDistribution}) {
    const Eigen::MatrixXd reconstruction =
        TestChannelCalculationsReconstructFromDistribution(targetPTM, *distribution, basis);
    EXPECT_TRUE(MatricesApproximatelyEqual(reconstruction, targetPTM, 1e-8));
    ASSERT_TRUE(distribution->contains("I"));
    const double finalNonidentityWeight = 1.0 - distribution->at("I");
    EXPECT_GE(finalNonidentityWeight, dominantChannelDistance / 10.0 - 1e-10);
    EXPECT_LE(finalNonidentityWeight, 10.0 * dominantChannelDistance + 1e-10);

    double weightSum = 0.0;
    for (const auto& [_, weight] : *distribution) {
      weightSum += weight;
    }
    EXPECT_NEAR(weightSum, 1.0, 1e-10);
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
/// @brief Verify channel distribution allows proxy l1 above former cap.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ChannelDistributionAllowsProxyL1AboveFormerCap) {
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

  EXPECT_TRUE(MatricesApproximatelyEqual(reconstruction, targetPTM, 1e-8))
      << "Distribution should reconstruct a channel whose proxy L1 exceeds the former cap.";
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
  EXPECT_NEAR(solvedGamma, gamma, 1e-8);
  EXPECT_NEAR(proxyL1, 3.2, 1e-7);
  EXPECT_GT(proxyL1, 3.1);
}

////////////////////////////////////////////////////////////
/// @brief Verify restricted distribution minimax tracks stable reference across degenerate basis.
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
      TestChannelCalculationsReconstructFromDistribution(targetPTM, firstDistribution, basis), 1e-8));

  const double solvedGamma = 1.0 - firstDistribution.at("I");
  EXPECT_NEAR((firstDistribution.at("XA") + firstDistribution.at("XB")) / solvedGamma, 1.3, 1e-7);
  EXPECT_NEAR((firstDistribution.at("YA") + firstDistribution.at("YB")) / solvedGamma, -0.3, 1e-7);
  for (const std::string label : {"XA", "XB", "YA", "YB"}) {
    const double referenceProxyWeight = referenceDistribution.at(label) / gamma;
    const double solvedProxyWeight = firstDistribution.at(label) / solvedGamma;
    EXPECT_LE(std::abs(solvedProxyWeight / referenceProxyWeight - 1.0), 0.5002);
  }

  double proxyL1 = 0.0;
  for (const auto& [label, weight] : firstDistribution) {
    EXPECT_NEAR(weight, secondDistribution.at(label), 1e-12);
    if (label != "I") {
      proxyL1 += std::abs(weight) / solvedGamma;
    }
  }
  const double proxyNegativity = std::max(0.0, 0.5 * (proxyL1 - 1.0));
  EXPECT_LE(proxyNegativity, 1.05 * 0.3 + 1e-8);
}

////////////////////////////////////////////////////////////
/// @brief Verify restricted distribution minimax preserves tiny reference coefficient ratios.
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
  EXPECT_GT(std::abs(distribution.at("Y")), 1e-15);
  EXPECT_NEAR(distribution.at("X") / solvedGamma, 1.0 - targetTinyProxyWeight, 1e-8);
  EXPECT_NEAR(distribution.at("Y") / solvedGamma, targetTinyProxyWeight, 1e-8);
  EXPECT_TRUE(
      targetPTM.isApprox(TestChannelCalculationsReconstructFromDistribution(targetPTM, distribution, basis), 1e-8));
}

////////////////////////////////////////////////////////////
/// @brief Verify restricted distribution minimax allows target sign change.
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
  EXPECT_NEAR(distribution.at("X") / solvedGamma, 0.8, 1e-8);
  EXPECT_NEAR(distribution.at("Y") / solvedGamma, 0.2, 1e-8);
  EXPECT_TRUE(incompatibleTarget.isApprox(
      TestChannelCalculationsReconstructFromDistribution(incompatibleTarget, distribution, basis), 1e-8));
}

////////////////////////////////////////////////////////////
/// @brief Verify sparse channel distribution uses relative proxy l1 bound.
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

  EXPECT_TRUE(MatricesApproximatelyEqual(sparseReconstruction, targetPTM, 1e-8))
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
  EXPECT_NEAR(standardProxyL1, 3.2, 1e-7);
  EXPECT_GT(sparseProxyL1, 3.1);
  EXPECT_LE(sparseProxyL1, 1.0 + 1.05 * (standardProxyL1 - 1.0) + 1e-7);
}

////////////////////////////////////////////////////////////
/// @brief Test for numerical stability
///
/// This test checks that the functions are numerically stable
/// for various input ranges and edge cases.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, NumericalStability) {
  // Test with very small noise values
  double smallP = 1e-10;
  std::vector<Eigen::MatrixXcd> smallNoiseKraus = {
      std::sqrt(1 - 3 * smallP / 4) * I,
      std::sqrt(smallP / 4) * X,
      std::sqrt(smallP / 4) * Y,
      std::sqrt(smallP / 4) * Z};

  auto smallNoisePTM = ComputePauliTransferMatrix(smallNoiseKraus);
  EXPECT_TRUE(smallNoisePTM.allFinite()) << "PTM should be finite for small noise values";

  // Test channel infidelity for very small depolarizing noise
  auto smallDepolarizingInfidelity = CalculateChannelInfidelity(smallNoisePTM);
  EXPECT_GE(smallDepolarizingInfidelity, 0.0) << "Infidelity should be non-negative for small noise";
  EXPECT_LE(smallDepolarizingInfidelity, 1.0) << "Infidelity should be at most 1 for small noise";
  EXPECT_NEAR(smallDepolarizingInfidelity, 0.0, 1e-6) << "Infidelity should be very small for very small noise";

  // Test quasi-distribution normalization for very small noise
  auto smallNoiseDistribution = CalculateChannelDistribution(smallNoisePTM, smallP);
  double smallNoiseSum = 0.0;
  for (const auto& [operation, weight] : smallNoiseDistribution) {
    smallNoiseSum += weight;
  }
  EXPECT_NEAR(smallNoiseSum, 1.0, 1e-10) << "Sampling distribution should sum to 1 for very small noise";

  // Test amplitude damping with very small gamma
  double smallGamma = 1e-10;
  std::vector<Eigen::MatrixXcd> smallAmplitudeDampingKraus = {
      (Eigen::MatrixXcd(2, 2) << 1, 0, 0, std::sqrt(1 - smallGamma)).finished(),
      (Eigen::MatrixXcd(2, 2) << 0, std::sqrt(smallGamma), 0, 0).finished()};

  auto smallAmplitudeDampingPTM = ComputePauliTransferMatrix(smallAmplitudeDampingKraus);
  EXPECT_TRUE(smallAmplitudeDampingPTM.allFinite()) << "PTM should be finite for small amplitude damping";

  // Test channel infidelity for very small amplitude damping
  auto smallAmplitudeDampingInfidelity = CalculateChannelInfidelity(smallAmplitudeDampingPTM);
  EXPECT_GE(smallAmplitudeDampingInfidelity, 0.0) << "Infidelity should be non-negative for small amplitude damping";
  EXPECT_LE(smallAmplitudeDampingInfidelity, 1.0) << "Infidelity should be at most 1 for small amplitude damping";
  EXPECT_NEAR(smallAmplitudeDampingInfidelity, 0.0, 1e-6)
      << "Infidelity should be very small for very small amplitude damping";

  // Test quasi-distribution normalization for very small amplitude damping
  auto smallAmplitudeDampingDistribution = CalculateChannelDistribution(smallAmplitudeDampingPTM, smallGamma);
  double smallAmplitudeDampingSum = 0.0;
  for (const auto& [operation, weight] : smallAmplitudeDampingDistribution) {
    smallAmplitudeDampingSum += weight;
  }
  EXPECT_NEAR(smallAmplitudeDampingSum, 1.0, 1e-10)
      << "Sampling distribution should sum to 1 for very small amplitude damping";

  // Test with very large noise values
  double largeP = 0.99;
  std::vector<Eigen::MatrixXcd> largeNoiseKraus = {
      std::sqrt(1 - 3 * largeP / 4) * I,
      std::sqrt(largeP / 4) * X,
      std::sqrt(largeP / 4) * Y,
      std::sqrt(largeP / 4) * Z};

  auto largeNoisePTM = ComputePauliTransferMatrix(largeNoiseKraus);
  EXPECT_TRUE(largeNoisePTM.allFinite()) << "PTM should be finite for large noise values";

  // Test channel infidelity for large noise
  auto largeNoiseInfidelity = CalculateChannelInfidelity(largeNoisePTM);
  EXPECT_GE(largeNoiseInfidelity, 0.0) << "Infidelity should be non-negative for large noise";
  EXPECT_LE(largeNoiseInfidelity, 1.0) << "Infidelity should be at most 1 for large noise";
  EXPECT_GT(largeNoiseInfidelity, 0.4) << "Infidelity should be significant for large noise";

  // Test quasi-distribution normalization for large noise
  auto largeNoiseDistribution = CalculateChannelDistribution(largeNoisePTM, largeP);
  double largeNoiseSum = 0.0;
  for (const auto& [operation, weight] : largeNoiseDistribution) {
    largeNoiseSum += weight;
  }
  EXPECT_NEAR(largeNoiseSum, 1.0, 1e-10) << "Sampling distribution should sum to 1 for large noise";

  // Test channel conversion sequence with small noise
  auto smallNoiseChoi = ConstructChoiFromPTM(smallNoisePTM);
  auto reconstructedSmallNoiseKraus = ConstructKrausFromChoi(smallNoiseChoi);
  auto reconstructedSmallNoisePTM = ComputePauliTransferMatrix(reconstructedSmallNoiseKraus);

  EXPECT_TRUE(MatricesApproximatelyEqual(smallNoisePTM, reconstructedSmallNoisePTM, 1e-8))
      << "Channel conversion should be stable for small noise values";

  // Test channel conversion sequence with small amplitude damping
  auto smallAmplitudeDampingChoi = ConstructChoiFromPTM(smallAmplitudeDampingPTM);
  auto reconstructedSmallAmplitudeDampingKraus = ConstructKrausFromChoi(smallAmplitudeDampingChoi);
  auto reconstructedSmallAmplitudeDampingPTM = ComputePauliTransferMatrix(reconstructedSmallAmplitudeDampingKraus);

  EXPECT_TRUE(MatricesApproximatelyEqual(smallAmplitudeDampingPTM, reconstructedSmallAmplitudeDampingPTM, 1e-8))
      << "Channel conversion should be stable for small amplitude damping";

  // Test extreme edge case: extremely small noise (near machine precision)
  double extremeSmallP = 1e-15;
  std::vector<Eigen::MatrixXcd> extremeSmallNoiseKraus = {
      std::sqrt(1 - 3 * extremeSmallP / 4) * I,
      std::sqrt(extremeSmallP / 4) * X,
      std::sqrt(extremeSmallP / 4) * Y,
      std::sqrt(extremeSmallP / 4) * Z};

  auto extremeSmallNoisePTM = ComputePauliTransferMatrix(extremeSmallNoiseKraus);
  EXPECT_TRUE(extremeSmallNoisePTM.allFinite()) << "PTM should be finite for extremely small noise values";

  // Test that extremely small noise gives near-zero infidelity
  auto extremeSmallNoiseInfidelity = CalculateChannelInfidelity(extremeSmallNoisePTM);
  EXPECT_GE(extremeSmallNoiseInfidelity, 0.0) << "Infidelity should be non-negative for extremely small noise";
  EXPECT_LE(extremeSmallNoiseInfidelity, 1e-10) << "Infidelity should be extremely small for extremely small noise";
}

////////////////////////////////////////////////////////////
/// @brief Test for stabilizer circuit layout construction sizes (1q/2q)
///
/// Checks that the constructed circuit-layout maps contain the expected
/// number of stabilizer operations:
/// - Single-qubit: 24 Clifford + 6 reset = 30 entries
/// - Two-qubit: 11520 Clifford + 30 reset = 11550 entries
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

    const Eigen::MatrixXcd beforeCnot =
        Eigen::kroneckerProduct(S, H).eval();
    const Eigen::MatrixXcd afterCnot =
        Eigen::kroneckerProduct(I, W).eval();
    const Eigen::MatrixXcd expectedOperator =
        afterCnot * CNOT_01 * beforeCnot;

    EXPECT_TRUE(MatricesApproximatelyEqual(
        ComputePauliTransferMatrix({twoQubitCliffords.at(label)}),
        ComputePauliTransferMatrix({expectedOperator}),
        1e-10));
}

////////////////////////////////////////////////////////////
/// @brief Verify two qubit layouts preserve same label targets.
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
/// @brief Test for GetStabilizerChannelCircuitLayouts() basic retrieval
///
/// Checks retrieval for representative operations and verifies that returned
/// layouts have expected instruction keys and qubit coordinates where applicable.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, GetStabilizerChannelCircuitLayoutsBasics) {
  // Single-qubit basic Clifford op: X
  {
    const CircuitLayout& layout = GetStabilizerChannelCircuitLayouts(1).at("X");
    ASSERT_FALSE(layout.empty());
    // Expect an instruction cycle containing key "X" acting on qubit {0}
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
        EXPECT_EQ(qubits.front()[0], 1);  // applied to second qubit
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
        EXPECT_EQ(qubits.front()[0], 0);  // applied to first qubit
        found = true;
        break;
      }
    }
    EXPECT_TRUE(found) << "Expected to find RZ on qubit 0 for RZI";
  }

  // Invalid numQubits should throw
  EXPECT_THROW({ (void)GetStabilizerChannelCircuitLayouts(3); }, std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Test for GetGhzCircuitLayout() GHZ preparation templates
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
/// @brief Test for CheckChannelsFormBasis function
///
/// This test checks that the CheckChannelsFormBasis function correctly
/// determines whether channels span the trace-preserving PTM space; the spanning
/// family may contain linearly dependent elements.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, CheckChannelsFormBasis) {
  // Test with empty basis
  std::unordered_map<std::string, Eigen::MatrixXd> emptyBasis;
  EXPECT_FALSE(CheckChannelsFormBasis(emptyBasis)) << "Empty basis should not form a basis";

  // Test with single-qubit stabilizer channels (should form a basis)
  const auto& singleQubitStabilizerPTMs = GetSingleQubitStabilizerChannelPTMs();
  EXPECT_TRUE(CheckChannelsFormBasis(singleQubitStabilizerPTMs))
      << "Single-qubit stabilizer channels should form a basis";

  // Test with two-qubit stabilizer channels (should form a basis)
  const auto& twoQubitStabilizerPTMs = GetTwoQubitStabilizerChannelPTMs();
  EXPECT_TRUE(CheckChannelsFormBasis(twoQubitStabilizerPTMs)) << "Two-qubit stabilizer channels should form a basis";

  // Test with insufficient channels (subset of stabilizer channels)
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

  // Test with mismatched dimensions (should throw)
  std::unordered_map<std::string, Eigen::MatrixXd> mismatchedBasis;
  mismatchedBasis["single"] = singleQubitStabilizerPTMs.at("I");
  mismatchedBasis["double"] = twoQubitStabilizerPTMs.at("I");
  EXPECT_THROW(
      { CheckChannelsFormBasis(mismatchedBasis); }, std::invalid_argument)
      << "Mismatched dimensions should throw exception";

  // Test with non-power-of-2 dimension (should throw)
  std::unordered_map<std::string, Eigen::MatrixXd> invalidBasis;
  invalidBasis["invalid"] = Eigen::MatrixXd::Random(3, 3);
  EXPECT_THROW(
      { CheckChannelsFormBasis(invalidBasis); }, std::invalid_argument)
      << "Non-power-of-2 dimension should throw exception";

  // Test with non-trace-preserving channels (should throw)
  std::unordered_map<std::string, Eigen::MatrixXd> nonTPBasis;
  // Create a non-TP channel by modifying the first row
  Eigen::MatrixXd nonTPChannel = singleQubitStabilizerPTMs.at("I");
  nonTPChannel(0, 0) = 0.5;  // This makes it non-TP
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
/// @brief Tests for CheckChannelsSpanChannel (linear span of PTMs)
///
/// Verifies empty-span behavior, exact linear combinations on small matrices, rejection
/// when the target lies outside the span, and invalid_argument for shape mismatches.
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

  // Non-square channel PTM.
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
/// @brief Validate standard full-basis decompositions over weak-noise channel families.
///
/// For representative one- and two-qubit unitary,
/// fixed-ratio nonunitary, and amplitude-damping channels, verifies:
/// - the generated PTM remains near the requested worst-case infidelity, except
///   fixed-ratio nonunitary channels, for which only finiteness is checked,
/// - identity remains the closest stabilizer channel,
/// - the standard LP converges and reconstructs the target PTM,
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
          EXPECT_NEAR(achievedInfidelity, targetInfidelity, std::max(1e-10, 2e-2 * targetInfidelity));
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
        EXPECT_TRUE(MatricesApproximatelyEqual(reconstruction, channelPTM, 1e-6));
        ASSERT_TRUE(distribution.contains(dominantChannelLabel));

        double distributionSum = 0.0;
        for (const auto& [_, weight] : distribution) {
          EXPECT_TRUE(std::isfinite(weight));
          distributionSum += weight;
        }
        EXPECT_NEAR(distributionSum, 1.0, 1e-8);

        const double dominantChannelDistance =
            std::sqrt(dominantSquaredDistance) / std::max(1.0, stabilizerPTMs.at(dominantChannelLabel).norm());
        const double nonDominantWeight = 1.0 - distribution.at(dominantChannelLabel);
        EXPECT_GE(nonDominantWeight, dominantChannelDistance / 10.0 - 1e-9);
        EXPECT_LE(nonDominantWeight, 10.0 * dominantChannelDistance + 1e-9);

        const auto samplingDistribution = CalculateSamplingDistribution(distribution);
        double samplingDistributionSum = 0.0;
        for (const auto& [_, probability] : samplingDistribution) {
          EXPECT_TRUE(std::isfinite(probability));
          EXPECT_GE(probability, 0.0);
          samplingDistributionSum += probability;
        }
        EXPECT_NEAR(samplingDistributionSum, 1.0, 1e-8);
      }
      std::cout << "[Passed] Standard full-basis sweep for " << channelScheme << " on " << numQubits << " qubit(s)\n";
    }
  };

  const std::filesystem::path priorResourcesPath = RESOURCES_PATH;
  const std::filesystem::path testResourcesPath =
      std::filesystem::temp_directory_path() / "FaultSimStandardChannelDistributionAcrossFamilies";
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
/// @brief Test sparse MILP decomposition for a 1-qubit channel.
///
/// Loops over representative single-qubit noise channels and verifies:
/// - both standard and sparse decompositions reconstruct the same target PTM,
/// - sparse decomposition uses no more significant terms than standard.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, SparseChannelDistributionSingleQubit) {
  const auto& stabilizerPTMs1Q = GetStabilizerChannelPTMs(1);
  const std::tuple<double, double, std::size_t> noiseRange{0.001, 0.2, 12};
  const double targetInfidelity = 1e-3;
  const double reconstructionTolerance = targetInfidelity / 1000.0;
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
/// @brief Test approximate sparse MILP decomposition for representative 1-qubit channels.
///
/// Compares the approximate sparse decomposition against the standard and exact sparse
/// decompositions by checking normalization, bounded reconstruction error, and support size.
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
    EXPECT_NEAR(standardWeightSum, 1.0, targetInfidelity / 1000.0);

    double sparseWeightSum = 0.0;
    for (const auto& [_, weight] : sparseDistribution) {
      sparseWeightSum += weight;
    }
    EXPECT_NEAR(sparseWeightSum, 1.0, targetInfidelity / 1000.0);

    double approximateWeightSum = 0.0;
    double approximateL1Norm = 0.0;
    std::size_t approximateNonidentitySupport = 0;
    for (const auto& [_, weight] : approximateDistribution) {
      approximateWeightSum += weight;
      approximateL1Norm += std::abs(weight);
    }
    for (const auto& [label, weight] : approximateDistribution) {
      if (label != "I" && std::abs(weight) > 1e-16) {
        ++approximateNonidentitySupport;
      }
    }
    EXPECT_NEAR(approximateWeightSum, 1.0, targetInfidelity / 1000.0);

    const Eigen::MatrixXd approximateReconstruction =
        TestChannelCalculationsReconstructFromDistribution(targetPTM, approximateDistribution, stabilizerPTMs1Q);
    const double allowedFrobeniusError = approximationFraction * std::max(1.0, targetPTM.norm()) + 1e-5;
    EXPECT_LE((targetPTM - approximateReconstruction).norm(), allowedFrobeniusError)
        << "Approximate sparse 1-qubit decomposition should remain close to channel "
        << channel().GetChannelIdentifier();
    const auto approximateKraus = ConstructKrausFromChoi(ConstructChoiFromPTM(approximateReconstruction));
    Eigen::MatrixXcd completeness = Eigen::MatrixXcd::Zero(2, 2);
    for (const auto& krausOperator : approximateKraus) {
      completeness += krausOperator.adjoint() * krausOperator;
    }
    EXPECT_LE((completeness - Eigen::MatrixXcd::Identity(2, 2)).norm(), 1e-10);
    EXPECT_NEAR(CalculateChannelInfidelity(approximateKraus), targetInfidelity, targetInfidelity * 1e-3);
    EXPECT_LE(approximateDistribution.size(), standardDistribution.size())
        << "Approximate sparse 1-qubit decomposition should not use more terms than standard for channel "
        << channel().GetChannelIdentifier();
    EXPECT_LE(approximateNonidentitySupport, 2u);
    EXPECT_NEAR(approximateL1Norm, 1.0, 1e-12)
        << "A certified stochastic candidate should attain the global zero-negativity endpoint for "
        << channel().GetChannelIdentifier();
  }
}

////////////////////////////////////////////////////////////
/// @brief Tight and tiny-target approximations retain CPTP and target-relative WRST accuracy.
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
    EXPECT_LE((reconstructed - targetPTM).norm() / std::max(1.0, targetPTM.norm()), approximationTolerance + 1e-12);
    const auto kraus = ConstructKrausFromChoi(ConstructChoiFromPTM(reconstructed));
    Eigen::MatrixXcd completeness = Eigen::MatrixXcd::Zero(2, 2);
    for (const auto& krausOperator : kraus) {
      completeness += krausOperator.adjoint() * krausOperator;
    }
    EXPECT_LE((completeness - Eigen::MatrixXcd::Identity(2, 2)).norm(), 1e-10);
    EXPECT_NEAR(
        CalculateChannelInfidelity(kraus),
        targetInfidelity,
        std::max(64.0 * std::numeric_limits<double>::epsilon(), targetInfidelity * 1e-3));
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
/// @brief Test certified sparse approximate decomposition for two-qubit channels.
///
/// Uses the full two-qubit stabilizer-channel basis and checks reconstruction,
/// trace preservation, target infidelity, zero negativity, and at most two
/// nonidentity terms for the selected targets; it does not prove minimum support.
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
    EXPECT_NEAR(standardWeightSum, 1.0, targetInfidelity / 1000.0);

    const auto approximateDistribution = CalculateSparseApproximateChannelDistribution(
        targetPTM, targetInfidelity, approximationFraction, stabilizerPTMs2Q);

    double approximateWeightSum = 0.0;
    double approximateL1Norm = 0.0;
    std::size_t approximateNonidentitySupport = 0;
    for (const auto& [label, weight] : approximateDistribution) {
      approximateWeightSum += weight;
      approximateL1Norm += std::abs(weight);
      if (label != "I" && std::abs(weight) > 1e-16) {
        ++approximateNonidentitySupport;
      }
    }
    EXPECT_NEAR(approximateWeightSum, 1.0, targetInfidelity / 1000.0);

    const Eigen::MatrixXd approximateReconstruction =
        TestChannelCalculationsReconstructFromDistribution(targetPTM, approximateDistribution, stabilizerPTMs2Q);
    const double allowedFrobeniusError = approximationFraction * std::max(1.0, targetPTM.norm()) + 1e-5;
    EXPECT_LE((targetPTM - approximateReconstruction).norm(), allowedFrobeniusError)
        << "Approximate sparse two-qubit decomposition should remain within the requested "
        << "tolerance for channel " << channel().GetChannelIdentifier();
    const auto kraus = ConstructKrausFromChoi(ConstructChoiFromPTM(approximateReconstruction));
    Eigen::MatrixXcd completeness = Eigen::MatrixXcd::Zero(4, 4);
    for (const auto& krausOperator : kraus) {
      completeness += krausOperator.adjoint() * krausOperator;
    }
    EXPECT_LE((completeness - Eigen::MatrixXcd::Identity(4, 4)).norm(), 1e-10);
    EXPECT_NEAR(CalculateChannelInfidelity(kraus), targetInfidelity, targetInfidelity * 1e-3);
    EXPECT_LE(approximateNonidentitySupport, 2u);
    EXPECT_NEAR(approximateL1Norm, 1.0, 1e-12);
  }
}

///////////////////////////////////////////
/// @brief Symmetric two-qubit approximation ties retain deterministic support across nearby targets.
///////////////////////////////////////////
TEST_F(ChannelCalculationsTest, SymmetricTwoQubitApproximationSupportIsStableAcrossRoundoffTies) {
    const auto& stabilizerPTMs2Q = GetStabilizerChannelPTMs(2);
    const std::tuple<double, double, std::size_t> noiseRange{
        1e-3,
        1e-2,
        3};
    Channel channel("AmplitudeDamping", noiseRange);

    for (const double targetInfidelity : {
             1e-3,
             1.0001e-3,
             1.0003e-3}) {
        SCOPED_TRACE(ToScientificString(targetInfidelity));
        const Eigen::MatrixXd targetPTM =
            channel().GetPauliTransferMatrix(
                targetInfidelity,
                2);
        const auto approximation =
            CalculateSparseApproximateChannelDistribution(
                targetPTM,
                targetInfidelity,
                0.1,
                stabilizerPTMs2Q);

        ASSERT_EQ(approximation.size(), 2u);
        EXPECT_TRUE(approximation.contains("I"));
        EXPECT_TRUE(approximation.contains("RIZ"));
        EXPECT_FALSE(approximation.contains("RZI"));
    }
}

///////////////////////////////////////////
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
    const double targetInfidelity = channelIdentifier == "Unitary(Z)" ? 0.03 : 1e-3;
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
      EXPECT_LE(relativePTMError, approximationTolerance + 1e-12);

      const Eigen::MatrixXcd choi = ConstructChoiFromPTM(reconstructedPTM);
      EXPECT_LE((choi - choi.adjoint()).norm(), std::max(1e-14, 1e-11 * std::max(1.0, choi.norm())));
      const Eigen::MatrixXcd hermitianChoi = 0.5 * (choi + choi.adjoint());
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> eigenSolver(hermitianChoi);
      ASSERT_EQ(eigenSolver.info(), Eigen::Success);
      const double choiTolerance = std::max(1e-14, 1e-10 * std::max(1.0, choi.norm()));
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
          1e-10);

      const auto kraus = ConstructKrausFromChoi(choi);
      Eigen::MatrixXcd completeness = Eigen::MatrixXcd::Zero(dimension, dimension);
      for (const auto& krausOperator : kraus) {
        completeness += krausOperator.adjoint() * krausOperator;
      }
      const double completenessResidual = (completeness - Eigen::MatrixXcd::Identity(dimension, dimension)).norm();
      EXPECT_LE(completenessResidual, 1e-10);
      const double achievedInfidelity = CalculateChannelInfidelity(kraus);
      EXPECT_NEAR(achievedInfidelity, targetInfidelity, targetInfidelity * 1e-3);
      certificationReport << channelIdentifier << " [" << numQubits << "Q]"
                          << " min_choi=" << minimumChoiEigenvalue << " ptm_error=" << relativePTMError
                          << " kraus_residual=" << completenessResidual << " wrst=" << achievedInfidelity << '\n';
    }
  }
  RecordProperty("cptp_certification_report", certificationReport.str());
}

////////////////////////////////////////////////////////////
/// @brief Recover a known correlated Pauli mixture using a bounded two-qubit basis.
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
  EXPECT_NEAR(distribution.at("I"), 0.97, 1e-10);
  EXPECT_NEAR(distribution.at("XX"), 0.01, 1e-10);
  EXPECT_NEAR(distribution.at("ZZ"), 0.02, 1e-10);
  double weightSum = 0.0;
  Eigen::MatrixXd reconstruction = Eigen::MatrixXd::Zero(16, 16);
  for (const auto& [label, weight] : distribution) {
    weightSum += weight;
    reconstruction += weight * basis.at(label);
  }
  EXPECT_NEAR(weightSum, 1.0, 1e-10);
  EXPECT_LT((reconstruction - targetPTM).cwiseAbs().maxCoeff(), 1e-10);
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
  EXPECT_LT(approximateNegativity, exactNegativity - 1e-4);
  EXPECT_TRUE(CertifyApproximateDistribution(approximate, approximateNegativity, basis, target, infidelity, tolerance));
  const auto sparse = CalculateSparseApproximateChannelDistribution(target, infidelity, tolerance, basis);
  const double ceiling = std::min(exactNegativity, 1.05 * approximateNegativity);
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
        CalculateDistributionProxyNegativity({{"I", 1.0 - gamma}, {"X", 1.1 * gamma}, {"Y", -0.1 * gamma}}), 0.1, 1e-8);
  }
}

////////////////////////////////////////////////////////////
/// @brief Tensor damping retains physical terms smaller than the old PTM entry cutoff.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, WeakTensorDampingPreservesSecondOrderPtmEntries) {
  for (const double strength : {3e-6, 5e-6, 1.1e-5}) {
    const std::vector<Eigen::MatrixXcd> kraus = {
        (Eigen::MatrixXcd(2, 2) << 1.0, 0.0, 0.0, std::sqrt(1.0 - strength)).finished(),
        (Eigen::MatrixXcd(2, 2) << 0.0, std::sqrt(strength), 0.0, 0.0).finished()};
    const auto tensorPtm = ComputePauliTransferMatrix(ExtendChannel(kraus, 2));
    EXPECT_NEAR(tensorPtm(15, 0), strength * strength, 5e-16);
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
/// @brief A physical damping basis continues across the former weak-noise coverage gap.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, RestrictedTensorDampingContinuesAcrossWeakNoiseGap) {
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
    EXPECT_LE((reconstructed - ptm).norm() / gamma / std::max(1.0, normalizedTarget.norm()), 1e-7);
  }
}

////////////////////////////////////////////////////////////
/// @brief Reference fitting covers disjoint physical reset decompositions without negativity.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, ReferenceFitCoversTargetUnionWithZeroTargetCoefficients) {
  const auto& allBasis = GetStabilizerChannelPTMs(1);
  std::unordered_map<std::string, Eigen::MatrixXd> basis;
  for (const auto& label : {"I", "RX", "R_X", "RY", "R_Y"})
    basis.emplace(label, allBasis.at(label));
  const double gamma = 0.01;
  const std::unordered_map<std::string, double> first{
      {"I", 1.0 - gamma}, {"RX", gamma / 2}, {"R_X", gamma / 2}, {"RY", 0.0}, {"R_Y", 0.0}};
  const std::unordered_map<std::string, double> second{
      {"I", 1.0 - gamma}, {"RX", 0.0}, {"R_X", 0.0}, {"RY", gamma / 2}, {"R_Y", gamma / 2}};
  const auto target = ReconstructDistributionPTM(first, basis, 4);
  ASSERT_TRUE(target.isApprox(ReconstructDistributionPTM(second, basis, 4), 1e-12));
  const auto reference = CalculateRestrictedReferenceChannelDistribution(target, first, {first, second}, 0.0, basis);
  EXPECT_TRUE(target.isApprox(ReconstructDistributionPTM(reference, basis, 4), 1e-12));
  EXPECT_NEAR(CalculateDistributionProxyNegativity(reference), 0.0, 1e-12);
  for (const auto& label : {"RX", "R_X", "RY", "R_Y"})
    EXPECT_NEAR(reference.at(label), gamma / 4, 1e-10);
  const auto continued =
      ChannelCalculationsStabilizeRestrictedDistributionByContinuation(target, first, reference, basis);
  EXPECT_TRUE(target.isApprox(ReconstructDistributionPTM(continued, basis, 4), 1e-12));
  for (const auto& label : {"RX", "R_X", "RY", "R_Y"})
    EXPECT_NEAR(continued.at(label), gamma / 4, 1e-10);
}

////////////////////////////////////////////////////////////
/// @brief Stable exact regions include weighted strengths below the former cutoff.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, StableExactRegionsIncludeRequestedLowerStrength) {
  const auto directory = RESOURCES_PATH / "Noise" / "Channels" / "Unitary_930103_";
  std::filesystem::remove_all(directory);
  std::filesystem::create_directories(directory);
  {
    std::ofstream seed(directory / "RandomRotationAngles.txt");
    seed << "0 0";
  }
  Channel channel("Unitary(930103)", {1e-10, 1e-3, 7});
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
    for (const auto& [label, weight] : distribution)
      EXPECT_TRUE(reference.contains(label));
    const auto reconstructed = ReconstructDistributionPTM(distribution, GetStabilizerChannelPTMs(1), 4);
    EXPECT_LE((reconstructed - target).norm() / (target - Eigen::MatrixXd::Identity(4, 4)).norm(), 1e-7);
  }
}

////////////////////////////////////////////////////////////
/// @brief Weak-channel projection removes roundoff but retains genuine missing components.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, WeakResidualProjectionPreservesPhysicalComponents) {
  const auto& fullBasis = GetStabilizerChannelPTMs(1);
  std::unordered_map<std::string, Eigen::MatrixXd> basis;
  for (const auto& label : {"I", "RZ", "Z"})
    basis.emplace(label, fullBasis.at(label));
  const Eigen::MatrixXd target = (1.0 - 7.5e-11) * basis.at("I") + 1e-10 * basis.at("RZ") - 2.5e-11 * basis.at("Z");
  Eigen::MatrixXd rounded = target;
  rounded(1, 1) += 2.0 * std::numeric_limits<double>::epsilon();
  const auto projected = ProjectNumericalChannelResidual(rounded, basis);
  EXPECT_LE((projected - (target - basis.at("I"))).norm(), 8.0 * std::numeric_limits<double>::epsilon());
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
  for (const auto& label : {"I", "X", "RX", "R_X", "RY", "R_Y"})
    basis.emplace(label, allBasis.at(label));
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
  EXPECT_TRUE(ptm.isApprox(ReconstructDistributionPTM(continued, basis, 4), 1e-12));
  EXPECT_NEAR(CalculateDistributionProxyNegativity(continued), 0.0, 1e-12);
  EXPECT_NEAR(1.0 - continued.at("I"), gamma, 1e-12);
  double maximumRatio = 0.0;
  double probabilityDistance = 0.0;
  for (const auto& [label, coefficient] : reference) {
    if (label == "I")
      continue;
    EXPECT_GT(continued.at(label), 0.0);
    maximumRatio = std::max(maximumRatio, continued.at(label) / coefficient);
    probabilityDistance += std::abs(continued.at(label) - coefficient) / gamma;
  }
  EXPECT_NEAR(maximumRatio, 2.0, 1e-8);
  EXPECT_NEAR(probabilityDistance, 0.2, 1e-8);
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
  ASSERT_TRUE(target.isApprox(ReconstructDistributionPTM(reference, basis, 4), 1e-12));
  const auto continued =
      ChannelCalculationsStabilizeRestrictedDistributionByContinuation(target, minimum, reference, basis);
  EXPECT_TRUE(target.isApprox(ReconstructDistributionPTM(continued, basis, 4), 1e-12));
  EXPECT_NEAR(CalculateDistributionProxyNegativity(continued), 0.0, 1e-12);
  for (const auto& [label, coefficient] : reference)
    EXPECT_NEAR(continued.at(label), coefficient, 1e-9);
}

////////////////////////////////////////////////////////////
/// @brief Nearby points of a saved random unitary preserve active labels and conditional probabilities.
////////////////////////////////////////////////////////////
TEST_F(ChannelCalculationsTest, NearbyRandomUnitarySharesActiveReferenceSupport) {
  const auto directory = RESOURCES_PATH / "Noise" / "Channels" / "Unitary_930104_";
  std::filesystem::remove_all(directory);
  std::filesystem::create_directories(directory);
  {
    std::ofstream seed(directory / "RandomRotationAngles.txt");
    seed << "2.4715994315323484 8.5559419014956077";
  }
  Channel channel("Unitary(930104)", {1e-9, 1e-2, 19});
  const double referenceInfidelity = 0.0006812920690579615;
  const auto reference = channel().GetQuasiDistribution(referenceInfidelity, 2);
  const auto Magnitude = [](const auto& distribution) {
    double total = 0.0;
    for (const auto& [label, weight] : distribution)
      if (label != "I")
        total += std::abs(weight);
    return total;
  };
  const double referenceMagnitude = Magnitude(reference);
  ASSERT_GT(referenceMagnitude, 0.0);
  for (const double targetInfidelity : {0.0006809055763175729, 0.0006813622092332863}) {
    const auto target = channel().GetQuasiDistribution(targetInfidelity, 2);
    const double targetMagnitude = Magnitude(target);
    ASSERT_GT(targetMagnitude, 0.0);
    double envelope = 1.0;
    for (const auto& [label, weight] : target) {
      if (label == "I" || weight == 0.0)
        continue;
      ASSERT_TRUE(reference.contains(label));
      ASSERT_GT(std::abs(reference.at(label)), 0.0) << label;
      envelope = std::max(envelope, std::abs(weight / reference.at(label)) * referenceMagnitude / targetMagnitude);
    }
    EXPECT_LT(envelope, 1.05);
  }
}
