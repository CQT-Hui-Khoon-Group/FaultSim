////////////////////////////////////////////////////////////
/// @file test_channel_base.cpp
/// @brief Tests for ChannelBase class in FaultSim
///
/// This test file checks the ChannelBase class functionality including:
/// - Channel construction and identifier management
/// - Kraus operator generation per channel (isolates failures by channel type)
/// - PTM computation per channel (ditto)
/// - Quasi- and sampling-distribution calculations
/// - Channel strength optimization
/// - File-based caching and retrieval
///
/// Metric-conversion tests also check bounded solver failures and cache separation by arity.
/// QuEST cache tests verify validation before sharing, retained ownership and parallel application.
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
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Cached complex expansions reconstruct damping without twirling or stale ownership.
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
            const Eigen::MatrixXcd factor = (term.x & bit) ? ((term.z & bit) ? Y : X) : ((term.z & bit) ? Z : I);
            matrix = Eigen::kroneckerProduct(matrix, factor).eval();
          }
          reconstructed += term.coefficient * matrix;
        }
        EXPECT_LT((reconstructed - operators[j]).norm(), 1e-13);
      }
      channel().ClearKrausCaches();
      EXPECT_EQ(expansion->size(), operators.size());
      EXPECT_NE(expansion, channel().GetKrausPauliExpansion(strength, arity));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Distribution labels round-trip beyond the former one-mebibyte limit.
////////////////////////////////////////////////////////////
TEST(ChannelDistributionCache, LargeLabelRoundTrip) {
  const auto path = std::filesystem::path("Testing") / "Resources" / "large-distribution-label.bin";
  const std::unordered_map<std::string, double> expected{{std::string((1U << 20U) + 1, 'X'), 0.25}};
  ChannelBaseSaveDistributionMap(path, expected);
  EXPECT_EQ(ChannelBaseLoadDistributionMap(path), expected);
  std::filesystem::remove(path);
}

////////////////////////////////////////////////////////////
/// @brief Distribution entry counts round-trip beyond the former fixed limit.
////////////////////////////////////////////////////////////
TEST(ChannelDistributionCache, LargeEntryCountRoundTrip) {
  const auto path = std::filesystem::path("Testing") / "Resources" / "large-distribution-count.bin";
  const std::size_t count = (1U << 20U) + 1;
  std::unordered_map<std::string, double> expected;
  expected.reserve(count);
  for (std::size_t i = 0; i < count; ++i)
    expected.emplace(std::to_string(i), static_cast<double>(i));
  ChannelBaseSaveDistributionMap(path, expected);
  EXPECT_EQ(ChannelBaseLoadDistributionMap(path), expected);
  std::filesystem::remove(path);
}

////////////////////////////////////////////////////////////
/// @brief Validation rejects mismatched large dimensions before allocating a completeness matrix.
////////////////////////////////////////////////////////////
TEST(ChannelCoherentExpansion, InvalidInputsFailBeforeAllocation) {
  EXPECT_THROW(ValidateKrausOperators({I}, 32), std::runtime_error);
  EXPECT_THROW(ExpandKrausOperators({}, 1), std::runtime_error);
  EXPECT_THROW(ExpandKrausOperators({0.5 * I}, 1), std::runtime_error);
  Eigen::MatrixXcd invalid = I;
  invalid(0, 0) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(ExpandKrausOperators({invalid}, 1), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Test fixture for ChannelBase tests
///
/// This fixture provides a controlled testing environment with:
/// - Temporary directory creation for test files
/// - Standardized test channels and parameters
/// - Proper cleanup to prevent test interference
///
/// Channel caches use the configured resource directory and may persist between tests.
/// The temporary directory is separate from those caches; the nonunitary index identifies
/// cached random-channel data. The index does not seed the generator.
////////////////////////////////////////////////////////////
class ChannelBaseTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initialize the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      // Create temporary test directory
      testDir = std::filesystem::temp_directory_path() / "FaultSimChannelBaseTest";
      std::filesystem::create_directories(testDir);

      // Create test channels
      CreateTestChannels();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Remove the temporary directory and the bounded-channel probe cache.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      // Clean up test directory
      std::filesystem::remove_all(testDir);
      std::filesystem::remove_all(GetChannelDir() / FilesystemPathSanitizer("BoundedAverageInfidelityChannel"));
    }

    ////////////////////////////////////////////////////////////
    /// @brief Creates standardized test channels for validation
    ///
    /// This method generates various test channels including:
    /// - One equally weighted depolarizing channel
    /// - Amplitude damping channels
    /// - Unitary channels
    /// - Nonunitary channels
    ////////////////////////////////////////////////////////////
    void CreateTestChannels() {
      // Create test noise range
      testNoiseRange = {0.001, 0.1, 10};

      // Create depolarizing channel
      depolarizingChannel = std::make_unique<Depolarizing>("X:1|Y:1|Z:1", testNoiseRange);

      // Create amplitude damping channel
      amplitudeDampingChannel = std::make_unique<AmplitudeDamping>("", testNoiseRange);

      // Create unitary channel
      unitaryChannel = std::make_unique<Unitary>("X", testNoiseRange);

      // Create nonunitary channel
      nonunitaryChannel = std::make_unique<Nonunitary>("2|0", testNoiseRange);
    }

    // Test channels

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

    // Test parameters

    ////////////////////////////////////////////////////////////
    /// @brief Minimum physical metric, maximum physical metric, and grid resolution.
    ////////////////////////////////////////////////////////////
    std::tuple<double, double, std::size_t> testNoiseRange;

    ////////////////////////////////////////////////////////////
    /// @brief Directory holding per-test fixture files.
    ////////////////////////////////////////////////////////////
    std::filesystem::path testDir;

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
};

////////////////////////////////////////////////////////////
/// @brief Resolve the cached worst-infidelity mapping for a channel and physical metric.
///
/// @param channel Channel whose cache identity is used.
/// @param physicalMetric Physical-metric identifier.
/// @return Path to resolved_worst_channel_infidelity.bin.
////////////////////////////////////////////////////////////
std::filesystem::path ResolvedWorstInfidelityCachePath(const ChannelBase& channel, const std::string& physicalMetric) {
  return GetChannelDir() / channel.GetChannelIdentifier(true) / "PhysicalMetrics" /
      FilesystemPathSanitizer(physicalMetric) / "resolved_worst_channel_infidelity.bin";
}

////////////////////////////////////////////////////////////
/// @brief One-qubit amplitude-damping probe with a restricted physical strength domain.
////////////////////////////////////////////////////////////
class BoundedAverageInfidelityChannel : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Construct a one-qubit amplitude-damping fixture limited to strength 0.25.
    ////////////////////////////////////////////////////////////
    BoundedAverageInfidelityChannel() : ChannelBase("BoundedAverageInfidelityChannel", {1e-5, 1e-1, 5}) {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Copy this probe through its base-class ownership interface.
    ///
    /// @return Independent heap-allocated copy of the probe.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> Clone() const override {
      return std::make_unique<BoundedAverageInfidelityChannel>(*this);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Construct one-qubit amplitude-damping Kraus matrices, rejecting strengths above 0.25.
    ///
    /// @param channelStrength Channel's internal strength parameter.
    /// @param numQubits Number of qubits in the test register.
    /// @return Two amplitude-damping Kraus matrices.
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
/// @brief Synthetic bounded channel exposing monotone-solver failures and evaluation counts.
////////////////////////////////////////////////////////////
class CountingMonotoneMetricChannel : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Construct a synthetic bounded channel for counting monotone-solver evaluations.
    ////////////////////////////////////////////////////////////
    CountingMonotoneMetricChannel() : ChannelBase("CountingMonotoneMetricChannel", {1e-5, 1e-1, 5}) {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Copy this probe through its base-class ownership interface.
    ///
    /// @return Independent heap-allocated copy of the probe.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> Clone() const override {
      return std::make_unique<CountingMonotoneMetricChannel>(*this);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Return the identity channel for the synthetic solver fixture, rejecting strengths above 0.8.
    ///
    /// @param channelStrength Channel's internal strength parameter.
    /// @param numQubits Number of qubits in the test register.
    /// @return Single identity Kraus matrix.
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
    /// @brief Solve the synthetic squared-strength metric on its valid interval and count evaluations.
    ///
    /// @param targetMetric Target value of the synthetic metric.
    /// @return Resolved channel strength.
    ////////////////////////////////////////////////////////////
    double SolveSquaredMetric(double targetMetric) const {
      evaluationCount = 0;
      return SolveMonotoneChannelMetric(
          targetMetric,
          1.0,
          1e-12,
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
    /// @brief Exercise a metric callback that fails during the monotone search.
    ///
    /// @param targetMetric Target value of the synthetic metric.
    /// @return Resolved strength if the solver succeeds.
    /// @throws std::runtime_error When the metric callback fails during the search.
    ////////////////////////////////////////////////////////////
    double SolveFailingMetric(double targetMetric) const {
      return SolveMonotoneChannelMetric(
          targetMetric,
          1.0,
          1e-12,
          [](double channelStrength) -> std::optional<double> {
            if (channelStrength > 0.4) {
              throw std::runtime_error("metric evaluation failed");
            }
            return channelStrength;
          },
          "CountingMonotoneMetricChannel::SolveFailingMetric");
    }

    ////////////////////////////////////////////////////////////
    /// @brief Read the number of synthetic metric evaluations.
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
/// @brief Test for channel construction and identifier management
///
/// This test checks that channels are constructed correctly and
/// that identifiers are managed as expected.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ChannelConstructionAndIdentifier) {
  // Test depolarizing channel construction
  EXPECT_NE(depolarizingChannel, nullptr) << "Depolarizing channel should be constructed";
  EXPECT_EQ(depolarizingChannel->GetChannelIdentifier(), "Depolarizing(X:1|Y:1|Z:1)")
      << "Channel identifier should match constructor argument";

  // Test amplitude damping channel construction
  EXPECT_NE(amplitudeDampingChannel, nullptr) << "Amplitude damping channel should be constructed";
  EXPECT_EQ(amplitudeDampingChannel->GetChannelIdentifier(), "AmplitudeDamping")
      << "Channel identifier should match constructor argument";

  // Test unitary channel construction
  EXPECT_NE(unitaryChannel, nullptr) << "Unitary channel should be constructed";
  EXPECT_EQ(unitaryChannel->GetChannelIdentifier(), "Unitary(X)")
      << "Channel identifier should match constructor argument";

  // Test nonunitary channel construction
  EXPECT_NE(nonunitaryChannel, nullptr) << "Nonunitary channel should be constructed";
  EXPECT_EQ(nonunitaryChannel->GetChannelIdentifier(), "Nonunitary(2|0)")
      << "Channel identifier should match constructor argument";
}

////////////////////////////////////////////////////////////
/// @brief Test for channel infidelity range retrieval
///
/// This test checks that the channel infidelity range is retrieved correctly
/// and matches the constructor parameters.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ChannelInfidelityRange) {
  // Test depolarizing channel range
  auto [min, max, resolution] = depolarizingChannel->GetChannelInfidelityRange();
  EXPECT_EQ(min, std::get<0>(testNoiseRange)) << "Minimum infidelity should match constructor";
  EXPECT_EQ(max, std::get<1>(testNoiseRange)) << "Maximum infidelity should match constructor";
  EXPECT_EQ(resolution, std::get<2>(testNoiseRange)) << "Resolution should match constructor";

  // Test amplitude damping channel range
  auto [min2, max2, resolution2] = amplitudeDampingChannel->GetChannelInfidelityRange();
  EXPECT_EQ(min2, std::get<0>(testNoiseRange)) << "Minimum infidelity should match constructor";
  EXPECT_EQ(max2, std::get<1>(testNoiseRange)) << "Maximum infidelity should match constructor";
  EXPECT_EQ(resolution2, std::get<2>(testNoiseRange)) << "Resolution should match constructor";
}

////////////////////////////////////////////////////////////
/// @brief Per-channel Kraus generation (isolates failures by channel identifier).
///
/// Checks matrix dimensions and equality on a repeated request for this channel.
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
/// @brief Verify Kraus generation amplitude damping.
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
/// @brief Verify Kraus generation unitary.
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
/// @brief Verify Kraus generation nonunitary.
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
/// @brief Per-channel PTM computation (isolates failures by channel identifier).
///
/// Checks finite entries, dimensions, and equality on a repeated request.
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
/// @brief Verify PTM computation amplitude damping.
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
/// @brief Verify PTM computation unitary.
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
/// @brief Verify PTM computation nonunitary.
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
/// @brief Test for quasi-distribution calculation
///
/// This test checks that quasi-distributions are calculated correctly
/// for different channel types.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, QuasiDistributionCalculation) {
  double testInfidelity = 0.05;
  int numQubits = 1;

  // Test depolarizing channel quasi-distribution
  auto quasiDist = depolarizingChannel->GetQuasiDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(quasiDist.empty()) << "Quasi-distribution should not be empty";

  // Check that distribution sums to 1
  double sum = 0.0;
  for (const auto& [operation, weight] : quasiDist) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, 1e-10) << "Quasi-distribution should sum to 1";

  // Test amplitude damping channel quasi-distribution
  auto amplitudeQuasiDist = amplitudeDampingChannel->GetQuasiDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(amplitudeQuasiDist.empty()) << "Amplitude damping quasi-distribution should not be empty";

  // Check that distribution sums to 1
  sum = 0.0;
  for (const auto& [operation, weight] : amplitudeQuasiDist) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, 1e-10) << "Amplitude damping quasi-distribution should sum to 1";

  // Test unitary channel quasi-distribution
  auto unitaryQuasiDist = unitaryChannel->GetQuasiDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(unitaryQuasiDist.empty()) << "Unitary quasi-distribution should not be empty";

  // Test nonunitary channel quasi-distribution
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
    EXPECT_TRUE(exactKrausBeforeApproximation[index].isApprox(exactKrausAfterApproximation[index], 1e-12));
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
  EXPECT_NEAR(coefficientSum, 1.0, 1e-12);
  EXPECT_LE((reconstructedPTM - targetPTM).norm() / std::max(1.0, targetPTM.norm()), approximationTolerance + 1e-12);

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
  EXPECT_LE((inputPartialTrace - 0.5 * Eigen::MatrixXcd::Identity(2, 2)).norm(), 1e-10);
  Eigen::MatrixXcd completeness = Eigen::MatrixXcd::Zero(2, 2);
  for (const auto& operatorMatrix : kraus) {
    completeness += operatorMatrix.adjoint() * operatorMatrix;
  }
  EXPECT_LE((completeness - Eigen::MatrixXcd::Identity(2, 2)).norm(), 1e-10);
  EXPECT_NEAR(CalculateChannelInfidelity(kraus), targetInfidelity, targetInfidelity * 1e-3);

  const auto& sampling =
      amplitudeDampingChannel->GetSamplingDistribution(targetInfidelity, numQubits, approximationTolerance);
  double probabilitySum = 0.0;
  for (const auto& [label, probability] : sampling) {
    (void)label;
    EXPECT_GE(probability, 0.0);
    probabilitySum += probability;
  }
  EXPECT_NEAR(probabilitySum, 1.0, 1e-12);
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
/// @brief Test for sampling distribution calculation
///
/// This test checks that sampling distributions are calculated correctly
/// for different channel types.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, SamplingDistributionCalculation) {
  double testInfidelity = 0.05;
  int numQubits = 1;

  // Test depolarizing channel sampling distribution
  const auto& samplingDist = depolarizingChannel->GetSamplingDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(samplingDist.empty()) << "Sampling distribution should not be empty";

  // Check that distribution sums to 1
  double sum = 0.0;
  for (const auto& [operation, weight] : samplingDist) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, 1e-10) << "Sampling distribution should sum to 1";

  // Test amplitude damping channel sampling distribution
  const auto& amplitudeSamplingDist = amplitudeDampingChannel->GetSamplingDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(amplitudeSamplingDist.empty()) << "Amplitude damping sampling distribution should not be empty";

  // Check that distribution sums to 1
  sum = 0.0;
  for (const auto& [operation, weight] : amplitudeSamplingDist) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, 1e-10) << "Amplitude damping sampling distribution should sum to 1";

  // Test unitary channel sampling distribution
  const auto& unitarySamplingDist = unitaryChannel->GetSamplingDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(unitarySamplingDist.empty()) << "Unitary sampling distribution should not be empty";

  // Test nonunitary channel sampling distribution
  const auto& nonunitarySamplingDist = nonunitaryChannel->GetSamplingDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(nonunitarySamplingDist.empty()) << "Nonunitary sampling distribution should not be empty";
}

////////////////////////////////////////////////////////////
/// @brief Test for channel strength optimization
///
/// Checks that each resolved strength lies in (0, 1), and that a repeated
/// depolarizing request returns the same value; it does not round-trip the metric.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ResolvedStrengthIsBoundedAndRepeatable) {
  double targetInfidelity = 0.05;
  int numQubits = 1;

  // Test depolarizing channel strength optimization
  auto strength = depolarizingChannel->GetStrength(targetInfidelity, numQubits);
  EXPECT_GT(strength, 0.0) << "Channel strength should be positive";
  EXPECT_LT(strength, 1.0) << "Channel strength should be less than 1";

  // Test that the same call returns the same result (caching)
  auto strength2 = depolarizingChannel->GetStrength(targetInfidelity, numQubits);
  EXPECT_NEAR(strength, strength2, 1e-10) << "Cached channel strength should be identical";

  // Test amplitude damping channel strength optimization
  auto amplitudeStrength = amplitudeDampingChannel->GetStrength(targetInfidelity, numQubits);
  EXPECT_GT(amplitudeStrength, 0.0) << "Amplitude damping channel strength should be positive";
  EXPECT_LT(amplitudeStrength, 1.0) << "Amplitude damping channel strength should be less than 1";

  // Test unitary channel strength optimization
  auto unitaryStrength = unitaryChannel->GetStrength(targetInfidelity, numQubits);
  EXPECT_GT(unitaryStrength, 0.0) << "Unitary channel strength should be positive";
  EXPECT_LT(unitaryStrength, 1.0) << "Unitary channel strength should be less than 1";

  // Test nonunitary channel strength optimization
  auto nonunitaryStrength = nonunitaryChannel->GetStrength(targetInfidelity, numQubits);
  EXPECT_GT(nonunitaryStrength, 0.0) << "Nonunitary channel strength should be positive";
  EXPECT_LT(nonunitaryStrength, 1.0) << "Nonunitary channel strength should be less than 1";
}

////////////////////////////////////////////////////////////
/// @brief Verify resolve channel infidelity worst case returns input.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ResolveChannelInfidelityWorstCaseReturnsInput) {
  const double noiseParameter = 1e-4;

  EXPECT_DOUBLE_EQ(
      amplitudeDampingChannel->ResolveChannelInfidelity(noiseParameter, 1, "ChannelInfidelity(WRST)"), noiseParameter);
  EXPECT_DOUBLE_EQ(
      amplitudeDampingChannel->ResolveChannelInfidelity(noiseParameter, 1, "ChannelInfidelity"), noiseParameter);
}

////////////////////////////////////////////////////////////
/// @brief Verify resolve channel infidelity rejects non exact physical metric forms.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ResolveChannelInfidelityRejectsNonExactPhysicalMetricForms) {
  EXPECT_THROW(
      amplitudeDampingChannel->ResolveChannelInfidelity(1e-4, 1, "ChannelInfidelity()"), std::invalid_argument);
  EXPECT_THROW(
      amplitudeDampingChannel->ResolveChannelInfidelity(1e-4, 1, "ChannelInfidelity( WRST )"), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Verify resolve channel infidelity average matches target.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ResolveChannelInfidelityAverageMatchesTarget) {
  const std::string uniqueChannelArgs = "X:13|Y:7|Z:5";
  const std::string physicalMetric = "ChannelInfidelity(AVG)";
  const std::string uniqueChannelIdentifier =
      ConstructParameterizedIdentifier("Depolarizing", Depolarizing::NormalizeArgumentFormat(uniqueChannelArgs));
  const std::filesystem::path channelCacheDir = GetChannelDir() / FilesystemPathSanitizer(uniqueChannelIdentifier);
  std::filesystem::remove_all(channelCacheDir);

  Depolarizing channel(uniqueChannelArgs, testNoiseRange);
  const double targetAverageInfidelity = 1e-4;
  const double resolvedWorstCaseInfidelity =
      channel.ResolveChannelInfidelity(targetAverageInfidelity, 1, physicalMetric);
  const auto krausOperators = channel.GetKrausOperators(resolvedWorstCaseInfidelity, 1);

  EXPECT_GT(resolvedWorstCaseInfidelity, 0.0);
  EXPECT_NEAR(
      CalculateAverageChannelInfidelity(krausOperators), targetAverageInfidelity, targetAverageInfidelity * 1e-3);

  std::filesystem::remove_all(channelCacheDir);
}

////////////////////////////////////////////////////////////
/// @brief Verify average strength solver rejects inaccurate best candidate.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, AverageStrengthSolverRejectsInaccurateBestCandidate) {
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
/// @brief Verify monotone metric solver uses bounded bracketed search.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, MonotoneMetricSolverUsesBoundedBracketedSearch) {
  CountingMonotoneMetricChannel channel;

  const double strength = channel.SolveSquaredMetric(0.36);

  EXPECT_NEAR(strength, 0.6, 1e-10);
  EXPECT_LT(channel.EvaluationCount(), 40u);
}

////////////////////////////////////////////////////////////
/// @brief Verify monotone metric solver reports physical endpoint.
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
/// @brief Verify monotone metric solver propagates metric failure.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, MonotoneMetricSolverPropagatesMetricFailure) {
  CountingMonotoneMetricChannel channel;

  EXPECT_THROW(channel.SolveFailingMetric(0.6), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Verify resolve channel infidelity average caches resolved worst case value.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ResolveChannelInfidelityAverageCachesResolvedWorstCaseValue) {
  const std::string uniqueChannelArgs = "X:17|Y:11|Z:3";
  const std::string physicalMetric = "ChannelInfidelity(AVG)";
  const std::string uniqueChannelIdentifier =
      ConstructParameterizedIdentifier("Depolarizing", Depolarizing::NormalizeArgumentFormat(uniqueChannelArgs));
  const std::filesystem::path channelCacheDir = GetChannelDir() / FilesystemPathSanitizer(uniqueChannelIdentifier);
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
      std::max(1e-10, targetAverageInfidelity * 1e-3));
  EXPECT_NEAR(CalculateChannelInfidelity(krausOperators), resolvedWorstCaseInfidelity, 1e-12);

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
      std::max(1e-10, targetAverageInfidelity * 1e-3));
  EXPECT_NEAR(CalculateChannelInfidelity(freshKrausOperators), resolvedFromFile, 1e-12);

  std::filesystem::remove_all(channelCacheDir);
}

////////////////////////////////////////////////////////////
/// @brief Verify average resolved strength cache is separated by arity.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, AverageResolvedStrengthCacheIsSeparatedByArity) {
  const std::string uniqueChannelArgs = "X:29|Y:29|Z:29";
  const std::string physicalMetric = "ChannelInfidelity(AVG)";
  const std::string uniqueChannelIdentifier =
      ConstructParameterizedIdentifier("Depolarizing", Depolarizing::NormalizeArgumentFormat(uniqueChannelArgs));
  const std::filesystem::path channelCacheDir = GetChannelDir() / FilesystemPathSanitizer(uniqueChannelIdentifier);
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
  EXPECT_GT(std::abs(oneQubitStrength - twoQubitStrength), 1e-6);

  const ChannelBase& channelBase = channel;
  const auto oneQubitKrausOperators = channelBase.GenerateKrausOperators(oneQubitStrength, 1);
  const auto twoQubitKrausOperators = channelBase.GenerateKrausOperators(twoQubitStrength, 2);

  EXPECT_NEAR(
      CalculateAverageChannelInfidelity(oneQubitKrausOperators),
      targetAverageInfidelity,
      std::max(1e-10, targetAverageInfidelity * 1e-3));
  EXPECT_NEAR(
      CalculateAverageChannelInfidelity(twoQubitKrausOperators),
      targetAverageInfidelity,
      std::max(1e-10, targetAverageInfidelity * 1e-3));
  EXPECT_NEAR(CalculateChannelInfidelity(oneQubitKrausOperators), oneQubitResolvedInfidelity, 1e-12);
  EXPECT_NEAR(CalculateChannelInfidelity(twoQubitKrausOperators), twoQubitResolvedInfidelity, 1e-12);

  std::filesystem::remove_all(channelCacheDir);
}

////////////////////////////////////////////////////////////
/// @brief Verify resolve channel infidelity worst case does not create physical metric cache.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ResolveChannelInfidelityWorstCaseDoesNotCreatePhysicalMetricCache) {
  const std::string uniqueChannelArgs = "X:19|Y:13|Z:7";
  const std::string uniqueChannelIdentifier =
      ConstructParameterizedIdentifier("Depolarizing", Depolarizing::NormalizeArgumentFormat(uniqueChannelArgs));
  const std::filesystem::path channelCacheDir = GetChannelDir() / FilesystemPathSanitizer(uniqueChannelIdentifier);
  std::filesystem::remove_all(channelCacheDir);

  Depolarizing channel(uniqueChannelArgs, testNoiseRange);
  const double noiseParameter = 1e-4;
  EXPECT_DOUBLE_EQ(channel.ResolveChannelInfidelity(noiseParameter, 1, "ChannelInfidelity"), noiseParameter);
  EXPECT_DOUBLE_EQ(channel.ResolveChannelInfidelity(noiseParameter, 1, "ChannelInfidelity(WRST)"), noiseParameter);
  EXPECT_FALSE(std::filesystem::exists(channelCacheDir / "PhysicalMetrics"));

  std::filesystem::remove_all(channelCacheDir);
}

////////////////////////////////////////////////////////////
/// @brief Verify unitary z strength tracks single qubit channel infidelity.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, UnitaryZStrengthTracksSingleQubitChannelInfidelity) {
  const std::filesystem::path channelCacheDir = GetChannelDir() / FilesystemPathSanitizer("Unitary(Z)");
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

    EXPECT_NEAR(strength, expectedTheta, std::max(1e-8, expectedTheta * 5e-3))
        << "Unitary(Z) strength should be the RZ angle for target infidelity " << targetInfidelity;
    EXPECT_NEAR(analyticInfidelity, targetInfidelity, std::max(1e-10, targetInfidelity * 1e-2))
        << "Unitary(Z) strength should round-trip through sin^2(theta/2)";
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify unitary z average resolution uses small angle branch for tiny infidelity.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, UnitaryZAverageResolutionUsesSmallAngleBranchForTinyInfidelity) {
  const std::filesystem::path channelCacheDir = GetChannelDir() / FilesystemPathSanitizer("Unitary(Z)");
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
/// @brief Test for channel cloning
///
/// This test checks that channels can be cloned correctly
/// and that cloned channels behave identically.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ChannelCloning) {
  double testInfidelity = 0.05;
  int numQubits = 1;

  // Test depolarizing channel cloning
  auto clonedDepolarizing = depolarizingChannel->Clone();
  EXPECT_NE(clonedDepolarizing, nullptr) << "Cloned channel should not be null";
  EXPECT_EQ(clonedDepolarizing->GetChannelIdentifier(), depolarizingChannel->GetChannelIdentifier())
      << "Cloned channel should have same identifier";

  // Test that cloned channel produces same Kraus operators
  auto originalKraus = depolarizingChannel->GetKrausOperators(testInfidelity, numQubits);
  auto clonedKraus = clonedDepolarizing->GetKrausOperators(testInfidelity, numQubits);
  EXPECT_TRUE(KrausOperatorsApproximatelyEqual(originalKraus, clonedKraus))
      << "Cloned channel should produce same Kraus operators";

  // Test that cloned channel produces same PTM
  auto originalPTM = depolarizingChannel->GetPauliTransferMatrix(testInfidelity, numQubits);
  auto clonedPTM = clonedDepolarizing->GetPauliTransferMatrix(testInfidelity, numQubits);
  EXPECT_TRUE(MatricesApproximatelyEqual(originalPTM, clonedPTM)) << "Cloned channel should produce same PTM";

  // Test amplitude damping channel cloning
  auto clonedAmplitude = amplitudeDampingChannel->Clone();
  EXPECT_NE(clonedAmplitude, nullptr) << "Cloned amplitude damping channel should not be null";
  EXPECT_EQ(clonedAmplitude->GetChannelIdentifier(), amplitudeDampingChannel->GetChannelIdentifier())
      << "Cloned amplitude damping channel should have same identifier";

  // Test unitary channel cloning
  auto clonedUnitary = unitaryChannel->Clone();
  EXPECT_NE(clonedUnitary, nullptr) << "Cloned unitary channel should not be null";
  EXPECT_EQ(clonedUnitary->GetChannelIdentifier(), unitaryChannel->GetChannelIdentifier())
      << "Cloned unitary channel should have same identifier";

  // Test nonunitary channel cloning
  auto clonedNonunitary = nonunitaryChannel->Clone();
  EXPECT_NE(clonedNonunitary, nullptr) << "Cloned nonunitary channel should not be null";
  EXPECT_EQ(clonedNonunitary->GetChannelIdentifier(), nonunitaryChannel->GetChannelIdentifier())
      << "Cloned nonunitary channel should have same identifier";
}

////////////////////////////////////////////////////////////
/// @brief Test for multi-qubit channel operations
///
/// This test checks that channels match expected behavior for multi-qubit systems.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, MultiQubitChannelOperations) {
  double testInfidelity = 0.05;
  int numQubits = 2;

  // Test depolarizing channel for 2 qubits
  auto krausOps = depolarizingChannel->GetKrausOperators(testInfidelity, numQubits);
  EXPECT_FALSE(krausOps.empty()) << "2-qubit Kraus operators should not be empty";

  // Check that all Kraus operators are 4x4 for 2 qubits
  for (const auto& op : krausOps) {
    EXPECT_EQ(op.rows(), 4) << "2-qubit Kraus operators should be 4x4";
    EXPECT_EQ(op.cols(), 4) << "2-qubit Kraus operators should be 4x4";
  }

  // Test PTM for 2 qubits
  auto ptm = depolarizingChannel->GetPauliTransferMatrix(testInfidelity, numQubits);
  EXPECT_EQ(ptm.rows(), 16) << "2-qubit PTM should be 16x16";
  EXPECT_EQ(ptm.cols(), 16) << "2-qubit PTM should be 16x16";

  // Test quasi-distribution for 2 qubits
  auto quasiDist = depolarizingChannel->GetQuasiDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(quasiDist.empty()) << "2-qubit quasi-distribution should not be empty";

  // Check that distribution sums to 1
  double sum = 0.0;
  for (const auto& [operation, weight] : quasiDist) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, 1e-10) << "2-qubit quasi-distribution should sum to 1";

  // Test sampling distribution for 2 qubits
  const auto& samplingDist = depolarizingChannel->GetSamplingDistribution(testInfidelity, numQubits);
  EXPECT_FALSE(samplingDist.empty()) << "2-qubit sampling distribution should not be empty";

  // Check that distribution sums to 1
  sum = 0.0;
  for (const auto& [operation, weight] : samplingDist) {
    sum += weight;
  }
  EXPECT_NEAR(sum, 1.0, 1e-10) << "2-qubit sampling distribution should sum to 1";
}

////////////////////////////////////////////////////////////
/// @brief Test for numerical stability
///
/// This test checks that the functions are numerically stable
/// for various input ranges and edge cases.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, NumericalStability) {
  // Test with very small infidelity values
  double smallInfidelity = 1e-6;
  auto smallKraus = depolarizingChannel->GetKrausOperators(smallInfidelity, 1);
  EXPECT_FALSE(smallKraus.empty()) << "Should handle very small infidelity values";

  // Test with very large infidelity values (within range)
  double largeInfidelity = 0.099;  // Just under the maximum
  auto largeKraus = depolarizingChannel->GetKrausOperators(largeInfidelity, 1);
  EXPECT_FALSE(largeKraus.empty()) << "Should handle large infidelity values";

  // Test that all Kraus operators are finite
  for (const auto& op : smallKraus) {
    EXPECT_TRUE(op.allFinite()) << "Kraus operators should be finite for small infidelity";
  }

  for (const auto& op : largeKraus) {
    EXPECT_TRUE(op.allFinite()) << "Kraus operators should be finite for large infidelity";
  }

  // Test PTM numerical stability
  auto smallPTM = depolarizingChannel->GetPauliTransferMatrix(smallInfidelity, 1);
  auto largePTM = depolarizingChannel->GetPauliTransferMatrix(largeInfidelity, 1);

  EXPECT_TRUE(smallPTM.allFinite()) << "PTM should be finite for small infidelity";
  EXPECT_TRUE(largePTM.allFinite()) << "PTM should be finite for large infidelity";
}

////////////////////////////////////////////////////////////
/// @brief Cache reset should selectively invalidate known channel cache artifacts.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ConstructorInvalidatesCacheOnResetFlag) {
  const std::string uniqueChannelArgs = "X:7|Y:5|Z:3";
  const std::string uniqueChannelIdentifier =
      ConstructParameterizedIdentifier("Depolarizing", Depolarizing::NormalizeArgumentFormat(uniqueChannelArgs));
  const std::filesystem::path channelCacheDir = GetChannelDir() / FilesystemPathSanitizer(uniqueChannelIdentifier);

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
  const std::filesystem::path stableDistributionDir = channelCacheDir / "StableDistributions";
  std::filesystem::create_directories(stableDistributionDir);
  const std::filesystem::path stableDistributionFile = stableDistributionDir / "1q.bin";
  {
    std::ofstream cacheFile(stableDistributionFile, std::ios::binary);
    cacheFile << "stable-stale";
  }
  const std::filesystem::path sentinelFile = channelCacheDir / "stale_cache.bin";
  {
    std::ofstream cacheFile(sentinelFile, std::ios::binary);
    cacheFile << "stale";
  }
  ASSERT_TRUE(std::filesystem::exists(knownCacheFile));
  ASSERT_TRUE(std::filesystem::exists(resolvedInfidelityCacheFile));
  ASSERT_TRUE(std::filesystem::exists(stableDistributionFile));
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
  EXPECT_FALSE(std::filesystem::exists(stableDistributionDir));
  EXPECT_FALSE(std::filesystem::exists(stableRegionDir));
  EXPECT_TRUE(std::filesystem::exists(sentinelFile));
}

////////////////////////////////////////////////////////////
/// @brief Recalibrate derived channel data without changing the persisted random channel seed.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, CacheResetPreservesRandomSeedAndRecalibratesStrength) {
  constexpr double target = 1e-3;
  const auto originalKraus = nonunitaryChannel->GetKrausOperators(target, 1);
  const auto seedPath = GetChannelDir() / ConstructParameterizedIdentifier("Nonunitary", "2|0", "()", true) / "KrausSeed.bin";
  const auto ReadSeed = [&]() {
    std::ifstream file(seedPath, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
  };
  const std::string originalSeed = ReadSeed();
  ASSERT_FALSE(originalSeed.empty());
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
  EXPECT_EQ(ReadSeed(), originalSeed);
  const auto regenerated = recalibrated->GetKrausOperators(target, 1);
  EXPECT_NEAR(CalculateChannelInfidelity(regenerated), target, std::max(1e-10, target * 1e-3));
  ASSERT_EQ(regenerated.size(), originalKraus.size());
  for (std::size_t k = 0; k < regenerated.size(); ++k) EXPECT_LT((regenerated[k] - originalKraus[k]).norm(), 1e-10);
  Nonunitary warm("2|0", testNoiseRange);
  const auto cached = warm.GetKrausOperators(target, 1);
  ASSERT_EQ(cached.size(), regenerated.size());
  for (std::size_t k = 0; k < cached.size(); ++k) EXPECT_LT((cached[k] - regenerated[k]).norm(), 1e-14);
}

////////////////////////////////////////////////////////////
/// @brief Test for consistency between different channel representations
///
/// Checks Kraus-to-PTM agreement and separate normalization of the quasi- and
/// sampling distributions; it does not reconstruct the PTM from those distributions.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, ChannelRepresentationConsistency) {
  double testInfidelity = 0.05;
  int numQubits = 1;

  // Get all representations
  auto krausOps = depolarizingChannel->GetKrausOperators(testInfidelity, numQubits);
  auto ptm = depolarizingChannel->GetPauliTransferMatrix(testInfidelity, numQubits);
  auto quasiDist = depolarizingChannel->GetQuasiDistribution(testInfidelity, numQubits);
  const auto& samplingDist = depolarizingChannel->GetSamplingDistribution(testInfidelity, numQubits);

  // Test that PTM can be computed from Kraus operators
  auto ptmFromKraus = ComputePauliTransferMatrix(krausOps);
  EXPECT_TRUE(MatricesApproximatelyEqual(ptm, ptmFromKraus))
      << "PTM from GetPauliTransferMatrix should match PTM from Kraus operators";

  // Test that distributions are consistent
  EXPECT_FALSE(quasiDist.empty()) << "Quasi-distribution should not be empty";
  EXPECT_FALSE(samplingDist.empty()) << "Sampling distribution should not be empty";

  // Test that both distributions sum to 1
  double exactSum = 0.0;
  for (const auto& [operation, weight] : quasiDist) {
    exactSum += weight;
  }
  EXPECT_NEAR(exactSum, 1.0, 1e-10) << "Quasi-distribution should sum to 1";

  double samplingSum = 0.0;
  for (const auto& [operation, weight] : samplingDist) {
    samplingSum += weight;
  }
  EXPECT_NEAR(samplingSum, 1.0, 1e-10) << "Sampling distribution should sum to 1";
}

////////////////////////////////////////////////////////////
/// @brief Verify amplitude damping weak restricted distribution retains support.
////////////////////////////////////////////////////////////
TEST_F(ChannelBaseTest, AmplitudeDampingWeakRestrictedDistributionRetainsSupport) {
  const auto& basis = GetStabilizerChannelPTMs(1);
  const Eigen::MatrixXd referencePTM = amplitudeDampingChannel->GetPauliTransferMatrix(1e-3, 1);
  auto referenceDistribution = CalculateSparseChannelDistribution(referencePTM, 1e-3, basis);
  PruneDistributionByThreshold(referenceDistribution, 1e-15);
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
    EXPECT_NEAR(weightSum, 1.0, 1e-12) << targetInfidelity;
    EXPECT_TRUE(targetPTM.isApprox(reconstructed, 1e-10)) << targetInfidelity;
  }

  constexpr double sparseTargetInfidelity = 1e-9;
  const Eigen::MatrixXd sparseTargetPTM = amplitudeDampingChannel->GetPauliTransferMatrix(sparseTargetInfidelity, 1);
  const auto sparseDistribution = CalculateSparseChannelDistribution(sparseTargetPTM, sparseTargetInfidelity, basis);
  Eigen::MatrixXd sparseReconstruction = Eigen::MatrixXd::Zero(4, 4);
  for (const auto& [label, weight] : sparseDistribution) {
    sparseReconstruction += weight * basis.at(label);
  }
  EXPECT_TRUE(sparseTargetPTM.isApprox(sparseReconstruction, 1e-10));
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
  EXPECT_NEAR(calcTotalProb(state), 1.0, 1e-12);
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
  Channel retainedUnitary(unitary), retainedDamping(channel);
  std::vector<std::future<std::pair<double, double>>> workers;
  for (unsigned worker = 0; worker < 4; ++worker) {
    Channel unitaryCopy(unitary), dampingCopy(channel);
    EXPECT_EQ(&matrix, &unitaryCopy().GetQuestCompMatr(0.1, 1));
    EXPECT_EQ(&map, &dampingCopy().GetQuestKrausMap(0.1, 1));
    workers.push_back(std::async(std::launch::async, [unitaryCopy, dampingCopy] {
      Qureg vector = createQureg(1), density = createDensityQureg(1);
      try {
        initZeroState(vector);
        initZeroState(density);
        applyCompMatr(vector, std::vector<int>{0}, unitaryCopy().GetQuestCompMatr(0.1, 1));
        applyPauliX(density, 0);
        mixKrausMap(density, std::vector<int>{0}, dampingCopy().GetQuestKrausMap(0.1, 1));
        const std::pair<double, double> result = {calcProbOfQubitOutcome(vector, 0, 0),
                                                 calcProbOfQubitOutcome(density, 0, 0)};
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
    EXPECT_NEAR(unitaryProbability, 1.0, 1e-12);
    EXPECT_NEAR(dampingProbability, 0.1, 1e-12);
  }
  EXPECT_EQ(&matrix, &retainedUnitary().GetQuestCompMatr(0.1, 1));
  EXPECT_EQ(&map, &retainedDamping().GetQuestKrausMap(0.1, 1));
  EXPECT_EQ(*matrix.isApproxUnitary, 1);
  EXPECT_EQ(*map.isApproxCPTP, 1);
}

////////////////////////////////////////////////////////////
/// @brief Runtime finite-value predicates reject NaN and both infinities in tests and optimized helpers.
////////////////////////////////////////////////////////////
TEST(ChannelNumericsTest, FinitePredicatesDetectRuntimeNonfiniteValues) {
  for (const double value : {0.0, -1.0, std::numeric_limits<double>::max()}) {
    volatile double runtimeValue = value;
    EXPECT_TRUE(std::isfinite(runtimeValue));
    EXPECT_TRUE(IsFiniteDistributionDouble(runtimeValue));
    EXPECT_TRUE(ChannelBaseIsFiniteChannelDouble(runtimeValue));
  }
  for (const double value : {std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity()}) {
    volatile double runtimeValue = value;
    EXPECT_FALSE(std::isfinite(runtimeValue));
    EXPECT_FALSE(IsFiniteDistributionDouble(runtimeValue));
    EXPECT_FALSE(ChannelBaseIsFiniteChannelDouble(runtimeValue));
  }
}
