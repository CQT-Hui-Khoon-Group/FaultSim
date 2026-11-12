////////////////////////////////////////////////////////////
/// @file test_noise.cpp
/// @brief Tests for noise models and quantum channels in FaultSim.
///
/// Covers Noise and Channel construction, identifiers, placement and decomposition tolerance; channel
/// representation conversions; one- and two-qubit channel caches; file-configured noise and its validation; and
/// localization event probabilities, sampling odds and cache resets. Range tests check that Noise returns its
/// configured range.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Channel/AmplitudeDamping.hpp>
#include <Simulation/Noise/Channel/Channel.hpp>
#include <Simulation/Noise/Channel/ChannelBase.hpp>
#include <Simulation/Noise/Channel/ChannelCalculations.hpp>
#include <Simulation/Noise/Channel/Depolarizing.hpp>
#include <Simulation/Noise/Channel/NonunitaryWithFixedRatios.hpp>
#include <Simulation/Noise/Channel/Unitary.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <Eigen/Dense>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <test_paths.hpp>
#include <unordered_set>
#include <utility>

////////////////////////////////////////////////////////////
/// @brief Allowance for closed-form and computed values that agree up to accumulated rounding.
////////////////////////////////////////////////////////////
static constexpr double NOISE_TEST_EXACT_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Allowance for transfer, Choi and Kraus matrices built along different exact routes.
////////////////////////////////////////////////////////////
static constexpr double NOISE_TEST_MATRIX_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Allowance between a cached fault probability and the probability computed from the channel.
////////////////////////////////////////////////////////////
static constexpr double NOISE_TEST_FAULT_PROBABILITY_TOLERANCE = 1e-7;

////////////////////////////////////////////////////////////
/// @brief Allowance between an empirical selection rate and its exact value.
////////////////////////////////////////////////////////////
static constexpr double NOISE_TEST_SAMPLED_RATE_TOLERANCE = 0.05;

////////////////////////////////////////////////////////////
/// @brief Smallest difference that counts two exact selection rates as distinct.
////////////////////////////////////////////////////////////
static constexpr double NOISE_TEST_DISTINCT_RATE_THRESHOLD = 1e-6;

////////////////////////////////////////////////////////////
/// @class TestNoiseScopedResourcesPath
/// @brief Points RESOURCES_PATH at an empty test directory for its scope, then restores it and removes the directory.
////////////////////////////////////////////////////////////
class TestNoiseScopedResourcesPath {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Saves the resource/cache settings and selects this scope's test directory, clearing its existing
    ///        contents.
    ///
    /// @param resourcesPath Isolated resource directory for this scope.
    ////////////////////////////////////////////////////////////
    explicit TestNoiseScopedResourcesPath(std::filesystem::path resourcesPath)
        : priorResourcesPath(RESOURCES_PATH), resourcesPath(std::move(resourcesPath)) {
      std::filesystem::remove_all(this->resourcesPath);
      std::filesystem::create_directories(this->resourcesPath);
      RESOURCES_PATH = this->resourcesPath;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restores the saved resource/cache settings and removes this scope's fixture directory.
    ////////////////////////////////////////////////////////////
    ~TestNoiseScopedResourcesPath() {
      RESOURCES_PATH = priorResourcesPath;
      std::filesystem::remove_all(resourcesPath);
    }

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Resource root saved for restoration.
    ////////////////////////////////////////////////////////////
    std::filesystem::path priorResourcesPath;

    ////////////////////////////////////////////////////////////
    /// @brief Resource directory owned by this test scope.
    ////////////////////////////////////////////////////////////
    std::filesystem::path resourcesPath;
};

////////////////////////////////////////////////////////////
/// @class TestNoiseScopedClearDataTargets
/// @brief Sets CLEAR_DATA_TARGETS for its scope and restores the previous targets when the scope ends, also when an
///        assertion returns early.
////////////////////////////////////////////////////////////
class TestNoiseScopedClearDataTargets {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Saves the current targets and selects @p targets.
    ///
    /// @param targets Canonical clear-data targets for this scope.
    ////////////////////////////////////////////////////////////
    explicit TestNoiseScopedClearDataTargets(std::unordered_set<std::string> targets)
        : priorTargets(CLEAR_DATA_TARGETS) {
      CLEAR_DATA_TARGETS = std::move(targets);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restores the saved targets.
    ////////////////////////////////////////////////////////////
    ~TestNoiseScopedClearDataTargets() {
      CLEAR_DATA_TARGETS = priorTargets;
    }

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Targets restored when the scope ends.
    ////////////////////////////////////////////////////////////
    std::unordered_set<std::string> priorTargets;
};

////////////////////////////////////////////////////////////
/// @brief Builds the channel cache directory segment matching ChannelBase storage.
///
/// @param channelScheme Channel scheme string normalized by `Channel::ConstructChannelIdentifier`.
/// @return Cache directory for the normalized channel identifier.
////////////////////////////////////////////////////////////
static std::filesystem::path TestNoiseGetChannelCacheDirectory(const std::string& channelScheme) {
  return GetChannelDir() / SanitizeFilenameToken(Channel::ConstructChannelIdentifier(channelScheme, false));
}

////////////////////////////////////////////////////////////
/// @brief Builds the cached Kraus file path for a channel/infidelity/qubit count.
///
/// @param channelScheme Channel scheme string used to select the cache directory.
/// @param channelInfidelity Channel infidelity encoded into the cache filename.
/// @param numQubits Channel arity encoded into the cache filename.
/// @return Expected Kraus cache file path.
////////////////////////////////////////////////////////////
static std::filesystem::path TestNoiseGetKrausCachePath(
    const std::string& channelScheme,
    double channelInfidelity,
    int numQubits) {
  return TestNoiseGetChannelCacheDirectory(channelScheme) / "Kraus" /
      (std::to_string(numQubits) + "q_" + std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
}

////////////////////////////////////////////////////////////
/// @brief Builds the cached Pauli transfer matrix (PTM) file path for a channel/infidelity/qubit count.
///
/// @param channelScheme Channel scheme string used to select the cache directory.
/// @param channelInfidelity Channel infidelity encoded into the cache filename.
/// @param numQubits Channel arity encoded into the cache filename.
/// @return Expected PTM cache file path.
////////////////////////////////////////////////////////////
static std::filesystem::path TestNoiseGetPTMCachePath(
    const std::string& channelScheme,
    double channelInfidelity,
    int numQubits) {
  return TestNoiseGetChannelCacheDirectory(channelScheme) / "PTM" /
      (std::to_string(numQubits) + "q_" + std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
}

////////////////////////////////////////////////////////////
/// @brief Builds the cached quasi-distribution path for a channel/infidelity/qubit count.
///
/// @param channelScheme Channel scheme string used to select the cache directory.
/// @param channelInfidelity Channel infidelity encoded into the cache filename.
/// @param numQubits Channel arity encoded into the cache filename.
/// @return Expected quasi-distribution cache file path.
////////////////////////////////////////////////////////////
static std::filesystem::path TestNoiseGetQuasiDistributionCachePath(
    const std::string& channelScheme,
    double channelInfidelity,
    int numQubits) {
  return TestNoiseGetChannelCacheDirectory(channelScheme) / "QuasiDistributions" /
      (std::to_string(numQubits) + "q_" + std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
}

////////////////////////////////////////////////////////////
/// @brief Builds the cached sampling-distribution path for a channel/infidelity/qubit count.
///
/// @param channelScheme Channel scheme string used to select the cache directory.
/// @param channelInfidelity Channel infidelity encoded into the cache filename.
/// @param numQubits Channel arity encoded into the cache filename.
/// @return Expected sampling-distribution cache file path.
////////////////////////////////////////////////////////////
static std::filesystem::path TestNoiseGetSamplingDistributionCachePath(
    const std::string& channelScheme,
    double channelInfidelity,
    int numQubits) {
  return TestNoiseGetChannelCacheDirectory(channelScheme) / "SamplingDistributions" /
      (std::to_string(numQubits) + "q_" + std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
}

////////////////////////////////////////////////////////////
/// @brief Builds a one-cycle single-operation circuit layout.
///
/// @param operation Operation name stored in the generated cycle.
/// @param qubits Qubits assigned to @p operation.
/// @return Circuit layout containing one instruction cycle.
////////////////////////////////////////////////////////////
static CircuitLayout TestNoiseBuildSingleOperationLayout(
    const std::string& operation,
    const std::vector<QubitCoordinates>& qubits) {
  return {{{{operation, qubits}}}};
}

////////////////////////////////////////////////////////////
/// @brief Returns the first sampled schedule index in a sampled fault configuration.
///
/// @param faultConfiguration Sampled fault configuration returned by localization.
/// @return First encoded schedule index listed in the sampled fault configuration.
/// @throws std::runtime_error If @p faultConfiguration lists no sampled fault.
////////////////////////////////////////////////////////////
static std::size_t TestNoiseFirstSampledScheduleIndex(const SampledFaultConfiguration& faultConfiguration) {
  for (const auto& [cycleIndex, cycleFaultConfiguration] : faultConfiguration) {
    (void)(cycleIndex);
    if (!cycleFaultConfiguration.first.first.empty()) {
      return cycleFaultConfiguration.first.first.front();
    }
    if (!cycleFaultConfiguration.second.first.empty()) {
      return cycleFaultConfiguration.second.first.front();
    }
  }
  throw std::runtime_error("FirstSampledScheduleIndex: empty fault configuration");
}

////////////////////////////////////////////////////////////
/// @brief Appends one encoded schedule index to a sampled fault configuration.
///
/// @param faultConfiguration Sampled fault configuration updated in place.
/// @param scheduleIndex Encoded localized-schedule index to append.
/// @param labelIndex Sampled channel-outcome label index to store beside @p scheduleIndex.
/// @param encodedLocalizedSchedule Schedule used to recover the cycle and operation type.
////////////////////////////////////////////////////////////
static void TestNoiseAppendSampledFault(
    SampledFaultConfiguration& faultConfiguration,
    std::size_t scheduleIndex,
    std::uint16_t labelIndex,
    const std::vector<std::pair<CircuitLocation, uint8_t>>& encodedLocalizedSchedule) {
  const auto& [circuitLocation, channelIndex] = encodedLocalizedSchedule.at(scheduleIndex);
  (void)(channelIndex);
  const bool isMeasurement = (circuitLocation.operationType[0] == 'M');
  auto& cycleFaultConfiguration = faultConfiguration[circuitLocation.cycleIndex];
  auto& cycleFaults = (isMeasurement ? cycleFaultConfiguration.first : cycleFaultConfiguration.second);
  cycleFaults.first.push_back(scheduleIndex);
  cycleFaults.second.push_back(labelIndex);
}

////////////////////////////////////////////////////////////
/// @class NoiseTest
/// @brief Test fixture for noise-related tests
///
/// Removes the noise files written by CreateNoiseFile after each test. Channel caches and random channel generation
/// are not reset, so it does not guarantee a clean cache or reproducible random channels.
////////////////////////////////////////////////////////////
class NoiseTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Removes the noise files written by CreateNoiseFile.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      for (const auto& noisePath : createdNoiseFiles) {
        std::filesystem::remove(noisePath);
      }
    }

    ////////////////////////////////////////////////////////////
    /// @brief Writes a test noise configuration and registers its path for fixture cleanup.
    ///
    /// @param filename Fixture filename.
    /// @param contents Complete configuration text.
    /// @return Path returned by WriteTestNoiseConfigFile.
    ////////////////////////////////////////////////////////////
    std::string CreateNoiseFile(const std::string& filename, const std::string& contents) {
      const std::string writtenPath = WriteTestNoiseConfigFile(filename, contents);
      createdNoiseFiles.push_back(writtenPath);
      return writtenPath;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Noise fixture paths retained for teardown cleanup.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> createdNoiseFiles;
};

////////////////////////////////////////////////////////////
/// @brief Noise constructs for each listed scheme and range and reports a nonempty identifier.
///
/// Rejection of invalid ranges is not tested.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, ConstructsConfiguredNoiseFamiliesAndRanges) {
  std::vector<std::string> noiseSchemes = {
      "Depolarizing(X:1|Y:1|Z:1)",
      "Depolarizing",
      "AmplitudeDamping",
      "Unitary(X)",
      "Unitary(Y)",
      "Unitary(Z)",
      "Nonunitary(2|0)",
      "Nonunitary(5|1)",
      "NonunitaryWithFixedRatios(3|0)",
      "NonunitaryWithFixedRatios(10|1)"};

  std::vector<std::tuple<double, double, std::size_t>> testRanges = {
      {0.001, 0.01, 5}, {0.01, 0.1, 10}, {0.1, 1.0, 20}, {0.0, 1.0, 100}};

  for (const auto& scheme : noiseSchemes) {
    for (const auto& range : testRanges) {
      Noise noise(scheme, range);
      EXPECT_FALSE(noise.GetNoiseIdentifier().empty()) << "Noise identifier should not be empty for scheme: " << scheme;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Gates and identities take the configured noise placement, while resets always place noise after the
/// operation and measurements always before it.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, ResolvesConfiguredPlacementWithResetAndMeasurementOverrides) {
  const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.01, 2};
  Noise beforeNoise("Depolarizing[GateLevel]", noiseRange, "ChannelInfidelity(WRST)", NoisePlacement::BEFORE);
  Noise afterNoise("Depolarizing[GateLevel]", noiseRange, "ChannelInfidelity(WRST)", NoisePlacement::AFTER);

  EXPECT_EQ(beforeNoise.GetConfiguredNoisePlacement(), NoisePlacement::BEFORE);
  EXPECT_EQ(afterNoise.GetConfiguredNoisePlacement(), NoisePlacement::AFTER);
  EXPECT_EQ(beforeNoise.GetNoisePlacementIdentifier(), "Before");
  EXPECT_EQ(afterNoise.GetNoisePlacementIdentifier(), "After");

  for (const std::string operation : {"H", "CNOT", "I"}) {
    EXPECT_EQ(beforeNoise.ResolveNoisePlacement(operation), NoisePlacement::BEFORE);
    EXPECT_EQ(afterNoise.ResolveNoisePlacement(operation), NoisePlacement::AFTER);
  }
  for (const std::string operation : {"RX", "RY", "RZ", "R_X", "R_Y", "R_Z"}) {
    EXPECT_EQ(beforeNoise.ResolveNoisePlacement(operation), NoisePlacement::AFTER);
    EXPECT_EQ(afterNoise.ResolveNoisePlacement(operation), NoisePlacement::AFTER);
  }
  for (const std::string operation : {"MX", "MY", "MZ"}) {
    EXPECT_EQ(beforeNoise.ResolveNoisePlacement(operation), NoisePlacement::BEFORE);
    EXPECT_EQ(afterNoise.ResolveNoisePlacement(operation), NoisePlacement::BEFORE);
  }
}

////////////////////////////////////////////////////////////
/// @brief Approximation tolerance changes cache identity but not the display identifier.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, DecompositionApproximationToleranceCacheIdentity) {
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Noise exactNoise("Depolarizing[GateLevel]", noiseRange, "ChannelInfidelity(WRST)", NoisePlacement::AFTER, 0.0);
  Noise approximateNoise("Depolarizing[GateLevel]", noiseRange, "ChannelInfidelity(WRST)", NoisePlacement::AFTER, 0.05);

  EXPECT_EQ(exactNoise.GetNoiseIdentifier(), approximateNoise.GetNoiseIdentifier());
  EXPECT_EQ(exactNoise.GetNoiseCacheIdentifier(), exactNoise.GetNoiseIdentifier());
  EXPECT_NE(exactNoise.GetNoiseCacheIdentifier(), approximateNoise.GetNoiseCacheIdentifier());
  EXPECT_NE(approximateNoise.GetNoiseCacheIdentifier().find("DecompositionApproximationTolerance"), std::string::npos);
  EXPECT_DOUBLE_EQ(approximateNoise.GetDecompositionApproximationTolerance(), 0.05);

  for (const std::size_t arity : {std::size_t{1}, std::size_t{2}}) {
    const auto exactKraus = exactNoise.GetChannel(0)().GetKrausOperators(1e-3, arity);
    const auto approximateConfigurationKraus = approximateNoise.GetChannel(0)().GetKrausOperators(1e-3, arity);
    ASSERT_EQ(exactKraus.size(), approximateConfigurationKraus.size());
    for (std::size_t index = 0; index < exactKraus.size(); ++index) {
      EXPECT_TRUE(exactKraus[index].isApprox(approximateConfigurationKraus[index], NOISE_TEST_EXACT_TOLERANCE));
    }
  }

  for (const double invalidTolerance :
       {-0.01, 1.01, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    EXPECT_THROW(
        Noise(
            "Depolarizing[GateLevel]", noiseRange, "ChannelInfidelity(WRST)", NoisePlacement::AFTER, invalidTolerance),
        std::invalid_argument);
    EXPECT_THROW(
        Noise::ConstructNoiseCacheIdentifier("Depolarizing[GateLevel]", invalidTolerance), std::invalid_argument);
  }
}

////////////////////////////////////////////////////////////
/// @brief Noise identifiers are nonempty, contain the scheme's type name and repeat across constructions.
///
/// Distinct schemes are not required to have distinct identifiers.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, NoiseIdentifiersContainTypesAndAreRepeatable) {
  std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};

  std::vector<std::string> testSchemes = {
      "Depolarizing(X:1|Y:1|Z:1)",
      "Depolarizing",
      "AmplitudeDamping",
      "Unitary(X)",
      "Unitary(Y)",
      "Unitary(Z)",
      "Nonunitary(2|0)",
      "NonunitaryWithFixedRatios(3|0)"};

  std::vector<std::string> identifiers;

  for (const auto& scheme : testSchemes) {
    Noise noise(scheme, noiseRange);
    std::string identifier = noise.GetNoiseIdentifier();

    EXPECT_FALSE(identifier.empty()) << "Identifier should not be empty for scheme: " << scheme;
    identifiers.push_back(identifier);

    auto [noiseType, noiseArgs] = ParseParameterizedIdentifier(scheme);
    EXPECT_TRUE(identifier.find(noiseType) != std::string::npos)
        << "Identifier should contain noise type: " << noiseType;
  }

  std::set<std::string> uniqueIdentifiers(identifiers.begin(), identifiers.end());
  // Some schemes may produce duplicate identifiers due to normalization
  // This is acceptable behavior, so we just check that we have at least some unique identifiers
  EXPECT_GT(uniqueIdentifiers.size(), 0) << "Should have at least some unique identifiers";
  EXPECT_LE(uniqueIdentifiers.size(), identifiers.size()) << "Unique identifiers should not exceed total identifiers";

  for (const auto& scheme : testSchemes) {
    Noise noise1(scheme, noiseRange);
    Noise noise2(scheme, noiseRange);

    std::string id1 = noise1.GetNoiseIdentifier();
    std::string id2 = noise2.GetNoiseIdentifier();

    EXPECT_EQ(id1, id2) << "Identifiers should be consistent for scheme: " << scheme;
  }
}

////////////////////////////////////////////////////////////
/// @brief Channels construct for each listed type and range with a nonempty identifier, and unknown types are
///        rejected.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, ConstructsKnownChannelsAndRejectsUnknownTypes) {
  std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};

  std::vector<std::string> channelTypes = {
      "Depolarizing(X:1|Y:1|Z:1)",
      "Depolarizing",
      "AmplitudeDamping",
      "Unitary(X)",
      "Unitary(Y)",
      "Unitary(Z)",
      "Nonunitary(2|0)",
      "Nonunitary(5|1)",
      "NonunitaryWithFixedRatios(3|0)",
      "NonunitaryWithFixedRatios(10|1)"};

  std::vector<std::tuple<double, double, std::size_t>> testRanges = {
      {0.001, 0.01, 5}, {0.01, 0.1, 10}, {0.1, 0.5, 20}, {0.5, 1.0, 50}};

  for (const auto& channelType : channelTypes) {
    for (const auto& range : testRanges) {
      auto [min, max, resolution] = range;

      EXPECT_GE(min, 0.0) << "Minimum must be non-negative";
      EXPECT_LE(max, 1.0) << "Maximum must not exceed 1.0";
      EXPECT_GT(resolution, 0) << "Resolution must be positive";
      EXPECT_LE(min, max) << "Minimum must not exceed maximum";

      Channel channel(channelType, range);
      EXPECT_FALSE(Channel::ConstructChannelIdentifier(channelType).empty())
          << "Channel identifier should not be empty for type: " << channelType;
    }
  }

  std::vector<std::string> invalidChannelTypes = {
      "NonExistentChannel", "InvalidChannel(1|2|3)", "ChannelWithInvalidArgs", ""};

  for (const auto& invalidType : invalidChannelTypes) {
    EXPECT_THROW(
        { Channel channel(invalidType, noiseRange); }, std::invalid_argument)
        << "Should throw exception for invalid channel type: " << invalidType;
  }
}

////////////////////////////////////////////////////////////
/// @brief Channel identifiers contain the channel type and argument text and repeat across calls.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, ChannelIdentifiersPreserveArgumentsAndAreRepeatable) {
  std::vector<std::string> basicChannels = {
      "Depolarizing", "AmplitudeDamping", "Unitary(Z)", "Nonunitary(2|0)", "NonunitaryWithFixedRatios(3|0)"};

  for (const auto& channel : basicChannels) {
    std::string identifier = Channel::ConstructChannelIdentifier(channel);
    auto [type, args] = ParseParameterizedIdentifier(channel);
    EXPECT_FALSE(identifier.empty()) << "Basic channel identifier should not be empty: " << channel;
    EXPECT_TRUE(identifier.find(type) != std::string::npos) << "Identifier should contain channel name: " << type;
  }

  std::vector<std::string> channelsWithArgs = {
      "Depolarizing(X:1|Y:1|Z:1)",
      "Unitary(X)",
      "Unitary(Y)",
      "Unitary(Z)",
      "Nonunitary(2|0)",
      "Nonunitary(5|1)",
      "NonunitaryWithFixedRatios(3|0)",
      "NonunitaryWithFixedRatios(10|1)"};

  for (const auto& channel : channelsWithArgs) {
    std::string identifier = Channel::ConstructChannelIdentifier(channel);
    EXPECT_FALSE(identifier.empty()) << "Parameterized channel identifier should not be empty: " << channel;

    auto [type, args] = ParseParameterizedIdentifier(channel);
    EXPECT_TRUE(identifier.find(type) != std::string::npos) << "Identifier should contain channel type: " << type;

    if (!args.empty()) {
      EXPECT_TRUE(identifier.find(args) != std::string::npos) << "Identifier should contain arguments: " << args;
    }
  }

  for (const auto& channel : channelsWithArgs) {
    std::string id1 = Channel::ConstructChannelIdentifier(channel);
    std::string id2 = Channel::ConstructChannelIdentifier(channel);
    EXPECT_EQ(id1, id2) << "Identifiers should be consistent for channel: " << channel;
  }
}

////////////////////////////////////////////////////////////
/// @brief Depolarizing channels construct for ordinary, single-point, two-point, high-resolution and very small
///        ranges.
///
/// Constructor rejection is not tested.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, DepolarizingAcceptsBoundaryAndSmallRangeTuples) {
  std::vector<std::tuple<double, double, std::size_t>> validRanges = {
      {0.001, 0.01, 5}, {0.01, 0.1, 10}, {0.1, 1.0, 20}, {0.0, 1.0, 100}, {1e-6, 1e-3, 10}};

  for (const auto& range : validRanges) {
    auto [min, max, resolution] = range;

    EXPECT_NO_THROW(Channel channel("Depolarizing", range);)
        << "Should not throw for valid range: " << min << " to " << max << " with resolution " << resolution;
  }

  std::vector<std::tuple<double, double, std::size_t>> edgeRanges = {
      {0.0, 0.1, 1},  // Single point at minimum boundary
      {0.1, 0.1, 1},  // Single point in middle
      {0.0, 1.0, 2},  // Two points - minimum resolution
      {0.0, 1.0, 1000}  // High resolution - stress test
  };

  for (const auto& range : edgeRanges) {
    auto [min, max, resolution] = range;

    EXPECT_NO_THROW(Channel channel("Depolarizing", range);)
        << "Should not throw for edge case range: " << min << " to " << max << " with resolution " << resolution;
  }
}

////////////////////////////////////////////////////////////
/// @brief The generic identifier parser extracts the type and argument text of Depolarizing, Unitary, Nonunitary and
///        NonunitaryWithFixedRatios schemes.
///
/// Channel constructors and invalid inputs are not exercised.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, GenericIdentifierParserExtractsChannelArguments) {
  std::vector<std::string> depolarizingFormats = {
      "Depolarizing(X:1|Y:1|Z:1)", "Depolarizing(X:0.5|Y:0.3|Z:0.2)", "Depolarizing(X:2|Y:1|Z:1)", "Depolarizing"};

  for (const auto& format : depolarizingFormats) {
    auto [type, args] = ParseParameterizedIdentifier(format);
    EXPECT_EQ(type, "Depolarizing") << "Should parse type correctly for: " << format;

    if (format != "Depolarizing") {
      EXPECT_FALSE(args.empty()) << "Should have arguments for parameterized format: " << format;
      EXPECT_TRUE(args.find("X:") != std::string::npos) << "Should contain X parameter: " << format;
      EXPECT_TRUE(args.find("Y:") != std::string::npos) << "Should contain Y parameter: " << format;
      EXPECT_TRUE(args.find("Z:") != std::string::npos) << "Should contain Z parameter: " << format;
    } else {
      EXPECT_TRUE(args.empty()) << "Should have no arguments for basic format: " << format;
    }
  }

  std::vector<std::string> unitaryFormats = {
      "Unitary(X)",
      "Unitary(Y)",
      "Unitary(Z)",
      "Unitary(0)",  // Random-axis index 0
      "Unitary(1)",  // Random-axis index 1
      "Unitary(2)"  // Random-axis index 2
  };

  for (const auto& format : unitaryFormats) {
    auto [type, args] = ParseParameterizedIdentifier(format);
    EXPECT_EQ(type, "Unitary") << "Should parse type correctly for: " << format;
    EXPECT_FALSE(args.empty()) << "Should have arguments for unitary format: " << format;

    EXPECT_TRUE(args == "X" || args == "Y" || args == "Z" || args == "0" || args == "1" || args == "2")
        << "Should have valid rotation axis: " << args;
  }

  std::vector<std::string> nonunitaryFormats = {
      "Nonunitary(2|0)", "Nonunitary(5|1)", "Nonunitary(10|2)", "Nonunitary(1|3)"};

  for (const auto& format : nonunitaryFormats) {
    auto [type, args] = ParseParameterizedIdentifier(format);
    EXPECT_EQ(type, "Nonunitary") << "Should parse type correctly for: " << format;
    EXPECT_FALSE(args.empty()) << "Should have arguments for nonunitary format: " << format;

    std::size_t pipePos = args.find('|');
    EXPECT_NE(pipePos, std::string::npos) << "Should contain pipe separator: " << format;

    std::string countStr = args.substr(0, pipePos);
    std::string labelStr = args.substr(pipePos + 1);

    EXPECT_FALSE(countStr.empty()) << "Count should not be empty: " << format;
    EXPECT_FALSE(labelStr.empty()) << "Label should not be empty: " << format;

    const std::size_t count = ParsePositiveSize(countStr, "test_noise nonunitary count");
    EXPECT_GT(count, 0U) << "Count should be positive: " << count;
  }

  std::vector<std::string> fixedRatiosFormats = {
      "NonunitaryWithFixedRatios(3|0)",
      "NonunitaryWithFixedRatios(5|1)",
      "NonunitaryWithFixedRatios(10|2)",
      "NonunitaryWithFixedRatios(1|3)"};

  for (const auto& format : fixedRatiosFormats) {
    auto [type, args] = ParseParameterizedIdentifier(format);
    EXPECT_EQ(type, "NonunitaryWithFixedRatios") << "Should parse type correctly for: " << format;
    EXPECT_FALSE(args.empty()) << "Should have arguments for fixed ratios format: " << format;

    std::size_t pipePos = args.find('|');
    EXPECT_NE(pipePos, std::string::npos) << "Should contain pipe separator: " << format;

    std::string countStr = args.substr(0, pipePos);
    std::string labelStr = args.substr(pipePos + 1);

    EXPECT_FALSE(countStr.empty()) << "Count should not be empty: " << format;
    EXPECT_FALSE(labelStr.empty()) << "Label should not be empty: " << format;

    const std::size_t count = ParsePositiveSize(countStr, "test_noise fixed-ratio count");
    EXPECT_GT(count, 0U) << "Count should be positive: " << count;
  }
}

////////////////////////////////////////////////////////////
/// @brief Noise returns its configured range for ordinary, small and single-point ranges.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, ReturnsConfiguredRange) {
  std::vector<std::tuple<double, double, std::size_t>> testRanges = {
      {0.001, 0.01, 5},
      {0.01, 0.1, 10},
      {0.1, 1.0, 20},
      {0.0, 1.0, 100},
      {1e-6, 1e-3, 10},
      {0.5, 0.5, 1},  // Single point - boundary case
      {0.0, 0.1, 1},  // Single point at minimum boundary
      {0.9, 1.0, 1}  // Single point at 0.9; range ends at the maximum boundary
  };

  for (const auto& range : testRanges) {
    Noise noise("Depolarizing", range);
    EXPECT_EQ(noise.GetChannelInfidelityRange(), range);
  }
}

////////////////////////////////////////////////////////////
/// @brief Converting a depolarizing channel's Pauli transfer matrix (PTM) to a Choi matrix, to Kraus operators and
/// back gives the same PTM and Choi matrices and the same action on a test state.
///
/// Kraus representations are not unique, so operator-by-operator equality is not required.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, ChannelConversionSequence) {
  std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
  Noise noise("Depolarizing(X:1|Y:1|Z:1)", noiseRange);

  double testInfidelity = 0.05;
  int numQubits = 1;
  std::string noiseId = noise.GetNoiseIdentifier();
  EXPECT_FALSE(noiseId.empty()) << "Should be able to get noise identifier";

  const auto& channel = noise.GetChannel(0);
  auto originalKraus = channel().GetKrausOperators(testInfidelity, numQubits);

  auto ptm1 = channel().GetPauliTransferMatrix(testInfidelity, numQubits);

  auto choi1 = ConstructChoiFromPTM(ptm1);

  auto kraus2 = ConstructKrausFromChoi(choi1);

  auto choi2 = ConstructChoiFromKraus(kraus2);

  auto ptm2 = ConstructPTMFromChoi(choi2);

  auto choi3 = ConstructChoiFromPTM(ptm2);

  EXPECT_TRUE(ptm1.isApprox(ptm2, NOISE_TEST_MATRIX_TOLERANCE))
      << "PTM matrices should be the same after conversion sequence";

  EXPECT_TRUE(choi1.isApprox(choi2, NOISE_TEST_MATRIX_TOLERANCE))
      << "Choi matrices should be the same after conversion sequence";
  EXPECT_TRUE(choi1.isApprox(choi3, NOISE_TEST_MATRIX_TOLERANCE))
      << "Choi matrices should be the same after conversion sequence";

  Eigen::MatrixXcd testState = (Eigen::MatrixXcd(2, 2) << 1, 0, 0, 0).finished();
  auto originalResult = ApplyChannel(originalKraus, testState);
  auto convertedResult = ApplyChannel(ptm2, testState);
  EXPECT_TRUE(originalResult.isApprox(convertedResult, NOISE_TEST_MATRIX_TOLERANCE))
      << "Channel action should be preserved through conversion sequence";
}

////////////////////////////////////////////////////////////
/// @brief Noise returns its configured range for resolutions 1 to 1000.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, ReturnsConfiguredResolution) {
  std::vector<std::size_t> testResolutions = {1, 2, 5, 10, 50, 100, 1000};

  for (std::size_t resolution : testResolutions) {
    const std::tuple<double, double, std::size_t> testRange = {0.001, 0.1, resolution};
    Noise noise("Depolarizing", testRange);
    EXPECT_EQ(noise.GetChannelInfidelityRange(), testRange) << "Resolution: " << resolution;
  }
}

////////////////////////////////////////////////////////////
/// @brief Noise returns its configured range for ranges that reach or approach 0 and 1.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, ReturnsConfiguredBoundaryRange) {
  std::vector<std::tuple<double, double, std::size_t>> testBounds = {
      {0.0, 0.1, 5},  // Min at 0.0 - minimum boundary
      {0.1, 1.0, 5},  // Max at 1.0 - maximum boundary
      {0.0, 1.0, 10},  // Full range including both boundaries
      {0.001, 0.999, 20},  // Near bounds - precision testing
      {1e-9, 1.0, 100},  // Very small min - extreme boundary
      {0.0, 1.0 - 1e-9, 100}  // Very close to max - extreme boundary
  };

  for (const auto& bounds : testBounds) {
    Noise noise("Depolarizing", bounds);
    EXPECT_EQ(noise.GetChannelInfidelityRange(), bounds);
  }
}

////////////////////////////////////////////////////////////
/// @brief Two-qubit amplitude-damping Kraus operators and Pauli transfer matrix (PTM) are valid and consistent, are
/// saved to the two-qubit cache paths, and are reloaded exactly by a fresh channel.
///
/// Amplitude damping stands for a channel that is not a Pauli channel. In detail:
/// - `GetKrausOperators(..., 2)` returns valid 4x4 Kraus operators
/// - the two-qubit Kraus set is trace preserving
/// - `GetPauliTransferMatrix(..., 2)` returns a 16x16 PTM consistent with the Kraus set
/// - both artifacts are saved to the qubit-count-specific cache paths
/// - a fresh `Channel` instance can reload the cached two-qubit data exactly
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, TwoQubitAmplitudeDampingKrausAndPTMAreCached) {
  const std::string channelScheme = "AmplitudeDamping";
  const std::tuple<double, double, std::size_t> noiseRange = {1e-6, 1e-2, 5};
  const double testInfidelity = 1.357e-4;
  const std::size_t numQubits = 2;

  Channel channel(channelScheme, noiseRange);
  const auto krausOperators = channel().GetKrausOperators(testInfidelity, numQubits);
  ASSERT_EQ(krausOperators.size(), 4u)
      << "Two-qubit amplitude damping should produce 2^n Kraus operators via tensor extension";
  for (const auto& kraus : krausOperators) {
    EXPECT_EQ(kraus.rows(), 4) << "Two-qubit Kraus operators should be 4x4";
    EXPECT_EQ(kraus.cols(), 4) << "Two-qubit Kraus operators should be 4x4";
  }

  Eigen::MatrixXcd completeness = Eigen::MatrixXcd::Zero(4, 4);
  for (const auto& kraus : krausOperators) {
    completeness += kraus.adjoint() * kraus;
  }
  EXPECT_TRUE(completeness.isApprox(Eigen::MatrixXcd::Identity(4, 4), NOISE_TEST_MATRIX_TOLERANCE))
      << "Two-qubit amplitude damping Kraus operators should form a trace-preserving channel";

  const auto channelPTM = channel().GetPauliTransferMatrix(testInfidelity, numQubits);
  ASSERT_EQ(channelPTM.rows(), 16) << "Two-qubit PTM should have 16 rows";
  ASSERT_EQ(channelPTM.cols(), 16) << "Two-qubit PTM should have 16 columns";
  EXPECT_TRUE(channelPTM.isApprox(ComputePauliTransferMatrix(krausOperators), NOISE_TEST_MATRIX_TOLERANCE))
      << "Stored/retrieved two-qubit PTM should match the PTM reconstructed from Kraus operators";

  const auto krausCachePath = TestNoiseGetKrausCachePath(channelScheme, testInfidelity, numQubits);
  const auto ptmCachePath = TestNoiseGetPTMCachePath(channelScheme, testInfidelity, numQubits);
  EXPECT_TRUE(std::filesystem::exists(krausCachePath))
      << "Two-qubit Kraus operators should be stored under the 2q cache path";
  EXPECT_TRUE(std::filesystem::exists(ptmCachePath)) << "Two-qubit PTM should be stored under the 2q cache path";

  Channel reloadedChannel(channelScheme, noiseRange);
  const auto reloadedKraus = reloadedChannel().GetKrausOperators(testInfidelity, numQubits);
  ASSERT_EQ(reloadedKraus.size(), krausOperators.size())
      << "Reloaded two-qubit Kraus cache should preserve operator count";
  for (std::size_t i = 0; i < krausOperators.size(); ++i) {
    EXPECT_TRUE(reloadedKraus[i].isApprox(krausOperators[i], NOISE_TEST_EXACT_TOLERANCE))
        << "Reloaded two-qubit Kraus operator should match the cached value";
  }

  const auto reloadedPTM = reloadedChannel().GetPauliTransferMatrix(testInfidelity, numQubits);
  EXPECT_TRUE(reloadedPTM.isApprox(channelPTM, NOISE_TEST_EXACT_TOLERANCE))
      << "Reloaded two-qubit PTM should match the cached value";
}

////////////////////////////////////////////////////////////
/// @brief The equal-ratio two-qubit depolarizing channel has the closed-form quasi-distribution over the 16
/// two-qubit Pauli operators, and its exact and sampling distributions are saved and reloaded exactly.
///
/// In detail:
/// - the quasi-distribution contains one identity term plus 15 non-identity terms
/// - non-identity probabilities are uniform for the equal-ratio two-qubit channel
/// - the sampling distribution is normalized and keyed consistently
/// - exact and sampling distributions are saved to the two-qubit cache paths
/// - a fresh `Channel` instance reloads both cached distributions exactly
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, TwoQubitDepolarizingDistributionsAreCachedSeparately) {
  const std::string channelScheme = "Depolarizing";
  const std::tuple<double, double, std::size_t> noiseRange = {1e-6, 1e-2, 5};
  const double testInfidelity = 2.468e-4;
  const std::size_t numQubits = 2;

  Channel channel(channelScheme, noiseRange);
  const auto quasiDistribution = channel().GetQuasiDistribution(testInfidelity, numQubits);
  ASSERT_EQ(quasiDistribution.size(), 16u)
      << "Two-qubit depolarizing quasi-distribution should contain I plus 15 non-identity Paulis";
  ASSERT_TRUE(quasiDistribution.contains("I"))
      << "Two-qubit depolarizing quasi-distribution should contain the identity term";

  double exactSum = 0.0;
  double nonIdentityProbability = -1.0;
  for (const auto& [operation, probability] : quasiDistribution) {
    exactSum += probability;
    if (operation == "I") {
      continue;
    }
    if (nonIdentityProbability < 0.0) {
      nonIdentityProbability = probability;
    } else {
      EXPECT_NEAR(probability, nonIdentityProbability, NOISE_TEST_EXACT_TOLERANCE)
          << "Equal-ratio two-qubit depolarizing should weight all non-identity Paulis equally";
    }
  }
  EXPECT_NEAR(exactSum, 1.0, NOISE_TEST_EXACT_TOLERANCE) << "Two-qubit quasi-distribution should be normalized";

  const auto& samplingDistribution = channel().GetSamplingDistribution(testInfidelity, numQubits);
  ASSERT_EQ(samplingDistribution.size(), quasiDistribution.size())
      << "Two-qubit sampling distribution should preserve the same operation support";
  double samplingSum = 0.0;
  for (const auto& [operation, probability] : samplingDistribution) {
    ASSERT_TRUE(quasiDistribution.contains(operation))
        << "Sampling distribution should use the same two-qubit operation labels as the quasi-distribution";
    samplingSum += probability;
  }
  EXPECT_NEAR(samplingSum, 1.0, NOISE_TEST_EXACT_TOLERANCE) << "Two-qubit sampling distribution should be normalized";

  const auto exactCachePath = TestNoiseGetQuasiDistributionCachePath(channelScheme, testInfidelity, numQubits);
  const auto samplingCachePath = TestNoiseGetSamplingDistributionCachePath(channelScheme, testInfidelity, numQubits);
  EXPECT_TRUE(std::filesystem::exists(exactCachePath))
      << "Two-qubit quasi-distribution should be stored under the 2q cache path";
  EXPECT_TRUE(std::filesystem::exists(samplingCachePath))
      << "Two-qubit sampling distribution should be stored under the 2q cache path";

  Channel reloadedChannel(channelScheme, noiseRange);
  const auto reloadedQuasiDistribution = reloadedChannel().GetQuasiDistribution(testInfidelity, numQubits);
  const auto& reloadedSamplingDistribution = reloadedChannel().GetSamplingDistribution(testInfidelity, numQubits);
  EXPECT_EQ(reloadedQuasiDistribution, quasiDistribution)
      << "Reloaded two-qubit quasi-distribution should match the cached value";
  EXPECT_EQ(reloadedSamplingDistribution, samplingDistribution)
      << "Reloaded two-qubit sampling distribution should match the cached value";
}

////////////////////////////////////////////////////////////
/// @brief Distinct quantized infidelities use distinct cache data files.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, ChannelCachesSeparateDistinctQuantizedInfidelities) {
  TestNoiseScopedResourcesPath scopedResources(GetTestScratchPath() / "FaultSimChannelCacheFilenameTest");
  const std::string channelScheme = "Unitary(Z)";
  const std::tuple<double, double, std::size_t> noiseRange = {1e-6, 1e-1, 5};
  const double firstInfidelity = 0.011560912813836;
  const double secondInfidelity = 0.011562801312182;
  ASSERT_NE(QuantizeDouble(firstInfidelity), QuantizeDouble(secondInfidelity));
  ASSERT_EQ(ToScientificString(firstInfidelity), ToScientificString(secondInfidelity));

  const std::filesystem::path channelDirectory = TestNoiseGetChannelCacheDirectory(channelScheme);
  Eigen::MatrixXd firstPTM;
  Eigen::MatrixXd secondPTM;
  std::unordered_map<std::string, double> firstQuasiDistribution;
  std::unordered_map<std::string, double> secondQuasiDistribution;
  std::unordered_map<std::string, double> firstSamplingDistribution;
  std::unordered_map<std::string, double> secondSamplingDistribution;
  {
    Channel channel(channelScheme, noiseRange);
    firstPTM = channel().GetPauliTransferMatrix(firstInfidelity, 1);
    secondPTM = channel().GetPauliTransferMatrix(secondInfidelity, 1);
    firstQuasiDistribution = channel().GetQuasiDistribution(firstInfidelity, 1);
    secondQuasiDistribution = channel().GetQuasiDistribution(secondInfidelity, 1);
    firstSamplingDistribution = channel().GetSamplingDistribution(firstInfidelity, 1);
    secondSamplingDistribution = channel().GetSamplingDistribution(secondInfidelity, 1);
  }

  EXPECT_FALSE(firstPTM.isApprox(secondPTM, NOISE_TEST_EXACT_TOLERANCE));
  EXPECT_NE(firstQuasiDistribution, secondQuasiDistribution);
  EXPECT_NE(firstSamplingDistribution, secondSamplingDistribution);
  EXPECT_TRUE(std::filesystem::exists(TestNoiseGetKrausCachePath(channelScheme, firstInfidelity, 1)));
  EXPECT_TRUE(std::filesystem::exists(TestNoiseGetKrausCachePath(channelScheme, secondInfidelity, 1)));
  EXPECT_TRUE(std::filesystem::exists(TestNoiseGetPTMCachePath(channelScheme, firstInfidelity, 1)));
  EXPECT_TRUE(std::filesystem::exists(TestNoiseGetPTMCachePath(channelScheme, secondInfidelity, 1)));
  EXPECT_TRUE(std::filesystem::exists(TestNoiseGetQuasiDistributionCachePath(channelScheme, firstInfidelity, 1)));
  EXPECT_TRUE(std::filesystem::exists(TestNoiseGetQuasiDistributionCachePath(channelScheme, secondInfidelity, 1)));
  EXPECT_TRUE(std::filesystem::exists(TestNoiseGetSamplingDistributionCachePath(channelScheme, firstInfidelity, 1)));
  EXPECT_TRUE(std::filesystem::exists(TestNoiseGetSamplingDistributionCachePath(channelScheme, secondInfidelity, 1)));

  Channel reloadedChannel(channelScheme, noiseRange);
  EXPECT_TRUE(ComputePauliTransferMatrix(reloadedChannel().GetKrausOperators(firstInfidelity, 1))
                  .isApprox(firstPTM, NOISE_TEST_EXACT_TOLERANCE));
  EXPECT_TRUE(ComputePauliTransferMatrix(reloadedChannel().GetKrausOperators(secondInfidelity, 1))
                  .isApprox(secondPTM, NOISE_TEST_EXACT_TOLERANCE));
  EXPECT_TRUE(
      reloadedChannel().GetPauliTransferMatrix(firstInfidelity, 1).isApprox(firstPTM, NOISE_TEST_EXACT_TOLERANCE));
  EXPECT_TRUE(
      reloadedChannel().GetPauliTransferMatrix(secondInfidelity, 1).isApprox(secondPTM, NOISE_TEST_EXACT_TOLERANCE));
  EXPECT_EQ(reloadedChannel().GetQuasiDistribution(firstInfidelity, 1), firstQuasiDistribution);
  EXPECT_EQ(reloadedChannel().GetQuasiDistribution(secondInfidelity, 1), secondQuasiDistribution);
  EXPECT_EQ(reloadedChannel().GetSamplingDistribution(firstInfidelity, 1), firstSamplingDistribution);
  EXPECT_EQ(reloadedChannel().GetSamplingDistribution(secondInfidelity, 1), secondSamplingDistribution);
}

////////////////////////////////////////////////////////////
/// @brief With the average-infidelity metric ChannelInfidelity(AVG) and two-qubit channels, Noise constructs and
///        resolves different one- and two-qubit worst-case (WRST) infidelities.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, AverageMetricResolvesDistinctOneAndTwoQubitWrstValues) {
  EXPECT_NO_THROW({
    Noise noise("AmplitudeDamping[GateLevel(1)]", {1e-5, 1e-2, 3}, "ChannelInfidelity(AVG)");
    EXPECT_TRUE(noise.UseTwoQubitChannels());
    const auto& channel = noise.GetChannel(0)();
    const double singleQubitWrst = channel.ResolveChannelInfidelity(1e-3, 1, "ChannelInfidelity(AVG)");
    const double twoQubitWrst = channel.ResolveChannelInfidelity(1e-3, 2, "ChannelInfidelity(AVG)");
    EXPECT_NE(QuantizeDouble(singleQubitWrst), QuantizeDouble(twoQubitWrst));
  });
}

////////////////////////////////////////////////////////////
/// @brief A noise file with two physical rules builds a registry of two channels and reads its flags, while inline
/// noise holds one channel with relative metric values.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, FileConfiguredNoiseBuildsUnifiedChannelRegistry) {
  const std::string noiseFile = CreateNoiseFile(
      "test_noise_multi_channel.json",
      R"json({
  "useTwoQubitChannels": true,
  "relativePhysicalMetricValues": false,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 0.5 },
    { "gateType": "I", "channel": "AmplitudeDamping", "channelInfidelity": 0.25 }
  ]
})json");

  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Noise fileNoise(noiseFile, noiseRange);
  EXPECT_EQ(fileNoise.GetNoiseIdentifier(), noiseFile);
  EXPECT_EQ(fileNoise.GetChannelCount(), 2u);
  EXPECT_FALSE(fileNoise.RelativePhysicalMetricValues());
  EXPECT_TRUE(fileNoise.UseTwoQubitChannels());

  Noise inlineNoise("Depolarizing(X:1|Y:1|Z:1)", noiseRange);
  EXPECT_EQ(inlineNoise.GetChannelCount(), 1u);
  EXPECT_TRUE(inlineNoise.RelativePhysicalMetricValues());
}

////////////////////////////////////////////////////////////
/// @brief Independently restored built-in and file localizers retain aligned location identities.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, LocalizationSchedulesRemainStableAcrossSetupReload) {
  const std::string noiseFile = CreateNoiseFile("test_noise_ordered_schedule.json", R"json({
      "useTwoQubitChannels": true,
      "relativePhysicalMetricValues": true,
      "logicalNoise": {"gates": "ALL", "initialization": false, "measurement": false},
      "physicalNoise": [
        {"gateType": "H", "channel": "Depolarizing", "channelInfidelity": 1.0},
        {"gateType": "CX", "channel": "Depolarizing", "channelInfidelity": 2.0},
        {"gateType": "I", "channel": "Depolarizing", "channelInfidelity": 3.0}
      ]
    })json");
  const CircuitLayout layout = {{{"H", {{0}}}, {"CX", {{1}, {2}}}}, {{"H", {{2}}}}};
  for (const std::string& scheme : std::vector<std::string>{
           "Depolarizing[GateLevel(1)]",
           "Depolarizing[CircuitLevel(1)]",
           "Depolarizing[CodeCapacity]",
           "Depolarizing[Phenomenological]",
           noiseFile}) {
    SCOPED_TRACE(scheme);
    Noise originalNoise(scheme, {0.001, 0.001, 1});
    Noise restoredNoise(scheme, {0.001, 0.001, 1});
    Encoding original("None"), restored("None");
    original().Initialize(
        {{"OrderedSchedule", layout}},
        {{PauliEigenstate{}, {{PauliOperator{false, {}}, "OrderedSchedule"}}}},
        originalNoise,
        false,
        false,
        "StabilizerState",
        5);
    originalNoise.localization().Initialize(original, originalNoise);
    const auto setup = GetTestResultsPath() / "OrderedLocalization" / SanitizeFilenameToken(scheme);
    original().SaveReplaySetup(setup, "OrderedSchedule");
    restored().LoadReplaySetup(setup, restoredNoise, "StabilizerState");
    restoredNoise.localization().Initialize(restored, restoredNoise);
    EXPECT_EQ(
        originalNoise.localization().GetEncodedLocalizedSchedule(),
        restoredNoise.localization().GetEncodedLocalizedSchedule());
    EXPECT_EQ(
        originalNoise.localization().GetEncodedLocalizedMultipliers(),
        restoredNoise.localization().GetEncodedLocalizedMultipliers());
    for (std::size_t cycle = 0; cycle < layout.size(); ++cycle) {
      const auto& before = originalNoise.localization().GetEncodedLocalizedScheduleIndices(cycle);
      const auto& after = restoredNoise.localization().GetEncodedLocalizedScheduleIndices(cycle);
      EXPECT_EQ(before, after);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A noise file without the physicalNoise array is rejected with std::invalid_argument.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, FileConfiguredNoiseRejectsInvalidSchema) {
  const std::string invalidNoiseFile = CreateNoiseFile(
      "test_noise_invalid_schema.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  }
})json");

  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  EXPECT_THROW(
      {
        Noise noise(invalidNoiseFile, noiseRange);
        (void)(noise);
      },
      std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief The probability of a sampled fault configuration uses the channel recorded at each location, with and
/// without a precomputed all-identity log probability.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, EventProbabilityUsesRecordedChannelIdentity) {
  const std::string noiseFile = CreateNoiseFile(
      "test_noise_probability_channels.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing(X:1|Y:1|Z:1)", "channelInfidelity": 1.0 },
    { "gateType": "I", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 1.0 }
  ]
})json");

  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Noise noise(noiseFile, noiseRange);
  const uint8_t hadamardChannelIndex =
      noise.GetChannelIndex(Channel::ConstructChannelIdentifier("Depolarizing(X:1|Y:1|Z:1)"));
  const uint8_t idleChannelIndex =
      noise.GetChannelIndex(Channel::ConstructChannelIdentifier("Depolarizing(X:1|Y:0|Z:0)"));
  (void)(hadamardChannelIndex);
  (void)(idleChannelIndex);

  const CircuitLayout layout = {{{"H", {{0}}}, {"I", {{1}}}}};
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"EventProbabilityCircuit", layout}};
  CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}}, "EventProbabilityCircuit"}}}};
  Encoding encoding("None");
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(1e-3, 2);
  noise.localization().ConstructNoiseMap(encoding, noise);

  const auto& labelIndexMap = GetSerializedFaultOperationLabelIndexMap();
  const auto& encodedLocalizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
  SampledFaultConfiguration faultConfiguration;
  TestNoiseAppendSampledFault(faultConfiguration, 0, labelIndexMap.at("X"), encodedLocalizedSchedule);
  TestNoiseAppendSampledFault(faultConfiguration, 1, labelIndexMap.at("X"), encodedLocalizedSchedule);

  TrialData trialData;
  trialData.SetFaultConfiguration(faultConfiguration);

  const double noiseParameter = 1e-3;
  const auto AbsoluteProbability = [&](uint8_t channelIndex) {
    const auto& distribution = noise.GetChannel(channelIndex)().GetSamplingDistribution(noiseParameter, 1);
    return distribution.at("X");
  };

  const double expectedProbability = AbsoluteProbability(hadamardChannelIndex) * AbsoluteProbability(idleChannelIndex);
  const double allIdentityLogProbability = noise.localization().GetAllIdentityLogProbability(noise, noiseParameter);
  EXPECT_NEAR(
      std::exp(noise.localization().GetEventLogProbability(noise, noiseParameter, trialData)),
      expectedProbability,
      NOISE_TEST_EXACT_TOLERANCE);
  EXPECT_NEAR(
      std::exp(
          noise.localization().GetEventLogProbability(noise, noiseParameter, trialData, allIdentityLogProbability)),
      expectedProbability,
      NOISE_TEST_EXACT_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Fixed-k trials include identity factors on unsampled schedule sites.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, EventProbabilityIncludesUnsampledIdentitySites) {
  const std::string noiseFile = CreateNoiseFile(
      "test_noise_heterogeneous_event_probability.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 1.0 },
    { "gateType": "I", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 1.0 }
  ]
})json");

  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Noise noise(noiseFile, noiseRange);

  CircuitLayout layout(1);
  layout.back()["H"].push_back(QubitCoordinates{{0}});
  layout.back()["I"].push_back(QubitCoordinates{{1}});
  layout.back()["I"].push_back(QubitCoordinates{{2}});
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"ThreeSiteCircuit", layout}};
  CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}, {{2}, 'Z'}}}, "ThreeSiteCircuit"}}}};
  Encoding encoding("None");
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(1e-3, 2);
  noise.localization().ConstructNoiseMap(encoding, noise);

  const auto& labelIndexMap = GetSerializedFaultOperationLabelIndexMap();
  const auto& encodedLocalizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
  ASSERT_EQ(encodedLocalizedSchedule.size(), 3u);

  SampledFaultConfiguration faultConfiguration;
  TestNoiseAppendSampledFault(faultConfiguration, 0, labelIndexMap.at("X"), encodedLocalizedSchedule);
  TestNoiseAppendSampledFault(faultConfiguration, 1, labelIndexMap.at("X"), encodedLocalizedSchedule);

  TrialData trialData;
  trialData.SetFaultConfiguration(faultConfiguration);

  const double noiseParameter = 1e-3;
  const uint8_t channelIndex = noise.GetChannelIndex(Channel::ConstructChannelIdentifier("Depolarizing(X:1|Y:0|Z:0)"));
  const auto AbsoluteX = [&](double configuredPhysicalMetricValue) {
    const double effectivePhysicalMetricValue = configuredPhysicalMetricValue * noiseParameter;
    const auto& distribution =
        noise.GetChannel(channelIndex)().GetSamplingDistribution(effectivePhysicalMetricValue, 1);
    return distribution.at("X");
  };
  const auto IdentityFactor = [&](double configuredPhysicalMetricValue) {
    const double effectivePhysicalMetricValue = configuredPhysicalMetricValue * noiseParameter;
    const auto& distribution =
        noise.GetChannel(channelIndex)().GetSamplingDistribution(effectivePhysicalMetricValue, 1);
    return distribution.at("I");
  };

  const auto& weights = noise.localization().GetEncodedLocalizedMultipliers();
  const double expectedProbability = AbsoluteX(weights[0]) * AbsoluteX(weights[1]) * IdentityFactor(weights[2]);
  const double allIdentityLogProbability = noise.localization().GetAllIdentityLogProbability(noise, noiseParameter);

  EXPECT_NEAR(
      std::exp(noise.localization().GetEventLogProbability(noise, noiseParameter, trialData)),
      expectedProbability,
      NOISE_TEST_EXACT_TOLERANCE);
  EXPECT_NEAR(
      std::exp(
          noise.localization().GetEventLogProbability(noise, noiseParameter, trialData, allIdentityLogProbability)),
      expectedProbability,
      NOISE_TEST_EXACT_TOLERANCE);

  const double secondNoiseParameter = 2e-3;
  const auto AbsoluteXAtSecondParameter = [&](double configuredPhysicalMetricValue) {
    const auto& distribution = noise.GetChannel(channelIndex)().GetSamplingDistribution(
        configuredPhysicalMetricValue * secondNoiseParameter, 1);
    return distribution.at("X");
  };
  const auto IdentityAtSecondParameter = [&](double configuredPhysicalMetricValue) {
    const auto& distribution = noise.GetChannel(channelIndex)().GetSamplingDistribution(
        configuredPhysicalMetricValue * secondNoiseParameter, 1);
    return distribution.at("I");
  };
  const double expectedSecondProbability = AbsoluteXAtSecondParameter(weights[0]) *
      AbsoluteXAtSecondParameter(weights[1]) * IdentityAtSecondParameter(weights[2]);
  EXPECT_NEAR(
      std::exp(noise.localization().GetEventLogProbability(noise, secondNoiseParameter, trialData)),
      expectedSecondProbability,
      NOISE_TEST_EXACT_TOLERANCE);
  EXPECT_NEAR(
      std::exp(noise.localization().GetEventLogProbability(noise, noiseParameter, trialData)),
      expectedProbability,
      NOISE_TEST_EXACT_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Zero-identity locations contribute through recorded fault types.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, EventProbabilityHandlesZeroIdentityFaultLocations) {
  const std::string noiseFile = CreateNoiseFile(
      "test_noise_zero_identity_event_probability.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing(X:1|Y:1|Z:0)", "channelInfidelity": 1.0 },
    { "gateType": "I", "channel": "Depolarizing(X:1|Y:1|Z:0)", "channelInfidelity": 1.0 }
  ]
})json");

  const std::tuple<double, double, std::size_t> noiseRange = {1.0, 1.0, 1};
  Noise noise(noiseFile, noiseRange);

  const CircuitLayout layout = {{{"H", {{0}}}, {"I", {{1}}}}};
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"ZeroIdentityCircuit", layout}};
  CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}}, "ZeroIdentityCircuit"}}}};
  Encoding encoding("None");
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(1.0, 2);
  noise.localization().ConstructNoiseMap(encoding, noise);

  const auto& labelIndexMap = GetSerializedFaultOperationLabelIndexMap();
  const auto& encodedLocalizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
  ASSERT_EQ(encodedLocalizedSchedule.size(), 2u);

  SampledFaultConfiguration faultConfiguration;
  TestNoiseAppendSampledFault(faultConfiguration, 0, labelIndexMap.at("X"), encodedLocalizedSchedule);
  TestNoiseAppendSampledFault(faultConfiguration, 1, labelIndexMap.at("X"), encodedLocalizedSchedule);

  TrialData trialData;
  trialData.SetFaultConfiguration(faultConfiguration);

  const double noiseParameter = 1.0;
  const uint8_t channelIndex = noise.GetChannelIndex(Channel::ConstructChannelIdentifier("Depolarizing(X:1|Y:1|Z:0)"));
  const auto& distribution = noise.GetChannel(channelIndex)().GetSamplingDistribution(noiseParameter, 1);
  ASSERT_NEAR(distribution.at("I"), 0.0, NOISE_TEST_EXACT_TOLERANCE);

  const double expectedProbability = distribution.at("X") * distribution.at("X");
  const double allIdentityLogProbability = noise.localization().GetAllIdentityLogProbability(noise, noiseParameter);
  EXPECT_EQ(allIdentityLogProbability, -std::numeric_limits<double>::infinity());

  EXPECT_NEAR(
      std::exp(noise.localization().GetEventLogProbability(noise, noiseParameter, trialData)),
      expectedProbability,
      NOISE_TEST_EXACT_TOLERANCE);
  EXPECT_NEAR(
      std::exp(
          noise.localization().GetEventLogProbability(noise, noiseParameter, trialData, allIdentityLogProbability)),
      expectedProbability,
      NOISE_TEST_EXACT_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Log event probabilities remain representable below the ordinary double range.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, EventLogProbabilityRemainsFiniteBelowOrdinaryDoubleRange) {
  const std::string noiseFile = CreateNoiseFile(
      "test_noise_event_log_underflow.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 1.0 }
  ]
})json");

  constexpr std::size_t scheduleSize = 10000;
  const std::tuple<double, double, std::size_t> noiseRange = {0.1, 0.1, 1};
  Noise noise(noiseFile, noiseRange);

  CircuitLayout layout(scheduleSize);
  for (InstructionCycle& cycle : layout) {
    cycle["H"].push_back(QubitCoordinates{{0}});
  }
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"UnderflowCircuit", layout}};
  CircuitConfigurationMap initObs = {{PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "UnderflowCircuit"}}}};
  Encoding encoding("None");
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(0.1, 1);
  noise.localization().ConstructNoiseMap(encoding, noise);

  const auto& encodedLocalizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
  ASSERT_EQ(encodedLocalizedSchedule.size(), scheduleSize);

  SampledFaultConfiguration faultConfiguration;
  TestNoiseAppendSampledFault(
      faultConfiguration, 0, GetSerializedFaultOperationLabelIndexMap().at("X"), encodedLocalizedSchedule);
  TrialData trialData;
  trialData.SetFaultConfiguration(faultConfiguration);

  const double allIdentityLogProbability = noise.localization().GetAllIdentityLogProbability(noise, 0.1);
  const double eventLogProbability =
      noise.localization().GetEventLogProbability(noise, 0.1, trialData, allIdentityLogProbability);

  EXPECT_TRUE(std::isfinite(allIdentityLogProbability));
  EXPECT_TRUE(std::isfinite(eventLogProbability));
  EXPECT_LT(allIdentityLogProbability, std::log(std::numeric_limits<double>::denorm_min()));
  EXPECT_DOUBLE_EQ(noise.localization().GetEventLogProbability(noise, 0.1, trialData), eventLogProbability);
}

////////////////////////////////////////////////////////////
/// @brief A relative noise file scales the swept infidelity by the configured weight and an absolute file uses the
/// weight itself, and the two write their fault distributions to separate cache folders.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, FaultDistributionHonorsConfiguredInfidelityModeAndSeparatesCaches) {
  const std::string relativeNoiseFile = CreateNoiseFile(
      "test_noise_relative.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 0.5 }
  ]
})json");
  const std::string absoluteNoiseFile = CreateNoiseFile(
      "test_noise_absolute.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": false,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 0.5 }
  ]
})json");

  const CircuitLayout layout = TestNoiseBuildSingleOperationLayout("H", {{0}});
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"SingleGate", layout}};
  CircuitConfigurationMap initObs = {{PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "SingleGate"}}}};
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  const double sampledNoiseParameter = 1e-3;

  Noise relativeNoise(relativeNoiseFile, noiseRange);
  Encoding relativeEncoding("None");
  relativeEncoding().Initialize(circuitLayouts, initObs, relativeNoise, false, false);
  relativeNoise.localization().Initialize(relativeEncoding, relativeNoise);
  const auto relativeDistribution = relativeNoise.localization().GetFaultDistribution(
      "SingleGate", relativeNoise, relativeEncoding, sampledNoiseParameter);

  Noise absoluteNoise(absoluteNoiseFile, noiseRange);
  Encoding absoluteEncoding("None");
  absoluteEncoding().Initialize(circuitLayouts, initObs, absoluteNoise, false, false);
  absoluteNoise.localization().Initialize(absoluteEncoding, absoluteNoise);
  const auto absoluteDistribution = absoluteNoise.localization().GetFaultDistribution(
      "SingleGate", absoluteNoise, absoluteEncoding, sampledNoiseParameter);

  const auto& relativeSamplingDistribution =
      relativeNoise.GetChannel(0)().GetSamplingDistribution(0.5 * sampledNoiseParameter, 1);
  const auto& absoluteSamplingDistribution = absoluteNoise.GetChannel(0)().GetSamplingDistribution(0.5, 1);
  const double expectedRelativeFaultProbability = 1.0 - relativeSamplingDistribution.at("I");
  const double expectedAbsoluteFaultProbability = 1.0 - absoluteSamplingDistribution.at("I");

  ASSERT_EQ(relativeDistribution.size(), 2u);
  ASSERT_EQ(absoluteDistribution.size(), 2u);
  EXPECT_NEAR(relativeDistribution[1].second, expectedRelativeFaultProbability, NOISE_TEST_FAULT_PROBABILITY_TOLERANCE);
  EXPECT_NEAR(absoluteDistribution[1].second, expectedAbsoluteFaultProbability, NOISE_TEST_FAULT_PROBABILITY_TOLERANCE);

  const auto relativeCacheDir = GetLocalizationDir() / relativeNoise.localization().GetLocalizationIdentifier(true) /
      relativeNoise.GetNoiseCacheIdentifier(true) / relativeNoise.GetPhysicalMetric(true) /
      relativeEncoding().GetEncodingIdentifier(true) / SanitizeFilenameToken("SingleGate");
  const auto absoluteCacheDir = GetLocalizationDir() / absoluteNoise.localization().GetLocalizationIdentifier(true) /
      absoluteNoise.GetNoiseCacheIdentifier(true) / absoluteNoise.GetPhysicalMetric(true) /
      absoluteEncoding().GetEncodingIdentifier(true) / SanitizeFilenameToken("SingleGate");
  const auto HasFaultDistributionCache = [&](const std::filesystem::path& dir) {
    if (!std::filesystem::is_directory(dir)) {
      return false;
    }
    const std::string suffix = "_" + ToScientificString(sampledNoiseParameter) + ".bin";
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
      const std::string name = entry.path().filename().string();
      if (name.starts_with("FaultDistribution_") && name.ends_with(suffix)) {
        return true;
      }
    }
    return false;
  };
  EXPECT_NE(relativeCacheDir, absoluteCacheDir);
  EXPECT_NE(relativeNoise.GetNoiseIdentifier(), absoluteNoise.GetNoiseIdentifier());
  EXPECT_TRUE(HasFaultDistributionCache(relativeCacheDir));
  EXPECT_TRUE(HasFaultDistributionCache(absoluteCacheDir));
}

////////////////////////////////////////////////////////////
/// @brief After noise-parameter updates, one-fault sampling picks each of two locations with frequency matching its
/// normalized odds p / (1 - p).
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, LocalizationSamplingMatchesConditionalOddsAfterUpdates) {
  const std::string noiseFile = CreateNoiseFile(
      "test_noise_localization_sampling_refresh.json",
      R"json({
  "useTwoQubitChannels": true,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 1.0 },
    { "gateType": "I", "channel": "AmplitudeDamping", "channelInfidelity": 1.0 }
  ]
})json");

  const CircuitLayout layout = {{{"H", {{0}}}, {"I", {{1}}}}};
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"TwoLocationCircuit", layout}};
  CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}}, "TwoLocationCircuit"}}}};
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};

  Noise noise(noiseFile, noiseRange);
  Encoding encoding("None");
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);

  auto EstimateHSelectionRate = [&](double noiseParameter) -> double {
    noise.localization().UpdateNoiseParameter(noiseParameter, 1);
    noise.localization().ConstructNoiseMap(encoding, noise);

    const std::size_t numTrials = 8000;
    int hSelections = 0;
    for (std::size_t trial = 0; trial < numTrials; ++trial) {
      const auto& [faultConfiguration, trialWeight] = noise.localization().SampleCircuit();
      (void)(trialWeight);
      if (faultConfiguration.empty()) {
        return 0.0;
      }
      const auto& encodedLocalizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
      const auto& sampledLocation =
          encodedLocalizedSchedule.at(TestNoiseFirstSampledScheduleIndex(faultConfiguration)).first;
      if (sampledLocation.operationType == "H") {
        ++hSelections;
      }
    }
    return static_cast<double>(hSelections) / numTrials;
  };

  auto ExpectedHSelectionRate = [&](double noiseParameter) {
    const auto& depolarizingChannel =
        noise.GetChannel(noise.GetChannelIndex(Channel::ConstructChannelIdentifier("Depolarizing(X:1|Y:0|Z:0)")));
    const auto& amplitudeChannel =
        noise.GetChannel(noise.GetChannelIndex(Channel::ConstructChannelIdentifier("AmplitudeDamping")));
    const double pH = 1.0 - depolarizingChannel().GetSamplingDistribution(noiseParameter, 1).at("I");
    const double pI = 1.0 - amplitudeChannel().GetSamplingDistribution(noiseParameter, 1).at("I");
    const double hOdds = pH / (1.0 - pH);
    const double iOdds = pI / (1.0 - pI);
    return hOdds / (hOdds + iOdds);
  };

  const double lowNoise = 1e-3;
  const double highNoise = 1e-2;

  const double empiricalLow = EstimateHSelectionRate(lowNoise);
  const double empiricalHigh = EstimateHSelectionRate(highNoise);
  const double expectedLow = ExpectedHSelectionRate(lowNoise);
  const double expectedHigh = ExpectedHSelectionRate(highNoise);

  EXPECT_NEAR(empiricalLow, expectedLow, NOISE_TEST_SAMPLED_RATE_TOLERANCE);
  EXPECT_NEAR(empiricalHigh, expectedHigh, NOISE_TEST_SAMPLED_RATE_TOLERANCE);
  EXPECT_GT(std::abs(expectedHigh - expectedLow), NOISE_TEST_DISTINCT_RATE_THRESHOLD);
}

////////////////////////////////////////////////////////////
/// @brief Localization fault-distribution cache invalidates on reset flag.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, LocalizationFaultDistributionCacheInvalidatesOnResetFlag) {
  const std::string noiseFile = CreateNoiseFile(
      "test_noise_localization_fingerprint_fault_distribution.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 0.5 }
  ]
})json");
  const CircuitLayout layout = TestNoiseBuildSingleOperationLayout("H", {{0}});
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"SingleGate", layout}};
  CircuitConfigurationMap initObs = {{PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "SingleGate"}}}};
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  const double sampledNoiseParameter = 1e-3;

  Noise noise(noiseFile, noiseRange);
  Encoding encoding("None");
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);

  (void)noise.localization().GetFaultDistribution("SingleGate", noise, encoding, sampledNoiseParameter);

  const auto cacheDir = GetLocalizationDir() / noise.localization().GetLocalizationIdentifier(true) /
      noise.GetNoiseCacheIdentifier(true) / noise.GetPhysicalMetric(true) / encoding().GetEncodingIdentifier(true) /
      SanitizeFilenameToken("SingleGate");
  const auto staleFile = cacheDir / "stale_fault_distribution.bin";
  {
    std::ofstream f(staleFile, std::ios::binary);
    f << "stale";
  }
  ASSERT_TRUE(std::filesystem::exists(staleFile));

  const bool priorResetCache = RESET_CACHE;
  RESET_CACHE = true;
  const auto distribution =
      noise.localization().GetFaultDistribution("SingleGate", noise, encoding, sampledNoiseParameter);
  RESET_CACHE = priorResetCache;
  ASSERT_FALSE(distribution.empty());
  EXPECT_FALSE(std::filesystem::exists(staleFile));
}

////////////////////////////////////////////////////////////
/// @brief Localization noise-parameter cache invalidates on reset flag.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, LocalizationNoiseParametersCacheInvalidatesOnResetFlag) {
  const std::string noiseFile = CreateNoiseFile(
      "test_noise_localization_fingerprint_noise_parameters.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 0.5 }
  ]
})json");
  const CircuitLayout layout = TestNoiseBuildSingleOperationLayout("H", {{0}});
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"SingleGate", layout}};
  CircuitConfigurationMap initObs = {{PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "SingleGate"}}}};
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};

  Noise noise(noiseFile, noiseRange);
  Encoding encoding("None");
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);

  (void)noise.localization().GetNoiseParameters("SingleGate", noise, encoding, 0.85);

  const auto cacheDir = GetLocalizationDir() / noise.localization().GetLocalizationIdentifier(true) /
      noise.GetNoiseCacheIdentifier(true) / noise.GetPhysicalMetric(true) / encoding().GetEncodingIdentifier(true) /
      "SingleGate" / ("Acceptance_" + std::to_string(QuantizeDouble(0.85)));
  const auto staleFile = cacheDir / "stale_noise_parameters.bin";
  {
    std::ofstream f(staleFile, std::ios::binary);
    f << "stale";
  }
  ASSERT_TRUE(std::filesystem::exists(staleFile));

  const bool priorResetCache = RESET_CACHE;
  RESET_CACHE = true;
  const auto parameters = noise.localization().GetNoiseParameters("SingleGate", noise, encoding, 0.85);
  RESET_CACHE = priorResetCache;
  ASSERT_FALSE(parameters.empty());
  EXPECT_FALSE(std::filesystem::exists(staleFile));
}

////////////////////////////////////////////////////////////
/// @brief With ClearData naming a generated channel, a second Noise built from the same model in the same process
/// keeps the ChannelDependencies.json, a cache file added to the noise-model folder and the channel's Kraus file that
/// were written after the first Noise cleared the channel's data.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, ClearDataClearsChannelFamilyOncePerProcess) {
  TestNoiseScopedResourcesPath scopedResources(GetTestScratchPath() / "NoiseClearDataOncePerProcess");
  const std::string channelScheme = "StochasticStabilizer(2|96101)";
  const TestNoiseScopedClearDataTargets scopedTargets({channelScheme});
  const std::tuple<double, double, std::size_t> noiseRange = {0.01, 0.1, 2};
  constexpr double krausInfidelity = 0.01;
  const std::string noiseScheme = channelScheme + "[CodeCapacity]";

  Noise first(noiseScheme, noiseRange);
  const std::filesystem::path noiseDirectory =
      GetLocalizationDir() / first.localization().GetLocalizationIdentifier(true) / first.GetNoiseCacheIdentifier(true);
  const std::filesystem::path dependencyPath = noiseDirectory / "ChannelDependencies.json";
  const std::filesystem::path laterCachePath = noiseDirectory / "LaterCache.bin";
  const std::filesystem::path krausPath = TestNoiseGetKrausCachePath(channelScheme, krausInfidelity, 1);
  ASSERT_TRUE(std::filesystem::exists(dependencyPath));
  std::ofstream(laterCachePath) << "written after the first clear";
  (void)first.GetChannel(0)().GetKrausOperators(krausInfidelity, 1);
  ASSERT_TRUE(std::filesystem::exists(laterCachePath));
  ASSERT_TRUE(std::filesystem::exists(krausPath));

  Noise second(noiseScheme, noiseRange);
  EXPECT_EQ(second.GetNoiseCacheIdentifier(true), first.GetNoiseCacheIdentifier(true));
  EXPECT_TRUE(std::filesystem::exists(dependencyPath));
  EXPECT_TRUE(std::filesystem::exists(laterCachePath));
  EXPECT_TRUE(std::filesystem::exists(krausPath));
}

////////////////////////////////////////////////////////////
/// @brief Noise files with malformed JSON (JavaScript Object Notation), no physical rules, a rule without a channel,
/// a negative infidelity, an unknown channel or an unknown gate are each rejected.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, FileConfiguredNoiseRejectsMalformedInputs) {
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};

  const std::string malformedJsonFile = CreateNoiseFile(
      "test_noise_malformed_json.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing", "channelInfidelity": 0.5 }
  ]
)json");
  const std::string emptyPhysicalNoiseFile = CreateNoiseFile(
      "test_noise_empty_physical.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": []
})json");
  const std::string missingPhysicalFieldFile = CreateNoiseFile(
      "test_noise_missing_physical_field.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channelInfidelity": 0.5 }
  ]
})json");
  const std::string invalidInfidelityFile = CreateNoiseFile(
      "test_noise_invalid_infidelity.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing", "channelInfidelity": -0.5 }
  ]
})json");
  const std::string unknownChannelFile = CreateNoiseFile(
      "test_noise_unknown_channel.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "NotAChannel", "channelInfidelity": 0.5 }
  ]
})json");
  const std::string invalidPhysicalGateFile = CreateNoiseFile(
      "test_noise_invalid_gate.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "NOT_A_GATE", "channel": "Depolarizing", "channelInfidelity": 0.5 }
  ]
})json");

  EXPECT_THROW(
      {
        Noise noise(malformedJsonFile, noiseRange);
        (void)(noise);
      },
      std::invalid_argument);
  EXPECT_THROW(
      {
        Noise noise(emptyPhysicalNoiseFile, noiseRange);
        (void)(noise);
      },
      std::invalid_argument);
  EXPECT_THROW(
      {
        Noise noise(missingPhysicalFieldFile, noiseRange);
        (void)(noise);
      },
      std::invalid_argument);
  EXPECT_THROW(
      {
        Noise noise(invalidInfidelityFile, noiseRange);
        (void)(noise);
      },
      std::invalid_argument);
  EXPECT_THROW(
      {
        Noise noise(unknownChannelFile, noiseRange);
        (void)(noise);
      },
      std::invalid_argument);
  EXPECT_THROW(
      {
        Noise noise(invalidPhysicalGateFile, noiseRange);
        (void)(noise);
      },
      std::invalid_argument);
}
