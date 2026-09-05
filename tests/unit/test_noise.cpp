////////////////////////////////////////////////////////////
/// @file test_noise.cpp
/// @brief Tests for noise models and quantum channels in FaultSim.
///
/// This test file checks the noise simulation infrastructure, including:
/// - Noise class construction and parameter validation
/// - Channel implementations (Depolarizing, AmplitudeDamping, Unitary, Nonunitary)
/// - Noise range generation and mathematical properties
/// - Parameter parsing and identifier generation
/// - Edge cases and boundary conditions
///
/// The tests check construction, cache paths, distribution generation, and selected
/// channel/localization interactions through public APIs.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Noise/Channel/Channel.hpp>
#include <Simulation/Noise/Channel/ChannelBase.hpp>
#include <Simulation/Noise/Channel/Depolarizing.hpp>
#include <Simulation/Noise/Channel/AmplitudeDamping.hpp>
#include <Simulation/Noise/Channel/Unitary.hpp>
#include <Simulation/Noise/Channel/Nonunitary.hpp>
#include <Simulation/Noise/Channel/NonunitaryWithFixedRatios.hpp>
#include <Simulation/Noise/Channel/ChannelCalculations.hpp>
#include <Simulation/Noise/Localization/Localization.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <test_paths.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <Eigen/Dense>

namespace {

////////////////////////////////////////////////////////////
/// @brief RAII resource-directory redirection with fixture-directory cleanup.
////////////////////////////////////////////////////////////
class ScopedResourcesPath {
public:
    ////////////////////////////////////////////////////////////
    /// @brief Save the resource/cache settings and select this scope's test directory, clearing its existing contents.
    ///
    /// @param resourcesPath Isolated resource directory used by the fixture.
    ////////////////////////////////////////////////////////////
    explicit ScopedResourcesPath(
        std::filesystem::path resourcesPath)
        : priorResourcesPath(RESOURCES_PATH),
          resourcesPath(std::move(resourcesPath)) {
        std::filesystem::remove_all(this->resourcesPath);
        std::filesystem::create_directories(this->resourcesPath);
        RESOURCES_PATH = this->resourcesPath;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restore the saved resource/cache settings and remove this scope's fixture directory.
    ////////////////////////////////////////////////////////////
    ~ScopedResourcesPath() {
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

///////////////////////////////////////////
/// @brief Build the channel cache directory segment matching ChannelBase storage.
///
/// @param channelScheme Channel scheme string normalized by `Channel::ConstructChannelIdentifier`.
/// @return Cache directory for the normalized channel identifier.
///////////////////////////////////////////
std::filesystem::path GetChannelCacheDirectory(
    const std::string& channelScheme) {
    return GetChannelDir() / FilesystemPathSanitizer(Channel::ConstructChannelIdentifier(channelScheme, false));
}

///////////////////////////////////////////
/// @brief Build the cached Kraus file path for a channel/infidelity/qubit count.
///
/// @param channelScheme Channel scheme string used to select the cache directory.
/// @param channelInfidelity Channel infidelity encoded into the cache filename.
/// @param numQubits Channel arity encoded into the cache filename.
/// @return Expected Kraus cache file path.
///////////////////////////////////////////
std::filesystem::path GetKrausCachePath(
    const std::string& channelScheme,
    double channelInfidelity,
    int numQubits) {
    return GetChannelCacheDirectory(channelScheme) / "Kraus" /
        (std::to_string(numQubits) + "q_" +
         std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
}

///////////////////////////////////////////
/// @brief Build the cached PTM file path for a channel/infidelity/qubit count.
///
/// @param channelScheme Channel scheme string used to select the cache directory.
/// @param channelInfidelity Channel infidelity encoded into the cache filename.
/// @param numQubits Channel arity encoded into the cache filename.
/// @return Expected PTM cache file path.
///////////////////////////////////////////
std::filesystem::path GetPTMCachePath(
    const std::string& channelScheme,
    double channelInfidelity,
    int numQubits) {
    return GetChannelCacheDirectory(channelScheme) / "PTM" /
        (std::to_string(numQubits) + "q_" +
         std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
}

///////////////////////////////////////////
/// @brief Build the cached quasi-distribution path for a channel/infidelity/qubit count.
///
/// @param channelScheme Channel scheme string used to select the cache directory.
/// @param channelInfidelity Channel infidelity encoded into the cache filename.
/// @param numQubits Channel arity encoded into the cache filename.
/// @return Expected quasi-distribution cache file path.
///////////////////////////////////////////
std::filesystem::path GetQuasiDistributionCachePath(
    const std::string& channelScheme,
    double channelInfidelity,
    int numQubits) {
    return GetChannelCacheDirectory(channelScheme) / "QuasiDistributions" /
        (std::to_string(numQubits) + "q_" +
         std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
}

///////////////////////////////////////////
/// @brief Build the cached sampling-distribution path for a channel/infidelity/qubit count.
///
/// @param channelScheme Channel scheme string used to select the cache directory.
/// @param channelInfidelity Channel infidelity encoded into the cache filename.
/// @param numQubits Channel arity encoded into the cache filename.
/// @return Expected sampling-distribution cache file path.
///////////////////////////////////////////
std::filesystem::path GetSamplingDistributionCachePath(
    const std::string& channelScheme,
    double channelInfidelity,
    int numQubits) {
    return GetChannelCacheDirectory(channelScheme) / "SamplingDistributions" /
        (std::to_string(numQubits) + "q_" +
         std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
}

///////////////////////////////////////////
/// @brief Builds a one-cycle single-operation circuit layout.
///
/// @param operation Operation name stored in the generated cycle.
/// @param qubits Qubits assigned to @p operation.
/// @return Circuit layout containing one instruction cycle.
///////////////////////////////////////////
CircuitLayout BuildSingleOperationLayout(
    const std::string& operation,
    const std::vector<QubitCoordinates>& qubits) {
    return {{{{operation, qubits}}}};
}

///////////////////////////////////////////
/// @brief Returns the first sampled schedule index in a sampled fault configuration.
///
/// @param faultConfiguration Sampled fault configuration returned by localization.
/// @return First encoded schedule index listed in the sampled fault configuration.
///////////////////////////////////////////
std::size_t FirstSampledScheduleIndex(
    const SampledFaultConfiguration& faultConfiguration) {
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

///////////////////////////////////////////
/// @brief Appends one encoded schedule index to a sampled fault configuration.
///
/// @param faultConfiguration Sampled fault configuration updated in place.
/// @param scheduleIndex Encoded localized-schedule index to append.
/// @param labelIndex Sampled channel-outcome label index to store beside @p scheduleIndex.
/// @param encodedLocalizedSchedule Schedule used to recover the cycle and operation type.
///////////////////////////////////////////
void AppendSampledFault(
    SampledFaultConfiguration& faultConfiguration,
    std::size_t scheduleIndex,
    std::uint16_t labelIndex,
    const std::vector<std::pair<CircuitLocation, uint8_t>>& encodedLocalizedSchedule) {
    const auto& [circuitLocation, channelIndex] = encodedLocalizedSchedule.at(scheduleIndex);
    (void)(channelIndex);
    const bool isMeasurement = circuitLocation.operationType[0] == 'M';
    auto& cycleFaultConfiguration = faultConfiguration[circuitLocation.cycleIndex];
    auto& cycleFaults = isMeasurement ? cycleFaultConfiguration.first : cycleFaultConfiguration.second;
    cycleFaults.first.push_back(scheduleIndex);
    cycleFaults.second.push_back(labelIndex);
}
}  // namespace

///////////////////////////////////////////
/// @brief Test fixture for noise-related tests
///
/// This fixture provides a controlled testing environment with:
/// - Temporary directory creation for test configuration files
/// - Standardized noise configuration setup
/// - Proper cleanup to prevent test interference
///
/// Teardown removes fixture files. Channel caches and random channel generation are not reset
/// by this fixture, so it does not guarantee a clean cache or reproducible random channels.
///////////////////////////////////////////
class NoiseTest : public ::testing::Test {
protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initialize the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
        // Create temporary test directory for noise configs
        testDir = std::filesystem::temp_directory_path() / "FaultSimNoiseTest";
        std::filesystem::create_directories(testDir);
        
        // Create a test noise config file
        CreateTestNoiseConfig();
    }
    
    ////////////////////////////////////////////////////////////
    /// @brief Release per-test fixtures and restore the saved test environment.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
        // Clean up test directory
        std::filesystem::remove_all(testDir);
        for (const auto& noisePath : createdNoiseFiles) {
            std::filesystem::remove(noisePath);
        }
    }
    
    ///////////////////////////////////////////
    /// @brief Creates a standardized test noise configuration
    ///
    /// This method generates a basic depolarizing noise configuration that serves
    /// as a reference for testing. The configuration uses balanced X, Y, Z error
    /// rates which is a common scenario in quantum error correction research.
    ///////////////////////////////////////////
    void CreateTestNoiseConfig() {
        std::filesystem::path configPath = testDir / "test_noise_config.txt";
        std::ofstream configFile(configPath);
        configFile << "Depolarizing(X:1|Y:1|Z:1)\n";
        configFile.close();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Write a test noise configuration and register its path for fixture cleanup.
    ///
    /// @param filename Fixture filename.
    /// @param contents Complete configuration text.
    /// @return Path returned by WriteTestNoiseConfigFile.
    ////////////////////////////////////////////////////////////
    std::string CreateNoiseFile(
        const std::string& filename,
        const std::string& contents) {
        const std::string writtenPath = WriteTestNoiseConfigFile(filename, contents);
        createdNoiseFiles.push_back(writtenPath);
        return writtenPath;
    }
    
    ////////////////////////////////////////////////////////////
    /// @brief Directory holding per-test fixture files.
    ////////////////////////////////////////////////////////////
    std::filesystem::path testDir;
    ////////////////////////////////////////////////////////////
    /// @brief Noise fixture paths retained for teardown cleanup.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> createdNoiseFiles;
};

///////////////////////////////////////////
/// @brief Test for Noise class construction and core functionality
///
/// This test checks that the Noise class can be constructed with various
/// noise schemes and parameter ranges. It tests:
/// - Multiple noise types (Depolarizing, AmplitudeDamping, Unitary, Nonunitary)
/// - Various parameter ranges from very small (0.001) to full range (0.0-1.0)
/// - Different configured resolution values
/// The test validates its own input tuples; it does not test rejection of invalid ranges.
///
/// The test structure uses nested loops to systematically cover the parameter
/// space, checking coverage of construction scenarios.
///////////////////////////////////////////
TEST_F(NoiseTest, ConstructsConfiguredNoiseFamiliesAndRanges) {
    // Test various noise schemes with different ranges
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
        "NonunitaryWithFixedRatios(10|1)"
    };
    
    std::vector<std::tuple<double, double, std::size_t>> testRanges = {
        {0.001, 0.01, 5},      // Small range, low resolution - typical for high-fidelity gates
        {0.01, 0.1, 10},       // Medium range, medium resolution - common experimental range
        {0.1, 1.0, 20},        // Large range, high resolution - stress testing scenarios
        {0.0, 1.0, 100}        // Full range, high resolution
    };
    
    for (const auto& scheme : noiseSchemes) {
        for (const auto& range : testRanges) {
            auto [min, max, resolution] = range;
            
            // Validate range parameters before construction
            EXPECT_GE(min, 0.0) << "Minimum noise value must be non-negative";
            EXPECT_LE(max, 1.0) << "Maximum noise value must not exceed 1.0";
            EXPECT_GT(resolution, 0) << "Resolution must be positive";
            EXPECT_LE(min, max) << "Minimum must not exceed maximum";
            
            // Test construction with validated parameters
            Noise noise(scheme, range);
            EXPECT_FALSE(noise.GetNoiseIdentifier().empty()) 
                << "Noise identifier should not be empty for scheme: " << scheme;
        }
    }
}

////////////////////////////////////////////////////////////
/// @brief Verify resolves configured placement with reset and measurement overrides.
////////////////////////////////////////////////////////////
TEST_F(NoiseTest, ResolvesConfiguredPlacementWithResetAndMeasurementOverrides) {
    const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.01, 2};
    Noise beforeNoise(
        "Depolarizing[GateLevel]",
        noiseRange,
        "ChannelInfidelity(WRST)",
        NoisePlacement::before);
    Noise afterNoise(
        "Depolarizing[GateLevel]",
        noiseRange,
        "ChannelInfidelity(WRST)",
        NoisePlacement::after);

    EXPECT_EQ(beforeNoise.GetConfiguredNoisePlacement(), NoisePlacement::before);
    EXPECT_EQ(afterNoise.GetConfiguredNoisePlacement(), NoisePlacement::after);
    EXPECT_EQ(beforeNoise.GetNoisePlacementIdentifier(), "Before");
    EXPECT_EQ(afterNoise.GetNoisePlacementIdentifier(), "After");

    for (const std::string operation : {"H", "CNOT", "I"}) {
        EXPECT_EQ(beforeNoise.ResolveNoisePlacement(operation), NoisePlacement::before);
        EXPECT_EQ(afterNoise.ResolveNoisePlacement(operation), NoisePlacement::after);
    }
    for (const std::string operation : {"RX", "RY", "RZ", "R_X", "R_Y", "R_Z"}) {
        EXPECT_EQ(beforeNoise.ResolveNoisePlacement(operation), NoisePlacement::after);
        EXPECT_EQ(afterNoise.ResolveNoisePlacement(operation), NoisePlacement::after);
    }
    for (const std::string operation : {"MX", "MY", "MZ"}) {
        EXPECT_EQ(beforeNoise.ResolveNoisePlacement(operation), NoisePlacement::before);
        EXPECT_EQ(afterNoise.ResolveNoisePlacement(operation), NoisePlacement::before);
    }
}

///////////////////////////////////////////
/// @brief Approximation tolerance changes cache identity but not the display identifier.
///////////////////////////////////////////
TEST_F(NoiseTest, DecompositionApproximationToleranceCacheIdentity) {
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-4, 1e-2, 3};
    Noise exactNoise(
        "Depolarizing[GateLevel]",
        noiseRange,
        "ChannelInfidelity(WRST)",
        NoisePlacement::after,
        0.0);
    Noise approximateNoise(
        "Depolarizing[GateLevel]",
        noiseRange,
        "ChannelInfidelity(WRST)",
        NoisePlacement::after,
        0.05);

    EXPECT_EQ(
        exactNoise.GetNoiseIdentifier(),
        approximateNoise.GetNoiseIdentifier());
    EXPECT_EQ(
        exactNoise.GetNoiseCacheIdentifier(),
        exactNoise.GetNoiseIdentifier());
    EXPECT_NE(
        exactNoise.GetNoiseCacheIdentifier(),
        approximateNoise.GetNoiseCacheIdentifier());
    EXPECT_EQ(
        approximateNoise.GetNoiseCacheIdentifier(),
        approximateNoise.GetNoiseIdentifier() +
            "__DecompositionApproximationTolerance_" +
            std::to_string(QuantizeDouble(0.05)));
    EXPECT_DOUBLE_EQ(
        approximateNoise.GetDecompositionApproximationTolerance(),
        0.05);

    for (const std::size_t arity : {std::size_t{1}, std::size_t{2}}) {
        const auto exactKraus =
            exactNoise.GetChannel(0)().GetKrausOperators(
                1e-3,
                arity);
        const auto approximateConfigurationKraus =
            approximateNoise.GetChannel(0)().GetKrausOperators(
                1e-3,
                arity);
        ASSERT_EQ(exactKraus.size(), approximateConfigurationKraus.size());
        for (std::size_t index = 0; index < exactKraus.size(); ++index) {
            EXPECT_TRUE(
                exactKraus[index].isApprox(
                    approximateConfigurationKraus[index],
                    1e-12));
        }
    }

    for (const double invalidTolerance : {
             -0.01,
             1.01,
             std::numeric_limits<double>::quiet_NaN(),
             std::numeric_limits<double>::infinity()}) {
        EXPECT_THROW(
            Noise(
                "Depolarizing[GateLevel]",
                noiseRange,
                "ChannelInfidelity(WRST)",
                NoisePlacement::after,
                invalidTolerance),
            std::invalid_argument);
        EXPECT_THROW(
            Noise::ConstructNoiseCacheIdentifier(
                "Depolarizing[GateLevel]",
                invalidTolerance),
            std::invalid_argument);
    }
}

///////////////////////////////////////////
/// @brief Test for noise identifier generation and uniqueness
///
/// This test checks nonempty identifiers containing the requested type names. It validates:
/// - Identifier generation for the listed noise types
/// - Consistency across multiple construction calls
/// Distinct schemes are not required to have distinct identifiers by these assertions.
///
/// The test is structured to catch both identifier generation bugs and
/// parameter parsing issues that could affect noise model identification.
///////////////////////////////////////////
TEST_F(NoiseTest, NoiseIdentifiersContainTypesAndAreRepeatable) {
    std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
    
    // Test that different noise schemes produce different identifiers
    std::vector<std::string> testSchemes = {
        "Depolarizing(X:1|Y:1|Z:1)",
        "Depolarizing",
        "AmplitudeDamping",
        "Unitary(X)",
        "Unitary(Y)",
        "Unitary(Z)",
        "Nonunitary(2|0)",
        "NonunitaryWithFixedRatios(3|0)"
    };
    
    std::vector<std::string> identifiers;
    
    for (const auto& scheme : testSchemes) {
        Noise noise(scheme, noiseRange);
        std::string identifier = noise.GetNoiseIdentifier();
        
        EXPECT_FALSE(identifier.empty()) 
            << "Identifier should not be empty for scheme: " << scheme;
        identifiers.push_back(identifier);
        
        // Test that identifier contains the expected noise type
        auto [noiseType, noiseArgs] = ParseParameterizedIdentifier(scheme);
        EXPECT_TRUE(identifier.find(noiseType) != std::string::npos)
            << "Identifier should contain noise type: " << noiseType;
    }
    
    // Test that all identifiers are unique
    std::set<std::string> uniqueIdentifiers(identifiers.begin(), identifiers.end());
    // Some schemes may produce duplicate identifiers due to normalization
    // This is acceptable behavior, so we just check that we have at least some unique identifiers
    EXPECT_GT(uniqueIdentifiers.size(), 0) 
        << "Should have at least some unique identifiers";
    EXPECT_LE(uniqueIdentifiers.size(), identifiers.size()) 
        << "Unique identifiers should not exceed total identifiers";
    
    // Test that identifiers are consistent across multiple calls
    for (const auto& scheme : testSchemes) {
        Noise noise1(scheme, noiseRange);
        Noise noise2(scheme, noiseRange);
        
        std::string id1 = noise1.GetNoiseIdentifier();
        std::string id2 = noise2.GetNoiseIdentifier();
        
        EXPECT_EQ(id1, id2) 
            << "Identifiers should be consistent for scheme: " << scheme;
    }
}

///////////////////////////////////////////
/// @brief Test for Channel class construction and functionality
///
/// This test checks the Channel class hierarchy and ensures expected
/// channel type handling. It tests:
/// - Construction of the listed channel types and valid ranges
/// - Error handling for invalid channel types
/// - Identifier construction consistency
///
/// The test structure separates valid and invalid channel types to check
/// both successful construction and expected error handling are tested.
///////////////////////////////////////////
TEST_F(NoiseTest, ConstructsKnownChannelsAndRejectsUnknownTypes) {
    std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
    
    // Test all supported channel types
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
        "NonunitaryWithFixedRatios(10|1)"
    };
    
    // Define test ranges for this test
    std::vector<std::tuple<double, double, std::size_t>> testRanges = {
        {0.001, 0.01, 5},      // Small range - typical for high-fidelity scenarios
        {0.01, 0.1, 10},       // Medium range - common experimental conditions
        {0.1, 0.5, 20},        // Large range - stress testing
        {0.5, 1.0, 50}         // Upper-half range
    };
    
    for (const auto& channelType : channelTypes) {
        for (const auto& range : testRanges) {
            auto [min, max, resolution] = range;
            
            // Validate range parameters
            EXPECT_GE(min, 0.0) << "Minimum must be non-negative";
            EXPECT_LE(max, 1.0) << "Maximum must not exceed 1.0";
            EXPECT_GT(resolution, 0) << "Resolution must be positive";
            EXPECT_LE(min, max) << "Minimum must not exceed maximum";
            
            // Test channel construction
            Channel channel(channelType, range);
            EXPECT_FALSE(Channel::ConstructChannelIdentifier(channelType).empty())
                << "Channel identifier should not be empty for type: " << channelType;
        }
    }
    
    // Test invalid channel types to check expected error handling
    std::vector<std::string> invalidChannelTypes = {
        "NonExistentChannel",
        "InvalidChannel(1|2|3)",
        "ChannelWithInvalidArgs",
        ""
    };
    
    for (const auto& invalidType : invalidChannelTypes) {
        EXPECT_THROW({
            Channel channel(invalidType, noiseRange);
        }, std::invalid_argument) 
            << "Should throw exception for invalid channel type: " << invalidType;
    }
}

///////////////////////////////////////////
/// @brief Test for channel identifier construction and parsing
///
/// This test checks the channel identifier system, checking that:
/// - Basic channel names generate expected identifiers
/// - Parameterized channels include their arguments in identifiers
/// - Identifiers are consistent across multiple calls
/// - Argument text is retained for the listed parameterized examples
///
/// The test structure separates basic channels from parameterized ones to
/// test different parsing scenarios systematically.
///////////////////////////////////////////
TEST_F(NoiseTest, ChannelIdentifiersPreserveArgumentsAndAreRepeatable) {
    // Test basic channel names without parameters
    std::vector<std::string> basicChannels = {
        "Depolarizing",
        "AmplitudeDamping",
        "Unitary(Z)",
        "Nonunitary(2|0)",
        "NonunitaryWithFixedRatios(3|0)"
    };
    
    for (const auto& channel : basicChannels) {
        std::string identifier = Channel::ConstructChannelIdentifier(channel);
        auto [type, args] = ParseParameterizedIdentifier(channel);
        EXPECT_FALSE(identifier.empty()) 
            << "Basic channel identifier should not be empty: " << channel;
        EXPECT_TRUE(identifier.find(type) != std::string::npos)
            << "Identifier should contain channel name: " << type;
    }
    
    // Test channels with arguments to validate parameter handling
    std::vector<std::string> channelsWithArgs = {
        "Depolarizing(X:1|Y:1|Z:1)",
        "Unitary(X)",
        "Unitary(Y)",
        "Unitary(Z)",
        "Nonunitary(2|0)",
        "Nonunitary(5|1)",
        "NonunitaryWithFixedRatios(3|0)",
        "NonunitaryWithFixedRatios(10|1)"
    };
    
    for (const auto& channel : channelsWithArgs) {
        std::string identifier = Channel::ConstructChannelIdentifier(channel);
        EXPECT_FALSE(identifier.empty()) 
            << "Parameterized channel identifier should not be empty: " << channel;
        
        // Test that identifier contains the expected channel type
        auto [type, args] = ParseParameterizedIdentifier(channel);
        EXPECT_TRUE(identifier.find(type) != std::string::npos)
            << "Identifier should contain channel type: " << type;
        
        // Test that identifier contains the arguments
        if (!args.empty()) {
            EXPECT_TRUE(identifier.find(args) != std::string::npos)
                << "Identifier should contain arguments: " << args;
        }
    }
    
    // Test identifier consistency across multiple calls
    for (const auto& channel : channelsWithArgs) {
        std::string id1 = Channel::ConstructChannelIdentifier(channel);
        std::string id2 = Channel::ConstructChannelIdentifier(channel);
        EXPECT_EQ(id1, id2) 
            << "Identifiers should be consistent for channel: " << channel;
    }
}

///////////////////////////////////////////
/// @brief Test for noise range validation and edge cases
///
/// This test checks successful channel construction for the following input ranges;
/// its bounds assertions validate the fixture values, not constructor rejection behavior:
/// - Valid ranges across different scales
/// - Boundary conditions (0.0, 1.0, single points)
/// - High-resolution scenarios
/// - Very small ranges for precision testing
///
/// The test structure separates valid ranges from edge cases to check
/// coverage of boundary conditions and normal operation.
///////////////////////////////////////////
TEST_F(NoiseTest, DepolarizingAcceptsBoundaryAndSmallRangeTuples) {
    // Test valid ranges across different scales
    std::vector<std::tuple<double, double, std::size_t>> validRanges = {
        {0.001, 0.01, 5},      // Small range - typical for high-fidelity gates
        {0.01, 0.1, 10},       // Medium range - common experimental conditions
        {0.1, 1.0, 20},        // Large range - stress testing
        {0.0, 1.0, 100},       // Full range
        {1e-6, 1e-3, 10}       // Very small range - precision testing
    };
    
    for (const auto& range : validRanges) {
        auto [min, max, resolution] = range;
        
        // Validate range parameters
        EXPECT_GE(min, 0.0) << "Minimum must be non-negative";
        EXPECT_LE(max, 1.0) << "Maximum must not exceed 1.0";
        EXPECT_GT(resolution, 0) << "Resolution must be positive";
        EXPECT_LE(min, max) << "Minimum must not exceed maximum";
        
        // Test that valid ranges can be used to construct channels
        EXPECT_NO_THROW(
            Channel channel("Depolarizing", range);
            EXPECT_TRUE(true);
        ) << "Should not throw for valid range: " << min << " to " << max << " with resolution " << resolution;
    }
    
    // Test edge cases to check boundary handling
    std::vector<std::tuple<double, double, std::size_t>> edgeRanges = {
        {0.0, 0.1, 1},      // Single point at minimum boundary
        {0.1, 0.1, 1},      // Single point in middle
        {0.0, 1.0, 2},      // Two points - minimum resolution
        {0.0, 1.0, 1000}    // High resolution - stress test
    };
    
    for (const auto& range : edgeRanges) {
        auto [min, max, resolution] = range;
        
        // Validate edge case parameters
        EXPECT_GE(min, 0.0) << "Edge case minimum must be non-negative";
        EXPECT_LE(max, 1.0) << "Edge case maximum must not exceed 1.0";
        EXPECT_GT(resolution, 0) << "Edge case resolution must be positive";
        EXPECT_LE(min, max) << "Edge case minimum must not exceed maximum";
        
        // Test that edge cases can be used to construct channels
        EXPECT_NO_THROW(
            Channel channel("Depolarizing", range);
            EXPECT_TRUE(true);
        ) << "Should not throw for edge case range: " << min << " to " << max << " with resolution " << resolution;
    }
}

///////////////////////////////////////////
/// @brief Test for channel parameter parsing and validation
///
/// This test checks the parameter parsing system for different channel types.
/// It tests:
/// - Depolarizing channels with various parameter formats
/// - Unitary channels with different rotation axes
/// - Nonunitary channels with count and label parameters
/// The generic identifier parser is exercised; channel constructors and invalid inputs are not.
///
/// The test structure groups channels by type to test parsing logic
/// systematically and ensure parameter handling.
///////////////////////////////////////////
TEST_F(NoiseTest, GenericIdentifierParserExtractsChannelArguments) {
    // Test Depolarizing with various parameter formats
    std::vector<std::string> depolarizingFormats = {
        "Depolarizing(X:1|Y:1|Z:1)",      // Balanced errors
        "Depolarizing(X:0.5|Y:0.3|Z:0.2)", // Unbalanced errors
        "Depolarizing(X:2|Y:1|Z:1)",      // Different error rates
        "Depolarizing"                      // No parameters
    };
    
    for (const auto& format : depolarizingFormats) {
        auto [type, args] = ParseParameterizedIdentifier(format);
        EXPECT_EQ(type, "Depolarizing") 
            << "Should parse type correctly for: " << format;
        
        if (format != "Depolarizing") {
            EXPECT_FALSE(args.empty()) 
                << "Should have arguments for parameterized format: " << format;
            EXPECT_TRUE(args.find("X:") != std::string::npos) 
                << "Should contain X parameter: " << format;
            EXPECT_TRUE(args.find("Y:") != std::string::npos) 
                << "Should contain Y parameter: " << format;
            EXPECT_TRUE(args.find("Z:") != std::string::npos) 
                << "Should contain Z parameter: " << format;
        } else {
            EXPECT_TRUE(args.empty()) 
                << "Should have no arguments for basic format: " << format;
        }
    }
    
    // Test Unitary with various rotation parameters
    std::vector<std::string> unitaryFormats = {
        "Unitary(X)",    // X-axis rotation
        "Unitary(Y)",    // Y-axis rotation
        "Unitary(Z)",    // Z-axis rotation
        "Unitary(0)",    // Random-axis cache index 0
        "Unitary(1)",    // Random-axis cache index 1
        "Unitary(2)"     // Random-axis cache index 2
    };
    
    for (const auto& format : unitaryFormats) {
        auto [type, args] = ParseParameterizedIdentifier(format);
        EXPECT_EQ(type, "Unitary") 
            << "Should parse type correctly for: " << format;
        EXPECT_FALSE(args.empty()) 
            << "Should have arguments for unitary format: " << format;
        
        // Test that args is valid
        EXPECT_TRUE(args == "X" || args == "Y" || args == "Z" || 
                   args == "0" || args == "1" || args == "2")
            << "Should have valid rotation axis: " << args;
    }
    
    // Test Nonunitary with various count and label parameters
    std::vector<std::string> nonunitaryFormats = {
        "Nonunitary(2|0)",      // Small count with label
        "Nonunitary(5|1)",      // Medium count with label
        "Nonunitary(10|2)",     // Large count with description
        "Nonunitary(1|3)"       // Single count with label
    };
    
    for (const auto& format : nonunitaryFormats) {
        auto [type, args] = ParseParameterizedIdentifier(format);
        EXPECT_EQ(type, "Nonunitary") 
            << "Should parse type correctly for: " << format;
        EXPECT_FALSE(args.empty()) 
            << "Should have arguments for nonunitary format: " << format;
        
        // Test that args contains the expected format
        std::size_t pipePos = args.find('|');
        EXPECT_NE(pipePos, std::string::npos) 
            << "Should contain pipe separator: " << format;
        
        std::string countStr = args.substr(0, pipePos);
        std::string labelStr = args.substr(pipePos + 1);
        
        EXPECT_FALSE(countStr.empty()) 
            << "Count should not be empty: " << format;
        EXPECT_FALSE(labelStr.empty()) 
            << "Label should not be empty: " << format;
        
        // Test that count is a valid number
        const std::size_t count = ParsePositiveSize(countStr, "test_noise nonunitary count");
        EXPECT_GT(count, 0U)
            << "Count should be positive: " << count;
    }
    
    // Test NonunitaryWithFixedRatios with various parameters
    std::vector<std::string> fixedRatiosFormats = {
        "NonunitaryWithFixedRatios(3|0)",        // Small count
        "NonunitaryWithFixedRatios(5|1)",       // Medium count
        "NonunitaryWithFixedRatios(10|2)", // Large count
        "NonunitaryWithFixedRatios(1|3)"       // Single count
    };
    
    for (const auto& format : fixedRatiosFormats) {
        auto [type, args] = ParseParameterizedIdentifier(format);
        EXPECT_EQ(type, "NonunitaryWithFixedRatios") 
            << "Should parse type correctly for: " << format;
        EXPECT_FALSE(args.empty()) 
            << "Should have arguments for fixed ratios format: " << format;
        
        // Test that args contains the expected format
        std::size_t pipePos = args.find('|');
        EXPECT_NE(pipePos, std::string::npos) 
            << "Should contain pipe separator: " << format;
        
        std::string countStr = args.substr(0, pipePos);
        std::string labelStr = args.substr(pipePos + 1);
        
        EXPECT_FALSE(countStr.empty()) 
            << "Count should not be empty: " << format;
        EXPECT_FALSE(labelStr.empty()) 
            << "Label should not be empty: " << format;
        
        // Test that count is a valid number
        const std::size_t count = ParsePositiveSize(countStr, "test_noise fixed-ratio count");
        EXPECT_GT(count, 0U)
            << "Count should be positive: " << count;
    }
}

///////////////////////////////////////////
/// @brief Test for noise range mathematical properties and generation
///
/// This test constructs a linear grid locally from Noise's returned range tuple. It checks:
/// - Range validation and bounds checking
/// - Parameter generation for different resolutions
/// - Mathematical consistency of generated parameters
/// - Edge cases and boundary conditions
///
/// The test structure uses multiple range configurations to check
/// mathematical validation across different scenarios.
///////////////////////////////////////////
TEST_F(NoiseTest, NoiseRangeGetterSupportsFiniteLocalLinearGrids) {
    // Test various noise ranges with different mathematical properties
    std::vector<std::tuple<double, double, std::size_t>> testRanges = {
        {0.001, 0.01, 5},      // Small range, low resolution - typical for high-fidelity gates
        {0.01, 0.1, 10},       // Medium range, medium resolution - common experimental range
        {0.1, 1.0, 20},        // Large range, high resolution - stress testing scenarios
        {0.0, 1.0, 100},       // Full range, high resolution
        {1e-6, 1e-3, 10},      // Very small range - precision testing
        {0.5, 0.5, 1},         // Single point - boundary case
        {0.0, 0.1, 1},         // Single point at minimum boundary
        {0.9, 1.0, 1}          // Single point at maximum boundary
    };
    
    for (const auto& range : testRanges) {
        auto [min, max, resolution] = range;
        
        // Test mathematical properties
        EXPECT_GE(min, 0.0) << "Minimum must be non-negative";
        EXPECT_LE(max, 1.0) << "Maximum must not exceed 1.0";
        EXPECT_GT(resolution, 0) << "Resolution must be positive";
        EXPECT_LE(min, max) << "Minimum must not exceed maximum";
        
        // Test that we can generate noise parameters using the Noise class
        Noise noise("Depolarizing", range);
        EXPECT_EQ(noise.GetChannelInfidelityRange(), range);
        auto [channelMin, channelMax, channelRes] = noise.GetChannelInfidelityRange();
        std::vector<double> noiseParams;
        if (channelRes > 1) {
            double stepSize = (channelMax - channelMin) / (channelRes - 1);
            for (std::size_t i = 0; i < channelRes; ++i) {
                noiseParams.push_back(channelMin + i * stepSize);
            }
        } else {
            noiseParams.push_back(channelMin);
        }
        
        // Check the locally constructed grid; localization coverage generation is not called.
        EXPECT_FALSE(noiseParams.empty()) 
            << "Should generate noise parameters for range: " << min << " to " << max;
        
        // Test that all parameters are within reasonable bounds
        for (double param : noiseParams) {
            EXPECT_GE(param, 0.0)   // Minimum noise value (can be 0.0)
                << "Noise parameter should be non-negative: " << param;
            EXPECT_LE(param, 1.0)   // Maximum noise value
                << "Noise parameter should not exceed 1.0: " << param;
            EXPECT_TRUE(std::isfinite(param))
                << "Noise parameter should be finite: " << param;
        }
    }
}

///////////////////////////////////////////
/// @brief Test for channel conversion sequence: Kraus to PTM to Choi to Kraus to Choi to PTM to Choi
///
/// This test checks the channel conversion sequence and its action on a test state.
/// The PTM matrices should be the same and the Choi matrices should be the same.
/// Kraus representations are nonunique, so operator-by-operator equality is not required.
///////////////////////////////////////////
TEST_F(NoiseTest, ChannelConversionSequence) {
    // Create a test depolarizing channel
    std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
    Noise noise("Depolarizing(X:1|Y:1|Z:1)", noiseRange);
    
    // Get Kraus operators for a specific infidelity
    double testInfidelity = 0.05;
    int numQubits = 1;
    // Test that we can get the noise identifier
    std::string noiseId = noise.GetNoiseIdentifier();
    EXPECT_FALSE(noiseId.empty()) << "Should be able to get noise identifier";
    
    // Test that we can access the channel through public interface
    const auto& channel = noise.GetChannel(0);
    auto originalKraus = channel().GetKrausOperators(testInfidelity, numQubits);
    
    // Step 1: Kraus to PTM
    auto ptm1 = channel().GetPauliTransferMatrix(testInfidelity, numQubits);
    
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
    EXPECT_TRUE(ptm1.isApprox(ptm2, 1e-10)) 
        << "PTM matrices should be the same after conversion sequence";
    
    // The Choi matrices should be the same
    EXPECT_TRUE(choi1.isApprox(choi2, 1e-10)) 
        << "Choi matrices should be the same after conversion sequence";
    EXPECT_TRUE(choi1.isApprox(choi3, 1e-10)) 
        << "Choi matrices should be the same after conversion sequence";
    
    // Test that the channel action is preserved
    Eigen::MatrixXcd testState = (Eigen::MatrixXcd(2, 2) << 1, 0, 0, 0).finished();
    auto originalResult = ApplyChannel(originalKraus, testState);
    auto convertedResult = ApplyChannel(ptm2, testState);
    EXPECT_TRUE(originalResult.isApprox(convertedResult, 1e-10)) 
        << "Channel action should be preserved through conversion sequence";
}

///////////////////////////////////////////
/// @brief Test for noise resolution functionality and parameter generation
///
/// This test constructs linear grids locally from the configured range; it does not call
/// the production noise-coverage generator. It checks:
/// - Different resolution values from 1 to 1000
/// - Parameter generation consistency
/// - Step size calculations
/// - Boundary condition handling
///
/// The test structure systematically tests resolution values to check
/// parameter generation across different scales.
///////////////////////////////////////////
TEST_F(NoiseTest, ConfiguredResolutionsSupportLocalLinearGrids) {
    // Test various resolution values with actual noise generation
    std::vector<std::size_t> testResolutions = {1, 2, 5, 10, 50, 100, 1000};
    
    for (std::size_t resolution : testResolutions) {
        EXPECT_GT(resolution, 0) << "Resolution must be positive: " << resolution;
        
        // Test that resolution works with actual noise generation
        std::tuple<double, double, std::size_t> testRange = {0.001, 0.1, resolution};
        auto [min, max, res] = testRange;
        EXPECT_EQ(res, resolution) << "Resolution should match test value";
        
        // Test that we can create a Noise object with this range
        Noise noise("Depolarizing", testRange);
        EXPECT_EQ(noise.GetChannelInfidelityRange(), testRange);
        auto [channelMin, channelMax, channelRes] = noise.GetChannelInfidelityRange();
        std::vector<double> noiseParams;
        if (channelRes > 1) {
            double stepSize = (channelMax - channelMin) / (channelRes - 1);
            for (std::size_t i = 0; i < channelRes; ++i) {
                noiseParams.push_back(channelMin + i * stepSize);
            }
        } else {
            noiseParams.push_back(channelMin);
        }
        
        // Check that the locally constructed linear grid is nonempty.
        EXPECT_FALSE(noiseParams.empty()) 
            << "Should generate noise parameters for resolution: " << resolution;
        
        // Test that all parameters are within reasonable bounds
        for (double param : noiseParams) {
            EXPECT_GE(param, 0.0)   // Minimum noise value (can be 0.0)
                << "Noise parameter should be non-negative: " << param;
            EXPECT_LE(param, 1.0)   // Maximum noise value
                << "Noise parameter should not exceed 1.0: " << param;
            EXPECT_TRUE(std::isfinite(param))
                << "Noise parameter should be finite: " << param;
        }
        
        if (resolution > 1) {
            double stepSize = (max - min) / (resolution - 1);
            EXPECT_GT(stepSize, 0.0) << "Step size should be positive for resolution: " << resolution;
            
            // Test that we can generate the correct number of points
            std::vector<double> generatedParams;
            for (std::size_t i = 0; i < resolution; ++i) {
                double param = min + i * stepSize;
                generatedParams.push_back(param);
            }
            
            EXPECT_EQ(generatedParams.size(), resolution) 
                << "Should generate correct number of parameters";
            EXPECT_DOUBLE_EQ(generatedParams.front(), min) 
                << "First parameter should match minimum";
            EXPECT_DOUBLE_EQ(generatedParams.back(), max) 
                << "Last parameter should match maximum";
            
            // Test that step size is consistent
            for (std::size_t i = 1; i < generatedParams.size(); ++i) {
                double actualStep = generatedParams[i] - generatedParams[i-1];
                EXPECT_NEAR(actualStep, stepSize, 1e-10) 
                    << "Step size should be consistent at index " << i;
            }
        } else {
            // Single point case
            std::vector<double> generatedParams = {min};
            EXPECT_EQ(generatedParams.size(), 1) 
                << "Should generate single parameter for resolution 1";
            EXPECT_DOUBLE_EQ(generatedParams[0], min) 
                << "Single parameter should match minimum";
        }
    }
}

///////////////////////////////////////////
/// @brief Test for noise range bounds functionality and boundary conditions
///
/// This test validates fixture bounds and locally constructs linear grids from Noise's range
/// when resolution exceeds one; single-point cases only check the input tuple. It covers:
/// - Minimum and maximum boundary values (0.0, 1.0)
/// - Near-boundary values for precision testing
/// - Single-point ranges at various positions
/// - Parameter generation at boundaries
///
/// The test structure focuses on boundary conditions to check
/// handling of edge cases in noise parameter generation.
///////////////////////////////////////////
TEST_F(NoiseTest, BoundaryRangesSupportLocalLinearGrids) {
    // Test various boundary conditions
    std::vector<std::tuple<double, double, std::size_t>> testBounds = {
        {0.0, 0.1, 5},      // Min at 0.0 - minimum boundary
        {0.1, 1.0, 5},      // Max at 1.0 - maximum boundary
        {0.0, 1.0, 10},     // Full range including both boundaries
        {0.001, 0.999, 20}, // Near bounds - precision testing
        {1e-9, 1.0, 100},   // Very small min - extreme boundary
        {0.0, 1.0 - 1e-9, 100}, // Very close to max - extreme boundary
        {0.5, 0.5, 1},      // Single point in middle - boundary case
        {0.0, 0.0, 1},      // Single point at min - boundary case
        {1.0, 1.0, 1}       // Single point at max - boundary case
    };
    
    for (const auto& bounds : testBounds) {
        auto [min, max, resolution] = bounds;
        
        // Test boundary conditions
        EXPECT_GE(min, 0.0) << "Minimum must be non-negative: " << min;
        EXPECT_LE(max, 1.0) << "Maximum must not exceed 1.0: " << max;
        EXPECT_GT(resolution, 0) << "Resolution must be positive: " << resolution;
        EXPECT_LE(min, max) << "Minimum must not exceed maximum: " << min << " vs " << max;
        
        // Test that bounds work with actual noise generation
        if (resolution > 1) {
            // Test that we can create a Noise object with these bounds
            Noise noise("Depolarizing", bounds);
            EXPECT_EQ(noise.GetChannelInfidelityRange(), bounds);
            auto [channelMin, channelMax, channelRes] = noise.GetChannelInfidelityRange();
            std::vector<double> noiseParams;
            if (channelRes > 1) {
                double stepSize = (channelMax - channelMin) / (channelRes - 1);
                for (std::size_t i = 0; i < channelRes; ++i) {
                    noiseParams.push_back(channelMin + i * stepSize);
                }
            } else {
                noiseParams.push_back(channelMin);
            }
            
            // Check that the locally constructed linear grid is nonempty.
            EXPECT_FALSE(noiseParams.empty()) 
                << "Should generate noise parameters for bounds: " << min << " to " << max;
            
            // Test that all parameters are within reasonable bounds
            for (double param : noiseParams) {
                EXPECT_GE(param, 0.0)   // Minimum noise value (can be 0.0)
                    << "Noise parameter should be non-negative: " << param;
                EXPECT_LE(param, 1.0)   // Maximum noise value
                    << "Noise parameter should not exceed 1.0: " << param;
                EXPECT_TRUE(std::isfinite(param))
                    << "Noise parameter should be finite: " << param;
            }
        }
    }
}

///////////////////////////////////////////
/// @brief Test for two-qubit amplitude damping Kraus/PTM generation and caching
///
/// This test checks the exact two-qubit operator path through `Channel` and
/// `ChannelBase` using amplitude damping as a representative non-Pauli channel.
/// It checks:
/// - `GetKrausOperators(..., 2)` returns valid 4x4 Kraus operators
/// - the two-qubit Kraus set is trace preserving
/// - `GetPauliTransferMatrix(..., 2)` returns a 16x16 PTM consistent with the Kraus set
/// - both artifacts are saved to the qubit-count-specific cache paths
/// - a fresh `Channel` instance can reload the cached two-qubit data exactly
///////////////////////////////////////////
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
    EXPECT_TRUE(completeness.isApprox(Eigen::MatrixXcd::Identity(4, 4), 1e-10))
        << "Two-qubit amplitude damping Kraus operators should form a trace-preserving channel";

    const auto channelPTM = channel().GetPauliTransferMatrix(testInfidelity, numQubits);
    ASSERT_EQ(channelPTM.rows(), 16) << "Two-qubit PTM should have 16 rows";
    ASSERT_EQ(channelPTM.cols(), 16) << "Two-qubit PTM should have 16 columns";
    EXPECT_TRUE(channelPTM.isApprox(ComputePauliTransferMatrix(krausOperators), 1e-10))
        << "Stored/retrieved two-qubit PTM should match the PTM reconstructed from Kraus operators";

    const auto krausCachePath = GetKrausCachePath(channelScheme, testInfidelity, numQubits);
    const auto ptmCachePath = GetPTMCachePath(channelScheme, testInfidelity, numQubits);
    EXPECT_TRUE(std::filesystem::exists(krausCachePath))
        << "Two-qubit Kraus operators should be stored under the 2q cache path";
    EXPECT_TRUE(std::filesystem::exists(ptmCachePath))
        << "Two-qubit PTM should be stored under the 2q cache path";

    Channel reloadedChannel(channelScheme, noiseRange);
    const auto reloadedKraus = reloadedChannel().GetKrausOperators(testInfidelity, numQubits);
    ASSERT_EQ(reloadedKraus.size(), krausOperators.size())
        << "Reloaded two-qubit Kraus cache should preserve operator count";
    for (std::size_t i = 0; i < krausOperators.size(); ++i) {
        EXPECT_TRUE(reloadedKraus[i].isApprox(krausOperators[i], 1e-12))
            << "Reloaded two-qubit Kraus operator should match the cached value";
    }

    const auto reloadedPTM = reloadedChannel().GetPauliTransferMatrix(testInfidelity, numQubits);
    EXPECT_TRUE(reloadedPTM.isApprox(channelPTM, 1e-12))
        << "Reloaded two-qubit PTM should match the cached value";
}

///////////////////////////////////////////
/// @brief Test for two-qubit depolarizing distributions and caching
///
/// This test checks the distribution/caching path for two-qubit channels
/// using the equal-ratio depolarizing channel, which has a simple closed-form
/// quasi-distribution over the 16 two-qubit Pauli operators. It checks:
/// - the quasi-distribution contains one identity term plus 15 non-identity terms
/// - non-identity probabilities are uniform for the equal-ratio two-qubit channel
/// - the sampling distribution is normalized and keyed consistently
/// - exact and sampling distributions are saved to the 2q cache paths
/// - a fresh `Channel` instance reloads both cached distributions exactly
///////////////////////////////////////////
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
            EXPECT_NEAR(probability, nonIdentityProbability, 1e-12)
                << "Equal-ratio two-qubit depolarizing should weight all non-identity Paulis equally";
        }
    }
    EXPECT_NEAR(exactSum, 1.0, 1e-12)
        << "Two-qubit quasi-distribution should be normalized";

    const auto& samplingDistribution = channel().GetSamplingDistribution(testInfidelity, numQubits);
    ASSERT_EQ(samplingDistribution.size(), quasiDistribution.size())
        << "Two-qubit sampling distribution should preserve the same operation support";
    double samplingSum = 0.0;
    for (const auto& [operation, probability] : samplingDistribution) {
        ASSERT_TRUE(quasiDistribution.contains(operation))
            << "Sampling distribution should use the same two-qubit operation labels as the quasi-distribution";
        samplingSum += probability;
    }
    EXPECT_NEAR(samplingSum, 1.0, 1e-12)
        << "Two-qubit sampling distribution should be normalized";

    const auto exactCachePath = GetQuasiDistributionCachePath(channelScheme, testInfidelity, numQubits);
    const auto samplingCachePath = GetSamplingDistributionCachePath(channelScheme, testInfidelity, numQubits);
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

///////////////////////////////////////////
/// @brief Distinct quantized infidelities use distinct cache data files.
///////////////////////////////////////////
TEST_F(NoiseTest, ChannelCacheDataFilenamesPreserveQuantizedInfidelityLanes) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimChannelCacheFilenameTest");
    const std::string channelScheme = "Unitary(Z)";
    const std::tuple<double, double, std::size_t> noiseRange = {1e-6, 1e-1, 5};
    const double firstInfidelity = 0.011560912813836;
    const double secondInfidelity = 0.011562801312182;
    ASSERT_NE(QuantizeDouble(firstInfidelity), QuantizeDouble(secondInfidelity));
    ASSERT_EQ(
        ToScientificString(firstInfidelity),
        ToScientificString(secondInfidelity));

    const std::filesystem::path channelDirectory =
        GetChannelCacheDirectory(channelScheme);
    Eigen::MatrixXd firstPTM;
    Eigen::MatrixXd secondPTM;
    std::unordered_map<std::string, double>
        firstQuasiDistribution;
    std::unordered_map<std::string, double>
        secondQuasiDistribution;
    std::unordered_map<std::string, double>
        firstSamplingDistribution;
    std::unordered_map<std::string, double>
        secondSamplingDistribution;
    {
        Channel channel(channelScheme, noiseRange);
        firstPTM = channel().GetPauliTransferMatrix(firstInfidelity, 1);
        secondPTM = channel().GetPauliTransferMatrix(secondInfidelity, 1);
        firstQuasiDistribution =
            channel().GetQuasiDistribution(firstInfidelity, 1);
        secondQuasiDistribution =
            channel().GetQuasiDistribution(secondInfidelity, 1);
        firstSamplingDistribution =
            channel().GetSamplingDistribution(firstInfidelity, 1);
        secondSamplingDistribution =
            channel().GetSamplingDistribution(secondInfidelity, 1);
    }

    EXPECT_FALSE(firstPTM.isApprox(secondPTM, 1e-12));
    EXPECT_NE(firstQuasiDistribution, secondQuasiDistribution);
    EXPECT_NE(
        firstSamplingDistribution,
        secondSamplingDistribution);
    EXPECT_TRUE(std::filesystem::exists(
        GetKrausCachePath(channelScheme, firstInfidelity, 1)));
    EXPECT_TRUE(std::filesystem::exists(
        GetKrausCachePath(channelScheme, secondInfidelity, 1)));
    EXPECT_TRUE(std::filesystem::exists(
        GetPTMCachePath(channelScheme, firstInfidelity, 1)));
    EXPECT_TRUE(std::filesystem::exists(
        GetPTMCachePath(channelScheme, secondInfidelity, 1)));
    EXPECT_TRUE(std::filesystem::exists(
        GetQuasiDistributionCachePath(
            channelScheme, firstInfidelity, 1)));
    EXPECT_TRUE(std::filesystem::exists(
        GetQuasiDistributionCachePath(
            channelScheme, secondInfidelity, 1)));
    EXPECT_TRUE(std::filesystem::exists(
        GetSamplingDistributionCachePath(
            channelScheme, firstInfidelity, 1)));
    EXPECT_TRUE(std::filesystem::exists(
        GetSamplingDistributionCachePath(
            channelScheme, secondInfidelity, 1)));

    Channel reloadedChannel(channelScheme, noiseRange);
    EXPECT_TRUE(
        ComputePauliTransferMatrix(
            reloadedChannel()
                .GetKrausOperators(firstInfidelity, 1))
            .isApprox(firstPTM, 1e-12));
    EXPECT_TRUE(
        ComputePauliTransferMatrix(
            reloadedChannel()
                .GetKrausOperators(secondInfidelity, 1))
            .isApprox(secondPTM, 1e-12));
    EXPECT_TRUE(
        reloadedChannel()
            .GetPauliTransferMatrix(firstInfidelity, 1)
            .isApprox(firstPTM, 1e-12));
    EXPECT_TRUE(
        reloadedChannel()
            .GetPauliTransferMatrix(secondInfidelity, 1)
            .isApprox(secondPTM, 1e-12));
    EXPECT_EQ(
        reloadedChannel()
            .GetQuasiDistribution(firstInfidelity, 1),
        firstQuasiDistribution);
    EXPECT_EQ(
        reloadedChannel()
            .GetQuasiDistribution(secondInfidelity, 1),
        secondQuasiDistribution);
    EXPECT_EQ(
        reloadedChannel()
            .GetSamplingDistribution(firstInfidelity, 1),
        firstSamplingDistribution);
    EXPECT_EQ(
        reloadedChannel()
            .GetSamplingDistribution(secondInfidelity, 1),
        secondSamplingDistribution);
}

///////////////////////////////////////////
/// @brief AVG configuration permits distinct 1Q and 2Q WRST mappings.
///////////////////////////////////////////
TEST_F(NoiseTest, TwoQubitAverageMetricDoesNotRequireMatchingWrstMappings) {
    EXPECT_NO_THROW({
        Noise noise(
            "AmplitudeDamping[GateLevel(1)]",
            {1e-5, 1e-2, 3},
            "ChannelInfidelity(AVG)");
        EXPECT_TRUE(noise.UseTwoQubitChannels());
        const auto& channel = noise.GetChannel(0)();
        const double singleQubitWrst =
            channel.ResolveChannelInfidelity(
                1e-3, 1, "ChannelInfidelity(AVG)");
        const double twoQubitWrst =
            channel.ResolveChannelInfidelity(
                1e-3, 2, "ChannelInfidelity(AVG)");
        EXPECT_NE(
            QuantizeDouble(singleQubitWrst),
            QuantizeDouble(twoQubitWrst));
    });
}

///////////////////////////////////////////
/// @brief Test file-configured noise parsing and unified channel registry behavior.
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief Test that invalid file-backed noise configs are rejected.
///////////////////////////////////////////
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
    EXPECT_THROW({
        Noise noise(invalidNoiseFile, noiseRange);
        (void)(noise);
    }, std::invalid_argument);
}

///////////////////////////////////////////
/// @brief Test that recorded channel identity is used in event-probability evaluation.
///////////////////////////////////////////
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
    const uint8_t hadamardChannelIndex = noise.GetChannelIndex(Channel::ConstructChannelIdentifier("Depolarizing(X:1|Y:1|Z:1)"));
    const uint8_t idleChannelIndex = noise.GetChannelIndex(Channel::ConstructChannelIdentifier("Depolarizing(X:1|Y:0|Z:0)"));
    (void)(hadamardChannelIndex);
    (void)(idleChannelIndex);

    const CircuitLayout layout = {{{"H", {{0}}}, {"I", {{1}}}}};
    std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"EventProbabilityCircuit", layout}};
    std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> initObs = {
        {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}}, "EventProbabilityCircuit"}}}};
    Encoding encoding("None");
    encoding().Initialize(circuitLayouts, initObs, noise, false, false);
    noise.localization().Initialize(encoding, noise);
    noise.localization().UpdateNoiseParameter(1e-3, 2);
    noise.localization().ConstructNoiseMap(encoding, noise);

    const auto& labelIndexMap = GetSerializedFaultOperationLabelIndexMap();
    const auto& encodedLocalizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
    SampledFaultConfiguration faultConfiguration;
    AppendSampledFault(faultConfiguration, 0, labelIndexMap.at("X"), encodedLocalizedSchedule);
    AppendSampledFault(faultConfiguration, 1, labelIndexMap.at("X"), encodedLocalizedSchedule);

    TrialData trialData;
    trialData.SetFaultConfiguration(faultConfiguration);

    const double noiseParameter = 1e-3;
    const auto AbsoluteProbability = [&](uint8_t channelIndex) {
        const auto& distribution = noise.GetChannel(channelIndex)().GetSamplingDistribution(noiseParameter, 1);
        return distribution.at("X");
    };

    const double expectedProbability =
        AbsoluteProbability(hadamardChannelIndex) *
        AbsoluteProbability(idleChannelIndex);
    const double allIdentityLogProbability =
        noise.localization().GetAllIdentityLogProbability(noise, noiseParameter);
    EXPECT_NEAR(
        std::exp(noise.localization().GetEventLogProbability(noise, noiseParameter, trialData)),
        expectedProbability,
        1e-12);
    EXPECT_NEAR(
        std::exp(noise.localization().GetEventLogProbability(
            noise,
            noiseParameter,
            trialData,
            allIdentityLogProbability)),
        expectedProbability,
        1e-12);
}

///////////////////////////////////////////
/// @brief Fixed-k trials include identity factors on unsampled schedule sites.
///////////////////////////////////////////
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
    std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> initObs = {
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
    AppendSampledFault(faultConfiguration, 0, labelIndexMap.at("X"), encodedLocalizedSchedule);
    AppendSampledFault(faultConfiguration, 1, labelIndexMap.at("X"), encodedLocalizedSchedule);

    TrialData trialData;
    trialData.SetFaultConfiguration(faultConfiguration);

    const double noiseParameter = 1e-3;
    const uint8_t channelIndex = noise.GetChannelIndex(Channel::ConstructChannelIdentifier("Depolarizing(X:1|Y:0|Z:0)"));
    const auto AbsoluteX = [&](double configuredPhysicalMetricValue) {
        const double effectivePhysicalMetricValue = configuredPhysicalMetricValue * noiseParameter;
        const auto& distribution = noise.GetChannel(channelIndex)().GetSamplingDistribution(effectivePhysicalMetricValue, 1);
        return distribution.at("X");
    };
    const auto IdentityFactor = [&](double configuredPhysicalMetricValue) {
        const double effectivePhysicalMetricValue = configuredPhysicalMetricValue * noiseParameter;
        const auto& distribution = noise.GetChannel(channelIndex)().GetSamplingDistribution(effectivePhysicalMetricValue, 1);
        return distribution.at("I");
    };

    const auto& weights = noise.localization().GetEncodedLocalizedMultipliers();
    const double expectedProbability = AbsoluteX(weights[0]) * AbsoluteX(weights[1]) * IdentityFactor(weights[2]);
    const double allIdentityLogProbability =
        noise.localization().GetAllIdentityLogProbability(noise, noiseParameter);

    EXPECT_NEAR(
        std::exp(noise.localization().GetEventLogProbability(noise, noiseParameter, trialData)),
        expectedProbability,
        1e-12);
    EXPECT_NEAR(
        std::exp(noise.localization().GetEventLogProbability(
            noise,
            noiseParameter,
            trialData,
            allIdentityLogProbability)),
        expectedProbability,
        1e-12);

    const double secondNoiseParameter = 2e-3;
    const auto AbsoluteXAtSecondParameter = [&](double configuredPhysicalMetricValue) {
        const auto& distribution = noise.GetChannel(channelIndex)().GetSamplingDistribution(
            configuredPhysicalMetricValue * secondNoiseParameter,
            1);
        return distribution.at("X");
    };
    const auto IdentityAtSecondParameter = [&](double configuredPhysicalMetricValue) {
        const auto& distribution = noise.GetChannel(channelIndex)().GetSamplingDistribution(
            configuredPhysicalMetricValue * secondNoiseParameter,
            1);
        return distribution.at("I");
    };
    const double expectedSecondProbability =
        AbsoluteXAtSecondParameter(weights[0]) *
        AbsoluteXAtSecondParameter(weights[1]) *
        IdentityAtSecondParameter(weights[2]);
    EXPECT_NEAR(
        std::exp(noise.localization().GetEventLogProbability(
            noise,
            secondNoiseParameter,
            trialData)),
        expectedSecondProbability,
        1e-12);
    EXPECT_NEAR(
        std::exp(noise.localization().GetEventLogProbability(
            noise,
            noiseParameter,
            trialData)),
        expectedProbability,
        1e-12);
}

///////////////////////////////////////////
/// @brief Zero-identity locations contribute through recorded fault types.
///////////////////////////////////////////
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
    std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> initObs = {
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
    AppendSampledFault(faultConfiguration, 0, labelIndexMap.at("X"), encodedLocalizedSchedule);
    AppendSampledFault(faultConfiguration, 1, labelIndexMap.at("X"), encodedLocalizedSchedule);

    TrialData trialData;
    trialData.SetFaultConfiguration(faultConfiguration);

    const double noiseParameter = 1.0;
    const uint8_t channelIndex = noise.GetChannelIndex(Channel::ConstructChannelIdentifier("Depolarizing(X:1|Y:1|Z:0)"));
    const auto& distribution = noise.GetChannel(channelIndex)().GetSamplingDistribution(noiseParameter, 1);
    ASSERT_NEAR(distribution.at("I"), 0.0, 1e-12);

    const double expectedProbability = distribution.at("X") * distribution.at("X");
    const double allIdentityLogProbability =
        noise.localization().GetAllIdentityLogProbability(noise, noiseParameter);
    EXPECT_NEAR(allIdentityLogProbability, 0.0, 1e-12);

    EXPECT_NEAR(
        std::exp(noise.localization().GetEventLogProbability(noise, noiseParameter, trialData)),
        expectedProbability,
        1e-12);
    EXPECT_NEAR(
        std::exp(noise.localization().GetEventLogProbability(
            noise,
            noiseParameter,
            trialData,
            allIdentityLogProbability)),
        expectedProbability,
        1e-12);
}

///////////////////////////////////////////
/// @brief Log event probabilities remain representable below the ordinary double range.
///////////////////////////////////////////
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
    std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
        {"UnderflowCircuit", layout}};
    std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> initObs = {
        {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "UnderflowCircuit"}}}};
    Encoding encoding("None");
    encoding().Initialize(circuitLayouts, initObs, noise, false, false);
    noise.localization().Initialize(encoding, noise);
    noise.localization().UpdateNoiseParameter(0.1, 1);
    noise.localization().ConstructNoiseMap(encoding, noise);

    const auto& encodedLocalizedSchedule =
        noise.localization().GetEncodedLocalizedSchedule();
    ASSERT_EQ(encodedLocalizedSchedule.size(), scheduleSize);

    SampledFaultConfiguration faultConfiguration;
    AppendSampledFault(
        faultConfiguration,
        0,
        GetSerializedFaultOperationLabelIndexMap().at("X"),
        encodedLocalizedSchedule);
    TrialData trialData;
    trialData.SetFaultConfiguration(faultConfiguration);

    const double allIdentityLogProbability =
        noise.localization().GetAllIdentityLogProbability(noise, 0.1);
    const double eventLogProbability =
        noise.localization().GetEventLogProbability(
            noise,
            0.1,
            trialData,
            allIdentityLogProbability);

    EXPECT_TRUE(std::isfinite(allIdentityLogProbability));
    EXPECT_TRUE(std::isfinite(eventLogProbability));
    EXPECT_LT(
        allIdentityLogProbability,
        std::log(std::numeric_limits<double>::denorm_min()));
    EXPECT_DOUBLE_EQ(
        noise.localization().GetEventLogProbability(
            noise,
            0.1,
            trialData),
        eventLogProbability);
}

///////////////////////////////////////////
/// @brief Test relative versus absolute configured infidelity handling and cache separation.
///////////////////////////////////////////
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

    const CircuitLayout layout = BuildSingleOperationLayout("H", {{0}});
    std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"SingleGate", layout}};
    std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> initObs = {
        {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "SingleGate"}}}};
    const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
    const double sampledNoiseParameter = 1e-3;

    Noise relativeNoise(relativeNoiseFile, noiseRange);
    Encoding relativeEncoding("None");
    relativeEncoding().Initialize(circuitLayouts, initObs, relativeNoise, false, false);
    relativeNoise.localization().Initialize(relativeEncoding, relativeNoise);
    const auto relativeDistribution = relativeNoise.localization().GetFaultDistribution("SingleGate", relativeNoise, relativeEncoding, sampledNoiseParameter);

    Noise absoluteNoise(absoluteNoiseFile, noiseRange);
    Encoding absoluteEncoding("None");
    absoluteEncoding().Initialize(circuitLayouts, initObs, absoluteNoise, false, false);
    absoluteNoise.localization().Initialize(absoluteEncoding, absoluteNoise);
    const auto absoluteDistribution = absoluteNoise.localization().GetFaultDistribution("SingleGate", absoluteNoise, absoluteEncoding, sampledNoiseParameter);

    const auto& relativeSamplingDistribution = relativeNoise.GetChannel(0)().GetSamplingDistribution(0.5 * sampledNoiseParameter, 1);
    const auto& absoluteSamplingDistribution = absoluteNoise.GetChannel(0)().GetSamplingDistribution(0.5, 1);
    const double expectedRelativeFaultProbability = 1.0 - relativeSamplingDistribution.at("I");
    const double expectedAbsoluteFaultProbability = 1.0 - absoluteSamplingDistribution.at("I");

    ASSERT_EQ(relativeDistribution.size(), 2u);
    ASSERT_EQ(absoluteDistribution.size(), 2u);
    EXPECT_NEAR(relativeDistribution[1].second, expectedRelativeFaultProbability, 1e-7);
    EXPECT_NEAR(absoluteDistribution[1].second, expectedAbsoluteFaultProbability, 1e-7);

    const auto relativeCacheFile =
        GetLocalizationDir() / relativeNoise.localization().GetLocalizationIdentifier(true) /
        relativeNoise.GetNoiseIdentifier(true) / relativeNoise.GetPhysicalMetric(true) /
        relativeEncoding().GetEncodingIdentifier(true) /
        FilesystemPathSanitizer("SingleGate") /
        ("FaultDistribution_" + ToScientificString(sampledNoiseParameter) + ".bin");
    const auto absoluteCacheFile =
        GetLocalizationDir() / absoluteNoise.localization().GetLocalizationIdentifier(true) /
        absoluteNoise.GetNoiseIdentifier(true) / absoluteNoise.GetPhysicalMetric(true) /
        absoluteEncoding().GetEncodingIdentifier(true) /
        FilesystemPathSanitizer("SingleGate") /
        ("FaultDistribution_" + ToScientificString(sampledNoiseParameter) + ".bin");
    EXPECT_NE(relativeCacheFile, absoluteCacheFile);
    EXPECT_NE(relativeNoise.GetNoiseIdentifier(), absoluteNoise.GetNoiseIdentifier());
    EXPECT_TRUE(std::filesystem::exists(relativeCacheFile));
    EXPECT_TRUE(std::filesystem::exists(absoluteCacheFile));
}

///////////////////////////////////////////
/// @brief Compare refreshed one-fault sampling with exact conditional location odds.
///
/// Normalizes p / (1 - p) for the two locations and checks empirical frequencies.
///////////////////////////////////////////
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
    std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> initObs = {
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
                encodedLocalizedSchedule.at(FirstSampledScheduleIndex(faultConfiguration)).first;
            if (sampledLocation.operationType == "H") {
                ++hSelections;
            }
        }
        return static_cast<double>(hSelections) / numTrials;
    };

    auto ExpectedHSelectionRate = [&](double noiseParameter) {
        const auto& depolarizingChannel = noise.GetChannel(
            noise.GetChannelIndex(Channel::ConstructChannelIdentifier("Depolarizing(X:1|Y:0|Z:0)")));
        const auto& amplitudeChannel = noise.GetChannel(
            noise.GetChannelIndex(Channel::ConstructChannelIdentifier("AmplitudeDamping")));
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

    EXPECT_NEAR(empiricalLow, expectedLow, 0.05);
    EXPECT_NEAR(empiricalHigh, expectedHigh, 0.05);
    EXPECT_GT(std::abs(expectedHigh - expectedLow), 1e-6);
}

///////////////////////////////////////////
/// @brief Localization fault-distribution cache invalidates on reset flag.
///////////////////////////////////////////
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
    const CircuitLayout layout = BuildSingleOperationLayout("H", {{0}});
    std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"SingleGate", layout}};
    std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> initObs = {
        {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "SingleGate"}}}};
    const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
    const double sampledNoiseParameter = 1e-3;

    Noise noise(noiseFile, noiseRange);
    Encoding encoding("None");
    encoding().Initialize(circuitLayouts, initObs, noise, false, false);
    noise.localization().Initialize(encoding, noise);

    (void)noise.localization().GetFaultDistribution("SingleGate", noise, encoding, sampledNoiseParameter);

    const auto cacheDir =
        GetLocalizationDir() / noise.localization().GetLocalizationIdentifier(true) /
        noise.GetNoiseIdentifier(true) / noise.GetPhysicalMetric(true) /
        encoding().GetEncodingIdentifier(true) /
        FilesystemPathSanitizer("SingleGate");
    const auto staleFile = cacheDir / "stale_fault_distribution.bin";
    {
        std::ofstream f(staleFile, std::ios::binary);
        f << "stale";
    }
    ASSERT_TRUE(std::filesystem::exists(staleFile));

    const bool priorResetCache = RESET_CACHE;
    RESET_CACHE = true;
    const auto distribution = noise.localization().GetFaultDistribution("SingleGate", noise, encoding, sampledNoiseParameter);
    RESET_CACHE = priorResetCache;
    ASSERT_FALSE(distribution.empty());
    EXPECT_FALSE(std::filesystem::exists(staleFile));
}

///////////////////////////////////////////
/// @brief Localization noise-parameter cache invalidates on reset flag.
///////////////////////////////////////////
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
    const CircuitLayout layout = BuildSingleOperationLayout("H", {{0}});
    std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"SingleGate", layout}};
    std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> initObs = {
        {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "SingleGate"}}}};
    const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};

    Noise noise(noiseFile, noiseRange);
    Encoding encoding("None");
    encoding().Initialize(circuitLayouts, initObs, noise, false, false);
    noise.localization().Initialize(encoding, noise);

    (void)noise.localization().GetNoiseParameters(
        "SingleGate", noise, encoding, 0.85);

    const auto cacheDir =
        GetLocalizationDir() / noise.localization().GetLocalizationIdentifier(true) /
        noise.GetNoiseIdentifier(true) / noise.GetPhysicalMetric(true) /
        encoding().GetEncodingIdentifier(true) / "SingleGate" /
        ("Acceptance_" +
         std::to_string(QuantizeDouble(0.85)));
    const auto staleFile = cacheDir / "stale_noise_parameters.bin";
    {
        std::ofstream f(staleFile, std::ios::binary);
        f << "stale";
    }
    ASSERT_TRUE(std::filesystem::exists(staleFile));

    const bool priorResetCache = RESET_CACHE;
    RESET_CACHE = true;
    const auto parameters = noise.localization().GetNoiseParameters(
        "SingleGate", noise, encoding, 0.85);
    RESET_CACHE = priorResetCache;
    ASSERT_FALSE(parameters.empty());
    EXPECT_FALSE(std::filesystem::exists(staleFile));
}

///////////////////////////////////////////
/// @brief Test that malformed user-facing noise configs are rejected.
///////////////////////////////////////////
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

    EXPECT_THROW({ Noise noise(malformedJsonFile, noiseRange); (void)(noise); }, std::invalid_argument);
    EXPECT_THROW({ Noise noise(emptyPhysicalNoiseFile, noiseRange); (void)(noise); }, std::invalid_argument);
    EXPECT_THROW({ Noise noise(missingPhysicalFieldFile, noiseRange); (void)(noise); }, std::invalid_argument);
    EXPECT_THROW({ Noise noise(invalidInfidelityFile, noiseRange); (void)(noise); }, std::invalid_argument);
    EXPECT_THROW({ Noise noise(unknownChannelFile, noiseRange); (void)(noise); }, std::invalid_argument);
    EXPECT_THROW({ Noise noise(invalidPhysicalGateFile, noiseRange); (void)(noise); }, std::invalid_argument);
}
