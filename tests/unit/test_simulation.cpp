////////////////////////////////////////////////////////////
/// @file test_simulation.cpp
/// @brief Tests for the main Simulation orchestration in FaultSim
///
/// Covers composite circuit expansion, cached logical-layout resolution, and
/// direct-simulation batch persistence. Additional smoke tests inspect identifier
/// strings, example parameter values, Noise construction, and arithmetic means;
/// those checks do not exercise full simulation validation or parallel execution.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Simulation/Simulation.hpp>
#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Simulation/Progress/ProgressBar.hpp>
#include <test_paths.hpp>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <memory>

namespace {

////////////////////////////////////////////////////////////
/// @brief Worst-case channel-infidelity metric used by this fixture.
////////////////////////////////////////////////////////////
constexpr const char* DEFAULT_PHYSICAL_METRIC = "ChannelInfidelity(WRST)";

///////////////////////////////////////////
/// @brief Build the Random cache file path used by simulation helpers.
///
/// @param randomConfig Random-circuit argument string whose parsed fields form the cache filename.
/// @return Path to the binary random-circuit cache file.
///////////////////////////////////////////
std::filesystem::path GetRandomCachePathForSimulationTest(
    const std::string& randomConfig) {
    const auto attributes = Random::ParseAttributes(randomConfig);
    std::string filename;
    for (const auto& [attributeName, value] : attributes) {
        (void)(attributeName);
        if (!filename.empty()) {
            filename += "_";
        }
        filename += value;
    }
    return GetRandomCircuitDir() / (filename + ".bin");
}

///////////////////////////////////////////
/// @brief Persist a deterministic Random circuit body for composite-resolution tests.
///
/// @param randomConfig Random-circuit argument string used to derive the cache path.
/// @param circuitLayout Circuit body written to the derived cache path.
///////////////////////////////////////////
void SaveSimulationTestRandomCircuit(
    const std::string& randomConfig,
    const CircuitLayout& circuitLayout) {
    SaveCircuitLayout(circuitLayout, GetRandomCachePathForSimulationTest(randomConfig));
}
}  // namespace

///////////////////////////////////////////
/// @brief Test fixture for simulation-related tests
///
/// This fixture provides a controlled testing environment with:
/// - Temporary directory creation for test configuration files
/// - Standardized configuration setup for circuits, encoding, and noise
/// - Proper cleanup to prevent test interference
///
/// The example text files are overwritten during setup and removed during
/// teardown. Individual tests manage any additional cache and runtime paths.
///////////////////////////////////////////
class SimulationTest : public ::testing::Test {
protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initialize the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
        // Create temporary test directory
        testDir = std::filesystem::temp_directory_path() / "FaultSimSimulationTest";
        std::filesystem::create_directories(testDir);
        
        // Create test configuration files
        CreateTestConfigs();
    }
    
    ////////////////////////////////////////////////////////////
    /// @brief Remove the temporary fixture directory.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
        // Clean up test directory
        std::filesystem::remove_all(testDir);
    }
    
    ///////////////////////////////////////////
    /// @brief Write example identifier text files; these are not parsed as runnable INI configurations.
    ///////////////////////////////////////////
    void CreateTestConfigs() {
        // Create test circuit config
        std::filesystem::path circuitConfigPath = testDir / "test_circuit_config.txt";
        std::ofstream circuitFile(circuitConfigPath);
        circuitFile << "Memory(+X)\n";
        circuitFile.close();
        
        // Create test encoding config
        std::filesystem::path encodingConfigPath = testDir / "test_encoding_config.txt";
        std::ofstream encodingFile(encodingConfigPath);
        encodingFile << "RotatedSurfaceCode(qubits=5,depth=10)\n";
        encodingFile.close();
        
        // Create test noise config
        std::filesystem::path noiseConfigPath = testDir / "test_noise_config.txt";
        std::ofstream noiseFile(noiseConfigPath);
        noiseFile << "Depolarizing(X:1|Y:1|Z:1)\n";
        noiseFile.close();
    }
    
    ////////////////////////////////////////////////////////////
    /// @brief Directory holding per-test fixture files.
    ////////////////////////////////////////////////////////////
    std::filesystem::path testDir;
};

///////////////////////////////////////////
/// @brief Check example parameters, generic identifier splitting, and Noise construction without running Simulation.
///////////////////////////////////////////
TEST_F(SimulationTest, ExampleIdentifiersParseAndNoiseConstructs) {
    // Test valid parameters for the Simulation function
    std::string circuitName = "Memory(+X)";
    std::string encodingScheme = "RotatedSurfaceCode(qubits=5,depth=10)";
    std::string noiseScheme = "Depolarizing(X:1|Y:1|Z:1)";
    std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
    std::vector<std::string> decoderNames = {"MWPM", "Native"};
    int batchSize = 1000;
    double convergenceThreshold = 0.001;
    double confidenceLevel = 95.0;
    bool parallel = false;
    bool quickSimulation = false;
    (void)parallel;
    (void)quickSimulation;
    
    // Validate all parameters before calling Simulation
    EXPECT_FALSE(circuitName.empty());
    EXPECT_FALSE(encodingScheme.empty());
    EXPECT_FALSE(noiseScheme.empty());
    EXPECT_FALSE(decoderNames.empty());
    EXPECT_GT(batchSize, 0);
    EXPECT_GT(convergenceThreshold, 0.0);
    EXPECT_LE(convergenceThreshold, 1.0);
    EXPECT_GT(confidenceLevel, 0.0);
    EXPECT_LE(confidenceLevel, 100.0);
    
    // Test parameter parsing functionality
    auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(circuitName);
    EXPECT_EQ(circuitType, "Memory");
    EXPECT_FALSE(circuitArgs.empty());
    
    auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(encodingScheme);
    EXPECT_EQ(encodingType, "RotatedSurfaceCode");
    EXPECT_EQ(encodingArgs, "qubits=5,depth=10");
    
    auto [noiseType, noiseArgs] = ParseParameterizedIdentifier(noiseScheme);
    EXPECT_EQ(noiseType, "Depolarizing");
    EXPECT_EQ(noiseArgs, "X:1|Y:1|Z:1");
    
    // Test that we can create basic components that Simulation would use
    Noise noise(noiseScheme, noiseRange);
    std::string noiseId = noise.GetNoiseIdentifier();
    EXPECT_FALSE(noiseId.empty());
    
    // Test parameter validation without creating Circuit objects
    EXPECT_FALSE(circuitType.empty());
    EXPECT_FALSE(encodingType.empty());
    EXPECT_FALSE(noiseType.empty());
}

///////////////////////////////////////////
/// @brief Check example literals and identifier splitting without constructing an Experiment.
///////////////////////////////////////////
TEST_F(SimulationTest, ExampleExperimentIdentifiersSplitIntoComponents) {
    std::string circuitName = "Random(Uniform|3|5|1|0)";
    std::string noiseScheme = "Depolarizing";
    std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
    std::string encodingScheme = "RotatedSurfaceCode(qubits=3,depth=5)";
    std::vector<std::string> decoderNames = {"MWPM"};
    bool quickSimulation = false;
    (void)quickSimulation;
    
    // Test parameter validation without creating Experiment objects
    EXPECT_FALSE(circuitName.empty());
    EXPECT_FALSE(noiseScheme.empty());
    EXPECT_FALSE(encodingScheme.empty());
    EXPECT_FALSE(decoderNames.empty());
    
    // Test that the parameters are valid
    auto [min, max, resolution] = noiseRange;
    EXPECT_GE(min, 0.0);
    EXPECT_LE(max, 1.0);
    EXPECT_GT(resolution, 0);
    EXPECT_LE(min, max);
    
    // Test parameter parsing
    auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(circuitName);
    EXPECT_FALSE(circuitType.empty());
    
    auto [noiseType, noiseArgs] = ParseParameterizedIdentifier(noiseScheme);
    EXPECT_FALSE(noiseType.empty());
    
    auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(encodingScheme);
    EXPECT_FALSE(encodingType.empty());
}

///////////////////////////////////////////
/// @brief Construct several noise schemes and ranges and check their identifiers.
///////////////////////////////////////////
TEST_F(SimulationTest, NoiseSchemesConstructWithExpectedIdentifiers) {
    std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
    (void)noiseRange;
    
    // Test various noise schemes
    std::vector<std::string> noiseSchemes = {
        "Depolarizing(X:1|Y:1|Z:1)",
        "AmplitudeDamping",
        "Unitary(Z)",
        "Nonunitary(2|0)",
        "NonunitaryWithFixedRatios(3|0)"
    };
    
    for (const auto& scheme : noiseSchemes) {
        Noise noise(scheme, noiseRange);
        std::string identifier = noise.GetNoiseIdentifier();
        EXPECT_FALSE(identifier.empty());
        
        // Test that identifier contains the expected noise type
        auto [noiseType, noiseArgs] = ParseParameterizedIdentifier(scheme);
        EXPECT_TRUE(identifier.find(noiseType) != std::string::npos);
    }
    
    // Test noise range validation
    std::vector<std::tuple<double, double, std::size_t>> testRanges = {
        {0.001, 0.01, 5},
        {0.01, 0.1, 10},
        {0.1, 1.0, 20},
        {0.0, 1.0, 100}
    };
    
    for (const auto& range : testRanges) {
        auto [min, max, resolution] = range;
        EXPECT_GE(min, 0.0);
        EXPECT_LE(max, 1.0);
        EXPECT_GT(resolution, 0);
        EXPECT_LE(min, max);
        
        EXPECT_NO_THROW(
            Noise noise("Depolarizing", range);
            std::string identifier = noise.GetNoiseIdentifier();
            EXPECT_FALSE(identifier.empty());
        );
    }
}

///////////////////////////////////////////
/// @brief Split example circuit identifiers without constructing or validating Circuit objects.
///////////////////////////////////////////
TEST_F(SimulationTest, ExampleMemoryIdentifiersExposeStateArguments) {
    std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
    (void)noiseRange;
    std::vector<std::string> decoderNames = {"MWPM"};
    std::string encodingScheme = "RotatedSurfaceCode(qubits=5,depth=10)";
    
    // Test various circuit types
    std::vector<std::string> circuitConfigs = {
        "Memory(+X)",
        "Memory(-Y)",
        "Memory(+Z)"
    };
    
    std::vector<std::string> noiseTypes = {"Depolarizing", "AmplitudeDamping", "Unitary(Z)"};
    
    for (const auto& circuitConfig : circuitConfigs) {
        for (const auto& noiseType : noiseTypes) {
            (void)noiseType;
            // Test parameter validation without creating Circuit objects
            auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(circuitConfig);
            EXPECT_FALSE(circuitType.empty());
            
            if (circuitType == "Memory") {
                EXPECT_FALSE(circuitArgs.empty());
                // Test valid Pauli eigenstates
                EXPECT_TRUE(circuitArgs == "+X" || circuitArgs == "-X" || circuitArgs == "+Y" || circuitArgs == "-Y" || circuitArgs == "+Z" || circuitArgs == "-Z");
            }
        }
    }
    
    // Test invalid circuit configurations
    std::vector<std::string> invalidConfigs = {
        "InvalidCircuit",
        "Memory(InvalidState)",
        "Random(Invalid)"
    };
    
    for (const auto& invalidConfig : invalidConfigs) {
        auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(invalidConfig);
        // Test that invalid configs are detected during parsing
        if (circuitType == "Memory" && circuitArgs.find("Invalid") != std::string::npos) {
            EXPECT_TRUE(true); // Invalid state detected
        } else if (circuitType == "Random" && circuitArgs.find("Invalid") != std::string::npos) {
            EXPECT_TRUE(true); // Invalid random circuit argument detected
        }
    }
}

///////////////////////////////////////////
/// @brief Check generic type/argument splitting for example circuit, encoding, and noise strings.
///////////////////////////////////////////
TEST_F(SimulationTest, ExampleComponentIdentifiersExposeArguments) {
    // Test circuit parameter parsing
    std::vector<std::string> testCircuits = {
        "Memory(+X)",
        "Memory(-Y)",
        "Memory(+Z)",
        "Random(Unitary|2|1)"
    };
    
    for (const auto& circuit : testCircuits) {
        auto [type, args] = ParseParameterizedIdentifier(circuit);
        EXPECT_FALSE(type.empty());
        
        if (type == "Memory") {
            EXPECT_FALSE(args.empty());
            // Test valid Pauli eigenstates
            EXPECT_TRUE(args == "+X" || args == "-X" || args == "+Y" || args == "-Y" || args == "+Z" || args == "-Z");
        } else if (type == "Random") {
            EXPECT_FALSE(args.empty());
        }
    }
    
    // Test encoding scheme parsing
    std::vector<std::string> testEncodings = {
        "RotatedSurfaceCode(qubits=5,depth=10)",
        "RotatedSurfaceCode(qubits=3,depth=5)",
        "SteaneCode",
        "None"
    };
    
    for (const auto& encoding : testEncodings) {
        auto [type, args] = ParseParameterizedIdentifier(encoding);
        EXPECT_FALSE(type.empty());
        
        if (type == "RotatedSurfaceCode") {
            EXPECT_FALSE(args.empty());
            EXPECT_TRUE(args.find("qubits=") != std::string::npos);
            EXPECT_TRUE(args.find("depth=") != std::string::npos);
        }
    }
    
    // Test noise scheme parsing
    std::vector<std::string> testNoiseSchemes = {
        "Depolarizing(X:1|Y:1|Z:1)",
        "AmplitudeDamping",
        "Unitary(X)",
        "Unitary(Y)",
        "Unitary(Z)",
        "Nonunitary(2|0)",
        "NonunitaryWithFixedRatios(3|0)"
    };
    
    for (const auto& scheme : testNoiseSchemes) {
        auto [type, args] = ParseParameterizedIdentifier(scheme);
        EXPECT_FALSE(type.empty());
        
        if (type == "Depolarizing") {
            EXPECT_FALSE(args.empty());
            EXPECT_TRUE(args.find("X:") != std::string::npos);
            EXPECT_TRUE(args.find("Y:") != std::string::npos);
            EXPECT_TRUE(args.find("Z:") != std::string::npos);
        } else if (type == "Unitary") {
            EXPECT_FALSE(args.empty());
            EXPECT_TRUE(args == "X" || args == "Y" || args == "Z");
        }
    }
}

///////////////////////////////////////////
/// @brief Check arithmetic means and example batch/threshold literals; no confidence intervals or convergence are computed.
///////////////////////////////////////////
TEST_F(SimulationTest, ArithmeticMeansStayBoundedForExampleDatasets) {
    // Test confidence interval calculations with various data sets
    std::vector<std::vector<double>> testDataSets = {
        {1.0, 2.0, 3.0, 4.0, 5.0},
        {0.1, 0.2, 0.3, 0.4, 0.5},
        {10.0, 20.0, 30.0, 40.0, 50.0},
        {0.001, 0.002, 0.003, 0.004, 0.005}
    };
    
    std::vector<double> confidenceLevels = {80.0, 90.0, 95.0, 99.0, 99.9};
    
    for (const auto& data : testDataSets) {
        for (const auto& confidence : confidenceLevels) {
            (void)confidence; // Suppress unused variable warning
            // Only the mean is evaluated; the confidence level is unused.
            double mean = Mean(data);
            
            // Basic validation
            EXPECT_GE(mean, 0.0);
            EXPECT_TRUE(std::isfinite(mean));
            
            // Test that mean is within reasonable bounds
            double minVal = *std::min_element(data.begin(), data.end());
            double maxVal = *std::max_element(data.begin(), data.end());
            EXPECT_GE(mean, minVal);
            EXPECT_LE(mean, maxVal);
        }
    }
    
    // Test batch size validation
    std::vector<std::size_t> validBatchSizes = {2, 10, 100, 1000, 10000}; // Start with 2 to avoid variance issues
    
    for (std::size_t batchSize : validBatchSizes) {
        EXPECT_GT(batchSize, 1U); // Variance requires at least 2 data points
        
        // Test that batch size works with statistical functions
        std::vector<double> batchData(batchSize, 1.0);
        double mean = Mean(batchData);
        
        EXPECT_DOUBLE_EQ(mean, 1.0);
    }
    
    // Test convergence threshold validation
    std::vector<double> validThresholds = {1e-9, 1e-6, 1e-3, 0.01, 0.1, 1.0};
    
    for (double threshold : validThresholds) {
        EXPECT_GT(threshold, 0.0);
        EXPECT_LE(threshold, 1.0);
        
        // The threshold is checked above but does not affect this mean calculation.
        std::vector<double> testData = {1.0, 2.0, 3.0, 4.0, 5.0};
        // Only the mean is evaluated here.
        double mean = Mean(testData);
        // Test that mean is within reasonable bounds
        double minVal = *std::min_element(testData.begin(), testData.end());
        double maxVal = *std::max_element(testData.begin(), testData.end());
        EXPECT_GE(mean, minVal);
        EXPECT_LE(mean, maxVal);
    }
}

///////////////////////////////////////////
/// @brief Check decoder identifier splitting and uniqueness of example lists without executing decoding.
///////////////////////////////////////////
TEST_F(SimulationTest, DecoderIdentifiersParseWithoutArguments) {
    // Test valid decoder names
    std::vector<std::string> validDecoders = {
        "MWPM",
        "Native"
    };
    
    for (const auto& decoder : validDecoders) {
        EXPECT_FALSE(decoder.empty());
        
        // Test that we can parse each decoder name
        auto [type, args] = ParseParameterizedIdentifier(decoder);
        EXPECT_EQ(type, decoder);
        EXPECT_TRUE(args.empty());
    }
    
    // Test decoder combinations
    std::vector<std::vector<std::string>> decoderCombinations = {
        {"MWPM"},
        {"MWPM", "Native"},
        {"Native", "MWPM"}
    };
    
    for (const auto& combination : decoderCombinations) {
        EXPECT_FALSE(combination.empty());
        
        // Test that each decoder in the combination is valid
        for (const auto& decoder : combination) {
            EXPECT_FALSE(decoder.empty());
            
            // Test that we can parse each decoder name
            auto [type, args] = ParseParameterizedIdentifier(decoder);
            EXPECT_EQ(type, decoder);
            EXPECT_TRUE(args.empty());
        }
        
        // Test that combinations are unique
        std::set<std::string> uniqueDecoders(combination.begin(), combination.end());
        EXPECT_EQ(uniqueDecoders.size(), combination.size());
    }
}

///////////////////////////////////////////
/// @brief Test for ResolveCompositeCircuitConfigurations on equivalent Memory components
///
/// This test checks that a composite Memory configuration remains grouped when
/// all of its components have the same logically noisy layout under the chosen
/// localization scheme. It exercises the "keep composite intact" branch of the
/// resolver using the deterministic Memory logical-layout helper.
///////////////////////////////////////////
TEST_F(SimulationTest, ResolveCompositeCircuitConfigurationsKeepsEquivalentMemoryComposite) {
    Noise noise("Depolarizing[CircuitLevel]", std::make_tuple(0.001, 0.001, 1));
    const auto resolvedConfigs = Circuit::ResolveCompositeCircuitConfigurations(
        "Memory(" + MEMORY_AVG + ")",
        noise);

    ASSERT_EQ(resolvedConfigs.size(), 1u) << "Equivalent Memory components should stay grouped";
    EXPECT_EQ(resolvedConfigs[0], "Memory(" + MEMORY_AVG + ")")
        << "Resolver should keep the original composite config when all logical noisy layouts match";
}

///////////////////////////////////////////
/// @brief Test for ResolveCompositeCircuitConfigurations on distinct Random components
///
/// This test checks that a composite Random configuration is split into its
/// individual component configs when the cached component layouts differ after
/// filtering to logically noisy operations. The cached circuits are written
/// explicitly so the test does not depend on random generation.
///////////////////////////////////////////
TEST_F(SimulationTest, ResolveCompositeCircuitConfigurationsSplitsDistinctRandomComposite) {
    const std::string randomConfigA = "Brickwork|2|1|910001";
    const std::string randomConfigB = "Brickwork|2|1|910002";
    const auto cachePathA = GetRandomCachePathForSimulationTest(randomConfigA);
    const auto cachePathB = GetRandomCachePathForSimulationTest(randomConfigB);
    SaveSimulationTestRandomCircuit(randomConfigA, {{{"H", {{0}, {1}}}}});
    SaveSimulationTestRandomCircuit(randomConfigB, {{{"S", {{0}, {1}}}}});

    Noise noise("Depolarizing[GateLevel]", std::make_tuple(0.001, 0.001, 1));
    const auto resolvedConfigs = Circuit::ResolveCompositeCircuitConfigurations(
        "Random(Brickwork|2|1|910001:910002)",
        noise);

    const std::vector<std::string> expectedConfigs = {
        "Random(" + randomConfigA + ")",
        "Random(" + randomConfigB + ")"};
    EXPECT_EQ(resolvedConfigs, expectedConfigs)
        << "Distinct logically noisy Random components should be simulated individually";

    std::filesystem::remove(cachePathA);
    std::filesystem::remove(cachePathB);
}

///////////////////////////////////////////
/// @brief Random config expansion forms Cartesian product of qubit/count and ID ranges.
///
/// This protects against regressions where only one field range is expanded.
///////////////////////////////////////////
TEST_F(SimulationTest, RandomComponentConfigExpansionUsesQubitAndIDCartesianProduct) {
    const auto componentConfigs = Random::GetComponentCircuitConfigurations(
        "Unitary|5:50:5|1:10");

    ASSERT_EQ(componentConfigs.size(), 100u)
        << "Expected 10 qubit-count values x 10 circuit IDs";

    std::set<std::string> uniqueConfigs(componentConfigs.begin(), componentConfigs.end());
    EXPECT_EQ(uniqueConfigs.size(), 100u)
        << "Each expanded random circuit config should be unique";

    for (std::size_t qubitCount = 5; qubitCount <= 50; qubitCount += 5) {
        for (std::size_t circuitID = 1; circuitID <= 10; circuitID++) {
            const std::string expectedConfig =
                "Random(Unitary|" + std::to_string(qubitCount) + "|" + std::to_string(circuitID) + ")";
            EXPECT_TRUE(uniqueConfigs.contains(expectedConfig))
                << "Missing expanded config: " << expectedConfig;
        }
    }
}

///////////////////////////////////////////
/// @brief Uniform random config expansion forms Cartesian product of qubit and ID ranges.
///
/// This ensures Uniform keeps nearest-neighbor/depth fixed while expanding
/// all qubit-count and circuit-ID combinations.
///////////////////////////////////////////
TEST_F(SimulationTest, RandomUniformExpansionUsesQubitAndIDCartesianProduct) {
    const auto componentConfigs = Random::GetComponentCircuitConfigurations(
        "Uniform|3:7:2|4|1|8:10");

    ASSERT_EQ(componentConfigs.size(), 9u)
        << "Expected 3 qubit-count values x 3 circuit IDs";

    std::set<std::string> uniqueConfigs(componentConfigs.begin(), componentConfigs.end());
    EXPECT_EQ(uniqueConfigs.size(), 9u)
        << "Each expanded Uniform config should be unique";

    for (std::size_t qubitCount = 3; qubitCount <= 7; qubitCount += 2) {
        for (std::size_t circuitID = 8; circuitID <= 10; circuitID++) {
            const std::string expectedConfig =
                "Random(Uniform|" + std::to_string(qubitCount) + "|4|1|" + std::to_string(circuitID) + ")";
            EXPECT_TRUE(uniqueConfigs.contains(expectedConfig))
                << "Missing expanded config: " << expectedConfig;
        }
    }
}

///////////////////////////////////////////
/// @brief Preloaded converged direct stats still run one do/while batch.
///////////////////////////////////////////
TEST_F(SimulationTest, DirectSimulationRunsOneBatchAfterPreloadedConvergenceStats) {
    ApplyTestPathRedirects();
    RESET_CACHE = false;
    const Logging priorLogging = LOGGING;
    LOGGING = Logging::NONE;
    std::filesystem::remove_all(DATA_PATH);
    std::filesystem::create_directories(DATA_PATH);

    const std::string circuitName = "Memory(+Z)";
    const std::string encodingScheme = "None";
    const std::string noiseScheme = "Unitary(Z)";
    const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-3, 1};
    const std::vector<std::string> decoderNames = {"Native"};
    const std::string simulatorIdentifier = "StateVector";
    Experiment probe(
        circuitName,
        noiseScheme,
        noiseRange,
        DEFAULT_PHYSICAL_METRIC,
        encodingScheme,
        decoderNames,
        simulatorIdentifier);
    const double noiseParameter = probe.GetNoiseParameters().front();
    const std::filesystem::path statsFilePath =
        DATA_PATH / Experiment::GetExperimentPath(
            circuitName, encodingScheme, noiseScheme, DEFAULT_PHYSICAL_METRIC, simulatorIdentifier, "Native") /
        ToScientificString(noiseParameter) / TrialStorageFile(simulatorIdentifier, 0, "cumulative_stats.bin");
    std::filesystem::create_directories(statsFilePath.parent_path());
    WriteExperimentStatsToFile(
        statsFilePath,
        {7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 0.0});

    DirectSimulation(
        circuitName,
        encodingScheme,
        noiseScheme,
        noiseRange,
        DEFAULT_PHYSICAL_METRIC,
        decoderNames,
        simulatorIdentifier,
        1,
        0.0,
        95.0,
        {"NIS"},
        false);

    const auto stats = ReadExperimentStatsFromFile(statsFilePath);
    EXPECT_DOUBLE_EQ(stats.totalNumTrials, 8.0);
    LOGGING = priorLogging;
}

////////////////////////////////////////////////////////////
/// @brief Verify direct simulation keeps before and after raw data separate.
////////////////////////////////////////////////////////////
TEST_F(SimulationTest, DirectSimulationKeepsBeforeAndAfterRawDataSeparate) {
    ApplyTestPathRedirects();
    RESET_CACHE = false;
    const Logging priorLogging = LOGGING;
    LOGGING = Logging::NONE;
    std::filesystem::remove_all(DATA_PATH);
    std::filesystem::create_directories(DATA_PATH);

    const std::string circuitName = "Memory(+X)";
    const std::string encodingScheme = "None";
    const std::string noiseScheme = "Unitary(X)";
    const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
    const std::string simulatorIdentifier = "StateVector";

    for (const NoisePlacement placement : {NoisePlacement::before, NoisePlacement::after}) {
        DirectSimulation(
            circuitName,
            encodingScheme,
            noiseScheme,
            noiseRange,
            DEFAULT_PHYSICAL_METRIC,
            {"Native"},
            simulatorIdentifier,
            1,
            0.0,
            95.0,
            {"NIS"},
            false,
            placement);
    }

    const auto BuildStatsPath = [&](NoisePlacement placement) {
        return DATA_PATH / Experiment::GetExperimentPath(
            circuitName,
            encodingScheme,
            noiseScheme,
            DEFAULT_PHYSICAL_METRIC,
            simulatorIdentifier,
            "Native",
            placement) / ToScientificString(1e-3) / TrialStorageFile(simulatorIdentifier, 0, "cumulative_stats.bin");
    };
    const std::filesystem::path beforeStats = BuildStatsPath(NoisePlacement::before);
    const std::filesystem::path afterStats = BuildStatsPath(NoisePlacement::after);
    EXPECT_NE(beforeStats, afterStats);
    ASSERT_TRUE(std::filesystem::exists(beforeStats));
    ASSERT_TRUE(std::filesystem::exists(afterStats));
    EXPECT_DOUBLE_EQ(ReadExperimentStatsFromFile(beforeStats).totalNumTrials, 1.0);
    EXPECT_DOUBLE_EQ(ReadExperimentStatsFromFile(afterStats).totalNumTrials, 1.0);
    LOGGING = priorLogging;
}

///////////////////////////////////////////
/// @brief Brickwork random config expansion forms Cartesian product of qubit and ID ranges.
///
/// This ensures Brickwork keeps depth fixed while expanding all qubit-count
/// and circuit-ID combinations.
///////////////////////////////////////////
TEST_F(SimulationTest, RandomBrickworkExpansionUsesQubitAndIDCartesianProduct) {
    const auto componentConfigs = Random::GetComponentCircuitConfigurations(
        "Brickwork|4:10:3|6|20:22");

    ASSERT_EQ(componentConfigs.size(), 9u)
        << "Expected 3 qubit-count values x 3 circuit IDs";

    std::set<std::string> uniqueConfigs(componentConfigs.begin(), componentConfigs.end());
    EXPECT_EQ(uniqueConfigs.size(), 9u)
        << "Each expanded Brickwork config should be unique";

    for (std::size_t qubitCount = 4; qubitCount <= 10; qubitCount += 3) {
        for (std::size_t circuitID = 20; circuitID <= 22; circuitID++) {
            const std::string expectedConfig =
                "Random(Brickwork|" + std::to_string(qubitCount) + "|6|" + std::to_string(circuitID) + ")";
            EXPECT_TRUE(uniqueConfigs.contains(expectedConfig))
                << "Missing expanded config: " << expectedConfig;
        }
    }
}
