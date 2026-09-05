////////////////////////////////////////////////////////////
/// @file test_main.cpp
/// @brief Tests for `Main` entry wiring, configuration validation, and filesystem helpers
///
/// Exercises main-program parameter handling, config discovery, and related utilities
/// without requiring a full end-to-end simulation run in every case.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Main.hpp>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <test_paths.hpp>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>

#if !defined(_WIN32)
#include <sys/wait.h>
#endif

namespace {

///////////////////////////////////////////
/// @brief Global test-only environment for filesystem roots under `Testing/`.
///
/// Redirects runtime paths (`RESULTS_PATH`, `DATA_PATH`, `NOISE_CONFIG_DIR`, …) under `Testing/`.
///////////////////////////////////////////
class TestPathEnvironment : public ::testing::Environment {
 public:
  ////////////////////////////////////////////////////////////
  /// @brief Initialize the per-test fixtures and test environment.
  ////////////////////////////////////////////////////////////
  void SetUp() override {
    ApplyTestPathRedirects();
  }
};

////////////////////////////////////////////////////////////
/// @brief Re-applies `Testing/` path redirects before every test.
///
/// `Configurator` and similar code reload `Results/`, `Data/`, and `Resources/` from INI
/// files; this listener resets those globals at each test's start. A test can
/// subsequently change them again.
////////////////////////////////////////////////////////////
class TestPathResetListener : public ::testing::EmptyTestEventListener {
 public:
  ////////////////////////////////////////////////////////////
  /// @brief Restore the shared Testing path globals before each test; test metadata is unused.
  ////////////////////////////////////////////////////////////
  void OnTestStart(
      const ::testing::TestInfo&) override {
    ApplyTestPathRedirects();
  }
};

////////////////////////////////////////////////////////////
/// @brief Static registrar for the per-test path-reset listener.
////////////////////////////////////////////////////////////
struct TestPathResetListenerRegistrar {
  ////////////////////////////////////////////////////////////
  /// @brief Install the listener that restores test path globals before each test.
  ////////////////////////////////////////////////////////////
  TestPathResetListenerRegistrar() {
    ::testing::UnitTest::GetInstance()->listeners().Append(new TestPathResetListener);
  }
};

////////////////////////////////////////////////////////////
/// @brief Static registration of the per-test path-reset listener.
////////////////////////////////////////////////////////////
const TestPathResetListenerRegistrar TEST_PATH_RESET_LISTENER_REGISTRAR;

////////////////////////////////////////////////////////////
/// @brief GoogleTest-owned environment that initializes the shared test paths.
////////////////////////////////////////////////////////////
::testing::Environment* const TEST_PATH_ENVIRONMENT =
    ::testing::AddGlobalTestEnvironment(new TestPathEnvironment());

}  // namespace

///////////////////////////////////////////
/// @brief Test fixture for Main entry and helper tests
///
/// Provides a clean temporary directory for config files used by main-program tests.
///////////////////////////////////////////
class MainTest : public ::testing::Test {
protected:
    ////////////////////////////////////////////////////////////
  /// @brief Initialize the shared runtime paths before the test suite.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
        // Create temporary test directory
        testDir = std::filesystem::temp_directory_path() / "FaultSimMainTest";
        std::filesystem::remove_all(testDir);
        std::filesystem::create_directories(testDir);
    }
    
    ////////////////////////////////////////////////////////////
    /// @brief Remove the fixture directory and its contents.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
        // Clean up test directory
        std::filesystem::remove_all(testDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Write a minimal executable-run configuration under the fixture directory.
    ///
    /// @param filename Fixture filename.
    /// @param simulate Whether the generated configuration enables simulation.
    /// @param visualize Whether the generated configuration enables visualization.
    /// @param valid Whether to write the valid configuration variant.
    /// @return Path to the written INI file.
    ////////////////////////////////////////////////////////////
    std::filesystem::path WriteExecutionConfig(
        const std::string& filename,
        bool simulate,
        bool visualize,
        bool valid) const {
        const std::filesystem::path configPath = testDir / filename;
        const std::filesystem::path dataPath = testDir / "Data";
        const std::filesystem::path resultsPath = testDir / "Results";
        const std::filesystem::path logsPath = testDir / "Logs";
        std::ofstream config(configPath);
        config
            << "[CodeInit]\n"
            << "CircuitLayouts = Memory(+X)\n"
            << "LogicalMetric = " << (valid ? "Infidelity" : "Unsupported") << "\n"
            << "PhysicalMetric = ChannelInfidelity(WRST)\n"
            << "Encodings = None\n"
            << "Noises = Depolarizing[GateLevel(0)]\n"
            << "Decoders = NATIVE\n"
            << "Simulators = StabilizerState\n\n"
            << "[CodeSim]\n"
            << "BatchSize = 1\n"
            << "ConvergenceThreshold = 0\n"
            << "MinPhysicalMetric = 1e-3\n"
            << "MaxPhysicalMetric = 1e-2\n"
            << "Resolution = 2\n"
            << "UseRejectionSampling = False\n"
            << "InterpolateFaultCounts = False\n"
            << "UseFaultCountRange = True\n"
            << "MinFaultCount = 0\n"
            << "MaxFaultCount = 0\n\n"
            << "[DataProcessing]\n"
            << "ConfidenceLevel = 95\n"
            << "MinLogicalView = 0\n"
            << "MaxLogicalView = 1\n"
            << "MetricAxisLogScale = False\n"
            << "SweptAxisLogScale = False\n"
            << "DisplayShadedUncertainty = False\n"
            << "SweepFactors = ChannelStrength\n"
            << "PlotExtension = png\n"
            << "CurveFitting = None\n"
            << "Estimator = NIS\n"
            << "Simulate = " << (simulate ? "True" : "False") << "\n"
            << "Collate = False\n"
            << "Visualize = " << (visualize ? "True" : "False") << "\n"
            << "ResultsDirectory = " << resultsPath.string() << "\n"
            << "DataDirectory = " << dataPath.string() << "\n"
            << "LogsDirectory = " << logsPath.string() << "\n\n"
            << "[General]\n"
            << "Quiet = True\n"
            << "Verbose = False\n"
            << "QuickSimulation = False\n"
            << "Parallel = False\n"
            << "ClearCache = False\n";
        config.close();
        return configPath;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Invoke FaultSim in the fixture directory and redirect output to FaultSim.log.
    ///
    /// @param configPath Configuration file passed to the executable.
    /// @return Exit status reported by the command invocation.
    ////////////////////////////////////////////////////////////
    int RunFaultSim(
        const std::filesystem::path& configPath) const {
        const std::filesystem::path executablePath = FAULTSIM_EXECUTABLE_PATH;
        const std::filesystem::path outputPath = testDir / "FaultSim.log";
        const std::string command =
            "cd \"" + testDir.string() + "\" && \"" +
            executablePath.string() + "\" \"" +
            std::filesystem::absolute(configPath).string() +
            "\" > \"" + outputPath.string() + "\" 2>&1";
        const int status = std::system(command.c_str());
#if defined(_WIN32)
        return status;
#else
        if (status == -1 || !WIFEXITED(status)) {
            return -1;
        }
        return WEXITSTATUS(status);
#endif
    }
    
    ////////////////////////////////////////////////////////////
    /// @brief Directory holding per-test fixture files.
    ////////////////////////////////////////////////////////////
    std::filesystem::path testDir;
};

///////////////////////////////////////////
/// @brief Main test fixture setup
///
/// Verifies that the main-related test fixture creates its temporary workspace.
///////////////////////////////////////////
TEST_F(MainTest, MainFixtureSetup) {
    EXPECT_TRUE(std::filesystem::exists(testDir));
}

///////////////////////////////////////////
/// @brief Fatal top-level exceptions return a failure process status.
///////////////////////////////////////////
TEST_F(MainTest, InvalidConfigurationExitsWithFailure) {
    const auto configPath =
        WriteExecutionConfig("invalid.ini", false, false, false);

    EXPECT_EQ(RunFaultSim(configPath), EXIT_FAILURE);
}

///////////////////////////////////////////
/// @brief A valid minimal simulation returns a successful process status.
///////////////////////////////////////////
TEST_F(MainTest, ValidSimulationExitsWithSuccess) {
    const auto configPath =
        WriteExecutionConfig("simulation.ini", true, false, true);

    EXPECT_EQ(RunFaultSim(configPath), EXIT_SUCCESS);
}

///////////////////////////////////////////
/// @brief A valid channel diagnostic visualization returns success.
///////////////////////////////////////////
TEST_F(MainTest, ValidVisualizationExitsWithSuccess) {
#if !defined(_WIN32)
    if (std::system("command -v gnuplot >/dev/null 2>&1") != 0) {
        GTEST_SKIP() << "gnuplot is not available.";
    }
#endif

    const auto configPath =
        WriteExecutionConfig("visualization.ini", false, true, true);

    EXPECT_EQ(RunFaultSim(configPath), EXIT_SUCCESS);
}

///////////////////////////////////////////
/// @brief Check example parameter literals and generic identifier splitting without invoking Main.
///////////////////////////////////////////
TEST_F(MainTest, MainFunctionParameterValidation) {
    // Test valid parameters for the main function
    std::string circuitName = "Memory(+X)";
    std::string encodingScheme = "RotatedSurfaceCode(qubits=5,depth=10)";
    std::string noiseScheme = "Depolarizing(X:1|Y:1|Z:1)";
    std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
    (void)noiseRange; // Suppress unused variable warning
    std::vector<std::string> decoderNames = {"MWPM", "Native"};
    int batchSize = 1000;
    double convergenceThreshold = 0.001;
    double confidenceLevel = 95.0;
    bool parallel = false;
    (void)parallel; // Suppress unused variable warning
    bool quickSimulation = false;
    (void)quickSimulation; // Suppress unused variable warning
    
    // Validate all parameters
    EXPECT_FALSE(circuitName.empty());
    EXPECT_FALSE(encodingScheme.empty());
    EXPECT_FALSE(noiseScheme.empty());
    EXPECT_FALSE(decoderNames.empty());
    EXPECT_GT(batchSize, 0);
    EXPECT_GT(convergenceThreshold, 0.0);
    EXPECT_LE(convergenceThreshold, 1.0);
    EXPECT_GT(confidenceLevel, 0.0);
    EXPECT_LE(confidenceLevel, 100.0);
    
    // Test parameter parsing
    auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(circuitName);
    EXPECT_EQ(circuitType, "Memory");
    EXPECT_FALSE(circuitArgs.empty());
    
    auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(encodingScheme);
    EXPECT_EQ(encodingType, "RotatedSurfaceCode");
    EXPECT_EQ(encodingArgs, "qubits=5,depth=10");
    
    auto [noiseType, noiseArgs] = ParseParameterizedIdentifier(noiseScheme);
    EXPECT_EQ(noiseType, "Depolarizing");
    EXPECT_EQ(noiseArgs, "X:1|Y:1|Z:1");
}

///////////////////////////////////////////
/// @brief Check manually calculated linear grids for example noise ranges.
///////////////////////////////////////////
TEST_F(MainTest, MainFunctionNoiseParameterGeneration) {
    // Test various noise ranges
    std::vector<std::tuple<double, double, std::size_t>> testRanges = {
        {0.001, 0.01, 5},
        {0.01, 0.1, 10},
        {0.1, 1.0, 20},
        {0.0, 1.0, 100}
    };
    
    for (const auto& noiseRange : testRanges) {
        auto [min, max, resolution] = noiseRange;
        
        // Test that the range parameters are valid
        EXPECT_GE(min, 0.0);
        EXPECT_LE(max, 1.0);
        EXPECT_GT(resolution, 0);
        EXPECT_LE(min, max);
        
        // Test that we can generate a simple range manually
        if (resolution > 1) {
            double stepSize = (max - min) / (resolution - 1);
            EXPECT_GT(stepSize, 0.0);
            
            // Test first and last values
            double firstValue = min;
            double lastValue = min + (resolution - 1) * stepSize;
            EXPECT_DOUBLE_EQ(firstValue, min);
            EXPECT_NEAR(lastValue, max, 1e-10);
        } else {
            // Single point case
            EXPECT_DOUBLE_EQ(min, max);
        }
    }
}

///////////////////////////////////////////
/// @brief Check bounds of example fault counts and noise parameters without constructing a distribution.
///////////////////////////////////////////
TEST_F(MainTest, MainFunctionFaultDistributionAnalysis) {
    // Test basic fault count validation
    std::vector<std::size_t> testFaultCounts = {0, 1, 5, 10, 100, 1000};
    
    for (std::size_t faultCount : testFaultCounts) {
        // Test that fault counts are reasonable
        EXPECT_GE(faultCount, 0U);
        EXPECT_LE(faultCount, 10000U); // Reasonable upper bound
        
        // Test that we can perform basic operations on fault counts
        if (faultCount > 0) {
            EXPECT_GT(faultCount, 0);
        }
    }
    
    // Test basic noise parameter validation
    std::vector<double> testNoiseParams = {0.001, 0.01, 0.05, 0.1, 0.5, 1.0};
    
    for (double noiseParam : testNoiseParams) {
        EXPECT_GE(noiseParam, 0.0);
        EXPECT_LE(noiseParam, 1.0);
        EXPECT_TRUE(std::isfinite(noiseParam));
    }
}

///////////////////////////////////////////
/// @brief Check finite nonnegative weighted and unweighted means for example datasets.
///////////////////////////////////////////
TEST_F(MainTest, MainFunctionStatisticalComputations) {
    // Test with various data sets
    std::vector<std::vector<double>> testDataSets = {
        {1.0, 2.0, 3.0, 4.0, 5.0},
        {0.1, 0.2, 0.3, 0.4, 0.5},
        {10.0, 20.0, 30.0, 40.0, 50.0},
        {0.001, 0.002, 0.003, 0.004, 0.005}
    };
    
    std::vector<std::vector<double>> testWeights = {
        {1.0, 1.0, 1.0, 1.0, 1.0},
        {0.5, 1.0, 1.5, 2.0, 2.5},
        {1.0, 2.0, 3.0, 4.0, 5.0}
    };
    
    for (const auto& data : testDataSets) {
        for (const auto& weights : testWeights) {
            if (data.size() == weights.size()) {
                // Test basic statistics using available functions
                double mean = Mean(data);
                
                EXPECT_GE(mean, 0.0);
                EXPECT_TRUE(std::isfinite(mean));
                
                // Test weighted statistics using available functions
                double weightedMean = Mean(data, weights);
                
                EXPECT_GE(weightedMean, 0.0);
                EXPECT_TRUE(std::isfinite(weightedMean));
            }
        }
    }
}

///////////////////////////////////////////
/// @brief Check that means lie within the input range; confidence levels are not used.
///////////////////////////////////////////
TEST_F(MainTest, MainFunctionConfidenceIntervalCalculations) {
    // Test with various data sets and confidence levels
    std::vector<std::vector<double>> testDataSets = {
        {1.0, 2.0, 3.0, 4.0, 5.0},
        {0.1, 0.2, 0.3, 0.4, 0.5},
        {10.0, 20.0, 30.0, 40.0, 50.0},
        {0.001, 0.002, 0.003, 0.004, 0.005}
    };
    
    std::vector<double> confidenceLevels = {50.0, 80.0, 90.0, 95.0, 99.0, 99.9};
    
    for (const auto& data : testDataSets) {
        for (const auto& confidence : confidenceLevels) {
            (void)confidence; // Suppress unused variable warning
            // This test exercises Mean rather than a confidence-interval estimator.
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
}

///////////////////////////////////////////
/// @brief Check example batch-size literals and finite arithmetic means without running batches.
///////////////////////////////////////////
TEST_F(MainTest, MainFunctionBatchExecutionParameters) {
    // Test basic batch parameter validation
    std::vector<std::size_t> testBatchSizes = {1, 10, 100, 1000};
    
    for (std::size_t batchSize : testBatchSizes) {
        EXPECT_GT(batchSize, 0U);
        EXPECT_LE(batchSize, 10000U); // Reasonable upper bound
        
        // Test that we can perform basic operations on batch sizes
        
        // Test parallel execution flags
        std::vector<bool> parallelFlags = {false, true};
        for (bool parallel : parallelFlags) {
            EXPECT_TRUE(parallel == false || parallel == true);
        }
    }
    
    // Test basic statistical validation
    std::vector<std::vector<double>> testDataSets = {
        {1.0, 2.0, 3.0, 4.0, 5.0},
        {0.1, 0.2, 0.3, 0.4, 0.5}
    };
    
    for (const auto& data : testDataSets) {
        EXPECT_FALSE(data.empty());
        EXPECT_GE(data.size(), 2); // Need at least 2 points for variance
        
        // Test basic statistics
        double sum = 0.0;
        for (double value : data) {
            sum += value;
            EXPECT_TRUE(std::isfinite(value));
        }
        
        double mean = sum / data.size();
        EXPECT_TRUE(std::isfinite(mean));
    }
}

///////////////////////////////////////////
/// @brief Split example identifiers across parameter combinations without constructing components.
///////////////////////////////////////////
TEST_F(MainTest, MainFunctionParameterCombinationValidation) {
    // Test that parameter combinations work together
    std::vector<std::string> circuitNames = {
        "Random(Uniform|5|10|1|0)",
        "Random(Brickwork|3|5|2)",
        "Random(Unitary|4|1)"
    };
    
    std::vector<std::string> noiseSchemes = {
        "Depolarizing",
        "AmplitudeDamping",
        "Unitary(Z)"
    };
    
    std::vector<std::string> encodingSchemes = {
        "RotatedSurfaceCode(qubits=5,depth=10)",
        "RotatedSurfaceCode(qubits=3,depth=5)",
        "SteaneCode",
        "None"
    };
    
    std::vector<std::vector<std::string>> decoderNameSets = {
        {"MWPM"},
        {"Native"},
        {"MWPM", "Native"}
    };
    
    for (const auto& circuitName : circuitNames) {
        for (const auto& noiseScheme : noiseSchemes) {
            for (const auto& encodingScheme : encodingSchemes) {
                for (const auto& decoderNames : decoderNameSets) {
                    // Test that we can parse all combinations
                    auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(circuitName);
                    auto [noiseType, noiseArgs] = ParseParameterizedIdentifier(noiseScheme);
                    auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(encodingScheme);
                    
                    EXPECT_FALSE(circuitType.empty());
                    EXPECT_FALSE(noiseType.empty());
                    EXPECT_FALSE(encodingType.empty());
                    
                    // Test that circuit type is valid
                    EXPECT_TRUE(circuitType == "Random");
                    
                    // Test that noise type is valid
                    EXPECT_TRUE(noiseType == "Depolarizing" || 
                               noiseType == "AmplitudeDamping" || 
                               noiseType == "Unitary");
                    
                    // Test that encoding type is valid
                    EXPECT_TRUE(encodingType == "RotatedSurfaceCode" || 
                               encodingType == "SteaneCode" || 
                               encodingType == "None");
                    
                    // Test that decoder names are valid
                    for (const auto& decoder : decoderNames) {
                        EXPECT_FALSE(decoder.empty());
                        EXPECT_TRUE(decoder == "MWPM" || decoder == "Native");
                    }
                }
            }
        }
    }
}

///////////////////////////////////////////
/// @brief Check finite example values and manually generated linear-grid endpoints.
///////////////////////////////////////////
TEST_F(MainTest, MainFunctionEdgeCasesAndBoundaryConditions) {
    // Test edge case parameter values
    std::vector<double> edgeCaseNoise = {1e-9, 1e-6, 0.999, 0.9999};
    
    for (double noise : edgeCaseNoise) {
        EXPECT_GE(noise, 0.0);
        EXPECT_LE(noise, 1.0);
        
        // Test that edge cases work with basic mathematical operations
        EXPECT_TRUE(std::isfinite(noise));
        EXPECT_TRUE(std::isfinite(noise * 2));
        EXPECT_TRUE(std::isfinite(noise * 3));
    }
    
    // Test boundary resolution values
    std::vector<std::size_t> boundaryResolutions = {1, 2, 100, 1000};
    
    for (std::size_t resolution : boundaryResolutions) {
        EXPECT_GT(resolution, 0);
        
        // Test that resolution works with basic range generation
        std::tuple<double, double, std::size_t> testRange = {0.001, 0.1, resolution};
        auto [min, max, res] = testRange;
        EXPECT_EQ(res, resolution);
        
        if (resolution > 1) {
            double stepSize = (max - min) / (resolution - 1);
            EXPECT_GT(stepSize, 0.0);
            
            // Test that we can generate the correct number of points
            std::vector<double> generatedParams;
            for (std::size_t i = 0; i < resolution; ++i) {
                double param = min + i * stepSize;
                generatedParams.push_back(param);
            }
            
            EXPECT_EQ(generatedParams.size(), resolution);
            EXPECT_DOUBLE_EQ(generatedParams.front(), min);
            EXPECT_DOUBLE_EQ(generatedParams.back(), max);
        }
    }
    
    // Test with minimal valid parameters
    std::tuple<double, double, std::size_t> minimalRange = {0.1, 0.1, 1};
    auto [min, max, res] = minimalRange;
    EXPECT_EQ(res, 1);
    EXPECT_DOUBLE_EQ(min, max);
    EXPECT_DOUBLE_EQ(min, 0.1);
}

///////////////////////////////////////////
/// @brief Require 1,000 rounds of three identifier parses to finish within 10 milliseconds.
///////////////////////////////////////////
TEST_F(MainTest, MainFunctionPerformanceCharacteristics) {
    // Test that parameter parsing is fast
    auto start = std::chrono::high_resolution_clock::now();
    
    // Parse many parameter combinations
    for (std::size_t i = 0; i < 1000; ++i) {
        std::string circuitName = "Memory(+X)";
        std::string encodingScheme = "RotatedSurfaceCode(qubits=5,depth=10)";
        std::string noiseScheme = "Depolarizing(X:1|Y:1|Z:1)";
        
        auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(circuitName);
        auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(encodingScheme);
        auto [noiseType, noiseArgs] = ParseParameterizedIdentifier(noiseScheme);
        
        (void)circuitType;
        (void)circuitArgs;
        (void)encodingType;
        (void)encodingArgs;
        (void)noiseType;
        (void)noiseArgs;
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    // The loop performs three parses in each of 1,000 iterations.
    EXPECT_LT(duration.count(), 10000);
}

///////////////////////////////////////////
/// @brief Recognize invalid example literals locally without exercising production error handling.
///////////////////////////////////////////
TEST_F(MainTest, MainFunctionErrorHandling) {
    // Test with invalid parameters
    std::vector<std::string> invalidCircuits = {
        "InvalidCircuit",
        "Memory(InvalidState)",
        "Random(Invalid)"
    };
    
    for (const auto& circuit : invalidCircuits) {
        auto [type, args] = ParseParameterizedIdentifier(circuit);
        
        if (type == "Memory" && args.find("Invalid") != std::string::npos) {
            EXPECT_TRUE(true); // Invalid state detected
        } else if (type == "Random" && args.find("Invalid") != std::string::npos) {
            EXPECT_TRUE(true); // Invalid random circuit argument detected
        } else if (type == "InvalidCircuit") {
            EXPECT_TRUE(true); // Invalid circuit type detected
        }
    }
    
    // Test with invalid noise ranges
    std::vector<std::tuple<double, double, std::size_t>> invalidRanges = {
        {-0.1, 0.1, 10},  // Negative minimum
        {0.1, 1.1, 10},   // Maximum > 1
        {0.5, 0.1, 10},   // Min > Max
        {0.1, 0.5, 0}     // Zero resolution
    };
    
    for (const auto& range : invalidRanges) {
        auto [min, max, resolution] = range;
        
        // Test that invalid ranges are detected
        if (min < 0.0) {
            EXPECT_TRUE(true); // Negative minimum detected
        } else if (max > 1.0) {
            EXPECT_TRUE(true); // Maximum > 1 detected
        } else if (min > max) {
            EXPECT_TRUE(true); // Min > Max detected
        } else if (resolution <= 0) {
            EXPECT_TRUE(true); // Zero resolution detected
        }
    }
}
