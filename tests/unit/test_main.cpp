////////////////////////////////////////////////////////////
/// @file test_main.cpp
/// @brief Tests for `Main` entry wiring, configuration validation, and filesystem helpers
///
/// Exercises main-program parameter handling, config discovery, and related utilities
/// without requiring a full end-to-end simulation run in every case.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <Main.hpp>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iostream>
#include <memory>
#include <sstream>
#include <test_paths.hpp>

#if !defined(_WIN32)
#include <sys/wait.h>
#endif

////////////////////////////////////////////////////////////
/// @brief Global test-only environment for filesystem roots under `Testing/`.
///
/// Redirects runtime paths (`RESULTS_PATH`, `DATA_PATH`, `NOISE_CONFIG_DIR`, …) under `Testing/`.
////////////////////////////////////////////////////////////
class TestMainTestPathEnvironment : public ::testing::Environment {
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
class TestMainTestPathResetListener : public ::testing::EmptyTestEventListener {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Restore the shared Testing path globals before each test; test metadata is unused.
    ////////////////////////////////////////////////////////////
    void OnTestStart(const ::testing::TestInfo&) override {
      ApplyTestPathRedirects();
    }
};

////////////////////////////////////////////////////////////
/// @brief Static registrar for the per-test path-reset listener.
////////////////////////////////////////////////////////////
struct TestMainTestPathResetListenerRegistrar {
    ////////////////////////////////////////////////////////////
    /// @brief Install the listener that restores test path globals before each test.
    ////////////////////////////////////////////////////////////
    TestMainTestPathResetListenerRegistrar() {
      ::testing::UnitTest::GetInstance()->listeners().Append(new TestMainTestPathResetListener);
    }
};

////////////////////////////////////////////////////////////
/// @brief Static registration of the per-test path-reset listener.
////////////////////////////////////////////////////////////
const TestMainTestPathResetListenerRegistrar TEST_PATH_RESET_LISTENER_REGISTRAR;

////////////////////////////////////////////////////////////
/// @brief GoogleTest-owned environment that initializes the shared test paths.
////////////////////////////////////////////////////////////
::testing::Environment* const TEST_PATH_ENVIRONMENT =
    ::testing::AddGlobalTestEnvironment(new TestMainTestPathEnvironment());

////////////////////////////////////////////////////////////
/// @brief Test fixture for Main entry and helper tests
///
/// Provides a clean temporary directory for config files used by main-program tests.
////////////////////////////////////////////////////////////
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
    std::filesystem::path WriteExecutionConfig(const std::string& filename, bool simulate, bool visualize, bool valid)
        const {
      const std::filesystem::path configPath = testDir / filename;
      const std::filesystem::path dataPath = testDir / "Data";
      const std::filesystem::path resultsPath = testDir / "Results";
      const std::filesystem::path logsPath = testDir / "Logs";
      std::ofstream config(configPath);
      config << "[CodeInit]\n"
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
             << "[DataProcessing]\nDarkMode = True\n"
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
    int RunFaultSim(const std::filesystem::path& configPath) const {
      const std::filesystem::path executablePath = FAULTSIM_EXECUTABLE_PATH;
      const std::filesystem::path outputPath = testDir / "FaultSim.log";
      const std::string command = "cd \"" + testDir.string() + "\" && \"" + executablePath.string() + "\" \"" +
          std::filesystem::absolute(configPath).string() + "\" > \"" + outputPath.string() + "\" 2>&1";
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
    /// @brief Replaces exact entries in a generated CLI configuration.
    /// @param path Configuration file to update.
    /// @param replacements Existing text and replacement pairs; missing entries are errors.
    ////////////////////////////////////////////////////////////
    void ReplaceConfigEntries(
        const std::filesystem::path& path,
        const std::vector<std::pair<std::string, std::string>>& replacements) const {
      std::ifstream input(path);
      std::string contents((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
      input.close();
      for (const auto& [from, to] : replacements) {
        const auto position = contents.find(from);
        if (position == std::string::npos) throw std::logic_error("Missing configuration entry: " + from);
        contents.replace(position, from.size(), to);
      }
      std::ofstream output(path);
      output << contents;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Reads the most recent CLI invocation's combined output.
    /// @return Captured stdout and stderr text.
    ////////////////////////////////////////////////////////////
    std::string ReadRunLog() const {
      std::ifstream input(testDir / "FaultSim.log");
      return {(std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>()};
    }

    ////////////////////////////////////////////////////////////
    /// @brief Directory holding per-test fixture files.
    ////////////////////////////////////////////////////////////
    std::filesystem::path testDir;
};

////////////////////////////////////////////////////////////
/// @brief Main test fixture setup
///
/// Verifies that the main-related test fixture creates its temporary workspace.
////////////////////////////////////////////////////////////
TEST_F(MainTest, MainFixtureSetup) {
  EXPECT_TRUE(std::filesystem::exists(testDir));
}

////////////////////////////////////////////////////////////
/// @brief Fatal top-level exceptions return a failure process status.
////////////////////////////////////////////////////////////
TEST_F(MainTest, InvalidConfigurationExitsWithFailure) {
  const auto configPath = WriteExecutionConfig("invalid.ini", false, false, false);

  EXPECT_EQ(RunFaultSim(configPath), EXIT_FAILURE);
}

////////////////////////////////////////////////////////////
/// @brief A CLI simulation writes one ideal zero-fault trial at each of two physical-metric points.
////////////////////////////////////////////////////////////
TEST_F(MainTest, ValidSimulationExitsWithSuccess) {
  const auto configPath = WriteExecutionConfig("simulation.ini", true, false, true);

  ASSERT_EQ(RunFaultSim(configPath), EXIT_SUCCESS);
  ASSERT_TRUE(std::filesystem::exists(testDir / "Data"));
  std::size_t statisticsFiles = 0;
  std::size_t trialFiles = 0;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(testDir / "Data")) {
    if (!entry.is_regular_file()) {
      continue;
    }
    if (entry.path().filename() == "0_cumulative_stats.bin") {
      const auto stats = ReadExperimentStatsFromFile(entry.path());
      EXPECT_DOUBLE_EQ(stats.totalNumTrials, 1.0);
      EXPECT_DOUBLE_EQ(stats.totalWeightSum, 1.0);
      EXPECT_DOUBLE_EQ(stats.totalExpectationSum, 1.0);
      ++statisticsFiles;
    } else if (entry.path().filename() == "0_data.bin.zst") {
      std::ifstream input(entry.path(), std::ios::binary);
      std::vector<TrialData> trials;
      ASSERT_TRUE(ReadCompressedTrialDataBatch(input, trials));
      ASSERT_EQ(trials.size(), 1u);
      EXPECT_DOUBLE_EQ(trials.front().trialWeight, 1.0);
      EXPECT_DOUBLE_EQ(trials.front().trialExpectation, 1.0);
      EXPECT_FALSE(ReadCompressedTrialDataBatch(input, trials));
      ++trialFiles;
    }
  }
  EXPECT_EQ(statisticsFiles, 2u);
  EXPECT_EQ(trialFiles, 2u);
}

////////////////////////////////////////////////////////////
/// @brief Unsupported pairs are skipped once per backend while later valid simulations still execute.
////////////////////////////////////////////////////////////
TEST_F(MainTest, UnsupportedDecodersSkipAndContinueAcrossBackends) {
  const auto config = WriteExecutionConfig("filtered.ini", true, false, true);
  ReplaceConfigEntries(config, {
      {"Encodings = None", "Encodings = RotatedSurfaceCode(3), None"},
      {"CircuitLayouts = Memory(+X)", "CircuitLayouts = Memory(+X), Memory(+Z)"},
      {"Simulators = StabilizerState", "Simulators = StabilizerState, StateVector"},
      {"ConvergenceThreshold = 0", "ConvergenceThreshold = 1"}});
  ASSERT_EQ(RunFaultSim(config), EXIT_SUCCESS);
  const auto log = ReadRunLog();
  const std::string warning = "WARNING: RotatedSurfaceCode(3) does not support: NATIVE\n";
  const auto first = log.find(warning);
  ASSERT_NE(first, std::string::npos);
  const auto second = log.find(warning, first + warning.size());
  ASSERT_NE(second, std::string::npos);
  EXPECT_EQ(log.find(warning, second + warning.size()), std::string::npos);
  EXPECT_EQ(log.find("EXCEPTION:"), std::string::npos);
  for (const auto& backend : {"StabilizerState", "StateVector"}) {
    const auto path = testDir / "Data" / Experiment::GetExperimentPath(
        "Memory(+Z)", "None", "Depolarizing[GateLevel(0)]", "ChannelInfidelity(WRST)", backend, "NATIVE");
    EXPECT_TRUE(std::filesystem::is_directory(path)) << path;
  }
  for (const auto& entry : std::filesystem::recursive_directory_iterator(testDir / "Data"))
    EXPECT_EQ(entry.path().string().find("RotatedSurfaceCode"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief A mixed list runs simulation and post-processing with only surface-compatible decoders.
////////////////////////////////////////////////////////////
TEST_F(MainTest, MixedDecoderListRunsSupportedSurfaceSelection) {
  const auto config = WriteExecutionConfig("mixed.ini", true, true, true);
  ReplaceConfigEntries(config, {
      {"Encodings = None", "Encodings = RotatedSurfaceCode(3)"},
      {"Decoders = NATIVE", "Decoders = Native, MWPM"},
      {"Collate = False", "Collate = True"},
      {"SweepFactors = ChannelStrength", "SweepFactors = ChannelInfidelity, FaultCount, CircuitDiagrams(1)"}});
  ASSERT_EQ(RunFaultSim(config), EXIT_SUCCESS);
  const auto log = ReadRunLog();
  EXPECT_NE(log.find("does not support: Native\nContinuing with: MWPM\n"), std::string::npos);
  const auto path = testDir / "Data" / Experiment::GetExperimentPath(
      "Memory(+X)", "RotatedSurfaceCode(3)", "Depolarizing[GateLevel(0)]", "ChannelInfidelity(WRST)",
      "StabilizerState", "MWPM");
  EXPECT_TRUE(std::filesystem::is_directory(path));
  EXPECT_EQ(log.find("EXCEPTION:"), std::string::npos);
  EXPECT_EQ(log.find("ERROR:"), std::string::npos);
  std::size_t figures = 0;
  std::size_t models = 0;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(testDir / "Results")) {
    EXPECT_EQ(entry.path().string().find("/NATIVE/"), std::string::npos);
    if (entry.path().extension() == ".png") ++figures;
    if (entry.path().extension() == ".usda") ++models;
  }
  EXPECT_GT(figures, 0U);
  EXPECT_GT(models, 0U);
}

////////////////////////////////////////////////////////////
/// @brief All-unsupported selections also skip standalone collation and visualization without warnings.
////////////////////////////////////////////////////////////
TEST_F(MainTest, UnsupportedSelectionsSkipAllWorkflowStages) {
  for (const bool simulate : {false, true}) {
    const auto config = WriteExecutionConfig("skipped.ini", simulate, true, true);
    ReplaceConfigEntries(config, {
        {"Encodings = None", "Encodings = RotatedSurfaceCode(3)"},
        {"Collate = False", "Collate = True"},
        {"SweepFactors = ChannelStrength", "SweepFactors = ChannelInfidelity, FaultCount, CircuitDiagrams(1)"}});
    const int status = RunFaultSim(config);
    ASSERT_EQ(status, EXIT_SUCCESS) << ReadRunLog();
    const auto log = ReadRunLog();
    EXPECT_EQ(log.find("ERROR:"), std::string::npos);
    EXPECT_EQ(log.find("EXCEPTION:"), std::string::npos);
    EXPECT_EQ(log.find("WARNING:") != std::string::npos, simulate);
    if (std::filesystem::exists(testDir / "Results")) {
      for (const auto& entry : std::filesystem::recursive_directory_iterator(testDir / "Results"))
        EXPECT_FALSE(entry.is_regular_file()) << entry.path();
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Supported decoder selection does not hide a logical compilation failure.
////////////////////////////////////////////////////////////
TEST_F(MainTest, SupportedDecoderDoesNotSuppressCircuitErrors) {
  const auto config = WriteExecutionConfig("bad_circuit.ini", true, false, true);
  ReplaceConfigEntries(config, {
      {"Encodings = None", "Encodings = RepetitionCode(Z|3)"},
      {"CircuitLayouts = Memory(+X)", "CircuitLayouts = BellPair(Phi+)"}});
  EXPECT_EQ(RunFaultSim(config), EXIT_FAILURE);
  EXPECT_NE(ReadRunLog().find("EXCEPTION:"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief The CLI executes nonunitary StateVector configurations instead of skipping them.
////////////////////////////////////////////////////////////
TEST_F(MainTest, StateVectorAmplitudeDampingIsNotSkipped) {
  const auto configPath = WriteExecutionConfig("trajectory.ini", true, false, true);
  std::ifstream input(configPath);
  std::string contents((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  input.close();
  const std::vector<std::pair<std::string, std::string>> replacements = {
      {"Simulators = StabilizerState", "Simulators = StateVector"},
      {"Noises = Depolarizing[GateLevel(0)]", "Noises = AmplitudeDamping[GateLevel(0)]"},
      {"ConvergenceThreshold = 0", "ConvergenceThreshold = 1"}};
  for (const auto& [from, to] : replacements) {
    const auto position = contents.find(from);
    ASSERT_NE(position, std::string::npos);
    contents.replace(position, from.size(), to);
  }
  std::ofstream output(configPath);
  output << contents;
  output.close();
  ASSERT_EQ(RunFaultSim(configPath), EXIT_SUCCESS);
  ASSERT_TRUE(std::filesystem::exists(testDir / "Data"));
  std::size_t statisticsFiles = 0;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(testDir / "Data")) {
    if (entry.path().filename() == TrialStorageFile("StateVector", 0, "cumulative_stats.bin").filename()) {
      const auto stats = ReadExperimentStatsFromFile(entry.path());
      EXPECT_GT(stats.totalNumTrials, 0.0);
      EXPECT_DOUBLE_EQ(stats.totalWeightSum, stats.totalNumTrials);
      ++statisticsFiles;
    }
  }
  EXPECT_EQ(statisticsFiles, 2U);
}

////////////////////////////////////////////////////////////
/// @brief A CLI channel diagnostic writes nonempty PNG images with valid signatures.
////////////////////////////////////////////////////////////
TEST_F(MainTest, ValidVisualizationExitsWithSuccess) {
#if !defined(_WIN32)
  if (std::system("command -v gnuplot >/dev/null 2>&1") != 0) {
    GTEST_SKIP() << "gnuplot is not available.";
  }
#endif

  const auto configPath = WriteExecutionConfig("visualization.ini", false, true, true);

  ASSERT_EQ(RunFaultSim(configPath), EXIT_SUCCESS);
  const auto outputRoot = testDir / "Results" / "Visualizations";
  ASSERT_TRUE(std::filesystem::exists(outputRoot));
  std::size_t pngCount = 0;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(outputRoot)) {
    if (!entry.is_regular_file() || entry.path().extension() != ".png") {
      continue;
    }
    ASSERT_GT(entry.file_size(), 8u);
    std::ifstream image(entry.path(), std::ios::binary);
    std::string signature(8, '\0');
    image.read(signature.data(), 8);
    ASSERT_EQ(image.gcount(), 8);
    EXPECT_EQ(signature, std::string("\x89PNG\r\n\x1a\n", 8));
    ++pngCount;
  }
  EXPECT_GT(pngCount, 0u);
}

////////////////////////////////////////////////////////////
/// @brief Check example parameter literals and generic identifier splitting without invoking Main.
////////////////////////////////////////////////////////////
TEST_F(MainTest, ExampleIdentifiersSplitIntoTypeAndArguments) {
  // Test valid parameters for the main function
  std::string circuitName = "Memory(+X)";
  std::string encodingScheme = "RotatedSurfaceCode(qubits=5,depth=10)";
  std::string noiseScheme = "Depolarizing(X:1|Y:1|Z:1)";
  std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
  (void)noiseRange;  // Suppress unused variable warning
  std::vector<std::string> decoderNames = {"MWPM", "Native"};
  int batchSize = 1000;
  double convergenceThreshold = 0.001;
  double confidenceLevel = 95.0;
  bool parallel = false;
  (void)parallel;  // Suppress unused variable warning
  bool quickSimulation = false;
  (void)quickSimulation;  // Suppress unused variable warning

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

////////////////////////////////////////////////////////////
/// @brief Check finite nonnegative weighted and unweighted means for example datasets.
////////////////////////////////////////////////////////////
TEST_F(MainTest, WeightedAndUnweightedMeansAreFinite) {
  // Test with various data sets
  std::vector<std::vector<double>> testDataSets = {
      {1.0, 2.0, 3.0, 4.0, 5.0},
      {0.1, 0.2, 0.3, 0.4, 0.5},
      {10.0, 20.0, 30.0, 40.0, 50.0},
      {0.001, 0.002, 0.003, 0.004, 0.005}};

  std::vector<std::vector<double>> testWeights = {
      {1.0, 1.0, 1.0, 1.0, 1.0}, {0.5, 1.0, 1.5, 2.0, 2.5}, {1.0, 2.0, 3.0, 4.0, 5.0}};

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

////////////////////////////////////////////////////////////
/// @brief Check that means lie within the input range; confidence levels are not used.
////////////////////////////////////////////////////////////
TEST_F(MainTest, ArithmeticMeansStayWithinInputBounds) {
  // Test with various data sets and confidence levels
  std::vector<std::vector<double>> testDataSets = {
      {1.0, 2.0, 3.0, 4.0, 5.0},
      {0.1, 0.2, 0.3, 0.4, 0.5},
      {10.0, 20.0, 30.0, 40.0, 50.0},
      {0.001, 0.002, 0.003, 0.004, 0.005}};

  std::vector<double> confidenceLevels = {50.0, 80.0, 90.0, 95.0, 99.0, 99.9};

  for (const auto& data : testDataSets) {
    for (const auto& confidence : confidenceLevels) {
      (void)confidence;  // Suppress unused variable warning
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

////////////////////////////////////////////////////////////
/// @brief Split example identifiers across parameter combinations without constructing components.
////////////////////////////////////////////////////////////
TEST_F(MainTest, ExampleComponentNamesParseAcrossCombinations) {
  // Test that parameter combinations work together
  std::vector<std::string> circuitNames = {
      "Random(Uniform|5|10|1|0)", "Random(Brickwork|3|5|2)", "Random(Unitary|4|1)"};

  std::vector<std::string> noiseSchemes = {"Depolarizing", "AmplitudeDamping", "Unitary(Z)"};

  std::vector<std::string> encodingSchemes = {
      "RotatedSurfaceCode(qubits=5,depth=10)", "RotatedSurfaceCode(qubits=3,depth=5)", "SteaneCode", "None"};

  std::vector<std::vector<std::string>> decoderNameSets = {{"MWPM"}, {"Native"}, {"MWPM", "Native"}};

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
          EXPECT_TRUE(noiseType == "Depolarizing" || noiseType == "AmplitudeDamping" || noiseType == "Unitary");

          // Test that encoding type is valid
          EXPECT_TRUE(encodingType == "RotatedSurfaceCode" || encodingType == "SteaneCode" || encodingType == "None");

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
