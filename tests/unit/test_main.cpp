////////////////////////////////////////////////////////////
/// @file test_main.cpp
/// @brief Tests that run the FaultSim executable on generated configurations.
///
/// Checks exit status, decoder filtering, and the data and figures written. Also installs the global
/// `Testing/` path redirects for the whole test binary.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Utility/Paths.hpp>
#include <Simulation/Utility/Process.hpp>

#include <Main.hpp>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <sys/wait.h>
#include <test_paths.hpp>

////////////////////////////////////////////////////////////
/// @class TestMainTestPathEnvironment
/// @brief Global test-only environment for filesystem roots under `Testing/`.
///
/// Redirects runtime paths (`RESULTS_PATH`, `DATA_PATH`, `NOISE_CONFIG_DIR`, …) under `Testing/`.
////////////////////////////////////////////////////////////
class TestMainTestPathEnvironment : public ::testing::Environment {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Applies the `Testing/` path redirects once before any test runs.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      ApplyTestPathRedirects();
    }
};

////////////////////////////////////////////////////////////
/// @class TestMainTestPathResetListener
/// @brief Re-applies `Testing/` path redirects and the program's default run settings before every test.
///
/// `Configurator` and similar code reload `Results/`, `Data/`, and `Resources/` from INI files and set the logging
/// level and the clear-cache and clear-data selections; this listener resets those globals at each test's start, so
/// one test's settings cannot carry into the next. A test can subsequently change them again.
////////////////////////////////////////////////////////////
class TestMainTestPathResetListener : public ::testing::EmptyTestEventListener {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Restores the shared Testing path globals, the INFO logging level, and empty clear-cache and clear-data
    ///        selections before each test; test metadata is unused.
    ////////////////////////////////////////////////////////////
    void OnTestStart(const ::testing::TestInfo&) override {
      ApplyTestPathRedirects();
      LOGGING = Logging::INFO;
      RESET_CACHE = false;
      CLEAR_DATA_TARGETS.clear();
    }
};

////////////////////////////////////////////////////////////
/// @struct TestMainTestPathResetListenerRegistrar
/// @brief Static registrar for the per-test path-reset listener.
////////////////////////////////////////////////////////////
struct TestMainTestPathResetListenerRegistrar {
    ////////////////////////////////////////////////////////////
    /// @brief Installs the listener that restores test path globals before each test.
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
/// @class MainTest
/// @brief Test fixture for tests that run the FaultSim executable
///
/// Provides a clean temporary directory for config files used by main-program tests.
////////////////////////////////////////////////////////////
class MainTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Creates an empty temporary directory for this test.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      testDir = GetTestScratchPath() / "FaultSimMainTest";
      std::filesystem::remove_all(testDir);
      std::filesystem::create_directories(testDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Removes the fixture directory and its contents.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      std::filesystem::remove_all(testDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Writes a minimal executable-run configuration under the fixture directory.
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
    /// @brief Invokes FaultSim in the fixture directory and redirects output to FaultSim.log.
    ///
    /// @param configPath Configuration file passed to the executable.
    /// @param leadingArguments Arguments passed before the configuration file, each quoted separately.
    /// @return Exit code of the shell command, or -1 when the shell did not exit normally.
    ////////////////////////////////////////////////////////////
    int RunFaultSim(const std::filesystem::path& configPath, const std::vector<std::string>& leadingArguments = {})
        const {
      const std::filesystem::path executablePath = FAULTSIM_EXECUTABLE_PATH;
      const std::filesystem::path outputPath = testDir / "FaultSim.log";
      std::string arguments;
      for (const auto& argument : leadingArguments) {
        arguments += "\"" + argument + "\" ";
      }
      const std::string command = "cd \"" + testDir.string() + "\" && \"" + executablePath.string() + "\" " +
          arguments + "\"" + std::filesystem::absolute(configPath).string() + "\" > \"" + outputPath.string() +
          "\" 2>&1";
      const int status = RunShellCommand(command);
      if (!WIFEXITED(status)) {
        return -1;
      }
      return WEXITSTATUS(status);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Replaces exact entries in a generated command-line interface (CLI) configuration.
    ///
    /// @param path Configuration file to update.
    /// @param replacements Existing text and replacement pairs; missing entries are errors.
    /// @throws std::logic_error If an entry to replace is missing from the file.
    ////////////////////////////////////////////////////////////
    void ReplaceConfigEntries(
        const std::filesystem::path& path,
        const std::vector<std::pair<std::string, std::string>>& replacements) const {
      std::ifstream input(path);
      std::string contents((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
      input.close();
      for (const auto& [from, to] : replacements) {
        const auto position = contents.find(from);
        if (position == std::string::npos) {
          throw std::logic_error("Missing configuration entry: " + from);
        }
        contents.replace(position, from.size(), to);
      }
      std::ofstream output(path);
      output << contents;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Reads the most recent CLI invocation's combined output.
    ///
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
/// @brief Fatal top-level exceptions return a failure process status.
////////////////////////////////////////////////////////////
TEST_F(MainTest, InvalidConfigurationExitsWithFailure) {
  const auto configPath = WriteExecutionConfig("invalid.ini", false, false, false);

  EXPECT_EQ(RunFaultSim(configPath), EXIT_FAILURE);
}

////////////////////////////////////////////////////////////
/// @brief A configuration file after a list option fails with a message naming it and simulates nothing.
////////////////////////////////////////////////////////////
TEST_F(MainTest, ConfigurationFileAfterListOptionExitsWithFailure) {
  const auto configPath = WriteExecutionConfig("after_list_option.ini", true, false, true);

  EXPECT_EQ(RunFaultSim(configPath, {"-dc", "NATIVE"}), EXIT_FAILURE);
  const std::string log = ReadRunLog();
  EXPECT_NE(
      log.find("'" + std::filesystem::absolute(configPath).string() + "' was read as an option value"),
      std::string::npos)
      << log;
  EXPECT_FALSE(std::filesystem::exists(testDir / "Data"));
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
/// @brief Unsupported pairs are skipped on every backend without a warning outside verbose mode, while later valid
///        simulations still execute.
////////////////////////////////////////////////////////////
TEST_F(MainTest, UnsupportedDecodersSkipAndContinueAcrossBackends) {
  const auto config = WriteExecutionConfig("filtered.ini", true, false, true);
  ReplaceConfigEntries(
      config,
      {{"Encodings = None", "Encodings = RotatedSurfaceCode(3), None"},
       {"CircuitLayouts = Memory(+X)", "CircuitLayouts = Memory(+X), Memory(+Z)"},
       {"Simulators = StabilizerState", "Simulators = StabilizerState, StateVector"},
       {"ConvergenceThreshold = 0", "ConvergenceThreshold = 1"}});
  ASSERT_EQ(RunFaultSim(config), EXIT_SUCCESS);
  const auto log = ReadRunLog();
  EXPECT_EQ(log.find("does not support"), std::string::npos);
  EXPECT_EQ(log.find("EXCEPTION:"), std::string::npos);
  for (const auto& backend : {"StabilizerState", "StateVector"}) {
    const auto path =
        testDir / "Data" /
        Experiment::GetExperimentPath(
            "Memory(+Z)", "None", "Depolarizing[GateLevel(0)]", "ChannelInfidelity(WRST)", backend, "NATIVE");
    EXPECT_TRUE(std::filesystem::is_directory(path)) << path;
  }
  for (const auto& entry : std::filesystem::recursive_directory_iterator(testDir / "Data")) {
    EXPECT_EQ(entry.path().string().find("RotatedSurfaceCode"), std::string::npos);
  }
}

////////////////////////////////////////////////////////////
/// @brief A mixed list runs simulation and post-processing with only surface-compatible decoders, and drops the
///        unsupported one without a warning outside verbose mode.
////////////////////////////////////////////////////////////
TEST_F(MainTest, MixedDecoderListRunsSupportedSurfaceSelection) {
  const auto config = WriteExecutionConfig("mixed.ini", true, true, true);
  ReplaceConfigEntries(
      config,
      {{"Encodings = None", "Encodings = RotatedSurfaceCode(3)"},
       {"Decoders = NATIVE", "Decoders = Native, MWPM"},
       {"Collate = False", "Collate = True"},
       {"SweepFactors = ChannelStrength", "SweepFactors = ChannelInfidelity, FaultCount, CircuitDiagrams(1)"}});
  ASSERT_EQ(RunFaultSim(config), EXIT_SUCCESS);
  const auto log = ReadRunLog();
  EXPECT_EQ(log.find("does not support"), std::string::npos);
  const auto path = testDir / "Data" /
      Experiment::GetExperimentPath(
                        "Memory(+X)",
                        "RotatedSurfaceCode(3)",
                        "Depolarizing[GateLevel(0)]",
                        "ChannelInfidelity(WRST)",
                        "StabilizerState",
                        "MWPM");
  EXPECT_TRUE(std::filesystem::is_directory(path));
  EXPECT_EQ(log.find("EXCEPTION:"), std::string::npos);
  EXPECT_EQ(log.find("ERROR:"), std::string::npos);
  std::size_t figures = 0;
  std::size_t models = 0;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(testDir / "Results")) {
    EXPECT_EQ(entry.path().string().find("/NATIVE/"), std::string::npos);
    if (entry.path().extension() == ".png") {
      ++figures;
    }
    if (entry.path().extension() == ".usda") {
      ++models;
    }
  }
  EXPECT_GT(figures, 0U);
  EXPECT_GT(models, 0U);
}

////////////////////////////////////////////////////////////
/// @brief All-unsupported selections write no result files and print no warning outside verbose mode.
////////////////////////////////////////////////////////////
TEST_F(MainTest, UnsupportedSelectionsSkipAllWorkflowStages) {
  for (const bool simulate : {false, true}) {
    const auto config = WriteExecutionConfig("skipped.ini", simulate, true, true);
    ReplaceConfigEntries(
        config,
        {{"Encodings = None", "Encodings = RotatedSurfaceCode(3)"},
         {"Collate = False", "Collate = True"},
         {"SweepFactors = ChannelStrength", "SweepFactors = ChannelInfidelity, FaultCount, CircuitDiagrams(1)"}});
    const int status = RunFaultSim(config);
    ASSERT_EQ(status, EXIT_SUCCESS) << ReadRunLog();
    const auto log = ReadRunLog();
    EXPECT_EQ(log.find("ERROR:"), std::string::npos);
    EXPECT_EQ(log.find("EXCEPTION:"), std::string::npos);
    EXPECT_EQ(log.find("Warning:"), std::string::npos);
    if (std::filesystem::exists(testDir / "Results")) {
      for (const auto& entry : std::filesystem::recursive_directory_iterator(testDir / "Results")) {
        EXPECT_FALSE(entry.is_regular_file()) << entry.path();
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Supported decoder selection does not hide a logical compilation failure.
////////////////////////////////////////////////////////////
TEST_F(MainTest, SupportedDecoderDoesNotSuppressCircuitErrors) {
  const auto config = WriteExecutionConfig("bad_circuit.ini", true, false, true);
  ReplaceConfigEntries(
      config,
      {{"Encodings = None", "Encodings = RepetitionCode(Z|3)"},
       {"CircuitLayouts = Memory(+X)", "CircuitLayouts = BellPair(Phi+)"}});
  EXPECT_EQ(RunFaultSim(config), EXIT_FAILURE);
  EXPECT_NE(ReadRunLog().find("EXCEPTION:"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief The CLI executes nonunitary StateVector configurations.
////////////////////////////////////////////////////////////
TEST_F(MainTest, StateVectorAmplitudeDampingWritesTrialStatistics) {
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
/// @brief A CLI channel diagnostic writes nonempty Portable Network Graphics (PNG) images with valid signatures.
////////////////////////////////////////////////////////////
TEST_F(MainTest, ValidVisualizationExitsWithSuccess) {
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
