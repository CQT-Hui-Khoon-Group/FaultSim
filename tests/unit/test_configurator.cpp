////////////////////////////////////////////////////////////
/// @file test_configurator.cpp
/// @brief Tests for configuration management in FaultSim
///
/// Covers initialization (INI) file and command-line interface (CLI) parsing and validation of Configurator settings,
/// shipped example configurations, and missing or empty configuration files.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <sstream>
#include <test_paths.hpp>
#include <tuple>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @class ConfiguratorTest
/// @brief Fixture that provides a temporary directory for configuration files; teardown removes it and restores the
///        shared test path globals.
////////////////////////////////////////////////////////////
class ConfiguratorTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initializes the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      testDir = GetTestScratchPath() / "FaultSimConfiguratorTest";
      std::filesystem::create_directories(testDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Releases per-test fixtures and restores the saved test environment.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      std::filesystem::remove_all(testDir);
      ApplyTestPathRedirects();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Directory holding per-test fixture files.
    ////////////////////////////////////////////////////////////
    std::filesystem::path testDir;
};

////////////////////////////////////////////////////////////
/// @brief Configuration files shipped in the repository's Configs folder.
////////////////////////////////////////////////////////////
const std::vector<std::string> SHIPPED_CONFIGURATION_FILES =
    {"CliNR.ini", "Default.ini", "NoiseAnalysis.ini", "SteaneCode.ini", "SteaneCodeSS.ini", "SteaneCodeSV.ini"};

////////////////////////////////////////////////////////////
/// @brief Builds a valid configuration that sets only the required keys and the test directories.
///
/// @param codeSimLines Lines appended to [CodeSim], each ending in a newline.
/// @param dataProcessingLines Lines appended to [DataProcessing], each ending in a newline.
/// @param generalLines Lines of the closing [General] section, each ending in a newline.
/// @return The configuration text.
////////////////////////////////////////////////////////////
static std::string TestConfiguratorText(
    const std::string& codeSimLines,
    const std::string& dataProcessingLines,
    const std::string& generalLines) {
  std::ostringstream text;
  text << "[CodeInit]\nCircuitLayouts = Memory(+X)\nEncodings = None\nNoises = Depolarizing\nDecoders = Native\n"
       << "LogicalMetric = Infidelity\nPhysicalMetric = ChannelInfidelity(WRST)\n"
       << "[CodeSim]\nBatchSize = 10\nConvergenceThreshold = 0.1\nMinPhysicalMetric = 1e-4\n"
       << "MaxPhysicalMetric = 1e-3\nResolution = 2\n"
       << codeSimLines << "[DataProcessing]\nSweepFactors = ChannelInfidelity\nConfidenceLevel = 95\n"
       << "ResultsDirectory = " << GetTestResultsPath().string() << '\n'
       << "DataDirectory = " << GetTestDataPath().string() << '\n'
       << "LogsDirectory = " << GetTestLoggingPath().string() << '\n'
       << dataProcessingLines << "[General]\n"
       << generalLines;
  return text.str();
}

////////////////////////////////////////////////////////////
/// @brief Replaces the first occurrence of a text, failing the test when it is missing.
///
/// @param text Text to edit.
/// @param from Text to replace.
/// @param to Replacement text.
/// @return The edited text.
////////////////////////////////////////////////////////////
static std::string TestConfiguratorReplace(std::string text, const std::string& from, const std::string& to) {
  const auto position = text.find(from);
  if (position == std::string::npos) {
    ADD_FAILURE() << "Missing configuration text: " << from;
    return text;
  }
  return text.replace(position, from.size(), to);
}

////////////////////////////////////////////////////////////
/// @brief Writes a configuration file and loads it as the only command-line argument.
///
/// @param path File to write.
/// @param text Configuration text.
/// @return The loaded configuration.
////////////////////////////////////////////////////////////
static Configurator TestConfiguratorLoad(const std::filesystem::path& path, const std::string& text) {
  {
    std::ofstream output(path);
    output << text;
  }
  const std::string pathText = path.string();
  const char* argv[] = {"FaultSim", pathText.c_str()};
  return Configurator(2, const_cast<char**>(argv));
}

////////////////////////////////////////////////////////////
/// @brief Writes a configuration file, loads it, and returns the std::invalid_argument message it raises.
///
/// @param path File to write.
/// @param text Configuration text.
/// @return The exception message, or empty text after recording a test failure when loading succeeds.
////////////////////////////////////////////////////////////
static std::string TestConfiguratorLoadError(const std::filesystem::path& path, const std::string& text) {
  try {
    (void)TestConfiguratorLoad(path, text);
  } catch (const std::invalid_argument& error) {
    return error.what();
  }
  ADD_FAILURE() << "Configurator accepted:\n" << text;
  return "";
}

////////////////////////////////////////////////////////////
/// @brief Diagram counts accept non-negative integers through INI and CLI, rejecting malformed values.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, CircuitDiagramSweepCounts) {
  const auto iniPath = testDir / "diagram_count.ini";
  const auto WriteConfig = [&](const std::string& sweep) {
    std::ofstream ini(iniPath);
    ini << "[CodeInit]\nCircuitLayouts = Memory(+X)\nEncodings = None\n"
        << "Noises = Depolarizing\nDecoders = Native\nSimulators = StabilizerState\n"
        << "LogicalMetric = Infidelity\nPhysicalMetric = ChannelInfidelity(WRST)\n"
        << "[CodeSim]\nBatchSize = 10\nConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-4\nMaxPhysicalMetric = 1e-3\nResolution = 2\n"
        << "[DataProcessing]\nSweepFactors = " << sweep << "\nConfidenceLevel = 95\n"
        << "Simulate = False\nCollate = False\nVisualize = False\n"
        << "ResultsDirectory = " << GetTestResultsPath().string() << '\n'
        << "DataDirectory = " << GetTestDataPath().string() << '\n'
        << "LogsDirectory = " << GetTestLoggingPath().string() << '\n';
  };
  const std::string filename = iniPath.string();
  const char* argv[] = {"FaultSim", filename.c_str()};
  for (const auto* sweep :
       {"CircuitDiagrams",
        "CircuitDiagrams(10)",
        "CircuitDiagrams(0)",
        "CircuitDiagrams(2)",
        "CircuitDiagrams( 3 )",
        "ChannelInfidelity,CircuitDiagrams(4)"}) {
    SCOPED_TRACE(sweep);
    WriteConfig(sweep);
    EXPECT_NO_THROW(Configurator(2, const_cast<char**>(argv)));
  }
  for (const auto* sweep :
       {"CircuitDiagrams()",
        "CircuitDiagrams(-1)",
        "CircuitDiagrams(1.5)",
        "CircuitDiagrams(two)",
        "CircuitDiagrams(2x)",
        "CircuitDiagrams(1,2)",
        "CircuitDiagrams((2))",
        "CircuitDiagrams(2",
        "CircuitDiagrams(99999999999999999999999999)"}) {
    SCOPED_TRACE(sweep);
    WriteConfig(sweep);
    EXPECT_THROW(Configurator(2, const_cast<char**>(argv)), std::invalid_argument);
  }
  WriteConfig("CircuitDiagrams(2)");
  const char* overrideArgv[] = {"FaultSim", filename.c_str(), "-sf", "CircuitDiagrams(7)"};
  const Configurator overridden(4, const_cast<char**>(overrideArgv));
  EXPECT_EQ(overridden.sweepFactors, std::vector<std::string>{"CircuitDiagrams(7)"});
  const char* invalidArgv[] = {"FaultSim", filename.c_str(), "-sf", "CircuitDiagrams(-2)"};
  EXPECT_THROW(Configurator(4, const_cast<char**>(invalidArgv)), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Verifies Portable Network Graphics (PNG) and light-theme defaults, explicit themes, and INI/CLI extension
///        precedence.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, PlotExtensionAndDarkModeSettings) {
  const auto iniPath = testDir / "plot_extension.ini";
  {
    std::ofstream ini(iniPath);
    ini << "[CodeInit]\nCircuitLayouts = Memory(+X)\nEncodings = None\n"
        << "Noises = Depolarizing\nDecoders = Native\nSimulators = StabilizerState\n"
        << "LogicalMetric = Infidelity\nPhysicalMetric = ChannelInfidelity(WRST)\n"
        << "[CodeSim]\nBatchSize = 10\nConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-4\nMaxPhysicalMetric = 1e-3\nResolution = 2\n"
        << "[DataProcessing]\nSweepFactors = ChannelInfidelity\nConfidenceLevel = 95\n"
        << "Simulate = False\nCollate = False\nVisualize = False\n"
        << "ResultsDirectory = " << GetTestResultsPath().string() << '\n'
        << "DataDirectory = " << GetTestDataPath().string() << '\n'
        << "LogsDirectory = " << GetTestLoggingPath().string() << '\n';
  }
  const std::string filename = iniPath.string();
  const char* argv[] = {"FaultSim", filename.c_str()};
  const Configurator defaults(2, const_cast<char**>(argv));
  EXPECT_EQ(defaults.plotExtension, "png");
  EXPECT_FALSE(defaults.darkMode);
  {
    std::ofstream ini(iniPath, std::ios::app);
    ini << "PlotExtension = svg\nDarkMode = True\n";
  }
  const Configurator configured(2, const_cast<char**>(argv));
  EXPECT_EQ(configured.plotExtension, "svg");
  EXPECT_TRUE(configured.darkMode);
  const char* overrideArgv[] = {"FaultSim", filename.c_str(), "-pe", "pdf"};
  const Configurator overridden(4, const_cast<char**>(overrideArgv));
  EXPECT_EQ(overridden.plotExtension, "pdf");
  {
    std::ifstream input(iniPath);
    std::string contents(std::istreambuf_iterator<char>(input), {});
    const auto setting = contents.find("DarkMode = True");
    ASSERT_NE(setting, std::string::npos);
    contents.replace(setting, std::string("DarkMode = True").size(), "DarkMode = False");
    std::ofstream ini(iniPath);
    ini << contents;
  }
  const Configurator light(2, const_cast<char**>(argv));
  EXPECT_FALSE(light.darkMode);
}

////////////////////////////////////////////////////////////
/// @brief Estimator lists are case-insensitive, trimmed and deduplicated in order; unknown values are rejected.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, EstimatorListParsing) {
  const std::filesystem::path iniPath = testDir / "ris_estimators.ini";
  std::ofstream ini(iniPath);
  ini << "[CodeInit]\n"
      << "CircuitLayouts = Memory(+X)\n"
      << "LogicalMetric = Infidelity\n"
      << "PhysicalMetric = ChannelInfidelity(WRST)\n"
      << "Encodings = None\n"
      << "Noises = Depolarizing\n"
      << "Decoders = Native\n"
      << "Simulators = StabilizerState\n"
      << "\n[CodeSim]\n"
      << "BatchSize = 10\n"
      << "ConvergenceThreshold = 0.1\n"
      << "MinPhysicalMetric = 1e-4\n"
      << "MaxPhysicalMetric = 1e-2\n"
      << "Resolution = 3\n"
      << "\n[DataProcessing]\n"
      << "SweepFactors = ChannelInfidelity\n"
      << "ResultsDirectory = " << GetTestResultsPath().string() << '\n'
      << "DataDirectory = " << GetTestDataPath().string() << '\n'
      << "LogsDirectory = " << GetTestLoggingPath().string() << '\n'
      << "Simulate = False\n"
      << "Collate = False\n"
      << "Visualize = False\n"
      << "ConfidenceLevel = 95\n"
      << "PlotExtension = png\n"
      << "CurveFitting = None\n"
      << "Estimator = is,  rIs , NIS, RIS\n";
  ini.close();

  const std::string iniPathString = iniPath.string();
  const char* argv[] = {"FaultSim", iniPathString.c_str()};
  const Configurator cfg(2, const_cast<char**>(argv));
  EXPECT_EQ(cfg.estimators, (std::vector<std::string>{"IS", "RIS", "NIS"}));

  std::ifstream validConfig(iniPath);
  std::stringstream invalidConfigText;
  invalidConfigText << validConfig.rdbuf();
  std::string invalidContents = invalidConfigText.str();
  const std::string validEstimatorLine = "Estimator = is,  rIs , NIS, RIS";
  ASSERT_NE(invalidContents.find(validEstimatorLine), std::string::npos);
  invalidContents.replace(invalidContents.find(validEstimatorLine), validEstimatorLine.size(), "Estimator = UNKNOWN");
  const std::filesystem::path invalidIniPath = testDir / "invalid_estimator.ini";
  std::ofstream invalidIni(invalidIniPath);
  invalidIni << invalidContents;
  invalidIni.close();
  const std::string invalidIniPathString = invalidIniPath.string();
  const char* invalidArgv[] = {"FaultSim", invalidIniPathString.c_str()};
  EXPECT_THROW(Configurator(2, const_cast<char**>(invalidArgv)), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Verifies noise placement parsing and default.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, NoisePlacementParsingAndDefault) {
  EXPECT_EQ(ParseNoisePlacement("Before"), NoisePlacement::BEFORE);
  EXPECT_EQ(ParseNoisePlacement("  bEfOrE  "), NoisePlacement::BEFORE);
  EXPECT_EQ(ParseNoisePlacement("After"), NoisePlacement::AFTER);
  EXPECT_EQ(ParseNoisePlacement("\taFtEr\n"), NoisePlacement::AFTER);
  EXPECT_THROW(ParseNoisePlacement(""), std::invalid_argument);
  EXPECT_THROW(ParseNoisePlacement("During"), std::invalid_argument);
  EXPECT_THROW(ParseNoisePlacement("Be fore"), std::invalid_argument);
  EXPECT_EQ(NoisePlacementToString(NoisePlacement::BEFORE), "Before");
  EXPECT_EQ(NoisePlacementToString(NoisePlacement::AFTER), "After");

  const auto WriteIni = [this](const std::filesystem::path& iniPath, const std::string& placementLine) {
    std::ofstream ini(iniPath);
    ini << "[CodeInit]\n"
        << "CircuitLayouts = Memory(+X)\n"
        << "LogicalMetric = Infidelity\n"
        << "PhysicalMetric = ChannelInfidelity(WRST)\n"
        << "Encodings = None\n"
        << "Noises = Depolarizing\n"
        << placementLine << "Decoders = Native\n"
        << "Simulators = StabilizerState\n"
        << "\n[CodeSim]\n"
        << "BatchSize = 10\n"
        << "ConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-4\n"
        << "MaxPhysicalMetric = 1e-2\n"
        << "Resolution = 3\n"
        << "\n[DataProcessing]\n"
        << "SweepFactors = ChannelInfidelity\n"
        << "ResultsDirectory = " << GetTestResultsPath().string() << '\n'
        << "DataDirectory = " << GetTestDataPath().string() << '\n'
        << "LogsDirectory = " << GetTestLoggingPath().string() << '\n'
        << "Simulate = False\n"
        << "Collate = False\n"
        << "Visualize = False\n"
        << "ConfidenceLevel = 95\n"
        << "PlotExtension = png\n"
        << "CurveFitting = None\n"
        << "Estimator = NIS\n";
  };

  const std::filesystem::path omittedPath = testDir / "noise_placement_omitted.ini";
  WriteIni(omittedPath, "");
  const std::string omittedPathString = omittedPath.string();
  const char* omittedArgv[] = {"FaultSim", omittedPathString.c_str()};
  Configurator omittedCfg(2, const_cast<char**>(omittedArgv));
  EXPECT_EQ(omittedCfg.noisePlacement, NoisePlacement::AFTER);

  const std::filesystem::path beforePath = testDir / "noise_placement_before.ini";
  WriteIni(beforePath, "NoisePlacement =  bEfOrE  \n");
  const std::string beforePathString = beforePath.string();
  const char* beforeArgv[] = {"FaultSim", beforePathString.c_str()};
  Configurator beforeCfg(2, const_cast<char**>(beforeArgv));
  EXPECT_EQ(beforeCfg.noisePlacement, NoisePlacement::BEFORE);

  for (const std::string invalidValue : {"", "During"}) {
    const std::filesystem::path invalidPath =
        testDir / ("noise_placement_invalid_" + SanitizeFilenameToken(invalidValue) + ".ini");
    WriteIni(invalidPath, "NoisePlacement = " + invalidValue + "\n");
    const std::string invalidPathString = invalidPath.string();
    const char* invalidArgv[] = {"FaultSim", invalidPathString.c_str()};
    EXPECT_THROW(Configurator(2, const_cast<char**>(invalidArgv)), std::invalid_argument);
  }
}

////////////////////////////////////////////////////////////
/// @brief Decomposition approximation tolerance defaults to zero and validates its domain.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, DecompositionApproximationToleranceParsing) {
  const auto WriteIni = [this](const std::filesystem::path& iniPath, const std::string& toleranceLine) {
    std::ofstream ini(iniPath);
    ini << "[CodeInit]\n"
        << "CircuitLayouts = Memory(+X)\n"
        << "LogicalMetric = Infidelity\n"
        << "PhysicalMetric = ChannelInfidelity(WRST)\n"
        << "Encodings = None\n"
        << "Noises = Depolarizing\n"
        << "Decoders = Native\n"
        << "Simulators = StabilizerState\n"
        << "\n[CodeSim]\n"
        << "BatchSize = 10\n"
        << toleranceLine << "ConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-4\n"
        << "MaxPhysicalMetric = 1e-2\n"
        << "Resolution = 3\n"
        << "\n[DataProcessing]\n"
        << "SweepFactors = ChannelInfidelity\n"
        << "ResultsDirectory = " << GetTestResultsPath().string() << '\n'
        << "DataDirectory = " << GetTestDataPath().string() << '\n'
        << "LogsDirectory = " << GetTestLoggingPath().string() << '\n'
        << "Simulate = False\n"
        << "Collate = False\n"
        << "Visualize = False\n"
        << "ConfidenceLevel = 95\n"
        << "PlotExtension = png\n"
        << "CurveFitting = None\n"
        << "Estimator = NIS\n";
  };

  for (const auto& [suffix, line, expected] : std::vector<std::tuple<std::string, std::string, double>>{
           {"missing", "", 0.0},
           {"zero", "DecompositionApproximationTolerance = 0\n", 0.0},
           {"positive", "DecompositionApproximationTolerance = 0.05\n", 0.05}}) {
    const auto iniPath = testDir / ("decomposition_tolerance_" + suffix + ".ini");
    WriteIni(iniPath, line);
    const std::string iniPathString = iniPath.string();
    const char* argv[] = {"FaultSim", iniPathString.c_str()};
    Configurator cfg(2, const_cast<char**>(argv));
    EXPECT_DOUBLE_EQ(cfg.decompositionApproximationTolerance, expected);
  }

  for (const auto& [suffix, value] : std::vector<std::pair<std::string, std::string>>{
           {"negative", "-0.01"}, {"large", "1.01"}, {"nan", "nan"}, {"infinite", "inf"}}) {
    const auto iniPath = testDir / ("invalid_decomposition_tolerance_" + suffix + ".ini");
    SCOPED_TRACE(suffix);
    WriteIni(iniPath, "DecompositionApproximationTolerance = " + value + "\n");
    const std::string iniPathString = iniPath.string();
    const char* argv[] = {"FaultSim", iniPathString.c_str()};
    EXPECT_THROW(Configurator(2, const_cast<char**>(argv)), std::invalid_argument);
  }
}

////////////////////////////////////////////////////////////
/// @brief MaxWorkers defaults to 0 (automatic), accepts a positive bound and rejects anything else.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, MaxWorkersParsing) {
  const auto WriteIni = [this](const std::filesystem::path& iniPath, const std::string& generalLine) {
    std::ofstream ini(iniPath);
    ini << "[CodeInit]\n"
        << "CircuitLayouts = Memory(+X)\n"
        << "LogicalMetric = Infidelity\n"
        << "PhysicalMetric = ChannelInfidelity(WRST)\n"
        << "Encodings = None\n"
        << "Noises = Depolarizing\n"
        << "Decoders = Native\n"
        << "Simulators = StabilizerState\n"
        << "\n[CodeSim]\n"
        << "BatchSize = 10\n"
        << "ConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-4\n"
        << "MaxPhysicalMetric = 1e-2\n"
        << "Resolution = 3\n"
        << "\n[DataProcessing]\n"
        << "SweepFactors = ChannelInfidelity\n"
        << "ResultsDirectory = " << GetTestResultsPath().string() << '\n'
        << "DataDirectory = " << GetTestDataPath().string() << '\n'
        << "LogsDirectory = " << GetTestLoggingPath().string() << '\n'
        << "Simulate = False\n"
        << "Collate = False\n"
        << "Visualize = False\n"
        << "ConfidenceLevel = 95\n"
        << "PlotExtension = png\n"
        << "CurveFitting = None\n"
        << "Estimator = NIS\n"
        << "\n[General]\n"
        << generalLine;
  };

  for (const auto& [suffix, line, expected] : std::vector<std::tuple<std::string, std::string, std::size_t>>{
           {"missing", "", 0}, {"zero", "MaxWorkers = 0\n", 0}, {"positive", "MaxWorkers = 6\n", 6}}) {
    SCOPED_TRACE(suffix);
    const auto iniPath = testDir / ("max_workers_" + suffix + ".ini");
    WriteIni(iniPath, line);
    const std::string iniPathString = iniPath.string();
    const char* argv[] = {"FaultSim", iniPathString.c_str()};
    Configurator cfg(2, const_cast<char**>(argv));
    EXPECT_EQ(cfg.maxWorkers, expected);
  }

  for (const auto& [suffix, value] :
       std::vector<std::pair<std::string, std::string>>{{"negative", "-2"}, {"text", "many"}, {"fraction", "1.5"}}) {
    SCOPED_TRACE(suffix);
    const auto iniPath = testDir / ("invalid_max_workers_" + suffix + ".ini");
    WriteIni(iniPath, "MaxWorkers = " + value + "\n");
    const std::string iniPathString = iniPath.string();
    const char* argv[] = {"FaultSim", iniPathString.c_str()};
    EXPECT_THROW(Configurator(2, const_cast<char**>(argv)), std::invalid_argument);
  }
}

////////////////////////////////////////////////////////////
/// @brief Absent optional keys keep their defaults, absent directory keys keep the current data, results and
///        logging paths, and an absent ConvergenceThreshold or ConfidenceLevel throws.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, MissingKeysUseOwnDefaults) {
  const auto WriteIni =
      [](const std::filesystem::path& iniPath, bool withThreshold, bool withConfidence, bool withDirectories = true) {
        std::ofstream ini(iniPath);
        ini << "[CodeInit]\n"
            << "CircuitLayouts = Memory(+X)\n"
            << "LogicalMetric = Infidelity\n"
            << "PhysicalMetric = ChannelInfidelity(WRST)\n"
            << "Encodings = None\n"
            << "Noises = Depolarizing\n"
            << "Decoders = Native\n"
            << "\n[CodeSim]\n"
            << "BatchSize = 10\n"
            << (withThreshold ? "ConvergenceThreshold = 0.1\n" : "") << "MinPhysicalMetric = 1e-4\n"
            << "MaxPhysicalMetric = 1e-2\n"
            << "Resolution = 3\n"
            << "UseFaultCountRange = True\n"
            << "\n[DataProcessing]\n"
            << "SweepFactors = ChannelInfidelity\n"
            << (withDirectories ? "ResultsDirectory = " + GetTestResultsPath().string() + "\n" : "")
            << (withDirectories ? "DataDirectory = " + GetTestDataPath().string() + "\n" : "")
            << (withDirectories ? "LogsDirectory = " + GetTestLoggingPath().string() + "\n" : "")
            << (withConfidence ? "ConfidenceLevel = 95\n" : "") << "\n[General]\n"
            << "QuickSimulation = True\n";
      };

  const auto iniPath = testDir / "missing_switches.ini";
  WriteIni(iniPath, true, true);
  const std::string iniPathString = iniPath.string();
  const char* argv[] = {"FaultSim", iniPathString.c_str()};
  const Configurator cfg(2, const_cast<char**>(argv));
  EXPECT_FALSE(cfg.simulate);
  EXPECT_FALSE(cfg.collate);
  EXPECT_FALSE(cfg.forceCollation);
  EXPECT_FALSE(cfg.visualize);
  EXPECT_FALSE(cfg.quiet);
  EXPECT_FALSE(cfg.verbose);
  EXPECT_TRUE(cfg.quickSimulation);
  EXPECT_FALSE(cfg.parallel);
  EXPECT_EQ(cfg.maxWorkers, 0u);
  EXPECT_FALSE(RESET_CACHE);
  EXPECT_TRUE(CLEAR_DATA_TARGETS.empty());
  EXPECT_EQ(cfg.simulators, std::vector<std::string>{"StabilizerState"});
  EXPECT_EQ(cfg.noisePlacement, NoisePlacement::AFTER);
  EXPECT_DOUBLE_EQ(cfg.decompositionApproximationTolerance, 0.0);
  EXPECT_TRUE(cfg.useRejectionSampling);
  EXPECT_DOUBLE_EQ(cfg.minimumRejectionAcceptance, 0.85);
  EXPECT_EQ(cfg.maxAttemptsPerTrial, 100u);
  EXPECT_TRUE(cfg.interpolateFaultCounts);
  EXPECT_TRUE(cfg.useFaultCountRange);
  EXPECT_EQ(cfg.minFaultCount, 1u);
  EXPECT_EQ(cfg.maxFaultCount, 100u);
  EXPECT_DOUBLE_EQ(cfg.minLogicalView, 0.0);
  EXPECT_DOUBLE_EQ(cfg.maxLogicalView, 1.0);
  EXPECT_DOUBLE_EQ(cfg.minPhysicalView, cfg.minPhysicalMetric);
  EXPECT_DOUBLE_EQ(cfg.maxPhysicalView, cfg.maxPhysicalMetric);
  EXPECT_TRUE(cfg.metricAxisLogScale);
  EXPECT_FALSE(cfg.sweptAxisLogScale);
  EXPECT_TRUE(cfg.displayShadedUncertainty);
  EXPECT_FALSE(cfg.displayLinearReference);
  EXPECT_FALSE(cfg.darkMode);
  EXPECT_EQ(cfg.plotExtension, "png");
  EXPECT_EQ(cfg.curveFittingMode, "Hill");
  EXPECT_EQ(cfg.estimators, std::vector<std::string>{"NIS"});

  const auto previousDataPath = DATA_PATH;
  const auto previousResultsPath = RESULTS_PATH;
  const auto previousLoggingPath = LOGGING_PATH;
  const auto noDirectoriesPath = testDir / "missing_directories.ini";
  WriteIni(noDirectoriesPath, true, true, false);
  const std::string noDirectoriesPathString = noDirectoriesPath.string();
  const char* noDirectoriesArgv[] = {"FaultSim", noDirectoriesPathString.c_str()};
  const Configurator noDirectories(2, const_cast<char**>(noDirectoriesArgv));
  EXPECT_EQ(noDirectories.dataDir, previousDataPath.string());
  EXPECT_EQ(noDirectories.resultsDir, previousResultsPath.string());
  EXPECT_EQ(noDirectories.loggingDir, previousLoggingPath.string());
  EXPECT_EQ(DATA_PATH, previousDataPath);
  EXPECT_EQ(RESULTS_PATH, previousResultsPath);
  EXPECT_EQ(LOGGING_PATH, previousLoggingPath);

  for (const auto& [suffix, withThreshold, withConfidence] :
       std::vector<std::tuple<std::string, bool, bool>>{{"threshold", false, true}, {"confidence", true, false}}) {
    SCOPED_TRACE(suffix);
    const auto missingPath = testDir / ("missing_" + suffix + ".ini");
    WriteIni(missingPath, withThreshold, withConfidence);
    const std::string missingPathString = missingPath.string();
    const char* missingArgv[] = {"FaultSim", missingPathString.c_str()};
    EXPECT_THROW(Configurator(2, const_cast<char**>(missingArgv)), std::invalid_argument);
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies shipped ini examples declare after noise placement.
///
/// Reads the copies the build places in Testing/Fixtures/Configs.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, ShippedIniExamplesDeclareAfterNoisePlacement) {
  const auto configsDirectory = GetTestFixturesPath() / "Configs";
  for (const auto& filename : SHIPPED_CONFIGURATION_FILES) {
    const std::filesystem::path configPath = configsDirectory / filename;
    ASSERT_TRUE(std::filesystem::exists(configPath)) << configPath;
    std::ifstream input(configPath);
    ASSERT_TRUE(input.is_open()) << configPath;
    std::stringstream contents;
    contents << input.rdbuf();
    EXPECT_NE(contents.str().find("NoisePlacement = After"), std::string::npos) << configPath;
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies logical and physical metrics parse and canonicalize.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, LogicalAndPhysicalMetricsParseAndCanonicalize) {
  const auto WriteIni =
      [this](
          const std::filesystem::path& iniPath, const std::string& logicalMetric, const std::string& physicalMetric) {
        std::ofstream ini(iniPath);
        ini << "[CodeInit]\n"
            << "CircuitLayouts = Memory(+X)\n"
            << "LogicalMetric = " << logicalMetric << "\n"
            << "PhysicalMetric = " << physicalMetric << "\n"
            << "Encodings = None\n"
            << "Noises = Depolarizing\n"
            << "Decoders = Native\n"
            << "Simulators = StabilizerState\n"
            << "\n[CodeSim]\n"
            << "BatchSize = 10\n"
            << "ConvergenceThreshold = 0.1\n"
            << "MinPhysicalMetric = 1e-4\n"
            << "MaxPhysicalMetric = 1e-2\n"
            << "Resolution = 3\n"
            << "\n[DataProcessing]\n"
            << "SweepFactors = ChannelInfidelity\n"
            << "ResultsDirectory = " << GetTestResultsPath().string() << '\n'
            << "DataDirectory = " << GetTestDataPath().string() << '\n'
            << "LogsDirectory = " << GetTestLoggingPath().string() << '\n'
            << "Simulate = False\n"
            << "Collate = False\n"
            << "Visualize = False\n"
            << "ConfidenceLevel = 95\n"
            << "PlotExtension = png\n"
            << "CurveFitting = None\n"
            << "Estimator = NIS\n";
      };

  const std::vector<std::string> logicalMetrics = {"Infidelity", "Fidelity"};
  const std::vector<std::pair<std::string, std::string>> physicalMetrics = {
      {"ChannelInfidelity", "ChannelInfidelity(WRST)"},
      {"ChannelInfidelity(WRST)", "ChannelInfidelity(WRST)"},
      {"ChannelInfidelity(AVG)", "ChannelInfidelity(AVG)"}};

  for (const auto& logicalMetric : logicalMetrics) {
    for (const auto& [physicalMetricInput, expectedPhysicalMetric] : physicalMetrics) {
      const std::filesystem::path iniPath =
          testDir / ("metrics_" + logicalMetric + "_" + SanitizeFilenameToken(physicalMetricInput) + ".ini");
      WriteIni(iniPath, logicalMetric, physicalMetricInput);
      const std::string iniPathStr = iniPath.string();
      const char* argv[] = {"FaultSim", iniPathStr.c_str()};
      Configurator cfg(2, const_cast<char**>(argv));

      EXPECT_EQ(cfg.logicalMetric, logicalMetric);
      EXPECT_EQ(cfg.physicalMetric, expectedPhysicalMetric);
      EXPECT_DOUBLE_EQ(cfg.minPhysicalMetric, 1e-4);
      EXPECT_DOUBLE_EQ(cfg.maxPhysicalMetric, 1e-2);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies invalid metric forms throw.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, InvalidMetricFormsThrow) {
  const auto WriteIni =
      [this](
          const std::filesystem::path& iniPath, const std::string& logicalMetric, const std::string& physicalMetric) {
        std::ofstream ini(iniPath);
        ini << "[CodeInit]\n"
            << "CircuitLayouts = Memory(+X)\n"
            << "LogicalMetric = " << logicalMetric << "\n"
            << "PhysicalMetric = " << physicalMetric << "\n"
            << "Encodings = None\n"
            << "Noises = Depolarizing\n"
            << "Decoders = Native\n"
            << "Simulators = StabilizerState\n"
            << "\n[CodeSim]\n"
            << "BatchSize = 10\n"
            << "ConvergenceThreshold = 0.1\n"
            << "MinPhysicalMetric = 1e-4\n"
            << "MaxPhysicalMetric = 1e-2\n"
            << "Resolution = 3\n"
            << "\n[DataProcessing]\n"
            << "SweepFactors = ChannelInfidelity\n"
            << "ResultsDirectory = " << GetTestResultsPath().string() << '\n'
            << "DataDirectory = " << GetTestDataPath().string() << '\n'
            << "LogsDirectory = " << GetTestLoggingPath().string() << '\n'
            << "Simulate = False\n"
            << "Collate = False\n"
            << "Visualize = False\n"
            << "ConfidenceLevel = 95\n"
            << "PlotExtension = png\n"
            << "CurveFitting = None\n"
            << "Estimator = NIS\n";
      };

  const std::vector<std::pair<std::string, std::string>> invalidConfigs = {
      {"LogicalInfidelity", "ChannelInfidelity(WRST)"},
      {"Infidelity", "ChannelInfidelity()"},
      {"Infidelity", "ChannelInfidelity( WRST )"},
      {"Infidelity", "ChannelInfidelity(WORST)"},
      {"Infidelity", "ChannelInfidelity(avg)"},
      {"Infidelity", "AVG"},
      {"Infidelity", "FaultProbability(WRST)"}};

  for (std::size_t index = 0; index < invalidConfigs.size(); ++index) {
    const auto& [logicalMetric, physicalMetric] = invalidConfigs[index];
    const std::filesystem::path iniPath = testDir / ("invalid_metrics_" + std::to_string(index) + ".ini");
    WriteIni(iniPath, logicalMetric, physicalMetric);
    const std::string iniPathStr = iniPath.string();
    const char* argv[] = {"FaultSim", iniPathStr.c_str()};
    EXPECT_THROW(Configurator(2, const_cast<char**>(argv)), std::invalid_argument);
  }
}

////////////////////////////////////////////////////////////
/// @brief Rejects missing and empty configurations; separately check a malformed text file's contents.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, MissingAndEmptyConfigurationFilesThrow) {
  std::filesystem::path nonExistentPath = testDir / "non_existent_config.txt";
  EXPECT_FALSE(std::filesystem::exists(nonExistentPath));
  const std::string nonExistentPathString = nonExistentPath.string();
  const char* nonExistentArgv[] = {"FaultSim", nonExistentPathString.c_str()};
  EXPECT_THROW(Configurator(2, const_cast<char**>(nonExistentArgv)), std::runtime_error);

  std::filesystem::path emptyConfigPath = testDir / "empty_config.txt";
  std::ofstream emptyFile(emptyConfigPath);
  emptyFile.close();

  std::ifstream emptyFileRead(emptyConfigPath);
  std::string emptyLine;
  std::getline(emptyFileRead, emptyLine);
  emptyFileRead.close();

  EXPECT_TRUE(emptyLine.empty());
  const std::string emptyConfigPathString = emptyConfigPath.string();
  const char* emptyConfigArgv[] = {"FaultSim", emptyConfigPathString.c_str()};
  EXPECT_THROW(Configurator(2, const_cast<char**>(emptyConfigArgv)), std::invalid_argument);

  std::filesystem::path malformedConfigPath = testDir / "malformed_config.txt";
  std::ofstream malformedFile(malformedConfigPath);
  malformedFile << "InvalidFormat\n";
  malformedFile.close();

  std::ifstream malformedFileRead(malformedConfigPath);
  std::string malformedLine;
  std::getline(malformedFileRead, malformedLine);
  malformedFileRead.close();

  EXPECT_FALSE(malformedLine.empty());
  EXPECT_TRUE(malformedLine.find("InvalidFormat") != std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verifies simulators INI and CLI parsing.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, SimulatorsIniAndCliParsing) {
  const std::filesystem::path iniPath = testDir / "simulators.ini";
  {
    std::ofstream ini(iniPath);
    ini << "[CodeInit]\n"
        << "CircuitLayouts = Memory(WRST)\n"
        << "LogicalMetric = Infidelity\n"
        << "PhysicalMetric = ChannelInfidelity(WRST)\n"
        << "Encodings = RotatedSurfaceCode(3)\n"
        << "Noises = Depolarizing\n"
        << "Decoders = MWPM\n"
        << "Simulators = StateVector, DensityMatrix\n"
        << "\n[CodeSim]\n"
        << "BatchSize = 1000\n"
        << "ConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-4\n"
        << "MaxPhysicalMetric = 1e-1\n"
        << "Resolution = 25\n"
        << "\n[DataProcessing]\n"
        << "SweepFactors = ChannelInfidelity\n"
        << "ResultsDirectory = " << GetTestResultsPath().string() << '\n'
        << "DataDirectory = " << GetTestDataPath().string() << '\n'
        << "LogsDirectory = " << GetTestLoggingPath().string() << '\n'
        << "Simulate = False\n"
        << "Collate = False\n"
        << "Visualize = False\n"
        << "ConfidenceLevel = 99\n"
        << "PlotExtension = png\n"
        << "CurveFitting = Hill\n"
        << "Estimator = NIS\n";
  }

  const std::string iniPathStr = iniPath.string();
  const char* argv[] = {"FaultSim", iniPathStr.c_str()};
  Configurator cfg(2, const_cast<char**>(argv));
  ASSERT_EQ(cfg.simulators.size(), 2u);
  EXPECT_EQ(cfg.simulators[0], "StateVector");
  EXPECT_EQ(cfg.simulators[1], "DensityMatrix");
  EXPECT_FALSE(cfg.displayLinearReference);

  const char* cliArgv[] = {"FaultSim", iniPathStr.c_str(), "-si", "StabilizerState", "StateVector"};
  Configurator cliCfg(5, const_cast<char**>(cliArgv));
  ASSERT_EQ(cliCfg.simulators.size(), 2u);
  EXPECT_EQ(cliCfg.simulators[0], "StabilizerState");
  EXPECT_EQ(cliCfg.simulators[1], "StateVector");
}

////////////////////////////////////////////////////////////
/// @brief Verifies force collation defaults INI and CLI parsing.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, ForceCollationDefaultsIniAndCliParsing) {
  const auto WriteIni =
      [this](
          const std::filesystem::path& iniPath, const std::string& forceCollationLine, const std::string& collateLine) {
        std::ofstream ini(iniPath);
        ini << "[CodeInit]\n"
            << "CircuitLayouts = Memory(+X)\n"
            << "LogicalMetric = Infidelity\n"
            << "PhysicalMetric = ChannelInfidelity(WRST)\n"
            << "Encodings = None\n"
            << "Noises = Depolarizing\n"
            << "Decoders = Native\n"
            << "Simulators = StabilizerState\n"
            << "\n[CodeSim]\n"
            << "BatchSize = 10\n"
            << "ConvergenceThreshold = 0.1\n"
            << "MinPhysicalMetric = 1e-4\n"
            << "MaxPhysicalMetric = 1e-2\n"
            << "Resolution = 3\n"
            << "\n[DataProcessing]\n"
            << "SweepFactors = ChannelInfidelity\n"
            << "ResultsDirectory = " << GetTestResultsPath().string() << '\n'
            << "DataDirectory = " << GetTestDataPath().string() << '\n'
            << "LogsDirectory = " << GetTestLoggingPath().string() << '\n'
            << "Simulate = False\n"
            << collateLine << forceCollationLine << "Visualize = False\n"
            << "ConfidenceLevel = 95\n"
            << "PlotExtension = png\n"
            << "CurveFitting = None\n"
            << "Estimator = NIS\n";
      };

  const std::filesystem::path omittedIniPath = testDir / "force_collation_omitted.ini";
  WriteIni(omittedIniPath, "", "Collate = False\n");
  const std::string omittedIniPathStr = omittedIniPath.string();
  const char* omittedArgv[] = {"FaultSim", omittedIniPathStr.c_str()};
  Configurator omittedCfg(2, const_cast<char**>(omittedArgv));
  EXPECT_FALSE(omittedCfg.forceCollation);
  EXPECT_FALSE(omittedCfg.collate);

  const std::filesystem::path iniTruePath = testDir / "force_collation_true.ini";
  WriteIni(iniTruePath, "ForceCollation = True\n", "Collate = False\n");
  const std::string iniTruePathStr = iniTruePath.string();
  const char* iniTrueArgv[] = {"FaultSim", iniTruePathStr.c_str()};
  Configurator iniTrueCfg(2, const_cast<char**>(iniTrueArgv));
  EXPECT_TRUE(iniTrueCfg.forceCollation);
  EXPECT_TRUE(iniTrueCfg.collate);

  const std::filesystem::path iniFalsePath = testDir / "force_collation_false_collate_true.ini";
  WriteIni(iniFalsePath, "ForceCollation = False\n", "Collate = True\n");
  const std::string iniFalsePathStr = iniFalsePath.string();
  const char* iniFalseArgv[] = {"FaultSim", iniFalsePathStr.c_str()};
  Configurator iniFalseCfg(2, const_cast<char**>(iniFalseArgv));
  EXPECT_FALSE(iniFalseCfg.forceCollation);
  EXPECT_TRUE(iniFalseCfg.collate);

  const std::filesystem::path cliOverridePath = testDir / "force_collation_cli.ini";
  WriteIni(cliOverridePath, "ForceCollation = False\n", "Collate = False\n");
  const std::string cliOverridePathStr = cliOverridePath.string();
  const char* cliArgv[] = {"FaultSim", cliOverridePathStr.c_str(), "--force-collation"};
  Configurator cliCfg(3, const_cast<char**>(cliArgv));
  EXPECT_TRUE(cliCfg.forceCollation);
  EXPECT_TRUE(cliCfg.collate);

  const char* shortCliArgv[] = {"FaultSim", cliOverridePathStr.c_str(), "-fco"};
  Configurator shortCliCfg(3, const_cast<char**>(shortCliArgv));
  EXPECT_TRUE(shortCliCfg.forceCollation);
  EXPECT_TRUE(shortCliCfg.collate);
}

////////////////////////////////////////////////////////////
/// @brief Verifies clear data INI and CLI parsing.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, ClearDataIniAndCliParsing) {
  const auto WriteIni = [this](const std::filesystem::path& iniPath, const std::string& clearDataLine) {
    std::ofstream ini(iniPath);
    ini << "[CodeInit]\n"
        << "CircuitLayouts = Memory(+X)\n"
        << "LogicalMetric = Infidelity\n"
        << "PhysicalMetric = ChannelInfidelity(WRST)\n"
        << "Encodings = None\n"
        << "Noises = Depolarizing\n"
        << "Decoders = Native\n"
        << "Simulators = StabilizerState\n"
        << "\n[CodeSim]\n"
        << "BatchSize = 10\n"
        << "ConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-4\n"
        << "MaxPhysicalMetric = 1e-2\n"
        << "Resolution = 3\n"
        << "UseRejectionSampling = True\n"
        << "InterpolateFaultCounts = True\n"
        << "UseFaultCountRange = False\n"
        << "MinFaultCount = 1\n"
        << "MaxFaultCount = 100\n"
        << "\n[DataProcessing]\n"
        << "SweepFactors = ChannelInfidelity\n"
        << "ResultsDirectory = " << GetTestResultsPath().string() << '\n'
        << "DataDirectory = " << GetTestDataPath().string() << '\n'
        << "LogsDirectory = " << GetTestLoggingPath().string() << '\n'
        << "Simulate = False\n"
        << "Collate = False\n"
        << "ForceCollation = False\n"
        << "Visualize = False\n"
        << "ConfidenceLevel = 95\n"
        << "PlotExtension = png\n"
        << "CurveFitting = None\n"
        << "Estimator = NIS\n"
        << "\n[General]\n"
        << "Quiet = True\n"
        << "Verbose = False\n"
        << "QuickSimulation = False\n"
        << "Parallel = False\n"
        << "ClearCache = False\n"
        << clearDataLine;
  };

  const auto priorTargets = CLEAR_DATA_TARGETS;
  const Logging priorLogging = LOGGING;

  const std::filesystem::path iniPath = testDir / "clear_data.ini";
  WriteIni(iniPath, "ClearData = Data,CliNR,Nonunitary(2|0)\n");
  const std::string iniPathStr = iniPath.string();
  const char* iniArgv[] = {"FaultSim", iniPathStr.c_str()};
  Configurator iniCfg(2, const_cast<char**>(iniArgv));
  (void)iniCfg;
  EXPECT_TRUE(CLEAR_DATA_TARGETS.contains("Data"));
  EXPECT_TRUE(CLEAR_DATA_TARGETS.contains("CliNR"));
  EXPECT_TRUE(CLEAR_DATA_TARGETS.contains("Nonunitary(2|0)"));

  const std::filesystem::path cliPath = testDir / "clear_data_cli.ini";
  WriteIni(cliPath, "ClearData = Data,CliNR\n");
  const std::string cliPathStr = cliPath.string();
  const char* cliArgv[] = {"FaultSim", cliPathStr.c_str(), "--clear-data", "Channel"};
  Configurator cliCfg(4, const_cast<char**>(cliArgv));
  (void)cliCfg;
  EXPECT_EQ(CLEAR_DATA_TARGETS.size(), 1u);
  EXPECT_TRUE(CLEAR_DATA_TARGETS.contains("Channel"));

  const std::filesystem::path invalidPath = testDir / "clear_data_invalid.ini";
  WriteIni(invalidPath, "ClearData = memory\n");
  const std::string invalidPathStr = invalidPath.string();
  const char* invalidArgv[] = {"FaultSim", invalidPathStr.c_str()};
  EXPECT_THROW(Configurator(2, const_cast<char**>(invalidArgv)), std::invalid_argument);

  CLEAR_DATA_TARGETS = priorTargets;
  LOGGING = priorLogging;
}

////////////////////////////////////////////////////////////
/// @brief CodeSim sampling and fault-count flags parse from INI.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, CodeSimSamplingFlagsParseFromIni) {
  const std::filesystem::path iniPath = testDir / "codesim_sampling_flags.ini";
  {
    std::ofstream ini(iniPath);
    ini << "[CodeInit]\n"
        << "CircuitLayouts = Memory(WRST)\n"
        << "LogicalMetric = Infidelity\n"
        << "PhysicalMetric = ChannelInfidelity(WRST)\n"
        << "Encodings = None\n"
        << "Noises = Depolarizing\n"
        << "Decoders = Native\n"
        << "Simulators = StabilizerState\n"
        << "\n[CodeSim]\n"
        << "BatchSize = 10\n"
        << "ConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-4\n"
        << "MaxPhysicalMetric = 1e-2\n"
        << "Resolution = 3\n"
        << "UseRejectionSampling = False\n"
        << "MinimumRejectionAcceptance = 0.9\n"
        << "InterpolateFaultCounts = False\n"
        << "UseFaultCountRange = True\n"
        << "MinFaultCount = 2\n"
        << "MaxFaultCount = 7\n"
        << "\n[DataProcessing]\n"
        << "SweepFactors = ChannelInfidelity\n"
        << "ResultsDirectory = " << GetTestResultsPath().string() << '\n'
        << "DataDirectory = " << GetTestDataPath().string() << '\n'
        << "LogsDirectory = " << GetTestLoggingPath().string() << '\n'
        << "Simulate = False\n"
        << "Collate = False\n"
        << "Visualize = False\n"
        << "ConfidenceLevel = 95\n"
        << "MinLogicalView = 1e-5\n"
        << "MaxLogicalView = 1e-3\n"
        << "MinPhysicalView = 2e-5\n"
        << "MaxPhysicalView = 2e-3\n"
        << "DisplayLinearReference = True\n"
        << "PlotExtension = png\n"
        << "CurveFitting = Hill\n"
        << "Estimator = NIS\n";
  }

  const std::string iniPathStr = iniPath.string();
  const char* argv[] = {"FaultSim", iniPathStr.c_str()};
  Configurator cfg(2, const_cast<char**>(argv));

  EXPECT_FALSE(cfg.useRejectionSampling);
  EXPECT_DOUBLE_EQ(cfg.minimumRejectionAcceptance, 0.9);
  EXPECT_FALSE(cfg.interpolateFaultCounts);
  EXPECT_TRUE(cfg.useFaultCountRange);
  EXPECT_EQ(cfg.minFaultCount, 2);
  EXPECT_EQ(cfg.maxFaultCount, 7);
  EXPECT_DOUBLE_EQ(cfg.minLogicalView, 1e-5);
  EXPECT_DOUBLE_EQ(cfg.maxLogicalView, 1e-3);
  EXPECT_DOUBLE_EQ(cfg.minPhysicalView, 2e-5);
  EXPECT_DOUBLE_EQ(cfg.maxPhysicalView, 2e-3);
  EXPECT_TRUE(cfg.displayLinearReference);
}

////////////////////////////////////////////////////////////
/// @brief `;` and `#` comments, on their own lines or after a value and even when they contain `=`, do not change the
///        values read.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, InlineAndFullLineCommentsAreIgnored) {
  const std::string text = TestConfiguratorText(
      "; Semicolon comment = 3\n# Hash comment = 3\nUseFaultCountRange = True ; note\nMinFaultCount = 2 # note = 3\n",
      "  # Indented comment\nSimulate = True # note\nCollate = yes;note\nPlotExtension = svg # note\n",
      "Parallel = 1 ; note = 0\n");
  const Configurator cfg = TestConfiguratorLoad(testDir / "comments.ini", text);
  EXPECT_TRUE(cfg.useFaultCountRange);
  EXPECT_EQ(cfg.minFaultCount, 2u);
  EXPECT_TRUE(cfg.simulate);
  EXPECT_TRUE(cfg.collate);
  EXPECT_EQ(cfg.plotExtension, "svg");
  EXPECT_TRUE(cfg.parallel);
}

////////////////////////////////////////////////////////////
/// @brief List entries that resolve to the same identifier are kept once, in the order first given.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, EquivalentListEntriesCollapse) {
  std::string text = TestConfiguratorText("", "", "");
  text =
      TestConfiguratorReplace(text, "Encodings = None\n", "Encodings = RepetitionCode(Z|3), RepetitionCode(Z|3|3)\n");
  text =
      TestConfiguratorReplace(text, "Noises = Depolarizing\n", "Noises = Depolarizing, Depolarizing[CircuitLevel]\n");
  text = TestConfiguratorReplace(text, "Decoders = Native\n", "Decoders = Native, None, MWPM, MWPM(Adaptive)\n");
  const Configurator cfg = TestConfiguratorLoad(testDir / "collapse.ini", text);
  EXPECT_EQ(cfg.encodings, std::vector<std::string>{"RepetitionCode(Z|3)"});
  EXPECT_EQ(cfg.noises, std::vector<std::string>{"Depolarizing"});
  EXPECT_EQ(cfg.decoders, (std::vector<std::string>{"Native", "MWPM"}));
  EXPECT_EQ(Decoding({"Native", "None", "MWPM"}).GetDecoderIdentifiers().size(), 2u);
}

////////////////////////////////////////////////////////////
/// @brief A comment after a section header is ignored, and an empty directory value uses the default folder name.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, SectionHeaderCommentsAndEmptyDirectoriesUseDefaults) {
  std::string text = TestConfiguratorText("", "", "");
  text = TestConfiguratorReplace(text, "[CodeSim]\n", "[CodeSim] # simulation settings\n");
  text = TestConfiguratorReplace(text, "DataDirectory = " + GetTestDataPath().string() + "\n", "DataDirectory =\n");
  text = TestConfiguratorReplace(
      text, "LogsDirectory = " + GetTestLoggingPath().string() + "\n", "LogsDirectory =   ; none\n");
  const Configurator cfg = TestConfiguratorLoad(testDir / "section_comment_defaults.ini", text);
  EXPECT_EQ(cfg.batchSize, 10u);
  EXPECT_EQ(cfg.dataDir, DEFAULT_DATA_DIRECTORY);
  EXPECT_EQ(cfg.loggingDir, DEFAULT_LOGGING_DIRECTORY);
  EXPECT_EQ(std::string(DEFAULT_LOGGING_DIRECTORY), "Logs");
  EXPECT_EQ(cfg.resultsDir, GetTestResultsPath().string());
}

////////////////////////////////////////////////////////////
/// @brief Boolean keys read true, yes and 1 as true and false, no and 0 as false in any letter case; other values,
///        including an empty one, throw with a message naming the key.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, BooleanWordsIgnoreLetterCase) {
  const auto iniPath = testDir / "boolean.ini";
  for (const auto& [word, expected] : std::vector<std::pair<std::string, bool>>{
           {"true", true},
           {"TRUE", true},
           {"Yes", true},
           {"YES", true},
           {"1", true},
           {"false", false},
           {"FALSE", false},
           {"No", false},
           {"nO", false},
           {"0", false}}) {
    SCOPED_TRACE(word);
    const Configurator cfg = TestConfiguratorLoad(
        iniPath, TestConfiguratorText("", "DarkMode = " + word + "\nDisplayLinearReference = " + word + "\n", ""));
    EXPECT_EQ(cfg.darkMode, expected);
    EXPECT_EQ(cfg.displayLinearReference, expected);
  }
  for (const std::string word : {"maybe", "2", "on", "t", "Truee", ""}) {
    SCOPED_TRACE(word);
    const std::string message =
        TestConfiguratorLoadError(iniPath, TestConfiguratorText("", "DarkMode = " + word + "\n", ""));
    EXPECT_NE(message.find("[DataProcessing] DarkMode"), std::string::npos) << message;
    EXPECT_NE(message.find(iniPath.string()), std::string::npos) << message;
  }
}

////////////////////////////////////////////////////////////
/// @brief Unknown keys, unknown sections (with or without keys) and keys before the first section header throw with a
///        message naming the file and the key or section.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, UnknownSectionsAndKeysThrow) {
  const auto iniPath = testDir / "unknown.ini";
  for (const auto& [text, expected] : std::vector<std::pair<std::string, std::string>>{
           {TestConfiguratorText("BatchSizes = 10\n", "", ""), "[CodeSim] BatchSizes"},
           {TestConfiguratorText("", "Simualte = True\n", ""), "[DataProcessing] Simualte"},
           {TestConfiguratorText("", "", "Parallel = False\n[Extra]\nParallel = True\n"), "[Extra]"},
           {TestConfiguratorText("", "", "[Extra]\n"), "[Extra]"},
           {TestConfiguratorText("", "", "[general]\nQuiet = False\n"), "[general]"},
           {"Stray = 1\n" + TestConfiguratorText("", "", ""), "Stray"}}) {
    SCOPED_TRACE(expected);
    const std::string message = TestConfiguratorLoadError(iniPath, text);
    EXPECT_NE(message.find(expected), std::string::npos) << message;
    EXPECT_NE(message.find(iniPath.string()), std::string::npos) << message;
  }
}

////////////////////////////////////////////////////////////
/// @brief A key given twice in one section, a repeated section header, an unclosed header and a line that is not a
///        Key = Value entry throw with a message naming the file and the offending key, section or line.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, DuplicateEntriesAndMalformedLinesThrow) {
  const auto iniPath = testDir / "duplicate.ini";
  for (const auto& [text, expected] : std::vector<std::pair<std::string, std::string>>{
           {TestConfiguratorText("", "Simulate = True\nSimulate = False\n", ""), "[DataProcessing] Simulate"},
           {TestConfiguratorText("", "", "Parallel = False\n[CodeSim]\nMaxFaultCount = 5\n"), "[CodeSim]"},
           {TestConfiguratorText("", "", "[Broken\n"), "[Broken"},
           {TestConfiguratorText("", "NotAnEntry\n", ""), "NotAnEntry"}}) {
    SCOPED_TRACE(expected);
    const std::string message = TestConfiguratorLoadError(iniPath, text);
    EXPECT_NE(message.find(expected), std::string::npos) << message;
    EXPECT_NE(message.find(iniPath.string()), std::string::npos) << message;
  }
}

////////////////////////////////////////////////////////////
/// @brief Numeric keys that do not parse in full, or lie outside their range, throw with a message naming the key.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, MalformedAndOutOfRangeNumbersThrow) {
  const auto iniPath = testDir / "numbers.ini";
  const std::string base = TestConfiguratorText("", "", "");
  for (const auto& [text, key] : std::vector<std::pair<std::string, std::string>>{
           {TestConfiguratorText("MinimumRejectionAcceptance = 0.9x\n", "", ""), "MinimumRejectionAcceptance"},
           {TestConfiguratorText("MinimumRejectionAcceptance = 1.5\n", "", ""), "MinimumRejectionAcceptance"},
           {TestConfiguratorText("MaxAttemptsPerTrial = 5 apples\n", "", ""), "MaxAttemptsPerTrial"},
           {TestConfiguratorText("MinFaultCount = -1\n", "", ""), "MinFaultCount"},
           {TestConfiguratorText("MaxFaultCount = 1e2\n", "", ""), "MaxFaultCount"},
           {TestConfiguratorText("", "MinLogicalView = abc\n", ""), "MinLogicalView"},
           {TestConfiguratorText("", "MaxLogicalView = nan\n", ""), "MaxLogicalView"},
           {TestConfiguratorText("", "MaxPhysicalView = 1e-3x\n", ""), "MaxPhysicalView"},
           {TestConfiguratorText("", "", "MaxWorkers = 2.5\n"), "MaxWorkers"},
           {TestConfiguratorReplace(base, "BatchSize = 10", "BatchSize = 10k"), "BatchSize"},
           {TestConfiguratorReplace(base, "MinPhysicalMetric = 1e-4", "MinPhysicalMetric = 1e-4x"),
            "MinPhysicalMetric"},
           {TestConfiguratorReplace(base, "ConvergenceThreshold = 0.1", "ConvergenceThreshold = 0.1.2"),
            "ConvergenceThreshold"},
           {TestConfiguratorReplace(base, "ConvergenceThreshold = 0.1", "ConvergenceThreshold = -0.1"),
            "ConvergenceThreshold"},
           {TestConfiguratorReplace(base, "ConfidenceLevel = 95", "ConfidenceLevel = 95%"), "ConfidenceLevel"},
           {TestConfiguratorReplace(base, "ConfidenceLevel = 95", "ConfidenceLevel = 100"), "ConfidenceLevel"},
           {TestConfiguratorReplace(base, "ConfidenceLevel = 95", "ConfidenceLevel = 0"), "ConfidenceLevel"}}) {
    SCOPED_TRACE(key);
    const std::string message = TestConfiguratorLoadError(iniPath, text);
    EXPECT_NE(message.find(key), std::string::npos) << message;
  }
}

////////////////////////////////////////////////////////////
/// @brief With UseFaultCountRange true, MinFaultCount above MaxFaultCount throws naming both keys and equal bounds
///        load; with UseFaultCountRange false the bounds are not compared.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, FaultCountRangeRequiresMinimumAtMostMaximum) {
  const auto iniPath = testDir / "fault_count_range.ini";
  const std::string message = TestConfiguratorLoadError(
      iniPath,
      TestConfiguratorText(
          "UseFaultCountRange = True\nInterpolateFaultCounts = True\nMinFaultCount = 5\nMaxFaultCount = 4\n", "", ""));
  EXPECT_NE(message.find("MinFaultCount"), std::string::npos) << message;
  EXPECT_NE(message.find("MaxFaultCount"), std::string::npos) << message;

  const Configurator equal = TestConfiguratorLoad(
      iniPath, TestConfiguratorText("UseFaultCountRange = True\nMinFaultCount = 4\nMaxFaultCount = 4\n", "", ""));
  EXPECT_EQ(equal.minFaultCount, 4u);
  EXPECT_EQ(equal.maxFaultCount, 4u);

  const Configurator unused = TestConfiguratorLoad(
      iniPath, TestConfiguratorText("UseFaultCountRange = False\nMinFaultCount = 5\nMaxFaultCount = 4\n", "", ""));
  EXPECT_FALSE(unused.useFaultCountRange);
}

////////////////////////////////////////////////////////////
/// @brief Sweep factors outside SWEEP_FACTOR_ROOTS throw from the INI file and the command line, naming the factor;
///        every root class (circuit, encoding, fault count, channel diagnostic, circuit diagrams) loads.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, UnknownSweepFactorsThrow) {
  const auto iniPath = testDir / "sweep_factors.ini";
  const std::string base = TestConfiguratorText("", "", "");
  const std::string message = TestConfiguratorLoadError(
      iniPath,
      TestConfiguratorReplace(base, "SweepFactors = ChannelInfidelity", "SweepFactors = ChannelInfidelity, Fidelity"));
  EXPECT_NE(message.find("'Fidelity'"), std::string::npos) << message;

  const std::string accepted =
      "Circuit(QubitCount), Encoding(Distance), FaultCount(5), ChannelStrength(AVG), "
      "CircuitDiagrams";
  const Configurator cfg = TestConfiguratorLoad(
      iniPath,
      TestConfiguratorReplace(base, "SweepFactors = ChannelInfidelity\n", "SweepFactors = " + accepted + "\n"));
  EXPECT_EQ(cfg.sweepFactors.size(), 5u);

  const std::string iniPathString = iniPath.string();
  const char* argv[] = {"FaultSim", iniPathString.c_str(), "-sf", "FaultCounts"};
  EXPECT_THROW(Configurator(4, const_cast<char**>(argv)), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Every shipped configuration in Testing/Fixtures/Configs loads without error.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, EveryShippedConfigurationLoads) {
  const Logging previousLogging = LOGGING;
  const bool previousResetCache = RESET_CACHE;
  const auto previousClearDataTargets = CLEAR_DATA_TARGETS;
  for (const auto& filename : SHIPPED_CONFIGURATION_FILES) {
    SCOPED_TRACE(filename);
    const std::string configPath = (GetTestFixturesPath() / "Configs" / filename).string();
    ASSERT_TRUE(std::filesystem::exists(configPath));
    const char* argv[] = {"FaultSim", configPath.c_str()};
    EXPECT_NO_THROW(Configurator(2, const_cast<char**>(argv)));
    LOGGING = previousLogging;
    RESET_CACHE = previousResetCache;
    CLEAR_DATA_TARGETS = previousClearDataTargets;
  }
}

////////////////////////////////////////////////////////////
/// @brief Writes a configuration file and loads it with extra command-line arguments after the file.
///
/// @param path File to write.
/// @param text Configuration text.
/// @param options Command-line arguments that follow the configuration file.
/// @return The loaded configuration.
////////////////////////////////////////////////////////////
static Configurator TestConfiguratorLoadWithOptions(
    const std::filesystem::path& path,
    const std::string& text,
    const std::vector<std::string>& options) {
  {
    std::ofstream output(path);
    output << text;
  }
  std::vector<std::string> arguments = {"FaultSim", path.string()};
  arguments.insert(arguments.end(), options.begin(), options.end());
  std::vector<char*> argv;
  for (auto& argument : arguments) {
    argv.push_back(argument.data());
  }
  return Configurator(static_cast<int>(argv.size()), argv.data());
}

////////////////////////////////////////////////////////////
/// @brief A blank or whitespace-only Simulators value uses StabilizerState, as an absent key does.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, BlankSimulatorsUseStabilizerState) {
  for (const std::string value : {"", "   "}) {
    SCOPED_TRACE("'" + value + "'");
    const std::string text = TestConfiguratorReplace(
        TestConfiguratorText("", "", ""), "Decoders = Native\n", "Decoders = Native\nSimulators =" + value + "\n");
    const Configurator cfg = TestConfiguratorLoad(testDir / "blank_simulators.ini", text);
    EXPECT_EQ(cfg.simulators, std::vector<std::string>{DEFAULT_SIMULATOR});
    EXPECT_EQ(DEFAULT_SIMULATOR, "StabilizerState");
  }
}

////////////////////////////////////////////////////////////
/// @brief The physical-metric range must satisfy 0 < MinPhysicalMetric <= MaxPhysicalMetric <= 1 after the
///        command-line overrides: invalid file ranges throw naming both keys, a command-line bound can repair or
///        break the file's range, and equal bounds or a maximum of 1 load.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, PhysicalMetricRangeIsValidatedAfterOverrides) {
  const auto iniPath = testDir / "physical_metric_range.ini";
  const std::string base = TestConfiguratorText("", "", "");
  const auto WithRange = [&](const std::string& minimum, const std::string& maximum) {
    return TestConfiguratorReplace(
        TestConfiguratorReplace(base, "MinPhysicalMetric = 1e-4", "MinPhysicalMetric = " + minimum),
        "MaxPhysicalMetric = 1e-3",
        "MaxPhysicalMetric = " + maximum);
  };
  for (const auto& [minimum, maximum] : std::vector<std::pair<std::string, std::string>>{
           {"0", "1e-3"}, {"-1e-4", "1e-3"}, {"1e-2", "1e-3"}, {"1e-4", "1.5"}}) {
    SCOPED_TRACE(minimum + " " + maximum);
    const std::string message = TestConfiguratorLoadError(iniPath, WithRange(minimum, maximum));
    EXPECT_NE(message.find("MinPhysicalMetric"), std::string::npos) << message;
    EXPECT_NE(message.find("MaxPhysicalMetric"), std::string::npos) << message;
  }

  const Configurator equal = TestConfiguratorLoad(iniPath, WithRange("1e-3", "1e-3"));
  EXPECT_DOUBLE_EQ(equal.minPhysicalMetric, equal.maxPhysicalMetric);
  const Configurator unit = TestConfiguratorLoad(iniPath, WithRange("1e-4", "1"));
  EXPECT_DOUBLE_EQ(unit.maxPhysicalMetric, MAXIMUM_CHANNEL_INFIDELITY);

  const Configurator repaired = TestConfiguratorLoadWithOptions(iniPath, WithRange("1e-2", "1e-3"), {"-max", "1e-1"});
  EXPECT_DOUBLE_EQ(repaired.minPhysicalMetric, 1e-2);
  EXPECT_DOUBLE_EQ(repaired.maxPhysicalMetric, 1e-1);
  EXPECT_THROW(TestConfiguratorLoadWithOptions(iniPath, base, {"-min", "1e-2"}), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Resolution 1 simulates one point, so it requires equal physical-metric bounds and names Resolution when
///        they differ.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, ResolutionOneRequiresEqualBounds) {
  const auto iniPath = testDir / "resolution_one.ini";
  const std::string singlePoint =
      TestConfiguratorReplace(TestConfiguratorText("", "", ""), "Resolution = 2", "Resolution = 1");
  const std::string message = TestConfiguratorLoadError(iniPath, singlePoint);
  EXPECT_NE(message.find("Resolution 1"), std::string::npos) << message;

  const Configurator equal = TestConfiguratorLoad(
      iniPath, TestConfiguratorReplace(singlePoint, "MinPhysicalMetric = 1e-4", "MinPhysicalMetric = 1e-3"));
  EXPECT_EQ(equal.resolution, 1u);
}

////////////////////////////////////////////////////////////
/// @brief Inverted logical or physical view ranges throw naming both bounds, including an explicit maximum below the
///        default minimum view taken from MinPhysicalMetric.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, InvertedViewRangesThrow) {
  const auto iniPath = testDir / "view_ranges.ini";
  for (const auto& [lines, minimumKey, maximumKey] : std::vector<std::tuple<std::string, std::string, std::string>>{
           {"MinLogicalView = 0.5\nMaxLogicalView = 0.1\n", "MinLogicalView", "MaxLogicalView"},
           {"MinPhysicalView = 1e-2\nMaxPhysicalView = 1e-3\n", "MinPhysicalView", "MaxPhysicalView"},
           {"MaxPhysicalView = 1e-5\n", "MinPhysicalView", "MaxPhysicalView"}}) {
    SCOPED_TRACE(lines);
    const std::string message = TestConfiguratorLoadError(iniPath, TestConfiguratorText("", lines, ""));
    EXPECT_NE(message.find(minimumKey), std::string::npos) << message;
    EXPECT_NE(message.find(maximumKey), std::string::npos) << message;
  }
  const Configurator equal =
      TestConfiguratorLoad(iniPath, TestConfiguratorText("", "MinLogicalView = 0.5\nMaxLogicalView = 0.5\n", ""));
  EXPECT_DOUBLE_EQ(equal.minLogicalView, equal.maxLogicalView);
}

////////////////////////////////////////////////////////////
/// @brief Visualize with no sweep factor, from the file or from -vz, throws naming SweepFactors; without
///        visualization an empty SweepFactors loads.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, VisualizeRequiresSweepFactors) {
  const auto iniPath = testDir / "visualize_sweep_factors.ini";
  const std::string noSweepFactors = TestConfiguratorReplace(
      TestConfiguratorText("", "", ""), "SweepFactors = ChannelInfidelity\n", "SweepFactors =\n");
  const Configurator plain = TestConfiguratorLoad(iniPath, noSweepFactors);
  EXPECT_TRUE(plain.sweepFactors.empty());
  EXPECT_FALSE(plain.visualize);

  const std::string message = TestConfiguratorLoadError(
      iniPath, TestConfiguratorReplace(noSweepFactors, "SweepFactors =\n", "SweepFactors =\nVisualize = True\n"));
  EXPECT_NE(message.find("SweepFactors"), std::string::npos) << message;
  EXPECT_THROW(TestConfiguratorLoadWithOptions(iniPath, noSweepFactors, {"-vz"}), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief A blank PlotExtension value, in the file or from -pe, uses DEFAULT_PLOT_EXTENSION, as an absent key does.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, BlankPlotExtensionUsesDefault) {
  const auto iniPath = testDir / "blank_plot_extension.ini";
  const Configurator blank = TestConfiguratorLoad(iniPath, TestConfiguratorText("", "PlotExtension =\n", ""));
  EXPECT_EQ(blank.plotExtension, DEFAULT_PLOT_EXTENSION);
  EXPECT_EQ(DEFAULT_PLOT_EXTENSION, "png");
  const Configurator option =
      TestConfiguratorLoadWithOptions(iniPath, TestConfiguratorText("", "PlotExtension = svg\n", ""), {"-pe", " "});
  EXPECT_EQ(option.plotExtension, DEFAULT_PLOT_EXTENSION);
}

////////////////////////////////////////////////////////////
/// @brief A decoder name that is neither Native, None nor a registered decoder throws, naming it, from the file and
///        from -dc; decoder family names are case-sensitive.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, UnknownDecodersThrow) {
  const auto iniPath = testDir / "unknown_decoder.ini";
  const std::string base = TestConfiguratorText("", "", "");
  const std::string message = TestConfiguratorLoadError(
      iniPath, TestConfiguratorReplace(base, "Decoders = Native\n", "Decoders = Native, MWMP\n"));
  EXPECT_NE(message.find("'MWMP'"), std::string::npos) << message;
  EXPECT_THROW(TestConfiguratorLoadWithOptions(iniPath, base, {"-dc", "Native", "mwpm"}), std::invalid_argument);
  const Configurator known = TestConfiguratorLoadWithOptions(iniPath, base, {"-dc", "Native", "MWPM(UniformPauli)"});
  EXPECT_EQ(known.decoders, (std::vector<std::string>{"Native", "MWPM(UniformPauli)"}));
}

////////////////////////////////////////////////////////////
/// @brief The note naming a dropped duplicate list entry is silent at the INFO logging level and printed to standard
///        error at the VERBOSE level.
////////////////////////////////////////////////////////////
TEST_F(ConfiguratorTest, DuplicateEntryNoteOnlyWhenVerbose) {
  const Logging priorLogging = LOGGING;
  const auto iniPath = testDir / "duplicate_note.ini";
  const std::string note =
      "Note: Encodings entry 'RepetitionCode(Z|3|3)' resolves to the same identifier as "
      "'RepetitionCode(Z|3)' and is used once.";
  const std::string text = TestConfiguratorReplace(
      TestConfiguratorText("", "", ""),
      "Encodings = None\n",
      "Encodings = RepetitionCode(Z|3), RepetitionCode(Z|3|3)\n");

  LOGGING = Logging::INFO;
  testing::internal::CaptureStderr();
  const Configurator quietCfg = TestConfiguratorLoad(iniPath, text);
  const std::string infoOutput = testing::internal::GetCapturedStderr();
  EXPECT_EQ(quietCfg.encodings, std::vector<std::string>{"RepetitionCode(Z|3)"});
  EXPECT_EQ(infoOutput.find("Note:"), std::string::npos) << infoOutput;

  testing::internal::CaptureStdout();
  testing::internal::CaptureStderr();
  const Configurator verboseCfg = TestConfiguratorLoad(iniPath, text + "Verbose = True\n");
  const std::string verboseOutput = testing::internal::GetCapturedStderr();
  (void)testing::internal::GetCapturedStdout();
  LOGGING = priorLogging;
  EXPECT_EQ(verboseCfg.encodings, std::vector<std::string>{"RepetitionCode(Z|3)"});
  EXPECT_NE(verboseOutput.find(note), std::string::npos) << verboseOutput;
}

////////////////////////////////////////////////////////////
/// @brief Command-line option values that are not numbers, not finite or not positive integers print the usage text
///        and exit with status 1 instead of reaching the caller as exceptions.
////////////////////////////////////////////////////////////
TEST(ConfiguratorDeathTest, InvalidOptionValuesPrintUsage) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  const auto directory = GetTestScratchPath() / "ConfiguratorDeathTestInvalidOptionValuesPrintUsage";
  std::filesystem::create_directories(directory);
  const auto iniPath = directory / "invalid_options.ini";
  const std::string text = TestConfiguratorText("", "", "");
  for (const auto& options : std::vector<std::vector<std::string>>{
           {"-cth", "abc"}, {"-cth", "nan"}, {"-max", "inf"}, {"-bs", "abc"}, {"-res", "0"}}) {
    SCOPED_TRACE(options.front() + " " + options.back());
    EXPECT_EXIT(
        (void)TestConfiguratorLoadWithOptions(iniPath, text, options), testing::ExitedWithCode(1), "Usage: FaultSim");
  }
  std::filesystem::remove_all(directory);
}
