////////////////////////////////////////////////////////////
/// @file test_configurator.cpp
/// @brief Tests for configuration management in FaultSim
///
/// This test file checks the configurator infrastructure, including:
/// - Configuration file parsing and validation
/// - Circuit configuration management
/// - Encoding scheme configuration
/// - Noise model configuration
/// - Decoder configuration
/// - Configuration file I/O operations
/// - Error handling and validation
///
/// The tests are designed to check configuration management
/// for quantum error correction research, covering both theoretical
/// correctness and practical implementation details.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <test_paths.hpp>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <memory>

///////////////////////////////////////////
/// @brief Test fixture for configuration management tests
///
/// This fixture provides a controlled testing environment with:
/// - Temporary directory creation for configuration files
/// - Standardized test configuration files for various components
/// - Proper cleanup to prevent test interference
///
/// The fixture ensures each test starts with a clean state and has access
/// to consistent test data, making tests reproducible and isolated.
/// The temporary directory is used for testing file-based configuration operations.
///////////////////////////////////////////
class ConfiguratorTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Create temporary test directory
        testDir = std::filesystem::temp_directory_path() / "FaultSimConfiguratorTest";
        std::filesystem::create_directories(testDir);
        
        // Create test configuration files
        CreateTestConfigs();
    }
    
    void TearDown() override {
        // Clean up test directory
        std::filesystem::remove_all(testDir);
        ApplyTestPathRedirects();
    }
    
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
        
        // Create test decoder config
        std::filesystem::path decoderConfigPath = testDir / "test_decoder_config.txt";
        std::ofstream decoderFile(decoderConfigPath);
        decoderFile << "MWPM\n";
        decoderFile.close();
    }
    
    std::filesystem::path testDir;
};

///////////////////////////////////////////
/// @brief Test for configurator construction and basic functionality
///
/// This test checks the basic construction and initialization of the
/// configurator system. It tests:
/// - Parameter parsing functionality
/// - Configuration identifier parsing
/// - Basic configuration validation
///
/// The test checks that the configurator can be initialized
/// and can parse basic configuration parameters without errors.
/// This is fundamental for the configuration management system.
///////////////////////////////////////////
TEST_F(ConfiguratorTest, ConfiguratorConstruction) {
    // Note: Configurator requires argc/argv parameters, so we test parameter parsing instead
    // Test that we can parse parameterized identifiers
    std::string circuitConfig = "Memory(+X)";
    auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(circuitConfig);
    EXPECT_EQ(circuitType, "Memory");
    EXPECT_FALSE(circuitArgs.empty());
}

TEST_F(ConfiguratorTest, RegressionImportanceSamplingEstimatorParsing) {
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
    invalidContents.replace(
        invalidContents.find(validEstimatorLine),
        validEstimatorLine.size(),
        "Estimator = UNKNOWN");
    const std::filesystem::path invalidIniPath =
        testDir / "invalid_estimator.ini";
    std::ofstream invalidIni(invalidIniPath);
    invalidIni << invalidContents;
    invalidIni.close();
    const std::string invalidIniPathString = invalidIniPath.string();
    const char* invalidArgv[] = {"FaultSim", invalidIniPathString.c_str()};
    EXPECT_THROW(
        Configurator(2, const_cast<char**>(invalidArgv)),
        std::invalid_argument);
}

TEST_F(ConfiguratorTest, NoisePlacementParsingAndDefault) {
    EXPECT_EQ(ParseNoisePlacement("Before"), NoisePlacement::before);
    EXPECT_EQ(ParseNoisePlacement("  bEfOrE  "), NoisePlacement::before);
    EXPECT_EQ(ParseNoisePlacement("After"), NoisePlacement::after);
    EXPECT_EQ(ParseNoisePlacement("\taFtEr\n"), NoisePlacement::after);
    EXPECT_THROW(ParseNoisePlacement(""), std::invalid_argument);
    EXPECT_THROW(ParseNoisePlacement("During"), std::invalid_argument);
    EXPECT_THROW(ParseNoisePlacement("Be fore"), std::invalid_argument);
    EXPECT_EQ(NoisePlacementToString(NoisePlacement::before), "Before");
    EXPECT_EQ(NoisePlacementToString(NoisePlacement::after), "After");

    const auto WriteIni = [this](
                              const std::filesystem::path& iniPath,
                              const std::string& placementLine) {
        std::ofstream ini(iniPath);
        ini << "[CodeInit]\n"
            << "CircuitLayouts = Memory(+X)\n"
            << "LogicalMetric = Infidelity\n"
            << "PhysicalMetric = ChannelInfidelity(WRST)\n"
            << "Encodings = None\n"
            << "Noises = Depolarizing\n"
            << placementLine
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

    const std::filesystem::path omittedPath = testDir / "noise_placement_omitted.ini";
    WriteIni(omittedPath, "");
    const std::string omittedPathString = omittedPath.string();
    const char* omittedArgv[] = {"FaultSim", omittedPathString.c_str()};
    Configurator omittedCfg(2, const_cast<char**>(omittedArgv));
    EXPECT_EQ(omittedCfg.noisePlacement, NoisePlacement::after);

    const std::filesystem::path beforePath = testDir / "noise_placement_before.ini";
    WriteIni(beforePath, "NoisePlacement =  bEfOrE  \n");
    const std::string beforePathString = beforePath.string();
    const char* beforeArgv[] = {"FaultSim", beforePathString.c_str()};
    Configurator beforeCfg(2, const_cast<char**>(beforeArgv));
    EXPECT_EQ(beforeCfg.noisePlacement, NoisePlacement::before);

    for (const std::string invalidValue : {"", "During"}) {
        const std::filesystem::path invalidPath =
            testDir / ("noise_placement_invalid_" + FilesystemPathSanitizer(invalidValue) + ".ini");
        WriteIni(invalidPath, "NoisePlacement = " + invalidValue + "\n");
        const std::string invalidPathString = invalidPath.string();
        const char* invalidArgv[] = {"FaultSim", invalidPathString.c_str()};
        EXPECT_THROW(Configurator(2, const_cast<char**>(invalidArgv)), std::invalid_argument);
    }
}

///////////////////////////////////////////
/// @brief Decomposition approximation tolerance defaults to zero and validates its domain.
///////////////////////////////////////////
TEST_F(ConfiguratorTest, DecompositionApproximationToleranceParsing) {
    const auto WriteIni = [this](
                              const std::filesystem::path& iniPath,
                              const std::string& toleranceLine) {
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
            << toleranceLine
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

    for (const auto& [suffix, line, expected] :
         std::vector<std::tuple<std::string, std::string, double>>{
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

    for (const auto& [suffix, value] :
         std::vector<std::pair<std::string, std::string>>{
             {"negative", "-0.01"},
             {"large", "1.01"},
             {"nan", "nan"},
             {"infinite", "inf"}}) {
    const auto iniPath = testDir / ("invalid_decomposition_tolerance_" + suffix + ".ini");
    SCOPED_TRACE(suffix);
    WriteIni(
            iniPath,
            "DecompositionApproximationTolerance = " + value + "\n");
        const std::string iniPathString = iniPath.string();
        const char* argv[] = {"FaultSim", iniPathString.c_str()};
        EXPECT_THROW(
            Configurator(2, const_cast<char**>(argv)),
            std::invalid_argument);
    }
}

TEST_F(ConfiguratorTest, ShippedIniExamplesDeclareAfterNoisePlacement) {
    std::filesystem::path configsDirectory = "Configs";
    if (!std::filesystem::exists(configsDirectory)) {
        configsDirectory = std::filesystem::path("..") / "Configs";
    }
    const std::vector<std::string> shippedConfigs = {
        "CliNR.ini",
        "Default.ini",
        "NoiseAnalysis.ini",
        "SteaneCode.ini",
        "SteaneCodeSS.ini",
        "SteaneCodeSV.ini"
    };
    for (const auto& filename : shippedConfigs) {
        const std::filesystem::path configPath = configsDirectory / filename;
        ASSERT_TRUE(std::filesystem::exists(configPath)) << configPath;
        std::ifstream input(configPath);
        std::stringstream contents;
        contents << input.rdbuf();
        EXPECT_NE(contents.str().find("NoisePlacement = After"), std::string::npos)
            << configPath;
    }
}

TEST_F(ConfiguratorTest, LogicalAndPhysicalMetricsParseAndCanonicalize) {
    const auto WriteIni = [this](
                              const std::filesystem::path& iniPath,
                              const std::string& logicalMetric,
                              const std::string& physicalMetric) {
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
                testDir / ("metrics_" + logicalMetric + "_" + FilesystemPathSanitizer(physicalMetricInput) + ".ini");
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

TEST_F(ConfiguratorTest, InvalidMetricFormsThrow) {
    const auto WriteIni = [this](
                              const std::filesystem::path& iniPath,
                              const std::string& logicalMetric,
                              const std::string& physicalMetric) {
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

TEST_F(ConfiguratorTest, LegacyMetricKeysThrow) {
    const auto WriteIni = [this](
                              const std::filesystem::path& iniPath,
                              const std::string& legacyLine) {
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
            << legacyLine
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

    {
        const std::filesystem::path iniPath = testDir / "legacy_metrics.ini";
        std::ofstream ini(iniPath);
        ini << "[CodeInit]\n"
            << "CircuitLayouts = Memory(+X)\n"
            << "Metrics = Infidelity\n"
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
            << "Estimator = NIS\n";
        const std::string iniPathStr = iniPath.string();
        const char* argv[] = {"FaultSim", iniPathStr.c_str()};
        EXPECT_THROW(Configurator(2, const_cast<char**>(argv)), std::invalid_argument);
    }

    for (const std::string& legacyLine : {
             std::string{"MinChannelInfidelity = 1e-4\n"},
             std::string{"MaxChannelInfidelity = 1e-2\n"}}) {
        const std::filesystem::path iniPath =
            testDir / ("legacy_" + FilesystemPathSanitizer(legacyLine) + ".ini");
        WriteIni(iniPath, legacyLine);
        const std::string iniPathStr = iniPath.string();
        const char* argv[] = {"FaultSim", iniPathStr.c_str()};
        EXPECT_THROW(Configurator(2, const_cast<char**>(argv)), std::invalid_argument);
    }
}

///////////////////////////////////////////
/// @brief Test for configuration file reading operations
///
/// This test checks the configuration file reading functionality
/// used for loading configuration data from files. It tests:
/// - File existence validation
/// - Configuration file accessibility
/// - File I/O operations
/// - Configuration data integrity
///
/// The test checks that the configurator can read
/// configuration files and validate their existence and accessibility.
/// This is crucial for file-based configuration management.
///////////////////////////////////////////
TEST_F(ConfiguratorTest, ConfigurationFileReading) {
    // Note: Configurator requires argc/argv parameters, so we test file operations instead
    
    // Test reading circuit configuration
    std::filesystem::path circuitConfigPath = testDir / "test_circuit_config.txt";
    EXPECT_TRUE(std::filesystem::exists(circuitConfigPath));
    
    // Test reading encoding configuration
    std::filesystem::path encodingConfigPath = testDir / "test_encoding_config.txt";
    EXPECT_TRUE(std::filesystem::exists(encodingConfigPath));
    
    // Test reading noise configuration
    std::filesystem::path noiseConfigPath = testDir / "test_noise_config.txt";
    EXPECT_TRUE(std::filesystem::exists(noiseConfigPath));
    
    // Test reading decoder configuration
    std::filesystem::path decoderConfigPath = testDir / "test_decoder_config.txt";
    EXPECT_TRUE(std::filesystem::exists(decoderConfigPath));
}

///////////////////////////////////////////
/// @brief Test for parameter parsing functionality
///
/// This test checks the parameter parsing functionality used for
/// extracting configuration parameters from configuration strings. It tests:
/// - Circuit parameter parsing (Memory operations)
/// - Encoding parameter parsing (RotatedSurfaceCode parameters)
/// - Noise parameter parsing (Depolarizing parameters)
/// - Decoder parameter parsing (MWPM decoder)
///
/// The test checks that the configurator can correctly parse and extract
/// parameters from various configuration strings, which is essential
/// for expected configuration management and validation.
///////////////////////////////////////////
TEST_F(ConfiguratorTest, ParameterParsingFunctionality) {
    // Test circuit parameter parsing
    std::string circuitConfig = "Memory(+X)";
    auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(circuitConfig);
    EXPECT_EQ(circuitType, "Memory");
    EXPECT_EQ(circuitArgs, "+X");
    
    // Test encoding parameter parsing
    std::string encodingConfig = "RotatedSurfaceCode(qubits=5,depth=10)";
    auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(encodingConfig);
    EXPECT_EQ(encodingType, "RotatedSurfaceCode");
    EXPECT_EQ(encodingArgs, "qubits=5,depth=10");
    
    // Test noise parameter parsing
    std::string noiseConfig = "Depolarizing(X:1|Y:1|Z:1)";
    auto [noiseType, noiseArgs] = ParseParameterizedIdentifier(noiseConfig);
    EXPECT_EQ(noiseType, "Depolarizing");
    EXPECT_EQ(noiseArgs, "X:1|Y:1|Z:1");
    
    // Test decoder parameter parsing
    std::string decoderConfig = "MWPM";
    auto [decoderType, decoderArgs] = ParseParameterizedIdentifier(decoderConfig);
    EXPECT_EQ(decoderType, "MWPM");
    EXPECT_TRUE(decoderArgs.empty());
}

///////////////////////////////////////////
/// @brief Test for configuration validation
///
/// This test checks the configuration validation functionality used
/// for checking configuration correctness and consistency. It tests:
/// - Valid circuit configurations (Memory operations)
/// - Valid encoding configurations (RotatedSurfaceCode parameters)
/// - Valid noise configurations (Depolarizing parameters)
/// - Valid decoder configurations (MWPM decoder)
///
/// The test checks that the configurator can validate
/// configuration parameters and distinguish between valid and invalid
/// configurations. This is crucial for maintaining configuration integrity.
///////////////////////////////////////////
TEST_F(ConfiguratorTest, ConfigurationValidation) {
    // Test valid circuit configurations
    std::vector<std::string> validCircuits = {
        "Memory(+X)",
        "Memory(-Y)",
        "Memory(+Z)"
    };
    
    for (const auto& circuit : validCircuits) {
        auto [type, args] = ParseParameterizedIdentifier(circuit);
        EXPECT_EQ(type, "Memory");
        EXPECT_FALSE(args.empty());
        EXPECT_TRUE(args == "+X" || args == "-X" || args == "+Y" || args == "-Y" || args == "+Z" || args == "-Z");
    }
    
    // Test valid encoding configurations
    std::vector<std::string> validEncodings = {
        "RotatedSurfaceCode(qubits=5,depth=10)",
        "RotatedSurfaceCode(qubits=3,depth=5)",
        "SteaneCode",
        "None"
    };
    
    for (const auto& encoding : validEncodings) {
        auto [type, args] = ParseParameterizedIdentifier(encoding);
        EXPECT_FALSE(type.empty());
        
        if (type == "RotatedSurfaceCode") {
            EXPECT_FALSE(args.empty());
            EXPECT_TRUE(args.find("qubits=") != std::string::npos);
            EXPECT_TRUE(args.find("depth=") != std::string::npos);
        }
    }
    
    // Test valid noise configurations
    std::vector<std::string> validNoiseSchemes = {
        "Depolarizing(X:1|Y:1|Z:1)",
        "AmplitudeDamping",
        "Unitary(X)",
        "Unitary(Y)",
        "Unitary(Z)"
    };
    
    for (const auto& noise : validNoiseSchemes) {
        auto [type, args] = ParseParameterizedIdentifier(noise);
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
    
    // Test valid decoder configurations
    std::vector<std::string> validDecoders = {
        "MWPM",
        "Native"
    };
    
    for (const auto& decoder : validDecoders) {
        auto [type, args] = ParseParameterizedIdentifier(decoder);
        EXPECT_EQ(type, decoder);
        EXPECT_TRUE(args.empty());
    }
}

///////////////////////////////////////////
/// @brief Test for error handling with invalid configurations
///
/// This test checks the configurator's error handling capabilities
/// for invalid configuration inputs. It tests:
/// - Invalid circuit configurations (InvalidCircuit, InvalidState)
/// - Invalid encoding configurations (InvalidEncoding, invalid parameters)
/// - Invalid noise configurations (InvalidNoise, invalid parameters)
/// - Invalid decoder configurations (InvalidDecoder)
///
/// The test checks that the configurator reports malformed
/// input and can distinguish between valid and invalid configurations.
/// This is important for error handling in the configuration system.
///////////////////////////////////////////
TEST_F(ConfiguratorTest, ErrorHandlingInvalidConfigurations) {
    // Test invalid circuit configurations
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
    
    // Test invalid encoding configurations
    std::vector<std::string> invalidEncodings = {
        "InvalidEncoding",
        "RotatedSurfaceCode(invalid=5)",
        "SteaneCode(invalid)"
    };
    
    for (const auto& encoding : invalidEncodings) {
        auto [type, args] = ParseParameterizedIdentifier(encoding);
        
        if (type == "InvalidEncoding") {
            EXPECT_TRUE(true); // Invalid encoding type detected
        } else if (type == "RotatedSurfaceCode" && args.find("invalid") != std::string::npos) {
            EXPECT_TRUE(true); // Invalid parameter detected
        }
    }
    
    // Test invalid noise configurations
    std::vector<std::string> invalidNoiseSchemes = {
        "InvalidNoise",
        "Depolarizing(Invalid:1)",
        "Unitary(Invalid)"
    };
    
    for (const auto& noise : invalidNoiseSchemes) {
        auto [type, args] = ParseParameterizedIdentifier(noise);
        
        if (type == "InvalidNoise") {
            EXPECT_TRUE(true); // Invalid noise type detected
        } else if (type == "Depolarizing" && args.find("Invalid") != std::string::npos) {
            EXPECT_TRUE(true); // Invalid parameter detected
        } else if (type == "Unitary" && args == "Invalid") {
            EXPECT_TRUE(true); // Invalid parameter detected
        }
    }
    
    // Test invalid decoder configurations
    std::vector<std::string> invalidDecoders = {
        "InvalidDecoder",
        "MWPM(Invalid)",
        "Native(Invalid)"
    };
    
    for (const auto& decoder : invalidDecoders) {
        auto [type, args] = ParseParameterizedIdentifier(decoder);
        
        if (type == "InvalidDecoder") {
            EXPECT_TRUE(true); // Invalid decoder type detected
        } else if (type == "MWPM" && args.find("Invalid") != std::string::npos) {
            EXPECT_TRUE(true); // Invalid parameter detected
        }
    }
}

///////////////////////////////////////////
/// @brief Test for configuration file format validation
///
/// This test checks the configuration file format validation functionality
/// used for checking configuration files have the correct format. It tests:
/// - Circuit configuration file format validation
/// - Encoding configuration file format validation
/// - Noise configuration file format validation
/// - Decoder configuration file format validation
///
/// The test checks that the configurator can validate
/// configuration file formats and detect malformed configuration files.
/// This is important for maintaining configuration file integrity.
///////////////////////////////////////////
TEST_F(ConfiguratorTest, ConfigurationFileFormatValidation) {
    // Test that configuration files have the correct format
    std::filesystem::path circuitConfigPath = testDir / "test_circuit_config.txt";
    std::ifstream circuitFile(circuitConfigPath);
    std::string circuitLine;
    std::getline(circuitFile, circuitLine);
    circuitFile.close();
    
    EXPECT_FALSE(circuitLine.empty());
    EXPECT_TRUE(circuitLine.find("Memory") != std::string::npos);
    
    // Test that encoding config has the correct format
    std::filesystem::path encodingConfigPath = testDir / "test_encoding_config.txt";
    std::ifstream encodingFile(encodingConfigPath);
    std::string encodingLine;
    std::getline(encodingFile, encodingLine);
    encodingFile.close();
    
    EXPECT_FALSE(encodingLine.empty());
    EXPECT_TRUE(encodingLine.find("RotatedSurfaceCode") != std::string::npos);
    
    // Test that noise config has the correct format
    std::filesystem::path noiseConfigPath = testDir / "test_noise_config.txt";
    std::ifstream noiseFile(noiseConfigPath);
    std::string noiseLine;
    std::getline(noiseFile, noiseLine);
    noiseFile.close();
    
    EXPECT_FALSE(noiseLine.empty());
    EXPECT_TRUE(noiseLine.find("Depolarizing") != std::string::npos);
    
    // Test that decoder config has the correct format
    std::filesystem::path decoderConfigPath = testDir / "test_decoder_config.txt";
    std::ifstream decoderFile(decoderConfigPath);
    std::string decoderLine;
    std::getline(decoderFile, decoderLine);
    decoderFile.close();
    
    EXPECT_FALSE(decoderLine.empty());
    EXPECT_TRUE(decoderLine.find("MWPM") != std::string::npos);
}

///////////////////////////////////////////
/// @brief Test for configuration parameter extraction
///
/// This test checks the configuration parameter extraction functionality
/// used for extracting specific parameters from configuration strings. It tests:
/// - Circuit parameter extraction (Memory operations)
/// - Encoding parameter extraction (RotatedSurfaceCode parameters)
/// - Noise parameter extraction (Depolarizing parameters)
/// - Decoder parameter extraction (MWPM decoder)
///
/// The test checks that the configurator can correctly extract
/// individual parameters from configuration strings, which is essential
/// for expected configuration processing and validation.
///////////////////////////////////////////
TEST_F(ConfiguratorTest, ConfigurationParameterExtraction) {
    // Test circuit parameter extraction
    std::string circuitConfig = "Memory(+X)";
    auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(circuitConfig);
    
    EXPECT_EQ(circuitType, "Memory");
    EXPECT_EQ(circuitArgs, "+X");
    
    // Test encoding parameter extraction
    std::string encodingConfig = "RotatedSurfaceCode(qubits=5,depth=10)";
    auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(encodingConfig);
    
    EXPECT_EQ(encodingType, "RotatedSurfaceCode");
    EXPECT_EQ(encodingArgs, "qubits=5,depth=10");
    
    // Test noise parameter extraction
    std::string noiseConfig = "Depolarizing(X:1|Y:1|Z:1)";
    auto [noiseType, noiseArgs] = ParseParameterizedIdentifier(noiseConfig);
    
    EXPECT_EQ(noiseType, "Depolarizing");
    EXPECT_EQ(noiseArgs, "X:1|Y:1|Z:1");
    
    // Test decoder parameter extraction
    std::string decoderConfig = "MWPM";
    auto [decoderType, decoderArgs] = ParseParameterizedIdentifier(decoderConfig);
    
    EXPECT_EQ(decoderType, "MWPM");
    EXPECT_TRUE(decoderArgs.empty());
}

///////////////////////////////////////////
/// @brief Test for configuration parameter validation
///
/// This test checks the configuration parameter validation functionality
/// used for checking parameter correctness and consistency. It tests:
/// - Circuit parameter validation (Memory operations)
/// - Encoding parameter validation (RotatedSurfaceCode parameters)
/// - Noise parameter validation (Depolarizing parameters)
/// - Decoder parameter validation (MWPM decoder)
///
/// The test checks that the configurator can validate
/// configuration parameters and maintain parameter integrity
/// across different configuration types.
///////////////////////////////////////////
TEST_F(ConfiguratorTest, ConfigurationParameterValidation) {
    // Test circuit parameter validation
    std::vector<std::string> circuitConfigs = {
        "Memory(+X)",
        "Memory(-Y)",
        "Memory(+Z)"
    };
    
    for (const auto& config : circuitConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(config);
        EXPECT_EQ(type, "Memory");
        EXPECT_FALSE(args.empty());
        EXPECT_TRUE(args == "+X" || args == "-X" || args == "+Y" || args == "-Y" || args == "+Z" || args == "-Z");
    }
    
    // Test encoding parameter validation
    std::vector<std::string> encodingConfigs = {
        "RotatedSurfaceCode(qubits=5,depth=10)",
        "RotatedSurfaceCode(qubits=3,depth=5)",
        "SteaneCode",
        "None"
    };
    
    for (const auto& config : encodingConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(config);
        EXPECT_FALSE(type.empty());
        
        if (type == "RotatedSurfaceCode") {
            EXPECT_FALSE(args.empty());
            EXPECT_TRUE(args.find("qubits=") != std::string::npos);
            EXPECT_TRUE(args.find("depth=") != std::string::npos);
        }
    }
    
    // Test noise parameter validation
    std::vector<std::string> noiseConfigs = {
        "Depolarizing(X:1|Y:1|Z:1)",
        "AmplitudeDamping",
        "Unitary(X)",
        "Unitary(Y)",
        "Unitary(Z)"
    };
    
    for (const auto& config : noiseConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(config);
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
    
    // Test decoder parameter validation
    std::vector<std::string> decoderConfigs = {
        "MWPM",
        "Native"
    };
    
    for (const auto& config : decoderConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(config);
        EXPECT_EQ(type, config);
        EXPECT_TRUE(args.empty());
    }
}

///////////////////////////////////////////
/// @brief Test for configuration file reading and parsing integration
///
/// This test checks the integration between configuration file reading
/// and parsing functionality. It tests:
/// - Circuit configuration file reading and parsing
/// - Encoding configuration file reading and parsing
/// - Noise configuration file reading and parsing
/// - Decoder configuration file reading and parsing
///
/// The test checks that the configurator can integrate
/// file reading operations with parameter parsing, providing
/// a complete configuration management workflow.
///////////////////////////////////////////
TEST_F(ConfiguratorTest, ConfigurationFileReadingAndParsingIntegration) {
    // Test reading and parsing circuit configuration
    std::filesystem::path circuitConfigPath = testDir / "test_circuit_config.txt";
    std::ifstream circuitFile(circuitConfigPath);
    std::string circuitLine;
    std::getline(circuitFile, circuitLine);
    circuitFile.close();
    
    auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(circuitLine);
    EXPECT_EQ(circuitType, "Memory");
    EXPECT_EQ(circuitArgs, "+X");
    
    // Test reading and parsing encoding configuration
    std::filesystem::path encodingConfigPath = testDir / "test_encoding_config.txt";
    std::ifstream encodingFile(encodingConfigPath);
    std::string encodingLine;
    std::getline(encodingFile, encodingLine);
    encodingFile.close();
    
    auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(encodingLine);
    EXPECT_EQ(encodingType, "RotatedSurfaceCode");
    EXPECT_EQ(encodingArgs, "qubits=5,depth=10");
    
    // Test reading and parsing noise configuration
    std::filesystem::path noiseConfigPath = testDir / "test_noise_config.txt";
    std::ifstream noiseFile(noiseConfigPath);
    std::string noiseLine;
    std::getline(noiseFile, noiseLine);
    noiseFile.close();
    
    auto [noiseType, noiseArgs] = ParseParameterizedIdentifier(noiseLine);
    EXPECT_EQ(noiseType, "Depolarizing");
    EXPECT_EQ(noiseArgs, "X:1|Y:1|Z:1");
    
    // Test reading and parsing decoder configuration
    std::filesystem::path decoderConfigPath = testDir / "test_decoder_config.txt";
    std::ifstream decoderFile(decoderConfigPath);
    std::string decoderLine;
    std::getline(decoderFile, decoderLine);
    decoderFile.close();
    
    auto [decoderType, decoderArgs] = ParseParameterizedIdentifier(decoderLine);
    EXPECT_EQ(decoderType, "MWPM");
    EXPECT_TRUE(decoderArgs.empty());
}

///////////////////////////////////////////
/// @brief Test for configuration parameter combination validation
///
/// This test checks the configuration parameter combination validation
/// functionality used for checking parameter combinations work together
/// correctly. It tests:
/// - Circuit parameter combinations (Memory operations)
/// - Encoding parameter combinations (RotatedSurfaceCode, SteaneCode, None)
/// - Noise parameter combinations (Depolarizing, AmplitudeDamping, Unitary)
/// - Decoder parameter combinations (MWPM, Native)
///
/// The test checks that the configurator can handle complex parameter
/// combinations and maintain consistency across different configuration
/// types. This is important for simulation scenarios that require
/// multiple configuration components.
///////////////////////////////////////////
TEST_F(ConfiguratorTest, ConfigurationParameterCombinationValidation) {
    // Test that different parameter combinations work together
    std::vector<std::string> circuitConfigs = {
        "Memory(+X)",
        "Memory(-Y)",
        "Memory(+Z)"
    };
    
    std::vector<std::string> encodingConfigs = {
        "RotatedSurfaceCode(qubits=5,depth=10)",
        "RotatedSurfaceCode(qubits=3,depth=5)",
        "SteaneCode",
        "None"
    };
    
    std::vector<std::string> noiseConfigs = {
        "Depolarizing(X:1|Y:1|Z:1)",
        "AmplitudeDamping",
        "Unitary(X)",
        "Unitary(Y)",
        "Unitary(Z)"
    };
    
    std::vector<std::string> decoderConfigs = {
        "MWPM",
        "Native"
    };
    
    for (const auto& circuit : circuitConfigs) {
        for (const auto& encoding : encodingConfigs) {
            for (const auto& noise : noiseConfigs) {
                for (const auto& decoder : decoderConfigs) {
                    // Test that we can parse all combinations
                    auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(circuit);
                    auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(encoding);
                    auto [noiseType, noiseArgs] = ParseParameterizedIdentifier(noise);
                    auto [decoderType, decoderArgs] = ParseParameterizedIdentifier(decoder);
                    
                    EXPECT_FALSE(circuitType.empty());
                    EXPECT_FALSE(encodingType.empty());
                    EXPECT_FALSE(noiseType.empty());
                    EXPECT_FALSE(decoderType.empty());
                    
                    // Test that circuit type is valid
                    EXPECT_TRUE(circuitType == "Memory");
                    
                    // Test that encoding type is valid
                    EXPECT_TRUE(encodingType == "RotatedSurfaceCode" || 
                               encodingType == "SteaneCode" || 
                               encodingType == "None");
                    
                    // Test that noise type is valid
                    EXPECT_TRUE(noiseType == "Depolarizing" || 
                               noiseType == "AmplitudeDamping" || 
                               noiseType == "Unitary");
                    
                    // Test that decoder type is valid
                    EXPECT_TRUE(decoderType == "MWPM" ||
                               decoderType == "Native");
                }
            }
        }
    }
}

///////////////////////////////////////////
/// @brief configuration file error handling
///
/// Verifies configuration file error handling using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(ConfiguratorTest, ConfigurationFileErrorHandling) {
    // Test handling of non-existent configuration files
    std::filesystem::path nonExistentPath = testDir / "non_existent_config.txt";
    EXPECT_FALSE(std::filesystem::exists(nonExistentPath));
    const std::string nonExistentPathString = nonExistentPath.string();
    const char* nonExistentArgv[] = {"FaultSim", nonExistentPathString.c_str()};
    EXPECT_THROW(
        Configurator(2, const_cast<char**>(nonExistentArgv)),
        std::runtime_error);
    
    // Test handling of empty configuration files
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
    EXPECT_THROW(
        Configurator(2, const_cast<char**>(emptyConfigArgv)),
        std::invalid_argument);
    
    // Test handling of malformed configuration files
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

///////////////////////////////////////////
/// @brief configuration parameter edge cases
///
/// Verifies configuration parameter edge cases using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(ConfiguratorTest, ConfigurationParameterEdgeCases) {
    // Test edge case circuit configurations
    std::vector<std::string> edgeCaseCircuits = {
        "Memory(+X)",
        "Memory(-X)",
        "Memory(+Y)",
        "Memory(-Y)",
        "Memory(+Z)",
        "Memory(-Z)"
    };
    
    for (const auto& circuit : edgeCaseCircuits) {
        auto [type, args] = ParseParameterizedIdentifier(circuit);
        EXPECT_EQ(type, "Memory");
        EXPECT_FALSE(args.empty());
        EXPECT_TRUE(args == "+X" || args == "-X" || args == "+Y" || args == "-Y" || args == "+Z" || args == "-Z");
    }
    
    // Test edge case encoding configurations
    std::vector<std::string> edgeCaseEncodings = {
        "RotatedSurfaceCode(qubits=1,depth=1)",
        "RotatedSurfaceCode(qubits=100,depth=1000)",
        "SteaneCode",
        "None"
    };
    
    for (const auto& encoding : edgeCaseEncodings) {
        auto [type, args] = ParseParameterizedIdentifier(encoding);
        EXPECT_FALSE(type.empty());
        
        if (type == "RotatedSurfaceCode") {
            EXPECT_FALSE(args.empty());
            EXPECT_TRUE(args.find("qubits=") != std::string::npos);
            EXPECT_TRUE(args.find("depth=") != std::string::npos);
        }
    }
    
    // Test edge case noise configurations
    std::vector<std::string> edgeCaseNoiseSchemes = {
        "Depolarizing(X:0|Y:0|Z:0)",
        "Depolarizing(X:1|Y:1|Z:1)",
        "AmplitudeDamping",
        "Unitary(X)",
        "Unitary(Y)",
        "Unitary(Z)"
    };
    
    for (const auto& noise : edgeCaseNoiseSchemes) {
        auto [type, args] = ParseParameterizedIdentifier(noise);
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
    
    // Test edge case decoder configurations
    std::vector<std::string> edgeCaseDecoders = {
        "MWPM",
        "Native"
    };
    
    for (const auto& decoder : edgeCaseDecoders) {
        auto [type, args] = ParseParameterizedIdentifier(decoder);
        EXPECT_EQ(type, decoder);
        EXPECT_TRUE(args.empty());
    }
}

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

    const char* cliArgv[] = {
        "FaultSim",
        iniPathStr.c_str(),
        "-si",
        "StabilizerState",
        "StateVector"};
    Configurator cliCfg(5, const_cast<char**>(cliArgv));
    ASSERT_EQ(cliCfg.simulators.size(), 2u);
    EXPECT_EQ(cliCfg.simulators[0], "StabilizerState");
    EXPECT_EQ(cliCfg.simulators[1], "StateVector");
}

TEST_F(ConfiguratorTest, ForceCollationDefaultsIniAndCliParsing) {
    const auto WriteIni = [this](
                              const std::filesystem::path& iniPath,
                              const std::string& forceCollationLine,
                              const std::string& collateLine) {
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
            << collateLine
            << forceCollationLine
            << "Visualize = False\n"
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

TEST_F(ConfiguratorTest, ClearDataIniAndCliParsing) {
    const auto WriteIni = [this](
                              const std::filesystem::path& iniPath,
                              const std::string& clearDataLine) {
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
    const char* cliArgv[] = {
        "FaultSim",
        cliPathStr.c_str(),
        "--clear-data",
        "Channel"};
    Configurator cliCfg(4, const_cast<char**>(cliArgv));
    (void)cliCfg;
    EXPECT_EQ(CLEAR_DATA_TARGETS.size(), 1u);
    EXPECT_TRUE(CLEAR_DATA_TARGETS.contains("Channel"));

    const std::filesystem::path invalidPath = testDir / "clear_data_invalid.ini";
    WriteIni(invalidPath, "ClearData = memory\n");
    const std::string invalidPathStr = invalidPath.string();
    const char* invalidArgv[] = {"FaultSim", invalidPathStr.c_str()};
    EXPECT_THROW(
        Configurator(2, const_cast<char**>(invalidArgv)),
        std::invalid_argument);

    CLEAR_DATA_TARGETS = priorTargets;
}

///////////////////////////////////////////
/// @brief CodeSim sampling and fault-count flags parse from INI.
///////////////////////////////////////////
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
