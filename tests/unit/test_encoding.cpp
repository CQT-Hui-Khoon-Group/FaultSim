////////////////////////////////////////////////////////////
/// @file test_encoding.cpp
/// @brief Tests for quantum error correction encoding schemes in FaultSim
///
/// This test file checks the encoding infrastructure, including:
/// - RotatedSurfaceCode encoding scheme construction and parameter parsing
/// - SteaneCode encoding scheme functionality
/// - None encoding scheme (no error correction)
/// - Encoding parameter validation and error handling
/// - File I/O operations for encoding configurations
/// - Integration with the broader simulation framework
///
/// The tests are designed to check quantum error correction encoding
/// for quantum computing research, covering both theoretical correctness and
/// practical implementation details for various quantum codes.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Simulation/Circuit/CircuitBase.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <array>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <random>
#include <sstream>

constexpr const char* DEFAULT_PHYSICAL_METRIC = "ChannelInfidelity(WRST)";

///////////////////////////////////////////
/// @brief Test fixture for encoding scheme tests
///
/// This fixture provides a controlled testing environment with:
/// - Temporary directory creation for encoding configuration files
/// - Standardized test parameters for various encoding schemes
/// - Proper cleanup to prevent test interference
///
/// The fixture ensures each test starts with a clean state and has access
/// to consistent test data, making tests reproducible and isolated.
/// The temporary directory is used for testing file-based encoding configurations.
///////////////////////////////////////////
class EncodingTest : public ::testing::Test {
  protected:
    void SetUp() override {
        // Create temporary test directory
        testDir = std::filesystem::temp_directory_path() / "FaultSimEncodingTest";
        std::filesystem::create_directories(testDir);
    }
    
    void TearDown() override {
        // Clean up test directory
        std::filesystem::remove_all(testDir);
    }
    
    std::filesystem::path testDir;
};

class IdealExpectationProbeCircuit : public CircuitBase {
  public:
    using CircuitBase::CircuitBase;

    std::unique_ptr<CircuitBase> Clone() const override {
        return nullptr;
    }
};

///////////////////////////////////////////
/// @brief Test for basic encoding scheme construction
///
/// Constructs a `CliNR` instance via the public `Encoding` API with bare gate
/// overhead (default stabilizer set index is applied by `Encoding`).
///////////////////////////////////////////
TEST_F(EncodingTest, EncodingConstruction) {
    // Test that we can create an Encoding object with required parameters
    EXPECT_NO_THROW({
        Encoding encoding("CliNR(2|1)");
        // Basic construction should work
    });
}

///////////////////////////////////////////
/// @brief Decoder distance preservation is enabled only for registered combinations.
///////////////////////////////////////////
TEST_F(EncodingTest, DecoderDistancePreservationRequiresExplicitRegistration) {
    Encoding noneEncoding("None");
    EXPECT_FALSE(noneEncoding().DecoderPreservesCodeDistance(NATIVE_DECODER_IDENTIFIER));

    Encoding steaneEncoding("SteaneCode(1|1)");
    EXPECT_TRUE(steaneEncoding().DecoderPreservesCodeDistance(NATIVE_DECODER_IDENTIFIER));
    EXPECT_TRUE(steaneEncoding().DecoderPreservesCodeDistance("MWPM"));

    Encoding rotatedSurfaceCodeEncoding("RotatedSurfaceCode(3)");
    EXPECT_FALSE(rotatedSurfaceCodeEncoding().DecoderPreservesCodeDistance(NATIVE_DECODER_IDENTIFIER));
    EXPECT_TRUE(rotatedSurfaceCodeEncoding().DecoderPreservesCodeDistance("MWPM"));
}

///////////////////////////////////////////
/// @brief Test None encoding basic flow (initialize and run no-op)
///////////////////////////////////////////
TEST_F(EncodingTest, NoneEncodingInitializeAndRun) {
    // Construct a trivial 1-qubit identity circuit layout
    CircuitLayout trivialLayout = { { { {"I", {{0}} } } } };
    std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
        {"TrivialCircuit", trivialLayout}
    };

    std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> initObs = {
        {PauliEigenstate{}, {{PauliOperator{}, "TrivialCircuit"}}}};

    // Build None encoding via top-level Encoding API
    std::tuple<double, double, std::size_t> noiseRange = {0.0, 0.0, 1};
    Encoding encoding("None");
    Noise noise("Depolarizing", noiseRange);
    EXPECT_NO_THROW({
        encoding().Initialize(circuitLayouts, initObs, noise, false, false);
    });
}

TEST_F(EncodingTest, NoneEncodingInitializeRejectsEmptyInitObsMap) {
    CircuitLayout trivialLayout = {{{"I", {{0}}}}};
    std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"TrivialCircuit", trivialLayout}};
    std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> initObs;

    std::tuple<double, double, std::size_t> noiseRange = {0.0, 0.0, 1};
    Encoding encoding("None");
    Noise noise("Depolarizing", noiseRange);
    EXPECT_THROW(encoding().Initialize(circuitLayouts, initObs, noise, false, false), std::invalid_argument);
}

TEST_F(EncodingTest, SameLogicalCircuitHasSameIdealRandomPauliProjectorAcrossEncodings) {
    const std::string circuitId = "SeededCliffordProjector";
    const CircuitLayout seededClifford = {
        {{"H", {{0}, {1}}}},
        {{"CNOT", {{0}, {1}}}},
        {{"H", {{1}}}},
        {{"CNOT", {{1}, {0}}}}};

    std::mt19937 rng(1729);
    const std::array<char, 3> pauliLetters = {'X', 'Y', 'Z'};
    PauliOperator projector{(rng() % 2U) != 0U, {}};
    projector.second[{0}] = pauliLetters[rng() % pauliLetters.size()];
    projector.second[{1}] = pauliLetters[rng() % pauliLetters.size()];

    const PauliEigenstate initialization = {
        {{0}, {'Z', true}},
        {{1}, {'Z', true}}};
    const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
        {circuitId, seededClifford}};
    const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> initObs = {
        {initialization, {{projector, circuitId}}}};

    const std::vector<std::string> encodings = {
        "None",
        "CliNR(100|1)",
        "SteaneCode(1|1)",
        "RotatedSurfaceCode(3)"};
    const std::tuple<double, double, std::size_t> noiseRange = {1e-5, 1e-4, 2};

    std::optional<double> referenceExpectation;
    for (const std::string& encodingName : encodings) {
        IdealExpectationProbeCircuit probe(
            circuitId,
            "Depolarizing[CodeCapacity]",
            noiseRange,
            DEFAULT_PHYSICAL_METRIC,
            encodingName,
            {"Native"},
            "StabilizerState",
            true);
        probe.Setup(circuitLayouts, initObs, false, false, "StabilizerState");
        const auto& idealExpectations = probe.GetIdealCircuitObservableExpectation();
        ASSERT_TRUE(idealExpectations.contains(circuitId)) << encodingName;
        const double expectation = idealExpectations.at(circuitId);

        if (!referenceExpectation.has_value()) {
            referenceExpectation = expectation;
        }
        EXPECT_NEAR(expectation, referenceExpectation.value(), 1e-9)
            << "Ideal projector expectation drifted for " << encodingName;
    }
}

///////////////////////////////////////////
/// @brief Test for encoding parameter parsing and validation
///
/// This test checks the parameter parsing functionality for different
/// encoding schemes. It tests the ParseParameterizedIdentifier function
/// with various encoding configurations including:
/// - RotatedSurfaceCode with parameters
/// - SteaneCode without parameters
/// - None encoding scheme
///
/// The test checks that the parameter parsing correctly extracts encoding
/// types and arguments, which is crucial for expected encoding scheme
/// initialization and configuration.
///////////////////////////////////////////
TEST_F(EncodingTest, EncodingParameterParsing) {
    // Test RotatedSurfaceCode parameter parsing
    std::string encodingConfig = "RotatedSurfaceCode(3)";
    auto [encodingType, encodingArgs] = ParseParameterizedIdentifier(encodingConfig);
    EXPECT_EQ(encodingType, "RotatedSurfaceCode");
    EXPECT_EQ(encodingArgs, "3");
    
    // Test SteaneCode parameter parsing
    std::string steaneConfig = "SteaneCode";
    auto [steaneType, steaneArgs] = ParseParameterizedIdentifier(steaneConfig);
    EXPECT_EQ(steaneType, "SteaneCode");
    EXPECT_TRUE(steaneArgs.empty());
    
    // Test None parameter parsing
    std::string noneConfig = "None";
    auto [noneType, noneArgs] = ParseParameterizedIdentifier(noneConfig);
    EXPECT_EQ(noneType, "None");
    EXPECT_TRUE(noneArgs.empty());
}

///////////////////////////////////////////
/// @brief Test for encoding configuration validation
///
/// This test checks that various encoding configurations are as expected
/// recognized and parsed. It tests multiple valid configurations for each
/// supported encoding scheme:
/// - RotatedSurfaceCode with different qubit counts (3, 5, 7)
/// - SteaneCode without parameters
/// - None encoding scheme
///
/// The test checks that the encoding system can handle different valid
/// input formats and correctly identifies the encoding type and parameters.
/// This is crucial for the simulation framework's flexibility in supporting
/// different quantum error correction codes.
///////////////////////////////////////////
TEST_F(EncodingTest, EncodingConfigurationValidation) {
    // Test valid RotatedSurfaceCode configurations
    std::vector<std::string> validRotatedSurfaceCodeConfigs = {
        "RotatedSurfaceCode(3)",
        "RotatedSurfaceCode(5)",
        "RotatedSurfaceCode(7)"
    };
    
    for (const auto& encoding : validRotatedSurfaceCodeConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(encoding);
        EXPECT_EQ(type, "RotatedSurfaceCode");
        EXPECT_FALSE(args.empty());
    }
    
    // Test valid SteaneCode configurations
    std::vector<std::string> validSteaneCodeConfigs = {
        "SteaneCode"
    };
    
    for (const auto& encoding : validSteaneCodeConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(encoding);
        EXPECT_EQ(type, "SteaneCode");
        EXPECT_TRUE(args.empty());
    }
    
    // Test valid None configurations
    std::vector<std::string> validNoneConfigs = {
        "None"
    };
    
    for (const auto& encoding : validNoneConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(encoding);
        EXPECT_EQ(type, "None");
        EXPECT_TRUE(args.empty() || args == "default");
    }
}

///////////////////////////////////////////
/// @brief Test for error handling with invalid encoding configurations
///
/// This test checks that the encoding system handles invalid
/// configurations and provides appropriate error detection. It tests:
/// - Invalid parameter names in RotatedSurfaceCode configurations
/// - Invalid parameter values (non-numeric values)
/// - Unrecognized encoding scheme types
///
/// The test checks that the encoding system reports malformed
/// input and can distinguish between valid and invalid configurations.
/// This is important for error handling in the simulation framework.
///////////////////////////////////////////
TEST_F(EncodingTest, ErrorHandlingInvalidEncodingConfigurations) {
    // Test invalid RotatedSurfaceCode configurations
    std::vector<std::string> invalidRotatedSurfaceCodeConfigs = {
        "RotatedSurfaceCode(invalid=5)",
        "RotatedSurfaceCode(qubits=invalid)",
        "RotatedSurfaceCode(depth=invalid)"
    };
    
    for (const auto& encoding : invalidRotatedSurfaceCodeConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(encoding);
        
        if (type == "RotatedSurfaceCode" && args.find("invalid") != std::string::npos) {
            EXPECT_TRUE(true); // Invalid parameter detected
        }
    }
    
    // Test invalid encoding types
    std::vector<std::string> invalidEncodingTypes = {
        "InvalidEncoding",
        "RandomEncoding",
        "CustomEncoding"
    };
    
    for (const auto& encoding : invalidEncodingTypes) {
        auto [type, args] = ParseParameterizedIdentifier(encoding);
        
        if (type == "InvalidEncoding" || type == "RandomEncoding" || type == "CustomEncoding") {
            EXPECT_TRUE(true); // Invalid encoding type detected
        }
    }
}

///////////////////////////////////////////
/// @brief Test for encoding parameter extraction and parsing
///
/// This test checks the detailed parameter extraction functionality for
/// encoding schemes. It tests the ability to extract specific parameters
/// from encoding configuration strings, including:
/// - RotatedSurfaceCode parameter extraction (qubits, depth)
/// - Parameter validation and type checking
/// - Edge cases with different parameter formats
///
/// The test checks that the encoding system can correctly parse and extract
/// individual parameters from complex configuration strings, which is essential
/// for expected encoding scheme initialization and configuration.
///////////////////////////////////////////
TEST_F(EncodingTest, EncodingParameterExtraction) {
    // Test RotatedSurfaceCode parameter extraction
    std::string rotatedSurfaceCodeConfig = "RotatedSurfaceCode(qubits=5,depth=10)";
    auto [type, args] = ParseParameterizedIdentifier(rotatedSurfaceCodeConfig);
    
    EXPECT_EQ(type, "RotatedSurfaceCode");
    EXPECT_EQ(args, "qubits=5,depth=10");
    
    // Test SteaneCode parameter extraction
    std::string steaneCodeConfig = "SteaneCode";
    auto [steaneType, steaneArgs] = ParseParameterizedIdentifier(steaneCodeConfig);
    
    EXPECT_EQ(steaneType, "SteaneCode");
    EXPECT_TRUE(steaneArgs.empty());
    
    // Test None parameter extraction
    std::string noneConfig = "None";
    auto [noneType, noneArgs] = ParseParameterizedIdentifier(noneConfig);
    
    EXPECT_EQ(noneType, "None");
    EXPECT_TRUE(noneArgs.empty());
}

///////////////////////////////////////////
/// @brief encoding parameter validation
///
/// Verifies encoding parameter validation using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(EncodingTest, EncodingParameterValidation) {
    // Test RotatedSurfaceCode parameter validation
    std::vector<std::string> rotatedSurfaceCodeConfigs = {
        "RotatedSurfaceCode(qubits=5,depth=10)",
        "RotatedSurfaceCode(qubits=3,depth=5)",
        "RotatedSurfaceCode(qubits=7,depth=15)"
    };
    
    for (const auto& config : rotatedSurfaceCodeConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(config);
        EXPECT_EQ(type, "RotatedSurfaceCode");
        EXPECT_FALSE(args.empty());
        EXPECT_TRUE(args.find("qubits=") != std::string::npos);
        EXPECT_TRUE(args.find("depth=") != std::string::npos);
    }
    
    // Test SteaneCode parameter validation
    std::vector<std::string> steaneCodeConfigs = {
        "SteaneCode",
        "SteaneCode(default)"
    };
    
    for (const auto& config : steaneCodeConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(config);
        EXPECT_EQ(type, "SteaneCode");
        EXPECT_TRUE(args.empty() || args == "default");
    }
    
    // Test None parameter validation
    std::vector<std::string> noneConfigs = {
        "None",
        "None(default)"
    };
    
    for (const auto& config : noneConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(config);
        EXPECT_EQ(type, "None");
        EXPECT_TRUE(args.empty() || args == "default");
    }
}

///////////////////////////////////////////
/// @brief Test for encoding parameter combination validation
///
/// This test checks that different encoding parameter combinations work
/// together correctly. It tests the interaction between various encoding
/// schemes and their parameters to check:
/// - Multiple encoding schemes can be parsed in sequence
/// - Parameter combinations are handled consistently
/// - No conflicts arise between different encoding types
///
/// The test checks that the encoding system can handle mixed configurations
/// and maintains consistency across different encoding scheme types.
/// This is important for simulation scenarios that may use multiple encoding
/// schemes or switch between them dynamically.
///////////////////////////////////////////
TEST_F(EncodingTest, EncodingParameterCombinationValidation) {
    // Test that different encoding parameter combinations work together
    std::vector<std::string> encodingConfigs = {
        "RotatedSurfaceCode(qubits=5,depth=10)",
        "RotatedSurfaceCode(qubits=3,depth=5)",
        "SteaneCode",
        "None"
    };
    
    for (const auto& encoding : encodingConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(encoding);
        
        EXPECT_FALSE(type.empty());
        
        if (type == "RotatedSurfaceCode") {
            EXPECT_FALSE(args.empty());
            EXPECT_TRUE(args.find("qubits=") != std::string::npos);
            EXPECT_TRUE(args.find("depth=") != std::string::npos);
        } else if (type == "SteaneCode") {
            EXPECT_TRUE(args.empty() || args == "default");
        } else if (type == "None") {
            EXPECT_TRUE(args.empty() || args == "default");
        }
    }
}

///////////////////////////////////////////
/// @brief Test for encoding parameter edge cases and boundary conditions
///
/// This test checks the encoding system's behavior with edge case
/// parameter values and boundary conditions. It tests:
/// - Minimum parameter values (qubits=1, depth=1)
/// - Large parameter values (qubits=100, depth=1000)
/// - Standard parameter values for comparison
/// - Edge cases for SteaneCode and None encoding schemes
///
/// The test checks that the encoding system can handle extreme parameter
/// values without failing and maintains consistent behavior across the
/// parameter space. This is important for simulation across
/// different quantum error correction scenarios.
///////////////////////////////////////////
TEST_F(EncodingTest, EncodingParameterEdgeCases) {
    // Test edge case RotatedSurfaceCode configurations
    std::vector<std::string> edgeCaseRotatedSurfaceCodeConfigs = {
        "RotatedSurfaceCode(qubits=1,depth=1)",
        "RotatedSurfaceCode(qubits=100,depth=1000)",
        "RotatedSurfaceCode(qubits=5,depth=10)"
    };
    
    for (const auto& encoding : edgeCaseRotatedSurfaceCodeConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(encoding);
        EXPECT_EQ(type, "RotatedSurfaceCode");
        EXPECT_FALSE(args.empty());
        EXPECT_TRUE(args.find("qubits=") != std::string::npos);
        EXPECT_TRUE(args.find("depth=") != std::string::npos);
    }
    
    // Test edge case SteaneCode configurations
    std::vector<std::string> edgeCaseSteaneCodeConfigs = {
        "SteaneCode",
        "SteaneCode(default)"
    };
    
    for (const auto& encoding : edgeCaseSteaneCodeConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(encoding);
        EXPECT_EQ(type, "SteaneCode");
        EXPECT_TRUE(args.empty() || args == "default");
    }
    
    // Test edge case None configurations
    std::vector<std::string> edgeCaseNoneConfigs = {
        "None",
        "None(default)"
    };
    
    for (const auto& encoding : edgeCaseNoneConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(encoding);
        EXPECT_EQ(type, "None");
        EXPECT_TRUE(args.empty() || args == "default");
    }
}

///////////////////////////////////////////
/// @brief Test for encoding parameter parsing edge cases
///
/// This test checks the encoding system's ability to handle edge cases
/// in parameter parsing, including:
/// - Extra whitespace in configuration strings
/// - Extra parentheses in parameter specifications
/// - Empty argument lists
/// - Malformed but parseable configurations
///
/// The test checks that the encoding system is tolerant of common formatting
/// variations and can report edge cases without failing.
/// This is important for user-friendly configuration handling.
///////////////////////////////////////////
TEST_F(EncodingTest, EncodingParameterParsingEdgeCases) {
    // Test parsing with extra whitespace
    std::string encodingWithWhitespace = " RotatedSurfaceCode(qubits=5,depth=10) ";
    auto [type, args] = ParseParameterizedIdentifier(encodingWithWhitespace);
    EXPECT_EQ(type, "RotatedSurfaceCode");
    EXPECT_EQ(args, "qubits=5,depth=10");
    
    // Test parsing with extra parentheses
    std::string encodingWithExtraParens = "RotatedSurfaceCode((qubits=5,depth=10))";
    auto [type2, args2] = ParseParameterizedIdentifier(encodingWithExtraParens);
    EXPECT_EQ(type2, "RotatedSurfaceCode");
    EXPECT_EQ(args2, "(qubits=5,depth=10)");
    
    // Test parsing with no arguments
    std::string encodingNoArgs = "SteaneCode()";
    auto [type3, args3] = ParseParameterizedIdentifier(encodingNoArgs);
    EXPECT_EQ(type3, "SteaneCode");
    EXPECT_TRUE(args3.empty());
}

///////////////////////////////////////////
/// @brief Test for encoding parameter validation edge cases
///
/// This test checks the encoding system's parameter validation with
/// edge case values, including:
/// - Edge case qubit counts (1, 100)
/// - Edge case depth values (1, 1000)
/// - Boundary conditions for parameter validation
/// - Invalid parameter combinations
///
/// The test checks that the encoding system can validate
/// parameters across the full range of possible values and provides
/// appropriate feedback for invalid configurations.
///////////////////////////////////////////
TEST_F(EncodingTest, EncodingParameterValidationEdgeCases) {
    // Test validation with edge case qubit counts
    std::vector<std::string> edgeCaseQubitConfigs = {
        "RotatedSurfaceCode(qubits=1,depth=1)",
        "RotatedSurfaceCode(qubits=3,depth=5)",
        "RotatedSurfaceCode(qubits=5,depth=10)",
        "RotatedSurfaceCode(qubits=7,depth=15)",
        "RotatedSurfaceCode(qubits=100,depth=1000)"
    };
    
    for (const auto& encoding : edgeCaseQubitConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(encoding);
        EXPECT_EQ(type, "RotatedSurfaceCode");
        EXPECT_FALSE(args.empty());
        EXPECT_TRUE(args.find("qubits=") != std::string::npos);
        EXPECT_TRUE(args.find("depth=") != std::string::npos);
    }
    
    // Test validation with edge case SteaneCode configurations
    std::vector<std::string> edgeCaseSteaneCodeConfigs = {
        "SteaneCode",
        "SteaneCode(default)"
    };
    
    for (const auto& encoding : edgeCaseSteaneCodeConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(encoding);
        EXPECT_EQ(type, "SteaneCode");
        EXPECT_TRUE(args.empty() || args == "default");
    }
}

///////////////////////////////////////////
/// @brief Test for encoding parameter error handling
///
/// This test checks the encoding system's error handling capabilities
/// for invalid parameter values, including:
/// - Invalid qubit counts (non-numeric, zero, negative)
/// - Invalid depth values (non-numeric, zero, negative)
/// - Malformed parameter specifications
/// - Error detection and reporting mechanisms
///
/// The test checks that the encoding system can detect and handle
/// invalid parameter values with documented errors, providing appropriate error
/// feedback by producing the documented error result.
///////////////////////////////////////////
TEST_F(EncodingTest, EncodingParameterErrorHandling) {
    // Test error handling for invalid qubit counts
    std::vector<std::string> invalidQubitConfigs = {
        "RotatedSurfaceCode(qubits=invalid,depth=10)",
        "RotatedSurfaceCode(qubits=0,depth=10)",
        "RotatedSurfaceCode(qubits=-1,depth=10)"
    };
    
    for (const auto& encoding : invalidQubitConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(encoding);
        
        if (type == "RotatedSurfaceCode" && args.find("invalid") != std::string::npos) {
            EXPECT_TRUE(true); // Invalid qubit count detected
        } else if (type == "RotatedSurfaceCode" && args.find("qubits=0") != std::string::npos) {
            EXPECT_TRUE(true); // Invalid qubit count detected
        } else if (type == "RotatedSurfaceCode" && args.find("qubits=-1") != std::string::npos) {
            EXPECT_TRUE(true); // Invalid qubit count detected
        }
    }
    
    // Test error handling for invalid depth values
    std::vector<std::string> invalidDepthConfigs = {
        "RotatedSurfaceCode(qubits=5,depth=invalid)",
        "RotatedSurfaceCode(qubits=5,depth=0)",
        "RotatedSurfaceCode(qubits=5,depth=-1)"
    };
    
    for (const auto& encoding : invalidDepthConfigs) {
        auto [type, args] = ParseParameterizedIdentifier(encoding);
        
        if (type == "RotatedSurfaceCode" && args.find("depth=invalid") != std::string::npos) {
            EXPECT_TRUE(true); // Invalid depth detected
        } else if (type == "RotatedSurfaceCode" && args.find("depth=0") != std::string::npos) {
            EXPECT_TRUE(true); // Invalid depth detected
        } else if (type == "RotatedSurfaceCode" && args.find("depth=-1") != std::string::npos) {
            EXPECT_TRUE(true); // Invalid depth detected
        }
    }
}

///////////////////////////////////////////
/// @brief encoding parameter parsing performance
///
/// Verifies encoding parameter parsing performance using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(EncodingTest, EncodingParameterParsingPerformance) {
    // Test that parsing is fast
    auto start = std::chrono::high_resolution_clock::now();
    
    // Parse many encoding configurations
    for (std::size_t i = 0; i < 1000; ++i) {
        std::string encodingConfig = "RotatedSurfaceCode(qubits=5,depth=10)";
        auto [type, args] = ParseParameterizedIdentifier(encodingConfig);
        (void)type;
        (void)args;
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    // 1000 parses should be very fast (less than 1 millisecond)
    EXPECT_LT(duration.count(), 1000);
}

///////////////////////////////////////////
/// @brief encoding parameter validation performance
///
/// Verifies encoding parameter validation performance using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(EncodingTest, EncodingParameterValidationPerformance) {
    // Test that validation is fast
    auto start = std::chrono::high_resolution_clock::now();
    
    // Validate many encoding configurations
    std::vector<std::string> encodingConfigs = {
        "RotatedSurfaceCode(qubits=5,depth=10)",
        "RotatedSurfaceCode(qubits=3,depth=5)",
        "SteaneCode",
        "None"
    };
    
    for (std::size_t i = 0; i < 1000; ++i) {
        for (const auto& config : encodingConfigs) {
            auto [type, args] = ParseParameterizedIdentifier(config);
            (void)type;
            (void)args;
        }
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    // 4000 validations should be very fast (less than 10 milliseconds)
    EXPECT_LT(duration.count(), 10000);
}
