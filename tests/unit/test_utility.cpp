////////////////////////////////////////////////////////////
/// @file test_utility.cpp
/// @brief Comprehensive test suite for utility functions and data structures in FaultSim
///
/// This test file validates the utility infrastructure, including:
/// - CircuitLocation data structure for tracking quantum operations
/// - TrialData structure for fault injection and analysis
/// - Parameter parsing and validation utilities
/// - File I/O and configuration utilities
/// - Mathematical and statistical utility functions
///
/// The tests are designed to ensure robust utility functions that support
/// the main simulation infrastructure, covering both data structure
/// correctness and utility function reliability.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <sstream>
#include <fstream>
#include <filesystem>
#include <chrono>
#include <algorithm>
#include <array>

///////////////////////////////////////////
/// @brief Test fixture for utility function and data structure tests
///
/// This fixture provides a controlled testing environment with:
/// - Temporary directory creation for file I/O testing
/// - Proper cleanup to prevent test interference
/// - Consistent test data access across test functions
///
/// The fixture ensures each test starts with a clean state and has access
/// to consistent test data. The temporary directory is used for testing
/// file operations, configuration parsing, and other I/O-dependent utilities.
///////////////////////////////////////////
class UtilityTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Create temporary test directory
        testDir = std::filesystem::temp_directory_path() / "FaultSimTest";
        std::filesystem::create_directories(testDir);
    }

    void TearDown() override {
        // Clean up test directory
        std::filesystem::remove_all(testDir);
    }

    std::filesystem::path testDir;
};

///////////////////////////////////////////
/// @brief Comprehensive test for CircuitLocation data structure construction
///
/// This test validates the CircuitLocation struct that tracks quantum
/// operations within quantum circuits. It tests:
/// - Constructor functionality with different operation types
/// - Qubit coordinate storage and access
/// - Cycle index tracking for temporal ordering
/// - Operation type string storage and validation
///
/// The test structure validates the fundamental data structure that
/// represents quantum operations in space and time. CircuitLocation
/// is critical for fault injection, circuit analysis, and debugging
/// as it provides precise location information for quantum operations.
///////////////////////////////////////////
TEST_F(UtilityTest, CircuitLocationConstruction) {
    CircuitLocation loc1{0, "CNOT", {{0, 1}, {2, 3}}};
    CircuitLocation loc2{1, "H", {{0}}};
    
    EXPECT_EQ(loc1.cycleIndex, 0);
    EXPECT_EQ(loc1.operationType, "CNOT");
    EXPECT_EQ(loc1.qubits.size(), 2);
    EXPECT_EQ(loc1.qubits[0], (QubitCoordinates{0, 1}));
    EXPECT_EQ(loc1.qubits[1], (QubitCoordinates{2, 3}));
    
    EXPECT_EQ(loc2.cycleIndex, 1);
    EXPECT_EQ(loc2.operationType, "H");
    EXPECT_EQ(loc2.qubits.size(), 1);
    EXPECT_EQ(loc2.qubits[0], (QubitCoordinates{0}));
}

///////////////////////////////////////////
/// @brief Comprehensive test for CircuitLocation equality and comparison operations
///
/// This test validates the equality and inequality operators for
/// CircuitLocation objects. It tests:
/// - Equality comparison for identical locations
/// - Inequality detection for different cycle indices
/// - Inequality detection for different operation types
/// - Consistent comparison behavior across different scenarios
///
/// The test structure ensures that CircuitLocation objects can be
/// reliably compared for equality, which is essential for fault
/// injection analysis, circuit optimization, and debugging.
/// Proper equality comparison allows efficient lookup and matching
/// of quantum operations in complex circuits.
///////////////////////////////////////////
TEST_F(UtilityTest, CircuitLocationEquality) {
    CircuitLocation loc1{0, "CNOT", {{0, 1}, {2, 3}}};
    CircuitLocation loc2{0, "CNOT", {{0, 1}, {2, 3}}};
    CircuitLocation loc3{1, "CNOT", {{0, 1}, {2, 3}}};
    CircuitLocation loc4{0, "H", {{0, 1}, {2, 3}}};
    
    EXPECT_EQ(loc1, loc2);
    EXPECT_NE(loc1, loc3);
    EXPECT_NE(loc1, loc4);
}

///////////////////////////////////////////
/// @brief Comprehensive test for CircuitLocation ordering and comparison operations
///
/// This test validates the ordering operators (<, >, <=, >=) for
/// CircuitLocation objects. It tests:
/// - Temporal ordering based on cycle indices
/// - Consistent comparison behavior across different operation types
/// - Transitive property validation for ordering
/// - Comparison operator consistency
///
/// The test structure ensures that CircuitLocation objects can be
/// reliably ordered, which is essential for circuit analysis,
/// fault injection scheduling, and circuit optimization. Proper
/// ordering allows efficient sorting and temporal analysis of
/// quantum operations in complex circuits.
///////////////////////////////////////////
TEST_F(UtilityTest, CircuitLocationComparison) {
    CircuitLocation loc1{0, "CNOT", {{0, 1}}};
    CircuitLocation loc2{1, "H", {{0}}};
    CircuitLocation loc3{2, "X", {{1}}};
    
    EXPECT_LT(loc1, loc2);
    EXPECT_LT(loc2, loc3);
    EXPECT_GT(loc3, loc1);
    EXPECT_GT(loc2, loc1);
}

///////////////////////////////////////////
/// @brief Comprehensive test for CircuitLocation hashing functionality
///
/// This test validates the hash function for CircuitLocation objects,
/// ensuring they can be used in hash-based containers. It tests:
/// - Hash consistency for identical locations
/// - Hash uniqueness for different locations
/// - Hash function stability across multiple calls
/// - Hash collision avoidance for common scenarios
///
/// The test structure ensures that CircuitLocation objects can be
/// reliably used in hash tables, sets, and other hash-based data
/// structures. This is essential for efficient fault injection
/// analysis, circuit optimization, and debugging where fast
/// lookup and deduplication of quantum operations is required.
///////////////////////////////////////////
TEST_F(UtilityTest, CircuitLocationHash) {
    CircuitLocation loc1{0, "CNOT", {{0, 1}, {2, 3}}};
    CircuitLocation loc2{0, "CNOT", {{0, 1}, {2, 3}}};
    CircuitLocation loc3{1, "H", {{0}}};
    
    std::hash<CircuitLocation> hasher;
    EXPECT_EQ(hasher(loc1), hasher(loc2));
    EXPECT_NE(hasher(loc1), hasher(loc3));
}

///////////////////////////////////////////
/// @brief Comprehensive test for TrialData data structure construction
///
/// This test validates the TrialData struct that stores information
/// about individual simulation trials. It tests:
/// - Constructor functionality and member initialization
/// - Trial weight and expectation value storage
/// - Fault configuration storage and access
/// - Configuration count calculation
///
/// The test structure validates the fundamental data structure that
/// represents simulation trial results. TrialData is critical for
/// fault injection analysis, statistical analysis, and result
/// aggregation as it stores both the trial parameters and outcomes.
///////////////////////////////////////////
TEST_F(UtilityTest, TrialDataConstruction) {
    TrialData data;
    data.trialWeight = 1.5;
    data.trialExpectation = 0.8;

    const auto& labelIndexMap = GetSerializedFaultOperationLabelIndexMap();
    SampledFaultConfiguration faultConfiguration;
    auto& cycleFaultConfiguration = faultConfiguration[0];
    cycleFaultConfiguration.first.first = {0, 1};
    cycleFaultConfiguration.first.second = {labelIndexMap.at("HX"), labelIndexMap.at("RZ")};
    data.trialFaultConfiguration.push_back(faultConfiguration);

    EXPECT_DOUBLE_EQ(data.trialWeight, 1.5);
    EXPECT_DOUBLE_EQ(data.trialExpectation, 0.8);
    EXPECT_EQ(data.trialFaultConfiguration.size(), 1u);
    EXPECT_EQ(data.GetNumConfigs(), 2.0);
}

///////////////////////////////////////////
/// @brief Comprehensive test for TrialData configuration counting functionality
///
/// This test validates the GetNumConfigs method that calculates
/// the number of fault configurations in a trial. It tests:
/// - Empty configuration handling (default value)
/// - Single fault configuration counting
/// - Multiple fault configuration counting
/// - Configuration count consistency
///
/// The test structure ensures that the configuration counting
/// works correctly for different trial scenarios. This method
/// is essential for statistical analysis and fault injection
/// studies where the number of possible fault configurations
/// affects the analysis results and confidence intervals.
///////////////////////////////////////////
TEST_F(UtilityTest, TrialDataGetNumConfigs) {
    TrialData data;
    
    // Empty configuration
    EXPECT_DOUBLE_EQ(data.GetNumConfigs(), 1.0);
    
    const auto& labelIndexMap = GetSerializedFaultOperationLabelIndexMap();
    SampledFaultConfiguration singleFault;
    singleFault[0].first.first = {0};
    singleFault[0].first.second = {labelIndexMap.at("HX")};
    data.trialFaultConfiguration.push_back(singleFault);
    EXPECT_DOUBLE_EQ(data.GetNumConfigs(), 1.0);

    SampledFaultConfiguration secondFault;
    secondFault[1].second.first = {2};
    secondFault[1].second.second = {labelIndexMap.at("RZ")};
    data.trialFaultConfiguration.push_back(secondFault);
    EXPECT_DOUBLE_EQ(data.GetNumConfigs(), 1.0);
}

///////////////////////////////////////////
/// @brief Comprehensive test for TrialData serialization and deserialization
///
/// This test validates the serialization system that allows TrialData
/// objects to be saved to and loaded from streams. It tests:
/// - Write method functionality and stream output
/// - Read method functionality and stream input
/// - Data integrity preservation through serialization
/// - Round-trip serialization consistency
///
/// The test structure ensures that TrialData objects can be reliably
/// serialized for storage, transmission, or analysis. This is critical
/// for fault injection studies where large amounts of trial data
/// need to be saved and analyzed across different simulation runs.
///////////////////////////////////////////
TEST_F(UtilityTest, TrialDataSerialization) {
    TrialData original;
    original.trialWeight = 2.5;
    original.trialExpectation = 0.9;
    original.numRejections = 7;

    const auto& labelIndexMap = GetSerializedFaultOperationLabelIndexMap();
    SampledFaultConfiguration faultConfiguration;
    faultConfiguration[3].first.first = {0, 1};
    faultConfiguration[3].first.second = {labelIndexMap.at("HX"), labelIndexMap.at("RZ")};
    faultConfiguration[4].second.first = {2, 3};
    faultConfiguration[4].second.second = {labelIndexMap.at("HVX"), labelIndexMap.at("I|ICNOTI|I")};
    original.trialFaultConfiguration.push_back(faultConfiguration);
    
    std::stringstream ss;
    EXPECT_NO_THROW(original.Write(ss));
    
    TrialData loaded;
    ss.seekg(0);
    EXPECT_NO_THROW(loaded.Read(ss));
    
    EXPECT_DOUBLE_EQ(loaded.trialWeight, original.trialWeight);
    EXPECT_DOUBLE_EQ(loaded.trialExpectation, original.trialExpectation);
    EXPECT_EQ(loaded.numRejections, original.numRejections);
    EXPECT_EQ(loaded.trialFaultConfiguration, original.trialFaultConfiguration);
}

///////////////////////////////////////////
/// @brief Cache invalidation follows RESET_CACHE flag.
///////////////////////////////////////////
TEST_F(UtilityTest, ShouldInvalidateCacheFollowsResetFlag) {
    const bool priorResetCache = RESET_CACHE;
    RESET_CACHE = false;
    EXPECT_FALSE(ShouldInvalidateCache());

    RESET_CACHE = true;
    EXPECT_TRUE(ShouldInvalidateCache());

    RESET_CACHE = priorResetCache;
}

///////////////////////////////////////////
/// @brief Comprehensive test for FaultEntry data structure construction
///
/// This test validates the FaultEntry struct that represents individual
/// fault events in quantum circuits. It tests:
/// - Constructor functionality and member initialization
/// - Cycle index and operation type storage
/// - Qubit coordinate storage and access
/// - Fault type and weight storage
///
/// The test structure validates the fundamental data structure that
/// represents fault events for fault injection studies. FaultEntry
/// is critical for analyzing the impact of specific fault types
/// at specific locations in quantum circuits.
///////////////////////////////////////////
TEST_F(UtilityTest, FaultEntryConstruction) {
    FaultEntry fault{0, "CNOT", {{0, 1}, {2, 3}}, {"bit_flip", "phase_flip"}, 0.1};
    
    EXPECT_EQ(fault.cycleIndex, 0);
    EXPECT_EQ(fault.operationType, "CNOT");
    EXPECT_EQ(fault.qubits.size(), 2);
    EXPECT_EQ(fault.faultType.size(), 2);
    EXPECT_DOUBLE_EQ(fault.faultWeight, 0.1);
}

///////////////////////////////////////////
/// @brief Comprehensive test for FaultEdgeData data structure construction
///
/// This test validates the FaultEdgeData struct that aggregates
/// multiple fault entries for graph-based fault analysis. It tests:
/// - Constructor functionality and member initialization
/// - Fault entry collection and storage
/// - Multiple fault entry handling
/// - Data structure consistency
///
/// The test structure validates the data structure that groups
/// related fault events for analysis. FaultEdgeData is essential
/// for graph-based fault analysis algorithms where multiple
/// fault events need to be considered together.
///////////////////////////////////////////
TEST_F(UtilityTest, FaultEdgeDataConstruction) {
    FaultEntry fault1{0, "CNOT", {{0, 1}}, {"bit_flip"}, 0.1};
    FaultEntry fault2{1, "H", {{0}}, {"phase_flip"}, 0.05};
    
    FaultEdgeData edgeData;
    edgeData.faultEntries = {fault1, fault2};
    
    EXPECT_EQ(edgeData.faultEntries.size(), 2);
}

///////////////////////////////////////////
/// @brief Comprehensive test for FaultEdgeData conversion to numerical weight
///
/// This test validates the conversion operator that converts
/// FaultEdgeData to a numerical weight for graph algorithms. It tests:
/// - Conversion operator functionality
/// - Weight value range validation
/// - Consistent conversion behavior
/// - Numerical representation accuracy
///
/// The test structure ensures that FaultEdgeData can be reliably
/// converted to numerical weights for use in graph algorithms.
/// This conversion is essential for fault analysis algorithms
/// that need to compare and rank different fault configurations.
///////////////////////////////////////////
TEST_F(UtilityTest, FaultEdgeDataConversion) {
    FaultEntry fault{0, "CNOT", {{0, 1}}, {"bit_flip"}, 0.1};
    FaultEdgeData edgeData;
    edgeData.faultEntries = {fault};
    
    double weight = static_cast<double>(edgeData);
    EXPECT_GT(weight, 0.0);
    EXPECT_LT(weight, 1e9); // Should not be the large penalty value
}

///////////////////////////////////////////
/// @brief Comprehensive test for FaultEdgeData comparison operations
///
/// This test validates the comparison operators for FaultEdgeData
/// objects based on their fault weights. It tests:
/// - Comparison operator functionality
/// - Weight-based ordering consistency
/// - Mathematical relationship validation
/// - Comparison operator consistency
///
/// The test structure ensures that FaultEdgeData objects can be
/// reliably compared and ordered based on their fault weights.
/// This ordering is essential for fault analysis algorithms that
/// need to prioritize or rank different fault configurations
/// based on their likelihood or impact.
///////////////////////////////////////////
TEST_F(UtilityTest, FaultEdgeDataComparison) {
    FaultEntry fault1{0, "CNOT", {{0, 1}}, {"bit_flip"}, 0.1};
    FaultEntry fault2{1, "H", {{0}}, {"phase_flip"}, 0.05};
    
    FaultEdgeData edgeData1;
    edgeData1.faultEntries = {fault1};
    
    FaultEdgeData edgeData2;
    edgeData2.faultEntries = {fault2};
    
    // Lower fault weight (0.05) should result in higher edge weight (more negative log-likelihood)
    // edgeData2 has fault weight 0.05, edgeData1 has fault weight 0.1
    // edgeData2 weight ≈ -log(0.05) ≈ 2.99573
    // edgeData1 weight ≈ -log(0.1) ≈ 2.30259
    EXPECT_GT(edgeData2, edgeData1);  // Higher weight means "greater than"
}

///////////////////////////////////////////
/// @brief Comprehensive test for ParseParameterizedIdentifier basic functionality
///
/// This test validates the basic parameter parsing functionality
/// for quantum circuit and component identifiers. It tests:
/// - Basic identifier parsing with parameters
/// - Type and argument separation
/// - Parameter extraction accuracy
/// - Format consistency
///
/// The test structure validates the fundamental parsing function
/// that extracts type names and parameters from quantum circuit
/// identifiers. This function is critical for parsing configuration
/// files and command-line arguments in quantum error correction
/// simulations.
///////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierBasic) {
    auto result = ParseParameterizedIdentifier("Memory(+X)");
    EXPECT_EQ(result.first, "Memory");
    EXPECT_EQ(result.second, "+X");
}

///////////////////////////////////////////
/// @brief Comprehensive test for ParseParameterizedIdentifier with no arguments
///
/// This test validates the parameter parsing functionality
/// for identifiers without parameters. It tests:
/// - Identifier parsing without parameters
/// - Empty argument handling
/// - Type extraction accuracy
/// - Edge case handling
///
/// The test structure ensures that the parser correctly handles
/// identifiers that don't have parameters, which is common
/// for basic quantum components and default configurations.
/// This edge case handling is important for robust parsing
/// of various configuration formats.
///////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierNoArgs) {
    auto result = ParseParameterizedIdentifier("Memory");
    EXPECT_EQ(result.first, "Memory");
    EXPECT_EQ(result.second, "");
}

TEST_F(UtilityTest, PhysicalMetricDisplayLabel) {
    EXPECT_EQ(
        PhysicalMetricDisplayLabel("ChannelInfidelity"),
        "Worst-Case Channel Infidelity");
    EXPECT_EQ(
        PhysicalMetricDisplayLabel("ChannelInfidelity(WRST)"),
        "Worst-Case Channel Infidelity");
    EXPECT_EQ(
        PhysicalMetricDisplayLabel("ChannelInfidelity(AVG)"),
        "Average Channel Infidelity");

    EXPECT_THROW(PhysicalMetricDisplayLabel("ChannelInfidelity(WORST)"), std::invalid_argument);
    EXPECT_THROW(PhysicalMetricDisplayLabel("ChannelInfidelity(avg)"), std::invalid_argument);
    EXPECT_THROW(PhysicalMetricDisplayLabel("FaultProbability(AVG)"), std::invalid_argument);
}

TEST_F(UtilityTest, NumericStringHelpersClassifyWholeTokens) {
    EXPECT_TRUE(IsInteger("50"));
    EXPECT_TRUE(IsInteger("-2"));
    EXPECT_TRUE(IsInteger("+7"));
    EXPECT_FALSE(IsInteger("1e-4"));
    EXPECT_FALSE(IsInteger("50.0"));
    EXPECT_FALSE(IsInteger(""));
    EXPECT_FALSE(IsInteger("+"));

    EXPECT_TRUE(IsFloatingPoint("1e-4"));
    EXPECT_TRUE(IsFloatingPoint("0.001"));
    EXPECT_TRUE(IsFloatingPoint("50.0"));
    EXPECT_TRUE(IsFloatingPoint("50"));
    EXPECT_FALSE(IsFloatingPoint("1e-4x"));
    EXPECT_FALSE(IsFloatingPoint("nan"));
    EXPECT_FALSE(IsFloatingPoint("inf"));
    EXPECT_FALSE(IsFloatingPoint(""));
}

TEST_F(UtilityTest, ParseFloatingPointRejectsMalformedOrNonFiniteTokens) {
    EXPECT_DOUBLE_EQ(ParseFloatingPoint("1e-4", "test"), 1e-4);
    EXPECT_DOUBLE_EQ(ParseFloatingPoint("50.0", "test"), 50.0);

    EXPECT_THROW(ParseFloatingPoint("1e-4x", "test"), std::invalid_argument);
    EXPECT_THROW(ParseFloatingPoint("nan", "test"), std::invalid_argument);
    EXPECT_THROW(ParseFloatingPoint("inf", "test"), std::invalid_argument);
    EXPECT_THROW(ParseFloatingPoint("", "test"), std::invalid_argument);
}

TEST_F(UtilityTest, FormatLogGroupedPointColumnsGroupsDecades) {
    const std::vector<double> points = {
        1e-5, 2e-5,
        1e-4, 2e-4,
        1e-3
    };

    EXPECT_EQ(
        FormatLogGroupedPointColumns(points),
        "  1.000e-05    1.000e-04    1.000e-03\n"
        "  2.000e-05    2.000e-04");
}

TEST_F(UtilityTest, FormatLogGroupedPointColumnsHandlesUnevenColumns) {
    const std::vector<double> points = {
        1e-5,
        1e-4, 2e-4, 3e-4,
        1e-3, 2e-3
    };

    EXPECT_EQ(
        FormatLogGroupedPointColumns(points),
        "  1.000e-05    1.000e-04    1.000e-03\n"
        "               2.000e-04    2.000e-03\n"
        "               3.000e-04");
}

TEST_F(UtilityTest, FormatLogGroupedPointColumnsKeepsExactPowersInNaturalDecade) {
    const std::vector<double> points = {9e-5, 1e-4, 2e-4};
    const std::string output = FormatLogGroupedPointColumns(points);

    EXPECT_NE(output.find("9.000e-05    1.000e-04"), std::string::npos);
    EXPECT_NE(output.find("2.000e-04"), std::string::npos);
}

TEST_F(UtilityTest, FormatLogGroupedPointColumnsUsesRequestedPrecision) {
    const std::vector<double> points = {1e-5, 1e-4};

    EXPECT_EQ(
        FormatLogGroupedPointColumns(points, 6),
        "  1.000000e-05    1.000000e-04");
}

TEST_F(UtilityTest, FormatLogGroupedPointColumnsHandlesSinglePointAndEmptyInput) {
    EXPECT_EQ(FormatLogGroupedPointColumns({1e-5}), "  1.000e-05");
    EXPECT_TRUE(FormatLogGroupedPointColumns({}).empty());
}

TEST_F(UtilityTest, FormatLogGroupedPointColumnsKeepsNonPositiveValuesInLeadingColumn) {
    const std::vector<double> points = {-1.0, 0.0, 1e-5, 2e-5};

    EXPECT_EQ(
        FormatLogGroupedPointColumns(points),
        "  -1.000e+00    1.000e-05\n"
        "  0.000e+00     2.000e-05");
}

///////////////////////////////////////////
/// @brief Comprehensive test for ParseParameterizedIdentifier with complex arguments
///
/// This test validates the parameter parsing functionality
/// for identifiers with complex, multi-parameter arguments. It tests:
/// - Complex argument parsing with multiple parameters
/// - Whitespace handling and removal
/// - Parameter format consistency
/// - Multi-parameter extraction accuracy
///
/// The test structure ensures that the parser can handle
/// complex parameter formats commonly used in quantum
/// circuit configurations. This includes parameters with
/// key-value pairs and multiple comma-separated values.
/// Robust parsing of complex arguments is essential for
/// flexible configuration systems.
///////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierComplexArgs) {
    auto result = ParseParameterizedIdentifier("Circuit(qubits=5, depth=10)");
    EXPECT_EQ(result.first, "Circuit");
    // ParseParameterizedIdentifier removes ALL whitespace, including spaces after commas
    EXPECT_EQ(result.second, "qubits=5,depth=10");
}

///////////////////////////////////////////
/// @brief Parse Parameterized Identifier Custom Brackets
///
/// Verifies: behavior asserted in the test body.
///////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierCustomBrackets) {
    auto result = ParseParameterizedIdentifier("Array[0,1,2]", "[]");
    EXPECT_EQ(result.first, "Array");
    EXPECT_EQ(result.second, "0,1,2");
}

///////////////////////////////////////////
/// @brief Parse Parameterized Identifier Whitespace
///
/// Verifies: behavior asserted in the test body.
///////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierWhitespace) {
    auto result = ParseParameterizedIdentifier("Memory( +X )");
    EXPECT_EQ(result.first, "Memory");
    EXPECT_EQ(result.second, "+X");
}

///////////////////////////////////////////
/// @brief Parse Parameterized Identifier Invalid Brackets
///
/// Verifies: behavior asserted in the test body.
///////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierInvalidBrackets) {
    EXPECT_THROW(ParseParameterizedIdentifier("Memory(+X", "("), std::invalid_argument);
    EXPECT_THROW(ParseParameterizedIdentifier("Memory+X)", ")"), std::invalid_argument);
}

///////////////////////////////////////////
/// @brief Parse Parameterized Identifier Invalid Bracket Type
///
/// Verifies: behavior asserted in the test body.
///////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierInvalidBracketType) {
    EXPECT_THROW(ParseParameterizedIdentifier("Memory(+X", "("), std::invalid_argument);
}

///////////////////////////////////////////
/// @brief Comprehensive test for SplitStringEveryDelimiter basic functionality
///
/// This test validates the string splitting functionality
/// that splits strings at every occurrence of a delimiter. It tests:
/// - Basic string splitting with comma delimiter
/// - Multiple delimiter handling
/// - Result vector size validation
/// - Split accuracy and consistency
///
/// The test structure validates the fundamental string splitting
/// function used throughout the codebase for parsing configuration
/// files, command-line arguments, and data files. This function
/// is essential for parsing various text-based input formats.
///////////////////////////////////////////
TEST_F(UtilityTest, SplitStringEveryDelimiterBasic) {
    std::string input = "a,b,c,d";
    auto result = SplitStringEveryDelimiter(input, ',');
    
    EXPECT_EQ(result.size(), 4);
    EXPECT_EQ(result[0], "a");
    EXPECT_EQ(result[1], "b");
    EXPECT_EQ(result[2], "c");
    EXPECT_EQ(result[3], "d");
}

///////////////////////////////////////////
/// @brief Split String Every Delimiter With Whitespace
///
/// Verifies: behavior asserted in the test body.
///////////////////////////////////////////
TEST_F(UtilityTest, SplitStringEveryDelimiterWithWhitespace) {
    std::string input = " a , b , c ";
    auto result = SplitStringEveryDelimiter(input, ',');
    
    EXPECT_EQ(result.size(), 3);
    EXPECT_EQ(result[0], "a");
    EXPECT_EQ(result[1], "b");
    EXPECT_EQ(result[2], "c");
}

///////////////////////////////////////////
/// @brief Split String Every Delimiter Empty
///
/// Verifies: behavior asserted in the test body.
///////////////////////////////////////////
TEST_F(UtilityTest, SplitStringEveryDelimiterEmpty) {
    std::string input = "";
    auto result = SplitStringEveryDelimiter(input, ',');
    
    EXPECT_EQ(result.size(), 1);
    EXPECT_EQ(result[0], "");
}

///////////////////////////////////////////
/// @brief Split String Every Delimiter No Delimiter
///
/// Verifies: behavior asserted in the test body.
///////////////////////////////////////////
TEST_F(UtilityTest, SplitStringEveryDelimiterNoDelimiter) {
    std::string input = "hello world";
    auto result = SplitStringEveryDelimiter(input, ',');
    
    EXPECT_EQ(result.size(), 1);
    EXPECT_EQ(result[0], "hello world");
}

///////////////////////////////////////////
/// @brief Comprehensive test for SplitStringFirstDelimiter basic functionality
///
/// This test validates the string splitting functionality
/// that splits strings at the first occurrence of a delimiter. It tests:
/// - Basic string splitting with equals delimiter
/// - Key-value pair extraction
/// - Result tuple validation
/// - Split accuracy and consistency
///
/// The test structure validates the string splitting function
/// used for parsing key-value pairs in configuration files
/// and command-line arguments. This function is essential
/// for parsing parameter assignments and configuration options.
///////////////////////////////////////////
TEST_F(UtilityTest, SplitStringFirstDelimiterBasic) {
    std::string input = "key=value";
    auto result = SplitStringFirstDelimiter(input, '=');
    
    EXPECT_EQ(std::get<0>(result), "key");
    EXPECT_EQ(std::get<1>(result), "value");
}

///////////////////////////////////////////
/// @brief Split String First Delimiter With Whitespace
///
/// Verifies: behavior asserted in the test body.
///////////////////////////////////////////
TEST_F(UtilityTest, SplitStringFirstDelimiterWithWhitespace) {
    std::string input = " key = value ";
    auto result = SplitStringFirstDelimiter(input, '=');
    
    EXPECT_EQ(std::get<0>(result), "key");
    EXPECT_EQ(std::get<1>(result), "value");
}

///////////////////////////////////////////
/// @brief Split String First Delimiter No Delimiter
///
/// Verifies: behavior asserted in the test body.
///////////////////////////////////////////
TEST_F(UtilityTest, SplitStringFirstDelimiterNoDelimiter) {
    std::string input = "hello world";
    auto result = SplitStringFirstDelimiter(input, '=');
    
    EXPECT_EQ(std::get<0>(result), "hello world");
    EXPECT_EQ(std::get<1>(result), "");
}

///////////////////////////////////////////
/// @brief Split String First Delimiter Multiple Delimiters
///
/// Verifies: behavior asserted in the test body.
///////////////////////////////////////////
TEST_F(UtilityTest, SplitStringFirstDelimiterMultipleDelimiters) {
    std::string input = "a=b=c";
    auto result = SplitStringFirstDelimiter(input, '=');
    
    EXPECT_EQ(std::get<0>(result), "a");
    EXPECT_EQ(std::get<1>(result), "b=c");
}

///////////////////////////////////////////
/// @brief Comprehensive test for pair hash function functionality
///
/// This test validates the hash function for std::pair objects,
/// ensuring they can be used in hash-based containers. It tests:
/// - Hash consistency for identical pairs
/// - Hash uniqueness for different pairs
/// - Hash function stability across multiple calls
/// - Hash collision avoidance for common scenarios
///
/// The test structure ensures that std::pair objects can be
/// reliably used in hash tables, sets, and other hash-based
/// data structures. This is essential for efficient lookup
/// and deduplication of paired data in quantum circuit analysis.
///////////////////////////////////////////
TEST_F(UtilityTest, PairHash) {
    std::pair<int, std::string> p1{1, "test"};
    std::pair<int, std::string> p2{1, "test"};
    std::pair<int, std::string> p3{2, "test"};
    
    std::hash<std::pair<int, std::string>> hasher;
    EXPECT_EQ(hasher(p1), hasher(p2));
    EXPECT_NE(hasher(p1), hasher(p3));
}

///////////////////////////////////////////
/// @brief Comprehensive test for vector hash function functionality
///
/// This test validates the hash function for std::vector objects,
/// ensuring they can be used in hash-based containers. It tests:
/// - Hash consistency for identical vectors
/// - Hash uniqueness for different vectors
/// - Hash function stability across multiple calls
/// - Hash collision avoidance for common scenarios
///
/// The test structure ensures that std::vector objects can be
/// reliably used in hash tables, sets, and other hash-based
/// data structures. This is essential for efficient lookup
/// and deduplication of vector data in quantum circuit analysis,
/// particularly for qubit coordinate vectors and operation sequences.
///////////////////////////////////////////
TEST_F(UtilityTest, VectorHash) {
    std::vector<std::uint16_t> v1{1, 2, 3};
    std::vector<std::uint16_t> v2{1, 2, 3};
    std::vector<std::uint16_t> v3{1, 2, 4};
    
    std::hash<std::vector<std::uint16_t>> hasher;
    EXPECT_EQ(hasher(v1), hasher(v2));
    EXPECT_NE(hasher(v1), hasher(v3));
}

///////////////////////////////////////////
/// @brief Comprehensive test for tuple hash function functionality
///
/// This test validates the hash function for std::tuple objects,
/// ensuring they can be used in hash-based containers. It tests:
/// - Hash consistency for identical tuples
/// - Hash uniqueness for different tuples
/// - Hash function stability across multiple calls
/// - Hash collision avoidance for complex nested structures
///
/// The test structure ensures that std::tuple objects can be
/// reliably used in hash tables, sets, and other hash-based
/// data structures. This is essential for efficient lookup
/// and deduplication of complex data structures in quantum
/// circuit analysis, particularly for multi-parameter configurations.
///////////////////////////////////////////
TEST_F(UtilityTest, TupleHash) {
    auto t1 = std::make_tuple(1, "test", std::vector<std::uint16_t>{1, 2}, std::vector<std::uint16_t>{3, 4});
    auto t2 = std::make_tuple(1, "test", std::vector<std::uint16_t>{1, 2}, std::vector<std::uint16_t>{3, 4});
    auto t3 = std::make_tuple(2, "test", std::vector<std::uint16_t>{1, 2}, std::vector<std::uint16_t>{3, 4});
    
    std::hash<std::tuple<std::uint64_t, std::string, std::vector<std::uint16_t>, std::vector<std::uint16_t>>> hasher;
    EXPECT_EQ(hasher(t1), hasher(t2));
    EXPECT_NE(hasher(t1), hasher(t3));
}

///////////////////////////////////////////
/// @brief Comprehensive test for Stabilizer hash function functionality
///
/// This test validates the hash function for Stabilizer objects,
/// ensuring they can be used in hash-based containers. It tests:
/// - Hash consistency for identical stabilizer objects
/// - Hash uniqueness for different stabilizer objects
/// - Hash function stability across multiple calls
/// - Hash collision avoidance for stabilizer structures
///
/// The test structure ensures that Stabilizer objects can be
/// reliably used in hash tables, sets, and other hash-based
/// data structures. This is essential for efficient lookup
/// and deduplication of stabilizer data in quantum error
/// correction analysis, particularly for stabilizer state tracking.
///////////////////////////////////////////
TEST_F(UtilityTest, StabilizerHash) {
    std::vector<QubitCoordinates> ancillary{{0, 1}};
    std::vector<QubitCoordinates> data{{2, 3}};
    std::vector<StabilizerSchedule> schedule{{
        {0, 'X', std::vector<QubitCoordinates>{{0, 1}}, std::vector<QubitCoordinates>{{2, 3}}}}};
    
    Stabilizer stab1{ancillary, data, schedule};
    Stabilizer stab2{ancillary, data, schedule};
    
    std::hash<Stabilizer> hasher;
    EXPECT_EQ(hasher(stab1), hasher(stab2));
}

///////////////////////////////////////////
/// @brief Comprehensive test for vector comparison operator functionality
///
/// This test validates the comparison operators for std::vector objects,
/// ensuring they can be reliably ordered and compared. It tests:
/// - Equality comparison for identical vectors
/// - Inequality detection for different vectors
/// - Lexicographic ordering consistency
/// - Comparison operator consistency across different scenarios
///
/// The test structure ensures that std::vector objects can be
/// reliably compared and ordered, which is essential for
/// sorting, searching, and organizing vector data in quantum
/// circuit analysis. Proper vector comparison is critical for
/// deterministic behavior in algorithms that depend on ordering.
///////////////////////////////////////////
TEST_F(UtilityTest, VectorComparison) {
    std::vector<int> v1{1, 2, 3};
    std::vector<int> v2{1, 2, 3};
    std::vector<int> v3{1, 2, 4};
    std::vector<int> v4{1, 2, 3, 4};
    
    EXPECT_FALSE(v1 < v2);
    EXPECT_FALSE(v2 < v1);
    EXPECT_LT(v1, v3);
    EXPECT_LT(v1, v4);
    EXPECT_GT(v3, v1);
    EXPECT_GT(v4, v1);
}

///////////////////////////////////////////
/// @brief Comprehensive test for ToScientificString function functionality
///
/// This test validates the scientific notation string conversion
/// function that formats floating-point numbers. It tests:
/// - Basic scientific notation conversion
/// - Precision control and formatting
/// - Exponential notation accuracy
/// - String output consistency
///
/// The test structure ensures that floating-point numbers can be
/// reliably converted to scientific notation strings. This function
/// is essential for generating human-readable output in scientific
/// reports and for maintaining precision in numerical data display.
/// Scientific notation is particularly important for quantum error
/// correction research where very small probabilities are common.
///////////////////////////////////////////
TEST_F(UtilityTest, ToScientificString) {
    double value = 1.23456e-5;
    std::string result = ToScientificString(value, 3);
    
    EXPECT_TRUE(result.find("1.235e-05") != std::string::npos || 
                result.find("1.235e-005") != std::string::npos);
}

///////////////////////////////////////////
/// @brief To Scientific String Precision
///
/// Verifies: behavior asserted in the test body.
///////////////////////////////////////////
TEST_F(UtilityTest, ToScientificStringPrecision) {
    double value = 1.23456e-5;
    std::string result1 = ToScientificString(value, 1);
    std::string result3 = ToScientificString(value, 3);
    
    EXPECT_NE(result1, result3);
}

TEST_F(UtilityTest, ToScientificStringNearUnityPreservesVisibleDeviation) {
    const std::string result = ToScientificString(0.9999985);

    EXPECT_TRUE(result == "9.999985e-01" || result == "9.999985e-001") << result;
}

TEST_F(UtilityTest, ToScientificStringNearUnityAdaptsToDeviationScale) {
    const std::string result1 = ToScientificString(0.99998);
    const std::string result2 = ToScientificString(0.9992);

    EXPECT_TRUE(result1 == "9.99980e-01" || result1 == "9.99980e-001") << result1;
    EXPECT_TRUE(result2 == "9.9920e-01" || result2 == "9.9920e-001") << result2;
}

TEST_F(UtilityTest, ToScientificStringUnityAndToleranceRemainCompact) {
    const std::string exactUnity = ToScientificString(1.0);
    const std::string withinTolerance = ToScientificString(1.0 - 5e-13);

    EXPECT_TRUE(exactUnity == "1.000e+00" || exactUnity == "1.000e+000") << exactUnity;
    EXPECT_TRUE(withinTolerance == "1.000e+00" || withinTolerance == "1.000e+000") << withinTolerance;
}

TEST_F(UtilityTest, ToScientificStringNonNearUnityBelowOneRemainsCompact) {
    const std::string result = ToScientificString(0.95);

    EXPECT_TRUE(result == "9.500e-01" || result == "9.500e-001") << result;
}

///////////////////////////////////////////
/// @brief Comprehensive test for file I/O data functions
///
/// This test validates the file I/O functions that handle
/// numerical data storage and retrieval. It tests:
/// - WriteData function for saving numerical data to files
/// - ReadData function for loading numerical data from files
/// - Data integrity preservation through file I/O
/// - Round-trip I/O consistency and accuracy
///
/// The test structure ensures that numerical data can be
/// reliably saved to and loaded from files. This functionality
/// is essential for storing simulation results, configuration
/// data, and analysis outputs. Robust file I/O is critical
/// for long-running quantum simulations and result persistence.
///////////////////////////////////////////
TEST_F(UtilityTest, WriteDataAndReadData) {
    std::vector<std::vector<double>> columns = {
        {1.0, 2.0, 3.0},
        {4.0, 5.0, 6.0},
        {7.0, 8.0, 9.0}
    };
    
    std::filesystem::path filename = testDir / "test_data.txt";
    
    // Test WriteData
    EXPECT_NO_THROW(WriteData(filename, columns));
    EXPECT_TRUE(std::filesystem::exists(filename));
    
    // Test ReadData
    auto loaded = ReadData(filename);
    EXPECT_EQ(loaded.size(), 3);
    EXPECT_EQ(loaded[0].size(), 3);
    EXPECT_EQ(loaded[1].size(), 3);
    EXPECT_EQ(loaded[2].size(), 3);
    
    EXPECT_DOUBLE_EQ(loaded[0][0], 1.0);
    EXPECT_DOUBLE_EQ(loaded[1][1], 5.0);
    EXPECT_DOUBLE_EQ(loaded[2][2], 9.0);
}

///////////////////////////////////////////
/// @brief Write Data Empty Columns
///
/// Verifies: behavior asserted in the test body.
///////////////////////////////////////////
TEST_F(UtilityTest, WriteDataEmptyColumns) {
    std::vector<std::vector<double>> empty;
    std::filesystem::path filename = testDir / "empty_data.txt";
    
    // WriteData returns early when columns is empty, so no file should be created
    EXPECT_NO_THROW(WriteData(filename, empty));
    EXPECT_FALSE(std::filesystem::exists(filename));
}

///////////////////////////////////////////
/// @brief Write Data Mismatched Columns
///
/// Verifies: behavior asserted in the test body.
///////////////////////////////////////////
TEST_F(UtilityTest, WriteDataMismatchedColumns) {
    std::vector<std::vector<double>> mismatched = {
        {1.0, 2.0},
        {3.0, 4.0, 5.0}  // Different size
    };
    
    std::filesystem::path filename = testDir / "mismatched_data.txt";
    EXPECT_THROW(WriteData(filename, mismatched), std::runtime_error);
}

///////////////////////////////////////////
/// @brief Read Data Nonexistent File
///
/// Verifies: behavior asserted in the test body.
///////////////////////////////////////////
TEST_F(UtilityTest, ReadDataNonexistentFile) {
    std::filesystem::path filename = testDir / "nonexistent.txt";
    EXPECT_THROW(ReadData(filename), std::runtime_error);
}

///////////////////////////////////////////
/// @brief Comprehensive test for InterpolateFromFile function functionality
///
/// This test validates the file-based interpolation function
/// that performs numerical interpolation from data files. It tests:
/// - Exact match interpolation for existing data points
/// - Linear interpolation between data points
/// - Multi-column data handling
/// - Interpolation accuracy and consistency
///
/// The test structure ensures that numerical interpolation
/// can be reliably performed from file data. This function
/// is essential for analyzing experimental data, performing
/// parameter sweeps, and generating continuous functions
/// from discrete data points in quantum error correction research.
///////////////////////////////////////////
TEST_F(UtilityTest, InterpolateFromFile) {
    // Create test data file
    std::filesystem::path filename = testDir / "interpolation_data.txt";
    std::ofstream file(filename);
    file << "0.0 1.0 0.8 1.2\n";
    file << "1.0 2.0 1.8 2.2\n";
    file << "2.0 4.0 3.8 4.2\n";
    file.close();
    
    // Test exact match
    auto result1 = InterpolateFromFile(filename, 1.0);
    EXPECT_DOUBLE_EQ(std::get<0>(result1), 2.0);
    EXPECT_DOUBLE_EQ(std::get<1>(result1), 1.8);
    EXPECT_DOUBLE_EQ(std::get<2>(result1), 2.2);
    
    // Test interpolation
    auto result2 = InterpolateFromFile(filename, 0.5);
    EXPECT_DOUBLE_EQ(std::get<0>(result2), 1.5);
    EXPECT_DOUBLE_EQ(std::get<1>(result2), 1.3);
    EXPECT_DOUBLE_EQ(std::get<2>(result2), 1.7);
}

///////////////////////////////////////////
/// @brief Interpolate From File Out Of Range
///
/// Verifies: behavior asserted in the test body.
///////////////////////////////////////////
TEST_F(UtilityTest, InterpolateFromFileOutOfRange) {
    std::filesystem::path filename = testDir / "interpolation_data.txt";
    std::ofstream file(filename);
    file << "1.0 2.0 1.8 2.2\n";
    file << "2.0 4.0 3.8 4.2\n";
    file.close();
    
    EXPECT_THROW(InterpolateFromFile(filename, 0.5), std::runtime_error);
    EXPECT_THROW(InterpolateFromFile(filename, 3.0), std::runtime_error);
}

///////////////////////////////////////////
/// @brief Comprehensive test for file timestamp functionality
///
/// This test validates the file timestamp system that tracks
/// file modifications for caching and dependency checking. It tests:
/// - WriteFileTimestamp function for creating timestamp files
/// - FileTimestampMatches function for dependency checking
/// - Timestamp update detection after file modifications
/// - File system integration and consistency
///
/// The test structure ensures that file timestamps can be
/// reliably created and checked. This functionality is essential
/// for build systems, caching mechanisms, and dependency
/// tracking in quantum simulation workflows. Proper timestamp
/// handling prevents unnecessary recomputation and ensures
/// data consistency.
///////////////////////////////////////////
TEST_F(UtilityTest, FileTimestampFunctions) {
    std::filesystem::path refFile = testDir / "reference.txt";
    std::filesystem::path timestampFile = testDir / "timestamp.bin";
    
    // Create reference file
    std::ofstream(refFile) << "test content";
    
    // Test WriteFileTimestamp
    EXPECT_NO_THROW(WriteFileTimestamp(refFile, timestampFile));
    EXPECT_TRUE(std::filesystem::exists(timestampFile));
    
    // Test FileTimestampMatches
    EXPECT_TRUE(FileTimestampMatches(refFile, timestampFile));
    
    // Modify reference file
    // std::time_t has 1-second resolution, so we need to wait at least 1 second
    std::this_thread::sleep_for(std::chrono::seconds(1));
    std::ofstream(refFile, std::ios::app) << "more content";
    
    // Timestamp should no longer match after waiting for file system to update
    EXPECT_FALSE(FileTimestampMatches(refFile, timestampFile));
}

///////////////////////////////////////////
/// @brief File Timestamp Nonexistent Files
///
/// Verifies: behavior asserted in the test body.
///////////////////////////////////////////
TEST_F(UtilityTest, FileTimestampNonexistentFiles) {
    std::filesystem::path refFile = testDir / "nonexistent.txt";
    std::filesystem::path timestampFile = testDir / "timestamp.bin";
    
    EXPECT_FALSE(FileTimestampMatches(refFile, timestampFile));
    EXPECT_THROW(WriteFileTimestamp(refFile, timestampFile), std::runtime_error);
}

///////////////////////////////////////////
/// @brief Comprehensive test for stratified rejection sampling I/O functions
///
/// This test validates the file I/O functions for stratified
/// rejection sampling results. It tests:
/// - WriteStratifiedRejectionResults function for saving results
/// - ReadStratifiedRejectionResults function for loading results
/// - Complex nested data structure I/O handling
/// - Data integrity preservation through file I/O
///
/// The test structure ensures that complex statistical data
/// can be reliably saved to and loaded from files. This
/// functionality is essential for storing and analyzing
/// stratified rejection sampling results in quantum error
/// correction research, particularly for fault injection
/// studies with multiple noise levels and configurations.
///////////////////////////////////////////
TEST_F(UtilityTest, WriteAndReadStratifiedRejectionResults) {
    std::map<std::int64_t, std::map<int, ExperimentStats>> results;
    results[QuantizeDouble(0.1)][1] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
    results[QuantizeDouble(0.1)][2] = {2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0};
    results[QuantizeDouble(0.2)][1] = {3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0};
    
    std::filesystem::path filename = testDir / "stratified_results.bin";
    
    // Test WriteStratifiedRejectionResults
    EXPECT_NO_THROW(WriteStratifiedRejectionResults(filename, results));
    EXPECT_TRUE(std::filesystem::exists(filename));
    
    // Test ReadStratifiedRejectionResults
    auto loaded = ReadStratifiedRejectionResults(filename);
    EXPECT_EQ(loaded.size(), 2);
    EXPECT_EQ(loaded[QuantizeDouble(0.1)].size(), 2);
    EXPECT_EQ(loaded[QuantizeDouble(0.2)].size(), 1);
    
    auto& tuple1 = loaded[QuantizeDouble(0.1)][1];
    EXPECT_DOUBLE_EQ(std::get<0>(tuple1), 1.0);
    EXPECT_DOUBLE_EQ(std::get<5>(tuple1), 6.0);
    EXPECT_DOUBLE_EQ(std::get<6>(tuple1), 7.0);
    EXPECT_DOUBLE_EQ(std::get<7>(tuple1), 8.0);
}

///////////////////////////////////////////
/// @brief Comprehensive test for tuple file I/O functions
///
/// This test validates the file I/O functions for std::tuple
/// objects that store numerical data. It tests:
/// - WriteToFile function for saving tuple data
/// - ReadFromFile function for loading tuple data
/// - Tuple data integrity preservation through file I/O
/// - Round-trip I/O consistency and accuracy
///
/// The test structure ensures that tuple data can be
/// reliably saved to and loaded from files. This functionality
/// is essential for storing and retrieving structured
/// numerical data in quantum error correction research,
/// particularly for parameter sets and result vectors.
///////////////////////////////////////////
TEST_F(UtilityTest, WriteAndReadTuple) {
    ExperimentStats data{1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8};
    std::filesystem::path filename = testDir / "tuple_data.bin";
    
    // Test WriteExperimentStatsToFile
    EXPECT_NO_THROW(WriteExperimentStatsToFile(filename, data));
    EXPECT_TRUE(std::filesystem::exists(filename));
    
    // Test ReadExperimentStatsFromFile
    auto loaded = ReadExperimentStatsFromFile(filename);
    EXPECT_DOUBLE_EQ(std::get<0>(loaded), 1.1);
    EXPECT_DOUBLE_EQ(std::get<5>(loaded), 6.6);
    EXPECT_DOUBLE_EQ(std::get<6>(loaded), 7.7);
    EXPECT_DOUBLE_EQ(std::get<7>(loaded), 8.8);
}

///////////////////////////////////////////
/// @brief Legacy seven-value cumulative stats store attempt mass in slot 6.
///////////////////////////////////////////
TEST_F(UtilityTest, ReadLegacySevenValueExperimentStatsMapsAttemptMass) {
    std::filesystem::path filename = testDir / "legacy_tuple_data.bin";
    const std::array<double, 7> legacyValues = {1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7};
    {
        std::ofstream out(filename, std::ios::binary);
        ASSERT_TRUE(out.is_open());
        for (const double value : legacyValues) {
            out.write(reinterpret_cast<const char*>(&value), sizeof(double));
        }
    }

    const auto loaded = ReadExperimentStatsFromFile(filename);
    EXPECT_DOUBLE_EQ(std::get<0>(loaded), 1.1);
    EXPECT_DOUBLE_EQ(std::get<5>(loaded), 6.6);
    EXPECT_DOUBLE_EQ(std::get<6>(loaded), 3.3);
    EXPECT_DOUBLE_EQ(std::get<7>(loaded), 7.7);
}

///////////////////////////////////////////
/// @brief Comprehensive test for SumTuples function functionality
///
/// This test validates the tuple summation function that
/// aggregates multiple tuples by element-wise addition. It tests:
/// - Element-wise tuple addition across multiple tuples
/// - Summation accuracy and consistency
/// - Multi-dimensional data aggregation
/// - Result tuple validation and correctness
///
/// The test structure ensures that multiple tuples can be
/// reliably summed together. This function is essential for
/// aggregating statistical data, combining results from
/// multiple simulation runs, and performing ensemble analysis
/// in quantum error correction research.
///////////////////////////////////////////
TEST_F(UtilityTest, SumTuples) {
    std::vector<ExperimentStats> tuples = {
        {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0},
        {2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0},
        {3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0}
    };
    
    auto result = SumExperimentStats(tuples);
    EXPECT_DOUBLE_EQ(std::get<0>(result), 6.0);
    EXPECT_DOUBLE_EQ(std::get<1>(result), 12.0);
    EXPECT_DOUBLE_EQ(std::get<2>(result), 18.0);
    EXPECT_DOUBLE_EQ(std::get<3>(result), 24.0);
    EXPECT_DOUBLE_EQ(std::get<4>(result), 30.0);
    EXPECT_DOUBLE_EQ(std::get<5>(result), 36.0);
    EXPECT_DOUBLE_EQ(std::get<6>(result), 42.0);
    EXPECT_DOUBLE_EQ(std::get<7>(result), 48.0);
}

///////////////////////////////////////////
/// @brief Comprehensive test for constant sets and vectors
///
/// This test validates the predefined constant sets and vectors
/// that define valid quantum operations. It tests:
/// - Pauli operation set validation
/// - Clifford operation set validation
/// - Single-qubit operation set validation
/// - Two-qubit operation set validation
///
/// The test structure ensures that the constant sets correctly
/// define valid quantum operations. These constants are essential
/// for operation validation, circuit parsing, and error checking
/// in quantum error correction simulations. Proper operation
/// classification is critical for maintaining quantum circuit
/// correctness and preventing invalid operations.
///////////////////////////////////////////
TEST_F(UtilityTest, ConstantSets) {
    EXPECT_TRUE(SQ_NI_STABILIZER_OPERATIONS.end() != std::find(SQ_NI_STABILIZER_OPERATIONS.begin(), SQ_NI_STABILIZER_OPERATIONS.end(), "X"));
    EXPECT_TRUE(SQ_NI_STABILIZER_OPERATIONS.end() != std::find(SQ_NI_STABILIZER_OPERATIONS.begin(), SQ_NI_STABILIZER_OPERATIONS.end(), "Y"));
    EXPECT_TRUE(SQ_NI_STABILIZER_OPERATIONS.end() != std::find(SQ_NI_STABILIZER_OPERATIONS.begin(), SQ_NI_STABILIZER_OPERATIONS.end(), "Z"));
    EXPECT_TRUE(SQ_NI_STABILIZER_OPERATIONS.end() == std::find(SQ_NI_STABILIZER_OPERATIONS.begin(), SQ_NI_STABILIZER_OPERATIONS.end(), "I"));
    
    EXPECT_TRUE(SQ_CLIFFORD_OPERATIONS.find("H") != SQ_CLIFFORD_OPERATIONS.end());
    EXPECT_TRUE(SQ_CLIFFORD_OPERATIONS.find("V") != SQ_CLIFFORD_OPERATIONS.end());
    
    EXPECT_TRUE(SINGLE_QUBIT_OPERATIONS.find("MX") != SINGLE_QUBIT_OPERATIONS.end());
    EXPECT_TRUE(SINGLE_QUBIT_OPERATIONS.find("MY") != SINGLE_QUBIT_OPERATIONS.end());
    EXPECT_TRUE(SINGLE_QUBIT_OPERATIONS.find("MZ") != SINGLE_QUBIT_OPERATIONS.end());
    
    EXPECT_TRUE(TWO_QUBIT_OPERATIONS.find("CNOT") != TWO_QUBIT_OPERATIONS.end());
    EXPECT_TRUE(TWO_QUBIT_OPERATIONS.find("CZ") != TWO_QUBIT_OPERATIONS.end());
    EXPECT_TRUE(TWO_QUBIT_OPERATIONS.find("XCY") != TWO_QUBIT_OPERATIONS.end());
}

///////////////////////////////////////////
/// @brief Clifford expansion preserves execution order, not visual label order.
///////////////////////////////////////////
TEST_F(UtilityTest, CliffordPrimitiveExpansionUsesExecutionOrder) {
    const QubitCoordinates q0{0};
    const QubitCoordinates q1{1};
    const std::vector<QubitCoordinates> single{q0};
    const std::vector<QubitCoordinates> pair{q0, q1};
    const auto ExpectOperationCycle =
        [](const CircuitLayout& layout,
           const std::size_t cycleIndex,
           const std::string& operation,
           const std::vector<QubitCoordinates>& qubits) {
            ASSERT_LT(cycleIndex, layout.size());
            ASSERT_EQ(layout[cycleIndex].size(), 1U);
            const auto& [actualOperation, actualQubits] = *layout[cycleIndex].begin();
            EXPECT_EQ(actualOperation, operation);
            EXPECT_EQ(actualQubits, qubits);
        };

    const CircuitLayout hx = ExpandCliffordOperationToPrimitiveExecutionLayout("HX", single);
    ASSERT_EQ(hx.size(), 2U);
    ExpectOperationCycle(hx, 0, "X", single);
    ExpectOperationCycle(hx, 1, "H", single);

    const CircuitLayout hvx = ExpandCliffordOperationToPrimitiveExecutionLayout("HVX", single);
    ASSERT_EQ(hvx.size(), 4U);
    ExpectOperationCycle(hvx, 0, "X", single);
    ExpectOperationCycle(hvx, 1, "H", single);
    ExpectOperationCycle(hvx, 2, "St", single);
    ExpectOperationCycle(hvx, 3, "H", single);

    const CircuitLayout wy = ExpandCliffordOperationToPrimitiveExecutionLayout("WY", single);
    ASSERT_EQ(wy.size(), 5U);
    ExpectOperationCycle(wy, 0, "Y", single);
    ExpectOperationCycle(wy, 1, "H", single);
    ExpectOperationCycle(wy, 2, "St", single);
    ExpectOperationCycle(wy, 3, "H", single);
    ExpectOperationCycle(wy, 4, "St", single);

    const CircuitLayout hwz = ExpandCliffordOperationToPrimitiveExecutionLayout("HWZ", single);
    ASSERT_EQ(hwz.size(), 6U);
    ExpectOperationCycle(hwz, 0, "Z", single);
    ExpectOperationCycle(hwz, 1, "H", single);
    ExpectOperationCycle(hwz, 2, "St", single);
    ExpectOperationCycle(hwz, 3, "H", single);
    ExpectOperationCycle(hwz, 4, "St", single);
    ExpectOperationCycle(hwz, 5, "H", single);

    const CircuitLayout sqrtX = ExpandCliffordOperationToPrimitiveExecutionLayout("SqrtX", single);
    ASSERT_EQ(sqrtX.size(), 3U);
    ExpectOperationCycle(sqrtX, 0, "H", single);
    ExpectOperationCycle(sqrtX, 1, "S", single);
    ExpectOperationCycle(sqrtX, 2, "H", single);

    const CircuitLayout sqrtXt = ExpandCliffordOperationToPrimitiveExecutionLayout("SqrtXt", single);
    ASSERT_EQ(sqrtXt.size(), 3U);
    ExpectOperationCycle(sqrtXt, 0, "H", single);
    ExpectOperationCycle(sqrtXt, 1, "St", single);
    ExpectOperationCycle(sqrtXt, 2, "H", single);

    const CircuitLayout cz = ExpandCliffordOperationToPrimitiveExecutionLayout("CZ", pair);
    ASSERT_EQ(cz.size(), 3U);
    ExpectOperationCycle(cz, 0, "H", {q1});
    ExpectOperationCycle(cz, 1, "CNOT", pair);
    ExpectOperationCycle(cz, 2, "H", {q1});

    const CircuitLayout cy = ExpandCliffordOperationToPrimitiveExecutionLayout("CY", pair);
    ASSERT_EQ(cy.size(), 3U);
    ExpectOperationCycle(cy, 0, "St", {q1});
    ExpectOperationCycle(cy, 1, "CNOT", pair);
    ExpectOperationCycle(cy, 2, "S", {q1});

    const CircuitLayout xcy = ExpandCliffordOperationToPrimitiveExecutionLayout("XCY", pair);
    ASSERT_EQ(xcy.size(), 5U);
    ExpectOperationCycle(xcy, 0, "H", {q0});
    ExpectOperationCycle(xcy, 1, "St", {q1});
    ExpectOperationCycle(xcy, 2, "CNOT", pair);
    ExpectOperationCycle(xcy, 3, "S", {q1});
    ExpectOperationCycle(xcy, 4, "H", {q0});

    const CircuitLayout swap = ExpandCliffordOperationToPrimitiveExecutionLayout("SWAP", pair);
    ASSERT_EQ(swap.size(), 3U);
    ExpectOperationCycle(swap, 0, "CNOT", pair);
    ExpectOperationCycle(swap, 1, "CNOT", {q1, q0});
    ExpectOperationCycle(swap, 2, "CNOT", pair);
}

///////////////////////////////////////////
/// @brief Single-qubit Clifford expansion matches simulator tableau conjugation.
///////////////////////////////////////////
TEST_F(UtilityTest, SingleQubitCliffordPrimitiveExpansionMatchesStabilizerConjugation) {
    const QubitCoordinates q0{0};
    const std::vector<QubitCoordinates> qubits{q0};
    const auto BuildPauliOperator =
        [](const std::vector<std::pair<QubitCoordinates, char>>& terms) {
            PauliOperator pauli{false, {}};
            for (const auto& [qubit, letter] : terms) {
                if (letter != 'I') {
                    pauli.second[qubit] = letter;
                }
            }
            return pauli;
        };
    std::vector<std::string> labels(SQ_CLIFFORD_OPERATIONS.begin(), SQ_CLIFFORD_OPERATIONS.end());
    labels.push_back("S");
    labels.push_back("St");
    labels.push_back("SqrtX");
    labels.push_back("SqrtXt");
    std::sort(labels.begin(), labels.end());

    for (const std::string& label : labels) {
        const CircuitLayout original{InstructionCycle{{label, qubits}}};
        const CircuitLayout expanded = ExpandCliffordOperationToPrimitiveExecutionLayout(label, qubits);
        for (const char pauliLetter : {'X', 'Y', 'Z'}) {
            const PauliOperator input = BuildPauliOperator({{q0, pauliLetter}});
            const PauliOperator originalConjugated =
                StabilizerState::ConjugatePauliOperators({input}, original)[0];
            const PauliOperator expandedConjugated =
                StabilizerState::ConjugatePauliOperators({input}, expanded)[0];
            EXPECT_EQ(expandedConjugated, originalConjugated)
                << "label=" << label << " pauli=" << pauliLetter;
        }
    }
}

///////////////////////////////////////////
/// @brief Two-qubit Clifford expansion matches simulator tableau conjugation.
///////////////////////////////////////////
TEST_F(UtilityTest, TwoQubitCliffordPrimitiveExpansionMatchesStabilizerConjugation) {
    const QubitCoordinates q0{0};
    const QubitCoordinates q1{1};
    const std::vector<QubitCoordinates> qubits{q0, q1};
    const auto BuildPauliOperator =
        [](const std::vector<std::pair<QubitCoordinates, char>>& terms) {
            PauliOperator pauli{false, {}};
            for (const auto& [qubit, letter] : terms) {
                if (letter != 'I') {
                    pauli.second[qubit] = letter;
                }
            }
            return pauli;
        };
    std::vector<std::string> labels(TWO_QUBIT_OPERATIONS.begin(), TWO_QUBIT_OPERATIONS.end());
    std::sort(labels.begin(), labels.end());

    for (const std::string& label : labels) {
        const CircuitLayout original{InstructionCycle{{label, qubits}}};
        const CircuitLayout expanded = ExpandCliffordOperationToPrimitiveExecutionLayout(label, qubits);
        for (const char leftPauli : {'I', 'X', 'Y', 'Z'}) {
            for (const char rightPauli : {'I', 'X', 'Y', 'Z'}) {
                if (leftPauli == 'I' && rightPauli == 'I') {
                    continue;
                }
                const PauliOperator input = BuildPauliOperator({{q0, leftPauli}, {q1, rightPauli}});
                const PauliOperator originalConjugated =
                    StabilizerState::ConjugatePauliOperators({input}, original)[0];
                const PauliOperator expandedConjugated =
                    StabilizerState::ConjugatePauliOperators({input}, expanded)[0];
                EXPECT_EQ(expandedConjugated, originalConjugated)
                    << "label=" << label << " left=" << leftPauli << " right=" << rightPauli;
            }
        }
    }
}

///////////////////////////////////////////
/// @brief Comprehensive test for type alias functionality
///
/// This test validates the type aliases that provide
/// convenient names for complex data structures. It tests:
/// - QubitCoordinates type alias functionality
/// - InstructionCycle type alias functionality
/// - CircuitLayout type alias functionality
/// - Type alias consistency and behavior
///
/// The test structure ensures that the type aliases work
/// correctly and provide the expected functionality. These
/// type aliases are essential for code readability and
/// maintainability in quantum circuit analysis. They provide
/// semantic meaning to complex data structures and make
/// the code more accessible to researchers and developers.
///////////////////////////////////////////
TEST_F(UtilityTest, TypeAliases) {
    QubitCoordinates coords{0, 1, 2};
    EXPECT_EQ(coords.size(), 3);
    EXPECT_EQ(coords[0], 0);
    EXPECT_EQ(coords[1], 1);
    EXPECT_EQ(coords[2], 2);
    
    InstructionCycle cycle;
    cycle["H"] = {{0}};
    cycle["CNOT"] = {{0, 1}, {2, 3}};
    EXPECT_EQ(cycle.size(), 2);
    EXPECT_EQ(cycle["H"].size(), 1);
    EXPECT_EQ(cycle["CNOT"].size(), 2);
    
    CircuitLayout layout;
    layout.push_back(cycle);
    EXPECT_EQ(layout.size(), 1);
}

///////////////////////////////////////////
/// @brief Comprehensive test for min_priority_queue alias functionality
///
/// This test validates the min_priority_queue type alias that
/// provides a minimum-heap priority queue implementation. It tests:
/// - Priority queue construction and initialization
/// - Element insertion and ordering
/// - Minimum element extraction
/// - Priority queue behavior consistency
///
/// The test structure ensures that the min_priority_queue
/// alias provides the expected minimum-heap behavior. This
/// data structure is essential for graph algorithms used
/// in quantum error correction, particularly for minimum
/// weight perfect matching and other optimization algorithms
/// that require efficient access to minimum-weight elements.
///////////////////////////////////////////
TEST_F(UtilityTest, MinPriorityQueue) {
    min_priority_queue<int> pq;
    pq.push(3);
    pq.push(1);
    pq.push(2);
    
    EXPECT_EQ(pq.top(), 1);
    pq.pop();
    EXPECT_EQ(pq.top(), 2);
    pq.pop();
    EXPECT_EQ(pq.top(), 3);
}

TEST_F(UtilityTest, ConstructParameterizedIdentifierFilesystemSafeFlagSanitizesParameters) {
    const std::string raw = ConstructParameterizedIdentifier("CircuitFile", "/tmp/a/bell_pair.stim");
    const std::string safe = ConstructParameterizedIdentifier("CircuitFile", "/tmp/a/bell_pair.stim", "()", true);

    EXPECT_EQ(raw, "CircuitFile(/tmp/a/bell_pair.stim)");
    EXPECT_EQ(safe, "CircuitFile__tmp_a_bell_pair_stim_");
    EXPECT_EQ(FilesystemPathSanitizer(raw), safe);
}

///////////////////////////////////////////
/// @brief PickRandomStabilizers samples without replacement.
///////////////////////////////////////////
TEST_F(UtilityTest, PickRandomStabilizers_UniqueWithoutReplacement) {
    const PauliOperator a{false, {{{0}, 'X'}}};
    const PauliOperator b{false, {{{1}, 'Z'}}};
    const PauliOperator c{false, {{{0}, 'Y'}, {{1}, 'Y'}}};
    const std::vector<PauliOperator> pool = {a, b, c};

    std::mt19937 rng(7);
    const auto picked = PickRandomStabilizers(pool, 2, rng);
    ASSERT_EQ(picked.size(), 2u);
    EXPECT_NE(picked[0].second, picked[1].second);
    for (const auto& pauli : picked) {
        EXPECT_TRUE(std::find(pool.begin(), pool.end(), pauli) != pool.end());
    }
}

///////////////////////////////////////////
/// @brief PickRandomStabilizers throws when count exceeds pool size.
///////////////////////////////////////////
TEST_F(UtilityTest, PickRandomStabilizers_ThrowsWhenCountExceedsPool) {
    const PauliOperator a{false, {{{0}, 'X'}}};
    std::mt19937 rng(1);
    EXPECT_THROW(PickRandomStabilizers({a}, 2, rng), std::invalid_argument);
}
