////////////////////////////////////////////////////////////
/// @file test_utility.cpp
/// @brief Tests for utility functions and data structures in FaultSim
///
/// This test file checks the utility infrastructure, including:
/// - CircuitLocation data structure for tracking quantum operations
/// - TrialData structure for fault injection and analysis
/// - Parameter parsing and validation utilities
/// - File I/O and configuration utilities
/// - Mathematical and statistical utility functions
///
/// The tests are designed to check utility functions that support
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
#include <cstdint>
#include <limits>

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
/// @brief Test for CircuitLocation data structure construction
///
/// This test checks the CircuitLocation struct that tracks quantum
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
/// @brief Test for CircuitLocation equality and comparison operations
///
/// This test checks the equality and inequality operators for
/// CircuitLocation objects. It tests:
/// - Equality comparison for identical locations
/// - Inequality detection for different cycle indices
/// - Inequality detection for different operation types
/// - Consistent comparison behavior across different scenarios
///
/// The test checks that CircuitLocation objects can be
/// as expected compared for equality, which is essential for fault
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
/// @brief Test for CircuitLocation ordering and comparison operations
///
/// This test checks the ordering operators (<, >, <=, >=) for
/// CircuitLocation objects. It tests:
/// - Temporal ordering based on cycle indices
/// - Consistent comparison behavior across different operation types
/// - Transitive property validation for ordering
/// - Comparison operator consistency
///
/// The test checks that CircuitLocation objects can be
/// as expected ordered, which is essential for circuit analysis,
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
/// @brief Test for CircuitLocation hashing functionality
///
/// This test checks the hash function for CircuitLocation objects,
/// checking they can be used in hash-based containers. It tests:
/// - Hash consistency for identical locations
/// - Hash uniqueness for different locations
/// - Hash function stability across multiple calls
/// - Hash collision avoidance for common scenarios
///
/// The test checks that CircuitLocation objects can be
/// as expected used in hash tables, sets, and other hash-based data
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
/// @brief Test for TrialData data structure construction
///
/// This test checks the TrialData struct that stores information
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
    EXPECT_EQ(data.GetNumConfigs(), 1.0);
}

///////////////////////////////////////////
/// @brief Test for TrialData configuration counting functionality
///
/// This test checks the GetNumConfigs method that calculates
/// the number of fault configurations in a trial. It tests:
/// - Empty configuration handling (default value)
/// - Single fault configuration counting
/// - Multiple fault configuration counting
/// - Configuration count consistency
///
/// The test checks that the configuration counting
/// matches expected behavior for different trial scenarios. This method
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
    EXPECT_DOUBLE_EQ(data.GetNumConfigs(), 2.0);
}

///////////////////////////////////////////
/// @brief Test for TrialData serialization and deserialization
///
/// This test checks the serialization system that allows TrialData
/// objects to be saved to and loaded from streams. It tests:
/// - Write method functionality and stream output
/// - Read method functionality and stream input
/// - Data integrity preservation through serialization
/// - Round-trip serialization consistency
///
/// The test checks that TrialData objects can be
/// serialized for storage, transmission, or analysis. This is critical
/// for fault injection studies where large amounts of trial data
/// need to be saved and analyzed across different simulation runs.
///////////////////////////////////////////
TEST_F(UtilityTest, TrialDataSerialization) {
    TrialData original;
    original.trialWeight = 2.5;
    original.trialExpectation = 0.9;
    original.configurationAcceptanceProbability = 0.375;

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
    EXPECT_DOUBLE_EQ(
        loaded.configurationAcceptanceProbability,
        original.configurationAcceptanceProbability);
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
/// @brief Cache path clearing only removes a path once per process.
///////////////////////////////////////////
TEST_F(UtilityTest, ClearCachePathDoesNotRemoveRegeneratedPathAgain) {
    const std::filesystem::path cacheDir = testDir / "clear_cache_path";
    std::filesystem::create_directories(cacheDir);
    const std::filesystem::path firstMarker = cacheDir / "first_marker.txt";
    {
        std::ofstream marker(firstMarker);
        marker << "first";
    }
    ASSERT_TRUE(std::filesystem::exists(firstMarker));

    EXPECT_TRUE(ClearCachePath(cacheDir));
    EXPECT_FALSE(std::filesystem::exists(cacheDir));

    std::filesystem::create_directories(cacheDir);
    const std::filesystem::path secondMarker = cacheDir / "second_marker.txt";
    {
        std::ofstream marker(secondMarker);
        marker << "second";
    }
    ASSERT_TRUE(std::filesystem::exists(secondMarker));

    EXPECT_FALSE(ClearCachePath(cacheDir));
    EXPECT_TRUE(std::filesystem::exists(secondMarker));
}

///////////////////////////////////////////
/// @brief Clear-data target construction canonicalizes modules, submodules, and identifiers.
///////////////////////////////////////////
TEST_F(UtilityTest, ConstructDataCacheClearTargetIdentifierCanonicalizesTargets) {
    EXPECT_EQ(ConstructDataCacheClearTargetIdentifier("Data"), "Data");
    EXPECT_EQ(ConstructDataCacheClearTargetIdentifier("Memory"), "Memory");
    EXPECT_EQ(ConstructDataCacheClearTargetIdentifier("CliNR"), "CliNR");
    EXPECT_EQ(
        ConstructDataCacheClearTargetIdentifier("Nonunitary( 2 | 0 )"),
        "Nonunitary(2|0)");
    EXPECT_EQ(
        ConstructDataCacheClearTargetIdentifier("PauliTwirling(Unitary(Z))"),
        "PauliTwirling(Unitary(Z))");
    EXPECT_EQ(
        ConstructDataCacheClearTargetIdentifier(
            "StochasticStabilizer( 3 | 7 | 2 | 1 | 5 )"),
        "StochasticStabilizer(3|7|2|1|5)");

    EXPECT_THROW(
        ConstructDataCacheClearTargetIdentifier("memory"),
        std::invalid_argument);
    EXPECT_THROW(
        ConstructDataCacheClearTargetIdentifier("UnknownModule"),
        std::invalid_argument);
}

///////////////////////////////////////////
/// @brief Clear-data matching handles broad modules, submodules, exact identifiers, and nested identifiers.
///////////////////////////////////////////
TEST_F(UtilityTest, ShouldInvalidateDataCacheMatchesTargetForms) {
    const auto priorTargets = CLEAR_DATA_TARGETS;

    CLEAR_DATA_TARGETS.clear();
    CLEAR_DATA_TARGETS.insert("Channel");
    EXPECT_TRUE(ShouldInvalidateDataCache("Channel", "Unitary(Z)"));
    EXPECT_FALSE(ShouldInvalidateDataCache("Encoding", "CliNR(2)"));

    CLEAR_DATA_TARGETS.clear();
    CLEAR_DATA_TARGETS.insert("Nonunitary");
    EXPECT_TRUE(ShouldInvalidateDataCache("Channel", "Nonunitary(2|0)"));
    EXPECT_TRUE(ShouldInvalidateDataCache("Channel", "PauliTwirling(Nonunitary(2|0))"));
    EXPECT_FALSE(ShouldInvalidateDataCache("Channel", "Unitary(Z)"));

    CLEAR_DATA_TARGETS.clear();
    CLEAR_DATA_TARGETS.insert("Nonunitary(2|0)");
    EXPECT_TRUE(ShouldInvalidateDataCache("Channel", "Nonunitary(2|0)"));
    EXPECT_TRUE(ShouldInvalidateDataCache("Channel", "PauliTwirling(Nonunitary(2|0))"));
    EXPECT_FALSE(ShouldInvalidateDataCache("Channel", "Nonunitary(3|0)"));

    CLEAR_DATA_TARGETS.clear();
    CLEAR_DATA_TARGETS.insert("Unitary");
    EXPECT_TRUE(ShouldInvalidateDataCache(
        "Channel",
        "Mixture(1|Depolarizing|1|PauliTwirling(Unitary(Z)))"));
    EXPECT_TRUE(ShouldInvalidateDataCache(
        "Channel",
        "PauliTwirling(Mixture(1|Depolarizing|1|Unitary(Z)))"));
    EXPECT_FALSE(ShouldInvalidateDataCache(
        "Channel",
        "Mixture(1|Depolarizing|1|AmplitudeDamping)"));

    CLEAR_DATA_TARGETS.clear();
    CLEAR_DATA_TARGETS.insert("StochasticStabilizer(3|7)");
    EXPECT_TRUE(ShouldInvalidateDataCache(
        "Channel",
        "StochasticStabilizer(3|7)"));
    EXPECT_TRUE(ShouldInvalidateDataCache(
        "Channel",
        "PauliTwirling(StochasticStabilizer(3|7))"));
    EXPECT_TRUE(ShouldInvalidateDataCache(
        "Channel",
        "Mixture(1|Depolarizing|1|StochasticStabilizer(3|7))"));
    EXPECT_FALSE(ShouldInvalidateDataCache(
        "Channel",
        "StochasticStabilizer(3|8)"));

    CLEAR_DATA_TARGETS.clear();
    CLEAR_DATA_TARGETS.insert("Data");
    EXPECT_TRUE(ShouldInvalidateDataCache("Data", ""));
    EXPECT_FALSE(ShouldInvalidateDataCache("Channel", ""));

    CLEAR_DATA_TARGETS = priorTargets;
}

///////////////////////////////////////////
/// @brief Test for FaultEntry data structure construction
///
/// This test checks the FaultEntry struct that represents individual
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
/// @brief Test for FaultEdgeData data structure construction
///
/// This test checks the FaultEdgeData struct that aggregates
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
/// @brief Test for FaultEdgeData conversion to numerical weight
///
/// This test checks the conversion operator that converts
/// FaultEdgeData to a numerical weight for graph algorithms. It tests:
/// - Conversion operator functionality
/// - Weight value range validation
/// - Consistent conversion behavior
/// - Numerical representation accuracy
///
/// The test checks that FaultEdgeData can be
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
/// @brief Test for FaultEdgeData comparison operations
///
/// This test checks the comparison operators for FaultEdgeData
/// objects based on their fault weights. It tests:
/// - Comparison operator functionality
/// - Weight-based ordering consistency
/// - Mathematical relationship validation
/// - Comparison operator consistency
///
/// The test checks that FaultEdgeData objects can be
/// as expected compared and ordered based on their fault weights.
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
/// @brief Test for ParseParameterizedIdentifier basic functionality
///
/// This test checks the basic parameter parsing functionality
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
/// @brief Test for ParseParameterizedIdentifier with no arguments
///
/// This test checks the parameter parsing functionality
/// for identifiers without parameters. It tests:
/// - Identifier parsing without parameters
/// - Empty argument handling
/// - Type extraction accuracy
/// - Edge case handling
///
/// The test checks that the parser correctly handles
/// identifiers that don't have parameters, which is common
/// for basic quantum components and default configurations.
/// This edge case handling is important for parsing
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

TEST_F(UtilityTest, ParseSizeAcceptsOnlyWholeNonNegativeTokens) {
    EXPECT_EQ(ParseSize("0", "test"), std::size_t{0});
    EXPECT_EQ(ParseSize("42", "test"), std::size_t{42});
    EXPECT_EQ(ParseSize("+42", "test"), std::size_t{42});

    EXPECT_THROW(ParseSize("", "test"), std::invalid_argument);
    EXPECT_THROW(ParseSize("+", "test"), std::invalid_argument);
    EXPECT_THROW(ParseSize("-1", "test"), std::invalid_argument);
    EXPECT_THROW(ParseSize("42x", "test"), std::invalid_argument);
    EXPECT_THROW(ParseSize(" 42", "test"), std::invalid_argument);
    EXPECT_THROW(ParseSize("42 ", "test"), std::invalid_argument);

    const std::string overflowToken = std::to_string(std::numeric_limits<std::uint64_t>::max()) + "0";
    EXPECT_THROW(ParseSize(overflowToken, "test"), std::invalid_argument);
}

TEST_F(UtilityTest, ParsePositiveSizeRejectsZeroAndMalformedTokens) {
    EXPECT_EQ(ParsePositiveSize("1", "test"), std::size_t{1});
    EXPECT_EQ(ParsePositiveSize("+7", "test"), std::size_t{7});

    EXPECT_THROW(ParsePositiveSize("0", "test"), std::invalid_argument);
    EXPECT_THROW(ParsePositiveSize("-1", "test"), std::invalid_argument);
    EXPECT_THROW(ParsePositiveSize("1x", "test"), std::invalid_argument);

    const std::string overflowToken = std::to_string(std::numeric_limits<std::uint64_t>::max()) + "0";
    EXPECT_THROW(ParsePositiveSize(overflowToken, "test"), std::invalid_argument);
}

TEST_F(UtilityTest, ParseUInt64AcceptsOnlyWholeNonNegativeTokens) {
    EXPECT_EQ(ParseUInt64("0", "test"), std::uint64_t{0});
    EXPECT_EQ(ParseUInt64("+42", "test"), std::uint64_t{42});
    EXPECT_EQ(
        ParseUInt64(std::to_string(std::numeric_limits<std::uint64_t>::max()), "test"),
        std::numeric_limits<std::uint64_t>::max());

    EXPECT_THROW(ParseUInt64("18446744073709551616", "test"), std::invalid_argument);
    EXPECT_THROW(ParseUInt64("-1", "test"), std::invalid_argument);
    EXPECT_THROW(ParseUInt64("12x", "test"), std::invalid_argument);
}

TEST_F(UtilityTest, ParsePositiveUInt64RejectsZeroAndOverflow) {
    EXPECT_EQ(ParsePositiveUInt64("1", "test"), std::uint64_t{1});
    EXPECT_EQ(ParsePositiveUInt64("+42", "test"), std::uint64_t{42});
    EXPECT_EQ(
        ParsePositiveUInt64(std::to_string(std::numeric_limits<std::uint64_t>::max()), "test"),
        std::numeric_limits<std::uint64_t>::max());

    EXPECT_THROW(ParsePositiveUInt64("0", "test"), std::invalid_argument);
    EXPECT_THROW(ParsePositiveUInt64("18446744073709551616", "test"), std::invalid_argument);
    EXPECT_THROW(ParsePositiveUInt64("-1", "test"), std::invalid_argument);
    EXPECT_THROW(ParsePositiveUInt64("12x", "test"), std::invalid_argument);
}

TEST_F(UtilityTest, PositiveAndNonNegativeFloatingParsersEnforceDomains) {
    EXPECT_DOUBLE_EQ(ParsePositiveFloatingPoint("1e-4", "test"), 1e-4);
    EXPECT_DOUBLE_EQ(ParsePositiveFloatingPoint("+2.5", "test"), 2.5);
    EXPECT_DOUBLE_EQ(ParseNonNegativeFloatingPoint("0", "test"), 0.0);
    EXPECT_DOUBLE_EQ(ParseNonNegativeFloatingPoint("2.5", "test"), 2.5);

    EXPECT_THROW(ParsePositiveFloatingPoint("0", "test"), std::invalid_argument);
    EXPECT_THROW(ParsePositiveFloatingPoint("-1", "test"), std::invalid_argument);
    EXPECT_THROW(ParsePositiveFloatingPoint("nan", "test"), std::invalid_argument);
    EXPECT_THROW(ParsePositiveFloatingPoint("inf", "test"), std::invalid_argument);
    EXPECT_THROW(ParsePositiveFloatingPoint("1x", "test"), std::invalid_argument);

    EXPECT_THROW(ParseNonNegativeFloatingPoint("-1", "test"), std::invalid_argument);
    EXPECT_THROW(ParseNonNegativeFloatingPoint("nan", "test"), std::invalid_argument);
    EXPECT_THROW(ParseNonNegativeFloatingPoint("inf", "test"), std::invalid_argument);
    EXPECT_THROW(ParseNonNegativeFloatingPoint("1x", "test"), std::invalid_argument);
}

TEST_F(UtilityTest, CheckedIntegerCastChecksIntegralBounds) {
    EXPECT_EQ(CheckedIntegerCast<std::uint8_t>(std::uint16_t{255}, "test"), std::uint8_t{255});
    EXPECT_EQ(CheckedIntegerCast<int>(std::uint16_t{42}, "test"), 42);
    EXPECT_EQ(CheckedIntegerCast<std::int8_t>(int{127}, "test"), std::int8_t{127});
    EXPECT_EQ(CheckedIntegerCast<std::int8_t>(int{-128}, "test"), std::int8_t{-128});

    EXPECT_THROW(CheckedIntegerCast<std::size_t>(-1, "test"), std::overflow_error);
    const std::uint64_t tooLargeForInt = std::numeric_limits<int>::max();
    EXPECT_THROW(CheckedIntegerCast<int>(tooLargeForInt + 1ULL, "test"), std::overflow_error);
    EXPECT_THROW(CheckedIntegerCast<std::uint8_t>(std::uint16_t{256}, "test"), std::overflow_error);
    EXPECT_THROW(CheckedIntegerCast<std::int8_t>(int{128}, "test"), std::overflow_error);
    EXPECT_THROW(CheckedIntegerCast<std::int8_t>(int{-129}, "test"), std::overflow_error);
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
/// @brief Test for ParseParameterizedIdentifier with complex arguments
///
/// This test checks the parameter parsing functionality
/// for identifiers with complex, multi-parameter arguments. It tests:
/// - Complex argument parsing with multiple parameters
/// - Whitespace handling and removal
/// - Parameter format consistency
/// - Multi-parameter extraction accuracy
///
/// The test checks that the parser can handle
/// complex parameter formats commonly used in quantum
/// circuit configurations. This includes parameters with
/// key-value pairs and multiple comma-separated values.
/// Parsing of complex arguments is essential for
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
/// Verifies Parse Parameterized Identifier Custom Brackets using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierCustomBrackets) {
    auto result = ParseParameterizedIdentifier("Array[0,1,2]", "[]");
    EXPECT_EQ(result.first, "Array");
    EXPECT_EQ(result.second, "0,1,2");
}

///////////////////////////////////////////
/// @brief Parse Parameterized Identifier Whitespace
///
/// Verifies Parse Parameterized Identifier Whitespace using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierWhitespace) {
    auto result = ParseParameterizedIdentifier("Memory( +X )");
    EXPECT_EQ(result.first, "Memory");
    EXPECT_EQ(result.second, "+X");
}

///////////////////////////////////////////
/// @brief Parse Parameterized Identifier Invalid Brackets
///
/// Verifies Parse Parameterized Identifier Invalid Brackets using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierInvalidBrackets) {
    EXPECT_THROW(ParseParameterizedIdentifier("Memory(+X", "("), std::invalid_argument);
    EXPECT_THROW(ParseParameterizedIdentifier("Memory+X)", ")"), std::invalid_argument);
}

///////////////////////////////////////////
/// @brief Parse Parameterized Identifier Invalid Bracket Type
///
/// Verifies Parse Parameterized Identifier Invalid Bracket Type using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierInvalidBracketType) {
    EXPECT_THROW(ParseParameterizedIdentifier("Memory(+X", "("), std::invalid_argument);
}

///////////////////////////////////////////
/// @brief Test for SplitStringEveryDelimiter basic functionality
///
/// This test checks the string splitting functionality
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
/// Verifies Split String Every Delimiter With Whitespace using explicit assertions in this test.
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
/// Verifies Split String Every Delimiter Empty using explicit assertions in this test.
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
/// Verifies Split String Every Delimiter No Delimiter using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(UtilityTest, SplitStringEveryDelimiterNoDelimiter) {
    std::string input = "hello world";
    auto result = SplitStringEveryDelimiter(input, ',');
    
    EXPECT_EQ(result.size(), 1);
    EXPECT_EQ(result[0], "hello world");
}

///////////////////////////////////////////
/// @brief Test for SplitStringFirstDelimiter basic functionality
///
/// This test checks the string splitting functionality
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
/// Verifies Split String First Delimiter With Whitespace using explicit assertions in this test.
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
/// Verifies Split String First Delimiter No Delimiter using explicit assertions in this test.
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
/// Verifies Split String First Delimiter Multiple Delimiters using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(UtilityTest, SplitStringFirstDelimiterMultipleDelimiters) {
    std::string input = "a=b=c";
    auto result = SplitStringFirstDelimiter(input, '=');
    
    EXPECT_EQ(std::get<0>(result), "a");
    EXPECT_EQ(std::get<1>(result), "b=c");
}

///////////////////////////////////////////
/// @brief Test for pair hash function functionality
///
/// This test checks the hash function for std::pair objects,
/// checking they can be used in hash-based containers. It tests:
/// - Hash consistency for identical pairs
/// - Hash uniqueness for different pairs
/// - Hash function stability across multiple calls
/// - Hash collision avoidance for common scenarios
///
/// The test checks that std::pair objects can be
/// as expected used in hash tables, sets, and other hash-based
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
/// @brief Test for vector hash function functionality
///
/// This test checks the hash function for std::vector objects,
/// checking they can be used in hash-based containers. It tests:
/// - Hash consistency for identical vectors
/// - Hash uniqueness for different vectors
/// - Hash function stability across multiple calls
/// - Hash collision avoidance for common scenarios
///
/// The test checks that std::vector objects can be
/// as expected used in hash tables, sets, and other hash-based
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
/// @brief Test for tuple hash function functionality
///
/// This test checks the hash function for std::tuple objects,
/// checking they can be used in hash-based containers. It tests:
/// - Hash consistency for identical tuples
/// - Hash uniqueness for different tuples
/// - Hash function stability across multiple calls
/// - Hash collision avoidance for complex nested structures
///
/// The test checks that std::tuple objects can be
/// as expected used in hash tables, sets, and other hash-based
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
/// @brief Test for Stabilizer hash function functionality
///
/// This test checks the hash function for Stabilizer objects,
/// checking they can be used in hash-based containers. It tests:
/// - Hash consistency for identical stabilizer objects
/// - Hash uniqueness for different stabilizer objects
/// - Hash function stability across multiple calls
/// - Hash collision avoidance for stabilizer structures
///
/// The test checks that Stabilizer objects can be
/// as expected used in hash tables, sets, and other hash-based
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
/// @brief Test for vector comparison operator functionality
///
/// This test checks the comparison operators for std::vector objects,
/// checking they can be ordered and compared. It tests:
/// - Equality comparison for identical vectors
/// - Inequality detection for different vectors
/// - Lexicographic ordering consistency
/// - Comparison operator consistency across different scenarios
///
/// The test checks that std::vector objects can be
/// as expected compared and ordered, which is essential for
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
/// @brief Test for ToScientificString function functionality
///
/// This test checks the scientific notation string conversion
/// function that formats floating-point numbers. It tests:
/// - Basic scientific notation conversion
/// - Precision control and formatting
/// - Exponential notation accuracy
/// - String output consistency
///
/// The test checks that floating-point numbers can be
/// as expected converted to scientific notation strings. This function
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
/// Verifies To Scientific String Precision using explicit assertions in this test.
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
/// @brief Test for file I/O data functions
///
/// This test checks the file I/O functions that handle
/// numerical data storage and retrieval. It tests:
/// - WriteData function for saving numerical data to files
/// - ReadData function for loading numerical data from files
/// - Data integrity preservation through file I/O
/// - Round-trip I/O consistency and accuracy
///
/// The test checks that numerical data can be
/// as expected saved to and loaded from files. This functionality
/// is essential for storing simulation results, configuration
/// data, and analysis outputs. File I/O behavior is part of the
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

////////////////////////////////////////////////////////////
/// @brief WriteData preserves adjacent large integer x-values needed by fault-count aggregation.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, WriteDataPreservesAdjacentLargeFaultCounts) {
  const std::filesystem::path filename = testDir / "large_fault_counts.txt";
  const std::vector<std::vector<double>> columns = {
      {9999.0, 10000.0, 10001.0},
      {0.1, 0.2, 0.3}};

  WriteData(filename, columns);
  const auto loaded = ReadData(filename);

  ASSERT_EQ(loaded.size(), columns.size());
  EXPECT_EQ(loaded[0], columns[0]);
  EXPECT_EQ(loaded[1], columns[1]);
}

///////////////////////////////////////////
/// @brief Write Data Empty Columns
///
/// Verifies Write Data Empty Columns using explicit assertions in this test.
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
/// Verifies Write Data Mismatched Columns using explicit assertions in this test.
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
/// Verifies Read Data Nonexistent File using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(UtilityTest, ReadDataNonexistentFile) {
    std::filesystem::path filename = testDir / "nonexistent.txt";
    EXPECT_THROW(ReadData(filename), std::runtime_error);
}

///////////////////////////////////////////
/// @brief Test for InterpolateFromFile function functionality
///
/// This test checks the file-based interpolation function
/// that performs numerical interpolation from data files. It tests:
/// - Exact match interpolation for existing data points
/// - Linear interpolation between data points
/// - Multi-column data handling
/// - Interpolation accuracy and consistency
///
/// The test checks that numerical interpolation
/// can be performed from file data. This function
/// is essential for analyzing experimental data, performing
/// parameter sweeps, and generating continuous functions
/// from discrete data points in quantum error correction research.
///////////////////////////////////////////
TEST_F(UtilityTest, InterpolateFromFile) {
    // Create test data file
    std::filesystem::path filename = testDir / "interpolation_data.txt";
    std::ofstream file(filename);
    file << "0.0 1.0 0.01 0.8 1.2\n";
    file << "1.0 2.0 0.02 1.8 2.2\n";
    file << "2.0 4.0 0.04 3.8 4.2\n";
    file.close();
    
    // Test exact match
    auto result1 = InterpolateFromFile(filename, 1.0);
    EXPECT_DOUBLE_EQ(result1.mean, 2.0);
    EXPECT_DOUBLE_EQ(result1.variance, 0.02);
    EXPECT_DOUBLE_EQ(result1.lowerCI, 1.8);
    EXPECT_DOUBLE_EQ(result1.upperCI, 2.2);
    
    // Test interpolation
    auto result2 = InterpolateFromFile(filename, 0.5);
    EXPECT_DOUBLE_EQ(result2.mean, 1.5);
    EXPECT_DOUBLE_EQ(result2.variance, 0.015);
    EXPECT_DOUBLE_EQ(result2.lowerCI, 1.3);
    EXPECT_DOUBLE_EQ(result2.upperCI, 1.7);
}

///////////////////////////////////////////
/// @brief Interpolate From File Out Of Range
///
/// Verifies Interpolate From File Out Of Range using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(UtilityTest, InterpolateFromFileOutOfRange) {
    std::filesystem::path filename = testDir / "interpolation_data.txt";
    std::ofstream file(filename);
    file << "1.0 2.0 0.02 1.8 2.2\n";
    file << "2.0 4.0 0.04 3.8 4.2\n";
    file.close();
    
    EXPECT_THROW(InterpolateFromFile(filename, 0.5), std::runtime_error);
    EXPECT_THROW(InterpolateFromFile(filename, 3.0), std::runtime_error);
}

///////////////////////////////////////////
/// @brief Rounded singleton coordinates retain their stored estimator statistics.
///////////////////////////////////////////
TEST_F(UtilityTest, InterpolateFromFileRoundedSingleton) {
    const auto filename = testDir / "rounded_singleton.txt";
    const double target = 1e-3;
    for (double direction : {0.0, 1.0}) {
        WriteData(filename, {{std::nextafter(target, direction)}, {0.6}, {0.01}, {0.4}, {0.9}});
        const auto result = InterpolateFromFile(filename, target);
        EXPECT_DOUBLE_EQ(result.mean, 0.6);
        EXPECT_DOUBLE_EQ(result.variance, 0.01);
        EXPECT_DOUBLE_EQ(result.lowerCI, 0.4);
        EXPECT_DOUBLE_EQ(result.upperCI, 0.9);
        EXPECT_THROW(InterpolateFromFile(filename, 2e-3), std::runtime_error);
    }
}

///////////////////////////////////////////
/// @brief Rounded boundary coordinates match rows without requiring extrapolation.
///////////////////////////////////////////
TEST_F(UtilityTest, InterpolateFromFileRoundedEndpoints) {
    const auto filename = testDir / "rounded_endpoints.txt";
    WriteData(filename, {{std::nextafter(1e-3, 1.0), std::nextafter(2e-3, 0.0)},
        {0.6, 0.7}, {0.01, 0.02}, {0.4, 0.5}, {0.9, 0.95}});
    EXPECT_DOUBLE_EQ(InterpolateFromFile(filename, 1e-3).mean, 0.6);
    EXPECT_DOUBLE_EQ(InterpolateFromFile(filename, 2e-3).mean, 0.7);
    EXPECT_THROW(InterpolateFromFile(filename, 3e-3), std::runtime_error);
}

///////////////////////////////////////////
/// @brief Test for file timestamp functionality
///
/// This test checks the file timestamp system that tracks
/// file modifications for caching and dependency checking. It tests:
/// - WriteFileTimestamp function for creating timestamp files
/// - FileTimestampMatches function for dependency checking
/// - Timestamp update detection after file modifications
/// - File system integration and consistency
///
/// The test checks that file timestamps can be
/// as expected created and checked. This functionality is essential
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
/// Verifies File Timestamp Nonexistent Files using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(UtilityTest, FileTimestampNonexistentFiles) {
    std::filesystem::path refFile = testDir / "nonexistent.txt";
    std::filesystem::path timestampFile = testDir / "timestamp.bin";
    
    EXPECT_FALSE(FileTimestampMatches(refFile, timestampFile));
    EXPECT_THROW(WriteFileTimestamp(refFile, timestampFile), std::runtime_error);
}

///////////////////////////////////////////
/// @brief Test for stratified rejection sampling I/O functions
///
/// This test checks the file I/O functions for stratified
/// rejection sampling results. It tests:
/// - WriteStratifiedRejectionResults function for saving results
/// - ReadStratifiedRejectionResults function for loading results
/// - Complex nested data structure I/O handling
/// - Data integrity preservation through file I/O
///
/// The test checks that complex statistical data
/// can be saved to and loaded from files. This
/// functionality is essential for storing and analyzing
/// stratified rejection sampling results in quantum error
/// correction research, particularly for fault injection
/// studies with multiple noise levels and configurations.
///////////////////////////////////////////
TEST_F(UtilityTest, WriteAndReadStratifiedRejectionResults) {
    std::map<std::int64_t, std::map<std::size_t, ExperimentStats>> results;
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
    
    const auto& stats = loaded[QuantizeDouble(0.1)][1];
    EXPECT_DOUBLE_EQ(stats.totalWeightSum, 1.0);
    EXPECT_DOUBLE_EQ(stats.totalNumTrials, 6.0);
    EXPECT_DOUBLE_EQ(stats.totalExpectationSum, 7.0);
    EXPECT_DOUBLE_EQ(stats.totalConfigurationAttempts, 8.0);
}

///////////////////////////////////////////
/// @brief Test for tuple file I/O functions
///
/// This test checks the file I/O functions for std::tuple
/// objects that store numerical data. It tests:
/// - WriteToFile function for saving tuple data
/// - ReadFromFile function for loading tuple data
/// - Tuple data integrity preservation through file I/O
/// - Round-trip I/O consistency and accuracy
///
/// The test checks that tuple data can be
/// as expected saved to and loaded from files. This functionality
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
    EXPECT_DOUBLE_EQ(loaded.totalWeightSum, 1.1);
    EXPECT_DOUBLE_EQ(loaded.totalNumTrials, 6.6);
    EXPECT_DOUBLE_EQ(loaded.totalExpectationSum, 7.7);
    EXPECT_DOUBLE_EQ(loaded.totalConfigurationAttempts, 8.8);
}

///////////////////////////////////////////
/// @brief Legacy seven-value cumulative stats store configuration attempts in slot 6.
///////////////////////////////////////////
TEST_F(UtilityTest, ReadLegacySevenValueExperimentStatsMapsConfigurationAttempts) {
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
    EXPECT_DOUBLE_EQ(loaded.totalWeightSum, 1.1);
    EXPECT_DOUBLE_EQ(loaded.totalNumTrials, 6.6);
    EXPECT_DOUBLE_EQ(loaded.totalExpectationSum, 3.3);
    EXPECT_DOUBLE_EQ(loaded.totalConfigurationAttempts, 7.7);
}

///////////////////////////////////////////
/// @brief Test for SumTuples function functionality
///
/// This test checks the tuple summation function that
/// aggregates multiple tuples by element-wise addition. It tests:
/// - Element-wise tuple addition across multiple tuples
/// - Summation accuracy and consistency
/// - Multi-dimensional data aggregation
/// - Result tuple validation and correctness
///
/// The test checks that multiple tuples can be
/// as expected summed together. This function is essential for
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
    EXPECT_DOUBLE_EQ(result.totalWeightSum, 6.0);
    EXPECT_DOUBLE_EQ(result.totalSqrWeightSum, 12.0);
    EXPECT_DOUBLE_EQ(result.totalWeightExpectSum, 18.0);
    EXPECT_DOUBLE_EQ(result.totalSqrWeightExpectSum, 24.0);
    EXPECT_DOUBLE_EQ(result.totalSqrWeightSqrExpectSum, 30.0);
    EXPECT_DOUBLE_EQ(result.totalNumTrials, 36.0);
    EXPECT_DOUBLE_EQ(result.totalExpectationSum, 42.0);
    EXPECT_DOUBLE_EQ(result.totalConfigurationAttempts, 48.0);
}

///////////////////////////////////////////
/// @brief Test for constant sets and vectors
///
/// This test checks the predefined constant sets and vectors
/// that define valid quantum operations. It tests:
/// - Pauli operation set validation
/// - Clifford operation set validation
/// - Single-qubit operation set validation
/// - Two-qubit operation set validation
///
/// The test checks that the constant sets correctly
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
/// @brief Test for type alias functionality
///
/// This test checks the type aliases that provide
/// convenient names for complex data structures. It tests:
/// - QubitCoordinates type alias functionality
/// - InstructionCycle type alias functionality
/// - CircuitLayout type alias functionality
/// - Type alias consistency and behavior
///
/// The test checks that the type aliases work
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
/// @brief Test for min_priority_queue alias functionality
///
/// This test checks the min_priority_queue type alias that
/// provides a minimum-heap priority queue implementation. It tests:
/// - Priority queue construction and initialization
/// - Element insertion and ordering
/// - Minimum element extraction
/// - Priority queue behavior consistency
///
/// The test checks that the min_priority_queue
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
