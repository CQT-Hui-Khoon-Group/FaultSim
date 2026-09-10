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
/// Creates a temporary directory for file fixtures and removes it after each test.
/// Setup preserves any pre-existing contents; no global settings are saved or restored.
///////////////////////////////////////////
class UtilityTest : public ::testing::Test {
protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initialize the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
        // Create temporary test directory
        testDir = std::filesystem::temp_directory_path() / "FaultSimTest";
        std::filesystem::create_directories(testDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Remove the temporary fixture directory and its contents.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
        // Clean up test directory
        std::filesystem::remove_all(testDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Directory holding per-test fixture files.
    ////////////////////////////////////////////////////////////
    std::filesystem::path testDir;
};

////////////////////////////////////////////////////////////
/// @brief Verify aggregate initialization preserves cycle, operation label, and qubit coordinates.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Verify identical locations compare equal and changes to cycle or operation compare unequal.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, CircuitLocationEquality) {
    CircuitLocation loc1{0, "CNOT", {{0, 1}, {2, 3}}};
    CircuitLocation loc2{0, "CNOT", {{0, 1}, {2, 3}}};
    CircuitLocation loc3{1, "CNOT", {{0, 1}, {2, 3}}};
    CircuitLocation loc4{0, "H", {{0, 1}, {2, 3}}};
    
    EXPECT_EQ(loc1, loc2);
    EXPECT_NE(loc1, loc3);
    EXPECT_NE(loc1, loc4);
}

////////////////////////////////////////////////////////////
/// @brief Verify less-than and greater-than comparisons order three locations by cycle index.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, CircuitLocationComparison) {
    CircuitLocation loc1{0, "CNOT", {{0, 1}}};
    CircuitLocation loc2{1, "H", {{0}}};
    CircuitLocation loc3{2, "X", {{1}}};
    
    EXPECT_LT(loc1, loc2);
    EXPECT_LT(loc2, loc3);
    EXPECT_GT(loc3, loc1);
    EXPECT_GT(loc2, loc1);
}

////////////////////////////////////////////////////////////
/// @brief Verify equal locations hash equally and the selected unequal example has a different hash.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, CircuitLocationHash) {
    CircuitLocation loc1{0, "CNOT", {{0, 1}, {2, 3}}};
    CircuitLocation loc2{0, "CNOT", {{0, 1}, {2, 3}}};
    CircuitLocation loc3{1, "H", {{0}}};
    
    std::hash<CircuitLocation> hasher;
    EXPECT_EQ(hasher(loc1), hasher(loc2));
    EXPECT_NE(hasher(loc1), hasher(loc3));
}

////////////////////////////////////////////////////////////
/// @brief Verify assigned trial statistics and a stored fault configuration can be retrieved.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Verify configuration counting returns one for an empty trial and otherwise the stored count.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Round-trip trial weight, expectation, acceptance probability, and faults through the compact stream format.
////////////////////////////////////////////////////////////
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
    EXPECT_TRUE(ShouldInvalidateDataCache(
        "Channel",
        "Composition(2|AmplitudeDamping|1|PauliTwirling(Unitary(Z)))"));
    EXPECT_TRUE(ShouldInvalidateDataCache(
        "Channel",
        "PauliTwirling(Composition(1|Unitary(X)|1|Unitary(Z)))"));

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

////////////////////////////////////////////////////////////
/// @brief Verify aggregate initialization preserves the supplied fault-event fields.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, FaultEntryConstruction) {
    FaultEntry fault{0, "CNOT", {{0, 1}, {2, 3}}, {"bit_flip", "phase_flip"}, 0.1};
    
    EXPECT_EQ(fault.cycleIndex, 0);
    EXPECT_EQ(fault.operationType, "CNOT");
    EXPECT_EQ(fault.qubits.size(), 2);
    EXPECT_EQ(fault.faultType.size(), 2);
    EXPECT_DOUBLE_EQ(fault.faultWeight, 0.1);
}

////////////////////////////////////////////////////////////
/// @brief Verify two fault entries can be stored together in an edge record.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, FaultEdgeDataConstruction) {
    FaultEntry fault1{0, "CNOT", {{0, 1}}, {"bit_flip"}, 0.1};
    FaultEntry fault2{1, "H", {{0}}, {"phase_flip"}, 0.05};
    
    FaultEdgeData edgeData;
    edgeData.faultEntries = {fault1, fault2};
    
    EXPECT_EQ(edgeData.faultEntries.size(), 2);
}

////////////////////////////////////////////////////////////
/// @brief Verify a nonzero-probability edge converts to a positive weight below the penalty scale.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, FaultEdgeDataConversion) {
    FaultEntry fault{0, "CNOT", {{0, 1}}, {"bit_flip"}, 0.1};
    FaultEdgeData edgeData;
    edgeData.faultEntries = {fault};
    
    double weight = static_cast<double>(edgeData);
    EXPECT_GT(weight, 0.0);
    EXPECT_LT(weight, 1e9); // Should not be the large penalty value
}

////////////////////////////////////////////////////////////
/// @brief Verify the lower-probability fault produces the higher negative-log edge weight.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Verify identifier parsing separates a component name from its argument text.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierBasic) {
    auto result = ParseParameterizedIdentifier("Memory(+X)");
    EXPECT_EQ(result.first, "Memory");
    EXPECT_EQ(result.second, "+X");
}

////////////////////////////////////////////////////////////
/// @brief Verify an unparameterized identifier returns an empty argument string.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierNoArgs) {
    auto result = ParseParameterizedIdentifier("Memory");
    EXPECT_EQ(result.first, "Memory");
    EXPECT_EQ(result.second, "");
}

////////////////////////////////////////////////////////////
/// @brief Verify physical metric display label.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Verify numeric string helpers classify whole tokens.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Verify parse floating point rejects malformed or non finite tokens.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ParseFloatingPointRejectsMalformedOrNonFiniteTokens) {
    EXPECT_DOUBLE_EQ(ParseFloatingPoint("1e-4", "test"), 1e-4);
    EXPECT_DOUBLE_EQ(ParseFloatingPoint("50.0", "test"), 50.0);

    EXPECT_THROW(ParseFloatingPoint("1e-4x", "test"), std::invalid_argument);
    EXPECT_THROW(ParseFloatingPoint("nan", "test"), std::invalid_argument);
    EXPECT_THROW(ParseFloatingPoint("inf", "test"), std::invalid_argument);
    EXPECT_THROW(ParseFloatingPoint("", "test"), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Verify parse size accepts only whole non negative tokens.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Verify parse positive size rejects zero and malformed tokens.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ParsePositiveSizeRejectsZeroAndMalformedTokens) {
    EXPECT_EQ(ParsePositiveSize("1", "test"), std::size_t{1});
    EXPECT_EQ(ParsePositiveSize("+7", "test"), std::size_t{7});

    EXPECT_THROW(ParsePositiveSize("0", "test"), std::invalid_argument);
    EXPECT_THROW(ParsePositiveSize("-1", "test"), std::invalid_argument);
    EXPECT_THROW(ParsePositiveSize("1x", "test"), std::invalid_argument);

    const std::string overflowToken = std::to_string(std::numeric_limits<std::uint64_t>::max()) + "0";
    EXPECT_THROW(ParsePositiveSize(overflowToken, "test"), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Verify parse u int64 accepts only whole non negative tokens.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Verify parse positive u int64 rejects zero and overflow.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Verify positive and non negative floating parsers enforce domains.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Verify checked integer cast checks integral bounds.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Verify format log grouped point columns groups decades.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Verify format log grouped point columns handles uneven columns.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Verify format log grouped point columns keeps exact powers in natural decade.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, FormatLogGroupedPointColumnsKeepsExactPowersInNaturalDecade) {
    const std::vector<double> points = {9e-5, 1e-4, 2e-4};
    const std::string output = FormatLogGroupedPointColumns(points);

    EXPECT_NE(output.find("9.000e-05    1.000e-04"), std::string::npos);
    EXPECT_NE(output.find("2.000e-04"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify format log grouped point columns uses requested precision.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, FormatLogGroupedPointColumnsUsesRequestedPrecision) {
    const std::vector<double> points = {1e-5, 1e-4};

    EXPECT_EQ(
        FormatLogGroupedPointColumns(points, 6),
        "  1.000000e-05    1.000000e-04");
}

////////////////////////////////////////////////////////////
/// @brief Verify format log grouped point columns handles single point and empty input.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, FormatLogGroupedPointColumnsHandlesSinglePointAndEmptyInput) {
    EXPECT_EQ(FormatLogGroupedPointColumns({1e-5}), "  1.000e-05");
    EXPECT_TRUE(FormatLogGroupedPointColumns({}).empty());
}

////////////////////////////////////////////////////////////
/// @brief Verify format log grouped point columns keeps non positive values in leading column.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, FormatLogGroupedPointColumnsKeepsNonPositiveValuesInLeadingColumn) {
    const std::vector<double> points = {-1.0, 0.0, 1e-5, 2e-5};

    EXPECT_EQ(
        FormatLogGroupedPointColumns(points),
        "  -1.000e+00    1.000e-05\n"
        "  0.000e+00     2.000e-05");
}

////////////////////////////////////////////////////////////
/// @brief Verify argument text is preserved with whitespace removed; no key-value interpretation is performed.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierComplexArgs) {
    auto result = ParseParameterizedIdentifier("Circuit(qubits=5, depth=10)");
    EXPECT_EQ(result.first, "Circuit");
    // ParseParameterizedIdentifier removes ALL whitespace, including spaces after commas
    EXPECT_EQ(result.second, "qubits=5,depth=10");
}

///////////////////////////////////////////
/// @brief Parse Parameterized Identifier Custom Brackets
///////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierCustomBrackets) {
    auto result = ParseParameterizedIdentifier("Array[0,1,2]", "[]");
    EXPECT_EQ(result.first, "Array");
    EXPECT_EQ(result.second, "0,1,2");
}

///////////////////////////////////////////
/// @brief Parse Parameterized Identifier Whitespace
///////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierWhitespace) {
    auto result = ParseParameterizedIdentifier("Memory( +X )");
    EXPECT_EQ(result.first, "Memory");
    EXPECT_EQ(result.second, "+X");
}

///////////////////////////////////////////
/// @brief Reject one-character bracket specifications.
///////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierRejectsSingleCharacterBracketSpecifications) {
    EXPECT_THROW(ParseParameterizedIdentifier("Memory(+X", "("), std::invalid_argument);
    EXPECT_THROW(ParseParameterizedIdentifier("Memory+X)", ")"), std::invalid_argument);
}


////////////////////////////////////////////////////////////
/// @brief Verify comma splitting returns each of four fields in order.
////////////////////////////////////////////////////////////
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
///////////////////////////////////////////
TEST_F(UtilityTest, SplitStringEveryDelimiterEmpty) {
    std::string input = "";
    auto result = SplitStringEveryDelimiter(input, ',');
    
    EXPECT_EQ(result.size(), 1);
    EXPECT_EQ(result[0], "");
}

///////////////////////////////////////////
/// @brief Split String Every Delimiter No Delimiter
///////////////////////////////////////////
TEST_F(UtilityTest, SplitStringEveryDelimiterNoDelimiter) {
    std::string input = "hello world";
    auto result = SplitStringEveryDelimiter(input, ',');
    
    EXPECT_EQ(result.size(), 1);
    EXPECT_EQ(result[0], "hello world");
}

////////////////////////////////////////////////////////////
/// @brief Verify splitting at an equals sign returns the key and value strings.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, SplitStringFirstDelimiterBasic) {
    std::string input = "key=value";
    auto result = SplitStringFirstDelimiter(input, '=');
    
    EXPECT_EQ(std::get<0>(result), "key");
    EXPECT_EQ(std::get<1>(result), "value");
}

///////////////////////////////////////////
/// @brief Split String First Delimiter With Whitespace
///////////////////////////////////////////
TEST_F(UtilityTest, SplitStringFirstDelimiterWithWhitespace) {
    std::string input = " key = value ";
    auto result = SplitStringFirstDelimiter(input, '=');
    
    EXPECT_EQ(std::get<0>(result), "key");
    EXPECT_EQ(std::get<1>(result), "value");
}

///////////////////////////////////////////
/// @brief Split String First Delimiter No Delimiter
///////////////////////////////////////////
TEST_F(UtilityTest, SplitStringFirstDelimiterNoDelimiter) {
    std::string input = "hello world";
    auto result = SplitStringFirstDelimiter(input, '=');
    
    EXPECT_EQ(std::get<0>(result), "hello world");
    EXPECT_EQ(std::get<1>(result), "");
}

///////////////////////////////////////////
/// @brief Split String First Delimiter Multiple Delimiters
///////////////////////////////////////////
TEST_F(UtilityTest, SplitStringFirstDelimiterMultipleDelimiters) {
    std::string input = "a=b=c";
    auto result = SplitStringFirstDelimiter(input, '=');
    
    EXPECT_EQ(std::get<0>(result), "a");
    EXPECT_EQ(std::get<1>(result), "b=c");
}

////////////////////////////////////////////////////////////
/// @brief Verify equal pairs hash equally and the selected unequal pair hashes differently.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, PairHash) {
    std::pair<int, std::string> p1{1, "test"};
    std::pair<int, std::string> p2{1, "test"};
    std::pair<int, std::string> p3{2, "test"};
    
    std::hash<std::pair<int, std::string>> hasher;
    EXPECT_EQ(hasher(p1), hasher(p2));
    EXPECT_NE(hasher(p1), hasher(p3));
}

////////////////////////////////////////////////////////////
/// @brief Verify equal vectors hash equally and the selected unequal vector hashes differently.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, VectorHash) {
    std::vector<std::uint16_t> v1{1, 2, 3};
    std::vector<std::uint16_t> v2{1, 2, 3};
    std::vector<std::uint16_t> v3{1, 2, 4};
    
    std::hash<std::vector<std::uint16_t>> hasher;
    EXPECT_EQ(hasher(v1), hasher(v2));
    EXPECT_NE(hasher(v1), hasher(v3));
}

////////////////////////////////////////////////////////////
/// @brief Verify equal nested tuples hash equally and a changed first element changes this example hash.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, TupleHash) {
    auto t1 = std::make_tuple(1, "test", std::vector<std::uint16_t>{1, 2}, std::vector<std::uint16_t>{3, 4});
    auto t2 = std::make_tuple(1, "test", std::vector<std::uint16_t>{1, 2}, std::vector<std::uint16_t>{3, 4});
    auto t3 = std::make_tuple(2, "test", std::vector<std::uint16_t>{1, 2}, std::vector<std::uint16_t>{3, 4});
    
    std::hash<std::tuple<std::uint64_t, std::string, std::vector<std::uint16_t>, std::vector<std::uint16_t>>> hasher;
    EXPECT_EQ(hasher(t1), hasher(t2));
    EXPECT_NE(hasher(t1), hasher(t3));
}

////////////////////////////////////////////////////////////
/// @brief Verify two identical stabilizer records produce equal hashes.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Verify strict lexicographic ordering for equal, differing, and prefix vectors.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Verify scientific formatting rounds the example to three digits after the decimal point.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ToScientificString) {
    double value = 1.23456e-5;
    std::string result = ToScientificString(value, 3);
    
    EXPECT_TRUE(result.find("1.235e-05") != std::string::npos || 
                result.find("1.235e-005") != std::string::npos);
}

///////////////////////////////////////////
/// @brief To Scientific String Precision
///////////////////////////////////////////
TEST_F(UtilityTest, ToScientificStringPrecision) {
    double value = 1.23456e-5;
    std::string result1 = ToScientificString(value, 1);
    std::string result3 = ToScientificString(value, 3);
    
    EXPECT_NE(result1, result3);
}

////////////////////////////////////////////////////////////
/// @brief Verify to scientific string near unity preserves visible deviation.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ToScientificStringNearUnityPreservesVisibleDeviation) {
    const std::string result = ToScientificString(0.9999985);

    EXPECT_TRUE(result == "9.999985e-01" || result == "9.999985e-001") << result;
}

////////////////////////////////////////////////////////////
/// @brief Verify to scientific string near unity adapts to deviation scale.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ToScientificStringNearUnityAdaptsToDeviationScale) {
    const std::string result1 = ToScientificString(0.99998);
    const std::string result2 = ToScientificString(0.9992);

    EXPECT_TRUE(result1 == "9.99980e-01" || result1 == "9.99980e-001") << result1;
    EXPECT_TRUE(result2 == "9.9920e-01" || result2 == "9.9920e-001") << result2;
}

////////////////////////////////////////////////////////////
/// @brief Verify to scientific string unity and tolerance remain compact.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ToScientificStringUnityAndToleranceRemainCompact) {
    const std::string exactUnity = ToScientificString(1.0);
    const std::string withinTolerance = ToScientificString(1.0 - 5e-13);

    EXPECT_TRUE(exactUnity == "1.000e+00" || exactUnity == "1.000e+000") << exactUnity;
    EXPECT_TRUE(withinTolerance == "1.000e+00" || withinTolerance == "1.000e+000") << withinTolerance;
}

////////////////////////////////////////////////////////////
/// @brief Verify to scientific string non near unity below one remains compact.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ToScientificStringNonNearUnityBelowOneRemainsCompact) {
    const std::string result = ToScientificString(0.95);

    EXPECT_TRUE(result == "9.500e-01" || result == "9.500e-001") << result;
}

////////////////////////////////////////////////////////////
/// @brief Verify numeric text I/O preserves column dimensions and selected cells of a three-column fixture.
////////////////////////////////////////////////////////////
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
///////////////////////////////////////////
TEST_F(UtilityTest, ReadDataNonexistentFile) {
    std::filesystem::path filename = testDir / "nonexistent.txt";
    EXPECT_THROW(ReadData(filename), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Verify exact lookup and midpoint interpolation of mean, variance, and confidence bounds.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Verify a saved modification timestamp matches initially and differs after a delayed file append.
////////////////////////////////////////////////////////////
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
///////////////////////////////////////////
TEST_F(UtilityTest, FileTimestampNonexistentFiles) {
    std::filesystem::path refFile = testDir / "nonexistent.txt";
    std::filesystem::path timestampFile = testDir / "timestamp.bin";
    
    EXPECT_FALSE(FileTimestampMatches(refFile, timestampFile));
    EXPECT_THROW(WriteFileTimestamp(refFile, timestampFile), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Verify stratified-statistics I/O preserves nested key counts and selected statistics fields.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Verify ExperimentStats binary I/O preserves every named statistics field.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, WriteAndReadExperimentStats) {
    ExperimentStats data{1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8};
    std::filesystem::path filename = testDir / "tuple_data.bin";
    
    // Test WriteExperimentStatsToFile
    EXPECT_NO_THROW(WriteExperimentStatsToFile(filename, data));
    EXPECT_TRUE(std::filesystem::exists(filename));
    
    // Test ReadExperimentStatsFromFile
    auto loaded = ReadExperimentStatsFromFile(filename);
    EXPECT_DOUBLE_EQ(loaded.totalWeightSum, 1.1);
    EXPECT_DOUBLE_EQ(loaded.totalSqrWeightSum, 2.2);
    EXPECT_DOUBLE_EQ(loaded.totalWeightExpectSum, 3.3);
    EXPECT_DOUBLE_EQ(loaded.totalSqrWeightExpectSum, 4.4);
    EXPECT_DOUBLE_EQ(loaded.totalSqrWeightSqrExpectSum, 5.5);
    EXPECT_DOUBLE_EQ(loaded.totalNumTrials, 6.6);
    EXPECT_DOUBLE_EQ(loaded.totalExpectationSum, 7.7);
    EXPECT_DOUBLE_EQ(loaded.totalConfigurationAttempts, 8.8);
}

///////////////////////////////////////////
/// @brief Legacy cumulative stats retain attempts while marking the missing unweighted sum unavailable.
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
    EXPECT_FALSE(ComputeUnweightedFidelity(loaded).has_value());
    EXPECT_DOUBLE_EQ(loaded.totalConfigurationAttempts, 7.7);
}

////////////////////////////////////////////////////////////
/// @brief Legacy import records never expose a weighted expectation sum as an unweighted mean.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, LegacyStratifiedResultsMarkUnweightedMeanUnavailable) {
    const auto filename = testDir / "legacy_stratified_stats.bin";
    {
        std::ofstream out(filename, std::ios::binary);
        const std::size_t count = 1;
        const double target = 1e-3;
        const std::size_t faultCount = 50;
        out.write(reinterpret_cast<const char*>(&count), sizeof(count));
        out.write(reinterpret_cast<const char*>(&target), sizeof(target));
        out.write(reinterpret_cast<const char*>(&count), sizeof(count));
        out.write(reinterpret_cast<const char*>(&faultCount), sizeof(faultCount));
        for (double value : {1.0, 2.0, 0.25, 0.75, 0.5, 2.0, 20.0}) {
            out.write(reinterpret_cast<const char*>(&value), sizeof(value));
        }
        ASSERT_TRUE(out.good());
    }
    const auto results = ReadStratifiedRejectionResults(filename);
    const auto& stats = results.at(QuantizeDouble(1e-3)).at(50);
    EXPECT_DOUBLE_EQ(stats.totalWeightExpectSum, 0.25);
    EXPECT_DOUBLE_EQ(stats.totalNumTrials, 2.0);
    EXPECT_DOUBLE_EQ(stats.totalConfigurationAttempts, 20.0);
    EXPECT_FALSE(ComputeUnweightedFidelity(stats).has_value());
}

////////////////////////////////////////////////////////////
/// @brief Verify SumExperimentStats adds all eight named statistics fields across three records.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, SumExperimentStatsAddsEveryField) {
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

////////////////////////////////////////////////////////////
/// @brief Verify representative operation labels belong to their expected operation sets.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Verify coordinate, instruction-cycle, and circuit-layout aliases store their expected elements.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Verify the minimum-priority queue exposes inserted integers in ascending order.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Verify construct parameterized identifier filesystem safe flag sanitizes parameters.
////////////////////////////////////////////////////////////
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
