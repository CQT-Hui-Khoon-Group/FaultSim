////////////////////////////////////////////////////////////
/// @file test_utility.cpp
/// @brief Tests for utility functions and data structures in FaultSim
///
/// This test file checks the utility infrastructure, including:
/// - CircuitLocation data structure for tracking quantum operations
/// - TrialData structure for fault injection and analysis
/// - Parameter parsing and validation utilities
/// - File input/output (I/O) and configuration utilities
/// - Mathematical and statistical utility functions
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Process.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <execution>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <test_paths.hpp>
#include <thread>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @class UtilityTest
/// @brief Test fixture for utility function and data structure tests
///
/// Creates a temporary directory for file fixtures and removes it after each test.
/// Setup preserves any pre-existing contents; no global settings are saved or restored.
////////////////////////////////////////////////////////////
class UtilityTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initializes the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      testDir = GetTestScratchPath() / "FaultSimTest";
      std::filesystem::create_directories(testDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Removes the temporary fixture directory and its contents.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      std::filesystem::remove_all(testDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Directory holding per-test fixture files.
    ////////////////////////////////////////////////////////////
    std::filesystem::path testDir;
};

////////////////////////////////////////////////////////////
/// @brief Aggregate initialization keeps the cycle, operation label and qubit coordinates of a circuit location.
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
/// @brief Identical circuit locations compare equal, and a changed cycle or operation compares unequal.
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
/// @brief Less-than and greater-than order three circuit locations by cycle index.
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
/// @brief Equal circuit locations hash equally, and the unequal example hashes differently.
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
/// @brief A trial keeps its assigned statistics and stored fault configuration and counts one configuration.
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
/// @brief Configuration counting returns one for an empty trial and the stored count otherwise.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, TrialDataGetNumConfigs) {
  TrialData data;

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
  EXPECT_DOUBLE_EQ(loaded.configurationAcceptanceProbability, original.configurationAcceptanceProbability);
  EXPECT_EQ(loaded.trialFaultConfiguration, original.trialFaultConfiguration);
}

////////////////////////////////////////////////////////////
/// @brief Cache invalidation follows RESET_CACHE flag.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ShouldInvalidateCacheFollowsResetFlag) {
  RESET_CACHE = false;
  EXPECT_FALSE(ShouldInvalidateCache());

  RESET_CACHE = true;
  EXPECT_TRUE(ShouldInvalidateCache());
}

////////////////////////////////////////////////////////////
/// @brief Cache path clearing only removes a path once per process.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ClearCachePathDoesNotRemoveRegeneratedPathAgain) {
  // ClearCachePath remembers cleared paths for the whole process, so a repeated run needs its own folder.
  static std::size_t invocation = 0;
  const std::filesystem::path cacheDir = testDir / ("clear_cache_path_" + std::to_string(++invocation));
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

////////////////////////////////////////////////////////////
/// @brief WriteFileAtomically creates the missing folder and writes the complete contents; a writer that throws
///        propagates its exception, keeps the previous file unchanged and leaves no temporary file in the folder.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, WriteFileAtomicallyKeepsPreviousFileWhenWriterThrows) {
  const std::filesystem::path folder = testDir / "atomic_write" / "nested";
  const std::filesystem::path file = folder / "contents.bin";
  const auto ReadContents = [&file] {
    std::ifstream input(file, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
  };
  const auto FolderEntries = [&folder] {
    return std::distance(std::filesystem::directory_iterator(folder), std::filesystem::directory_iterator());
  };

  WriteFileAtomically(file, [](std::ostream& output) { output << "first"; });
  EXPECT_EQ(ReadContents(), "first");
  EXPECT_EQ(FolderEntries(), 1);

  EXPECT_THROW(
      WriteFileAtomically(
          file,
          [](std::ostream& output) {
            output << "partial";
            throw std::logic_error("writer failed");
          }),
      std::logic_error);
  EXPECT_EQ(ReadContents(), "first");
  EXPECT_EQ(FolderEntries(), 1);

  WriteFileAtomically(file, [](std::ostream& output) { output << "second"; });
  EXPECT_EQ(ReadContents(), "second");
  EXPECT_EQ(FolderEntries(), 1);
}

////////////////////////////////////////////////////////////
/// @brief Clear-data target construction canonicalizes modules, submodules, and identifiers.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ConstructDataCacheClearTargetIdentifierCanonicalizesTargets) {
  EXPECT_EQ(ConstructDataCacheClearTargetIdentifier("Data"), "Data");
  EXPECT_EQ(ConstructDataCacheClearTargetIdentifier("Memory"), "Memory");
  EXPECT_EQ(ConstructDataCacheClearTargetIdentifier("CliNR"), "CliNR");
  EXPECT_EQ(ConstructDataCacheClearTargetIdentifier("Nonunitary( 2 | 0 )"), "Nonunitary(2|0)");
  EXPECT_EQ(ConstructDataCacheClearTargetIdentifier("PauliTwirling(Unitary(Z))"), "PauliTwirling(Unitary(Z))");
  EXPECT_EQ(
      ConstructDataCacheClearTargetIdentifier("StochasticStabilizer( 3 | 7 | 2 | 1 | 5 )"),
      "StochasticStabilizer(3|7|2|1|5)");

  EXPECT_THROW(ConstructDataCacheClearTargetIdentifier("memory"), std::invalid_argument);
  EXPECT_THROW(ConstructDataCacheClearTargetIdentifier("UnknownModule"), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Clear-data matching handles broad modules, submodules, exact identifiers, and nested identifiers.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ShouldInvalidateDataCacheMatchesTargetForms) {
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
  EXPECT_TRUE(ShouldInvalidateDataCache("Channel", "Mixture(1|Depolarizing|1|PauliTwirling(Unitary(Z)))"));
  EXPECT_TRUE(ShouldInvalidateDataCache("Channel", "PauliTwirling(Mixture(1|Depolarizing|1|Unitary(Z)))"));
  EXPECT_FALSE(ShouldInvalidateDataCache("Channel", "Mixture(1|Depolarizing|1|AmplitudeDamping)"));
  EXPECT_TRUE(ShouldInvalidateDataCache("Channel", "JointComposition(2|AmplitudeDamping|1|PauliTwirling(Unitary(Z)))"));
  EXPECT_TRUE(ShouldInvalidateDataCache("Channel", "PauliTwirling(JointComposition(1|Unitary(X)|1|Unitary(Z)))"));

  CLEAR_DATA_TARGETS.clear();
  CLEAR_DATA_TARGETS.insert("StochasticStabilizer(3|7)");
  EXPECT_TRUE(ShouldInvalidateDataCache("Channel", "StochasticStabilizer(3|7)"));
  EXPECT_TRUE(ShouldInvalidateDataCache("Channel", "PauliTwirling(StochasticStabilizer(3|7))"));
  EXPECT_TRUE(ShouldInvalidateDataCache("Channel", "Mixture(1|Depolarizing|1|StochasticStabilizer(3|7))"));
  EXPECT_FALSE(ShouldInvalidateDataCache("Channel", "StochasticStabilizer(3|8)"));

  CLEAR_DATA_TARGETS.clear();
  CLEAR_DATA_TARGETS.insert("Data");
  EXPECT_TRUE(ShouldInvalidateDataCache("Data", ""));
  EXPECT_FALSE(ShouldInvalidateDataCache("Channel", ""));
}

////////////////////////////////////////////////////////////
/// @brief Aggregate initialization keeps the supplied fault-event fields.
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
/// @brief An edge record holds two fault entries.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, FaultEdgeDataConstruction) {
  FaultEntry fault1{0, "CNOT", {{0, 1}}, {"bit_flip"}, 0.1};
  FaultEntry fault2{1, "H", {{0}}, {"phase_flip"}, 0.05};

  FaultEdgeData edgeData;
  edgeData.faultEntries = {fault1, fault2};

  EXPECT_EQ(edgeData.faultEntries.size(), 2);
}

////////////////////////////////////////////////////////////
/// @brief A nonzero-probability edge converts to a positive weight below the penalty scale.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, FaultEdgeDataConversion) {
  FaultEntry fault{0, "CNOT", {{0, 1}}, {"bit_flip"}, 0.1};
  FaultEdgeData edgeData;
  edgeData.faultEntries = {fault};

  double weight = static_cast<double>(edgeData);
  EXPECT_GT(weight, 0.0);
  EXPECT_LT(weight, 1e9);  // Should not be the large penalty value
}

////////////////////////////////////////////////////////////
/// @brief The lower-probability fault gives the higher negative-log edge weight.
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
  EXPECT_GT(edgeData2, edgeData1);
}

////////////////////////////////////////////////////////////
/// @brief Identifier parsing separates a component name from its argument text.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierBasic) {
  auto result = ParseParameterizedIdentifier("Memory(+X)");
  EXPECT_EQ(result.first, "Memory");
  EXPECT_EQ(result.second, "+X");
}

////////////////////////////////////////////////////////////
/// @brief An identifier without arguments parses to an empty argument string.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierNoArgs) {
  auto result = ParseParameterizedIdentifier("Memory");
  EXPECT_EQ(result.first, "Memory");
  EXPECT_EQ(result.second, "");
}

////////////////////////////////////////////////////////////
/// @brief Physical-metric labels name the worst-case channel infidelity for the bare and WRST forms and the average
///        channel infidelity for AVG, and reject other forms.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, PhysicalMetricDisplayLabel) {
  EXPECT_EQ(PhysicalMetricDisplayLabel("ChannelInfidelity"), "Worst-Case Channel Infidelity");
  EXPECT_EQ(PhysicalMetricDisplayLabel("ChannelInfidelity(WRST)"), "Worst-Case Channel Infidelity");
  EXPECT_EQ(PhysicalMetricDisplayLabel("ChannelInfidelity(AVG)"), "Average Channel Infidelity");

  EXPECT_THROW(PhysicalMetricDisplayLabel("ChannelInfidelity(WORST)"), std::invalid_argument);
  EXPECT_THROW(PhysicalMetricDisplayLabel("ChannelInfidelity(avg)"), std::invalid_argument);
  EXPECT_THROW(PhysicalMetricDisplayLabel("FaultProbability(AVG)"), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief The integer and floating-point classifiers accept only whole finite tokens of their kind.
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
/// @brief Floating-point parsing reads finite tokens and rejects malformed, empty and non-finite ones.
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
/// @brief Size parsing accepts only whole nonnegative tokens without surrounding spaces and rejects overflow.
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
/// @brief Derived seeds are the 64-bit FNV-1a (Fowler-Noll-Vo) hash of the identity text, matching the published test
///        vectors, and different identity texts give different seeds.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, DeriveSeedHashesTheIdentityText) {
  EXPECT_EQ(DeriveSeed(""), FNV1A_64_OFFSET_BASIS);
  EXPECT_EQ(DeriveSeed("a"), 0xaf63dc4c8601ec8cULL);
  EXPECT_EQ(DeriveSeed("Random(Uniform|5|32|1|17)"), HashFnv1a64("Random(Uniform|5|32|1|17)"));
  EXPECT_NE(DeriveSeed("Random(Uniform|5|32|1|17)"), DeriveSeed("Random(Uniform|5|32|1|18)"));
}

////////////////////////////////////////////////////////////
/// @brief Each unit-interval draw is the top 53 bits of exactly one engine output scaled by 2^-53, so it lies in
///        [0, 1) and repeats for the same seed.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, DrawUnitIntervalUsesTopBitsOfOneOutput) {
  constexpr int mantissaBits = std::numeric_limits<double>::digits;
  constexpr int discardedBits = std::numeric_limits<std::uint64_t>::digits - mantissaBits;
  std::mt19937_64 engine(DeriveSeed("unit interval"));
  std::mt19937_64 reference(DeriveSeed("unit interval"));
  for (int draw = 0; draw < 1000; ++draw) {
    const double value = DrawUnitInterval(engine);
    EXPECT_EQ(value, std::ldexp(static_cast<double>(reference() >> discardedBits), -mantissaBits));
    EXPECT_GE(value, 0.0);
    EXPECT_LT(value, 1.0);
  }
  EXPECT_EQ(engine, reference);
}

////////////////////////////////////////////////////////////
/// @brief Standard normal draws repeat for the same seed and have sample mean near zero and sample variance near one.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, DrawStandardNormalIsReproducibleAndStandard) {
  constexpr std::size_t drawCount = 20000;
  // At least five standard errors of the sample mean (0.007) and of the sample variance (0.01) for drawCount draws.
  constexpr double sampleMomentTolerance = 0.05;
  std::mt19937_64 engine(DeriveSeed("standard normal"));
  std::mt19937_64 repeat(DeriveSeed("standard normal"));
  double sum = 0.0;
  double squareSum = 0.0;
  for (std::size_t draw = 0; draw < drawCount; ++draw) {
    const double value = DrawStandardNormal(engine);
    EXPECT_EQ(value, DrawStandardNormal(repeat));
    EXPECT_TRUE(std::isfinite(value));
    sum += value;
    squareSum += value * value;
  }
  // Each polar-method attempt takes two engine outputs and every draw makes at least one attempt. An attempt is
  // accepted with probability pi/4, so draws take about 2.5 outputs on average; the search stops at eight per draw.
  std::mt19937_64 advanced(DeriveSeed("standard normal"));
  std::size_t consumedOutputs = 0;
  while (advanced != engine && consumedOutputs < 4 * 2 * drawCount) {
    advanced.discard(1);
    ++consumedOutputs;
  }
  EXPECT_EQ(advanced, engine);
  EXPECT_EQ(consumedOutputs % 2, 0U);
  EXPECT_GE(consumedOutputs, 2 * drawCount);
  const double mean = sum / drawCount;
  EXPECT_NEAR(mean, 0.0, sampleMomentTolerance);
  EXPECT_NEAR(squareSum / drawCount - mean * mean, 1.0, sampleMomentTolerance);
}

////////////////////////////////////////////////////////////
/// @brief Counts the representable doubles between two finite values of any sign.
///
/// @param first First value.
/// @param second Second value.
/// @return Distance in units in the last place.
////////////////////////////////////////////////////////////
static std::uint64_t TestUtilityUlpDistance(double first, double second) {
  const auto Ordered = [](double value) {
    const auto bits = std::bit_cast<std::int64_t>(value);
    return (bits < 0) ? std::numeric_limits<std::int64_t>::min() - bits : bits;
  };
  const std::int64_t firstOrdered = Ordered(first);
  const std::int64_t secondOrdered = Ordered(second);
  return (firstOrdered > secondOrdered) ? static_cast<std::uint64_t>(firstOrdered) - secondOrdered
                                        : static_cast<std::uint64_t>(secondOrdered) - firstOrdered;
}

////////////////////////////////////////////////////////////
/// @brief The portable helpers reproduce, bit for bit, the values of the Python reference port of mt19937_64,
///        DeriveSeed, DrawUnitInterval, DrawIndex, PortableLog and DrawStandardNormal, and the default
///        std::mt19937_64 gives the value the C++ standard specifies for its 10000th output.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, PortableDrawsMatchTheReferenceExactly) {
  std::mt19937_64 standardEngine;
  standardEngine.discard(9999);
  EXPECT_EQ(standardEngine(), 9981545732273789042ULL);

  EXPECT_EQ(DeriveSeed("Random(Uniform|5|32|1|17)"), 8582984287495364262ULL);
  EXPECT_EQ(DeriveSeed("Nonunitary(2|0)"), 7829120622119341705ULL);

  ////////////////////////////////////////////////////////////
  /// @struct ReferenceDraws
  /// @brief Reference draws for one identity text.
  ////////////////////////////////////////////////////////////
  struct ReferenceDraws {
      ////////////////////////////////////////////////////////////
      /// @brief Identity text whose DeriveSeed() seeds each engine.
      ////////////////////////////////////////////////////////////
      std::string identity;

      ////////////////////////////////////////////////////////////
      /// @brief First DrawUnitInterval() values.
      ////////////////////////////////////////////////////////////
      std::array<double, 4> unitInterval;

      ////////////////////////////////////////////////////////////
      /// @brief First DrawIndex() values for a count of 24.
      ////////////////////////////////////////////////////////////
      std::array<std::size_t, 6> smallIndex;

      ////////////////////////////////////////////////////////////
      /// @brief First DrawIndex() values for a count of 2^63 + 1, which rejects about half of all outputs.
      ////////////////////////////////////////////////////////////
      std::array<std::size_t, 4> largeIndex;

      ////////////////////////////////////////////////////////////
      /// @brief First DrawStandardNormal() values.
      ////////////////////////////////////////////////////////////
      std::array<double, 4> standardNormal;
  };
  const std::array<ReferenceDraws, 2> references = {
      ReferenceDraws{
          "Random(Uniform|5|32|1|17)",
          {0x1.9d1bedcc4e7e6p-1, 0x1.13cbe51931e28p-2, 0x1.5a2643699ea5cp-3, 0x1.f29ca9aec8efap-2},
          {5, 19, 11, 2, 19, 17},
          {4968307419269081035ULL, 3117837213393795443ULL, 8982194623853882474ULL, 975853199481983993ULL},
          {0x1.a4c77c2fdb570p-1, -0x1.4849fbf528c44p+0, 0x1.595abf4ee62e0p-1, -0x1.252666e15ec52p-1}},
      ReferenceDraws{
          "Nonunitary(2|0)",
          {0x1.2e09e68a31bbep-2, 0x1.93f5d95181786p-2, 0x1.a406171c59689p-1, 0x1.a5d0aa413d046p-1},
          {10, 0, 0, 13, 6, 17},
          {5441045038864727026ULL, 7277102677666701168ULL, 3021518447980940046ULL, 4296678370201595465ULL},
          {-0x1.9083e9399f306p+0, 0x1.b788d2361e242p-2, -0x1.38e295ae0a328p-1, -0x1.0f4f54b032c90p-1}}};
  const std::size_t largeCount = (std::size_t{1} << 63) + 1;
  for (const auto& reference : references) {
    std::mt19937_64 unitEngine(DeriveSeed(reference.identity));
    for (const double expected : reference.unitInterval) {
      EXPECT_EQ(DrawUnitInterval(unitEngine), expected) << reference.identity;
    }
    std::mt19937_64 smallEngine(DeriveSeed(reference.identity));
    for (const std::size_t expected : reference.smallIndex) {
      EXPECT_EQ(DrawIndex(smallEngine, 24), expected) << reference.identity;
    }
    std::mt19937_64 largeEngine(DeriveSeed(reference.identity));
    for (const std::size_t expected : reference.largeIndex) {
      EXPECT_EQ(DrawIndex(largeEngine, largeCount), expected) << reference.identity;
    }
    std::mt19937_64 normalEngine(DeriveSeed(reference.identity));
    for (const double expected : reference.standardNormal) {
      EXPECT_EQ(DrawStandardNormal(normalEngine), expected) << reference.identity;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief PortableLog reproduces the Python reference bit for bit, stays within two units in the last place of
///        std::log across normal and subnormal arguments, and rejects nonpositive or nonfinite arguments.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, PortableLogMatchesTheReferenceAndTheMathLibrary) {
  const std::array<std::pair<double, double>, 11> references = {{
      {1.0, 0.0},
      {2.0, 0x1.62e42fefa39efp-1},
      {0.5, -0x1.62e42fefa39efp-1},
      {1.5, 0x1.9f323ecbf984cp-2},
      {10.0, 0x1.26bb1bbb55516p+1},
      {1.28, 0x1.f991c6cb3b37ap-3},
      {1e-300, -0x1.5963447f87fb5p+9},
      {std::numeric_limits<double>::denorm_min(), -0x1.74385446d71c3p+9},
      {std::numeric_limits<double>::max(), 0x1.62e42fefa39efp+9},
      {0.999999, -0x1.0c6f82d74d230p-20},
      {1.000001, 0x1.0c6f713f33a1dp-20},
  }};
  for (const auto& [argument, expected] : references) {
    EXPECT_EQ(PortableLog(argument), expected) << argument;
  }

  constexpr int stepsPerBinade = 37;
  constexpr int exponentStride = 7;
  std::uint64_t worstDistance = 0;
  for (int exponent = std::numeric_limits<double>::min_exponent - std::numeric_limits<double>::digits;
       exponent < std::numeric_limits<double>::max_exponent;
       exponent += exponentStride) {
    for (int step = 0; step < stepsPerBinade; ++step) {
      const double argument = std::ldexp(1.0 + static_cast<double>(step) / stepsPerBinade, exponent);
      if (argument > 0.0 && std::isfinite(argument)) {
        worstDistance = std::max(worstDistance, TestUtilityUlpDistance(PortableLog(argument), std::log(argument)));
      }
    }
  }
  constexpr int nearOneSteps = 20000;
  for (int step = -nearOneSteps; step <= nearOneSteps; ++step) {
    const double argument = 1.0 + 1e-5 * step;
    worstDistance = std::max(worstDistance, TestUtilityUlpDistance(PortableLog(argument), std::log(argument)));
  }
  EXPECT_LE(worstDistance, 2U);

  for (const double invalid :
       {0.0, -1.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
    EXPECT_THROW(PortableLog(invalid), std::invalid_argument) << invalid;
  }
}

////////////////////////////////////////////////////////////
/// @brief Index draws reject a zero count, stay in range for small and very large counts, use one output when the
///        count divides 2^64, repeat for the same seed, and fill every index of a small range about equally.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, DrawIndexIsUniformInRangeAndRejectsZero) {
  std::mt19937_64 engine(DeriveSeed("index"));
  EXPECT_THROW(DrawIndex(engine, 0), std::invalid_argument);

  std::mt19937_64 single(DeriveSeed("index"));
  std::mt19937_64 singleReference(DeriveSeed("index"));
  for (int draw = 0; draw < 100; ++draw) {
    EXPECT_EQ(DrawIndex(single, 1), 0U);
    EXPECT_LT(DrawIndex(single, 8), 8U);
  }
  singleReference.discard(200);
  EXPECT_EQ(single, singleReference);

  const std::size_t largeCount = (std::size_t{1} << 63) + 1;
  std::mt19937_64 repeat(DeriveSeed("index"));
  for (int draw = 0; draw < 100; ++draw) {
    const std::size_t index = DrawIndex(engine, largeCount);
    EXPECT_LT(index, largeCount);
    EXPECT_EQ(index, DrawIndex(repeat, largeCount));
  }

  constexpr std::size_t bucketCount = 3;
  constexpr int drawsPerBucket = 10000;
  // About 3.7 binomial standard deviations (82 draws) of one bucket's count.
  constexpr double bucketCountRelativeTolerance = 0.03;
  std::array<int, bucketCount> counts{};
  for (std::size_t draw = 0; draw < bucketCount * drawsPerBucket; ++draw) {
    ++counts.at(DrawIndex(engine, bucketCount));
  }
  for (const int count : counts) {
    EXPECT_NEAR(count, drawsPerBucket, bucketCountRelativeTolerance * drawsPerBucket);
  }
}

////////////////////////////////////////////////////////////
/// @brief Positive-size parsing rejects zero, negative, malformed and overflowing tokens.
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
/// @brief Unsigned 64-bit parsing accepts whole nonnegative tokens up to the maximum and rejects overflow, negative
///        and malformed tokens.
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
/// @brief Positive unsigned 64-bit parsing accepts 1 to the maximum and rejects zero, overflow, negative and malformed
///        tokens.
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
/// @brief The positive floating-point parser rejects zero and below, the nonnegative one rejects values below zero,
///        and both reject non-finite and malformed tokens.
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
/// @brief Checked integer casts keep values inside the target range and throw std::overflow_error outside it.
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
/// @brief Log-grouped point columns put each decade in its own column.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, FormatLogGroupedPointColumnsGroupsDecades) {
  const std::vector<double> points = {1e-5, 2e-5, 1e-4, 2e-4, 1e-3};

  EXPECT_EQ(
      FormatLogGroupedPointColumns(points),
      "  1.000e-05    1.000e-04    1.000e-03\n"
      "  2.000e-05    2.000e-04");
}

////////////////////////////////////////////////////////////
/// @brief Log-grouped point columns of different lengths stay aligned, with blank cells below the shorter ones.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, FormatLogGroupedPointColumnsHandlesUnevenColumns) {
  const std::vector<double> points = {1e-5, 1e-4, 2e-4, 3e-4, 1e-3, 2e-3};

  EXPECT_EQ(
      FormatLogGroupedPointColumns(points),
      "  1.000e-05    1.000e-04    1.000e-03\n"
      "               2.000e-04    2.000e-03\n"
      "               3.000e-04");
}

////////////////////////////////////////////////////////////
/// @brief An exact power of ten starts its own decade column instead of joining the decade below.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, FormatLogGroupedPointColumnsKeepsExactPowersInNaturalDecade) {
  const std::vector<double> points = {9e-5, 1e-4, 2e-4};
  const std::string output = FormatLogGroupedPointColumns(points);

  EXPECT_NE(output.find("9.000e-05    1.000e-04"), std::string::npos);
  EXPECT_NE(output.find("2.000e-04"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Log-grouped point columns use the requested number of digits.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, FormatLogGroupedPointColumnsUsesRequestedPrecision) {
  const std::vector<double> points = {1e-5, 1e-4};

  EXPECT_EQ(FormatLogGroupedPointColumns(points, 6), "  1.000000e-05    1.000000e-04");
}

////////////////////////////////////////////////////////////
/// @brief One point formats as one cell, and no points format as an empty string.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, FormatLogGroupedPointColumnsHandlesSinglePointAndEmptyInput) {
  EXPECT_EQ(FormatLogGroupedPointColumns({1e-5}), "  1.000e-05");
  EXPECT_TRUE(FormatLogGroupedPointColumns({}).empty());
}

////////////////////////////////////////////////////////////
/// @brief Zero and negative values share the leading column of log-grouped point columns.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, FormatLogGroupedPointColumnsKeepsNonPositiveValuesInLeadingColumn) {
  const std::vector<double> points = {-1.0, 0.0, 1e-5, 2e-5};

  EXPECT_EQ(
      FormatLogGroupedPointColumns(points),
      "  -1.000e+00    1.000e-05\n"
      "  0.000e+00     2.000e-05");
}

////////////////////////////////////////////////////////////
/// @brief Identifier parsing keeps the argument text with all whitespace removed and does not interpret key-value
///        pairs.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierComplexArgs) {
  auto result = ParseParameterizedIdentifier("Circuit(qubits=5, depth=10)");
  EXPECT_EQ(result.first, "Circuit");
  // ParseParameterizedIdentifier removes ALL whitespace, including spaces after commas
  EXPECT_EQ(result.second, "qubits=5,depth=10");
}

////////////////////////////////////////////////////////////
/// @brief ParseParameterizedIdentifier splits a name from arguments in custom square brackets.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierCustomBrackets) {
  auto result = ParseParameterizedIdentifier("Array[0,1,2]", "[]");
  EXPECT_EQ(result.first, "Array");
  EXPECT_EQ(result.second, "0,1,2");
}

////////////////////////////////////////////////////////////
/// @brief ParseParameterizedIdentifier trims whitespace around the argument text.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierWhitespace) {
  auto result = ParseParameterizedIdentifier("Memory( +X )");
  EXPECT_EQ(result.first, "Memory");
  EXPECT_EQ(result.second, "+X");
}

////////////////////////////////////////////////////////////
/// @brief Nested parentheses stay in the argument text, and empty parentheses give an empty argument.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierEdgeCases) {
  const auto nested = ParseParameterizedIdentifier("Memory((+X))");
  EXPECT_EQ(nested.first, "Memory");
  EXPECT_EQ(nested.second, "(+X)");

  const auto empty = ParseParameterizedIdentifier("Memory()");
  EXPECT_EQ(empty.first, "Memory");
  EXPECT_TRUE(empty.second.empty());
}

////////////////////////////////////////////////////////////
/// @brief Rejects one-character bracket specifications.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ParseParameterizedIdentifierRejectsSingleCharacterBracketSpecifications) {
  EXPECT_THROW(ParseParameterizedIdentifier("Memory(+X", "("), std::invalid_argument);
  EXPECT_THROW(ParseParameterizedIdentifier("Memory+X)", ")"), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Comma splitting returns each of four fields in order.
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

////////////////////////////////////////////////////////////
/// @brief SplitStringEveryDelimiter trims whitespace around every field.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, SplitStringEveryDelimiterWithWhitespace) {
  std::string input = " a , b , c ";
  auto result = SplitStringEveryDelimiter(input, ',');

  EXPECT_EQ(result.size(), 3);
  EXPECT_EQ(result[0], "a");
  EXPECT_EQ(result[1], "b");
  EXPECT_EQ(result[2], "c");
}

////////////////////////////////////////////////////////////
/// @brief SplitStringEveryDelimiter returns one empty field for empty input.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, SplitStringEveryDelimiterEmpty) {
  std::string input = "";
  auto result = SplitStringEveryDelimiter(input, ',');

  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0], "");
}

////////////////////////////////////////////////////////////
/// @brief SplitStringEveryDelimiter returns the whole input when it has no delimiter.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, SplitStringEveryDelimiterNoDelimiter) {
  std::string input = "hello world";
  auto result = SplitStringEveryDelimiter(input, ',');

  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0], "hello world");
}

////////////////////////////////////////////////////////////
/// @brief Splitting at an equals sign returns the key and value strings.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, SplitStringFirstDelimiterBasic) {
  std::string input = "key=value";
  auto result = SplitStringFirstDelimiter(input, '=');

  EXPECT_EQ(std::get<0>(result), "key");
  EXPECT_EQ(std::get<1>(result), "value");
}

////////////////////////////////////////////////////////////
/// @brief SplitStringFirstDelimiter trims whitespace around the key and the value.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, SplitStringFirstDelimiterWithWhitespace) {
  std::string input = " key = value ";
  auto result = SplitStringFirstDelimiter(input, '=');

  EXPECT_EQ(std::get<0>(result), "key");
  EXPECT_EQ(std::get<1>(result), "value");
}

////////////////////////////////////////////////////////////
/// @brief SplitStringFirstDelimiter returns the whole input and an empty value when it has no delimiter.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, SplitStringFirstDelimiterNoDelimiter) {
  std::string input = "hello world";
  auto result = SplitStringFirstDelimiter(input, '=');

  EXPECT_EQ(std::get<0>(result), "hello world");
  EXPECT_EQ(std::get<1>(result), "");
}

////////////////////////////////////////////////////////////
/// @brief SplitStringFirstDelimiter splits only at the first of several delimiters.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, SplitStringFirstDelimiterMultipleDelimiters) {
  std::string input = "a=b=c";
  auto result = SplitStringFirstDelimiter(input, '=');

  EXPECT_EQ(std::get<0>(result), "a");
  EXPECT_EQ(std::get<1>(result), "b=c");
}

////////////////////////////////////////////////////////////
/// @brief Equal pairs hash equally, and the unequal example pair hashes differently.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, PairHash) {
  std::pair<int, std::string> p1{1, "test"};
  std::pair<int, std::string> p2{1, "test"};
  std::pair<int, std::string> p3{2, "test"};

  ProjectHash<std::pair<int, std::string>> hasher;
  EXPECT_EQ(hasher(p1), hasher(p2));
  EXPECT_NE(hasher(p1), hasher(p3));
}

////////////////////////////////////////////////////////////
/// @brief Equal vectors hash equally, and the unequal example vector hashes differently.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, VectorHash) {
  std::vector<std::uint16_t> v1{1, 2, 3};
  std::vector<std::uint16_t> v2{1, 2, 3};
  std::vector<std::uint16_t> v3{1, 2, 4};

  ProjectHash<std::vector<std::uint16_t>> hasher;
  EXPECT_EQ(hasher(v1), hasher(v2));
  EXPECT_NE(hasher(v1), hasher(v3));
}

////////////////////////////////////////////////////////////
/// @brief Equal nested tuples hash equally, and changing the first element changes the example's hash.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, TupleHash) {
  auto t1 = std::make_tuple(1, "test", std::vector<std::uint16_t>{1, 2}, std::vector<std::uint16_t>{3, 4});
  auto t2 = std::make_tuple(1, "test", std::vector<std::uint16_t>{1, 2}, std::vector<std::uint16_t>{3, 4});
  auto t3 = std::make_tuple(2, "test", std::vector<std::uint16_t>{1, 2}, std::vector<std::uint16_t>{3, 4});

  ProjectHash<StabilizerGate> hasher;
  EXPECT_EQ(hasher(t1), hasher(t2));
  EXPECT_NE(hasher(t1), hasher(t3));
}

////////////////////////////////////////////////////////////
/// @brief Two identical stabilizer records hash equally.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, StabilizerHash) {
  std::vector<QubitCoordinates> ancillary{{0, 1}};
  std::vector<QubitCoordinates> data{{2, 3}};
  std::vector<StabilizerSchedule> schedule{
      {{0, 'X', std::vector<QubitCoordinates>{{0, 1}}, std::vector<QubitCoordinates>{{2, 3}}}}};

  Stabilizer stab1{ancillary, data, schedule};
  Stabilizer stab2{ancillary, data, schedule};

  ProjectHash<Stabilizer> hasher;
  EXPECT_EQ(hasher(stab1), hasher(stab2));
}

////////////////////////////////////////////////////////////
/// @brief Vectors order strictly and lexicographically when equal, differing or one a prefix of the other.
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
/// @brief Scientific formatting rounds the example to three digits after the decimal point.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ToScientificString) {
  double value = 1.23456e-5;
  std::string result = ToScientificString(value, 3);

  EXPECT_TRUE(result.find("1.235e-05") != std::string::npos || result.find("1.235e-005") != std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief ToScientificString output depends on the requested precision.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ToScientificStringPrecision) {
  double value = 1.23456e-5;
  std::string result1 = ToScientificString(value, 1);
  std::string result3 = ToScientificString(value, 3);

  EXPECT_NE(result1, result3);
}

////////////////////////////////////////////////////////////
/// @brief Scientific formatting of a value just below one keeps enough digits to show its deviation from one.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ToScientificStringNearUnityPreservesVisibleDeviation) {
  const std::string result = ToScientificString(0.9999985);

  EXPECT_TRUE(result == "9.999985e-01" || result == "9.999985e-001") << result;
}

////////////////////////////////////////////////////////////
/// @brief Scientific formatting near one uses more digits the smaller the deviation from one.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ToScientificStringNearUnityAdaptsToDeviationScale) {
  const std::string result1 = ToScientificString(0.99998);
  const std::string result2 = ToScientificString(0.9992);

  EXPECT_TRUE(result1 == "9.99980e-01" || result1 == "9.99980e-001") << result1;
  EXPECT_TRUE(result2 == "9.9920e-01" || result2 == "9.9920e-001") << result2;
}

////////////////////////////////////////////////////////////
/// @brief Scientific formatting of one, and of a value within rounding of one, uses the default three digits.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ToScientificStringUnityAndToleranceRemainCompact) {
  const std::string exactUnity = ToScientificString(1.0);
  const std::string withinTolerance = ToScientificString(1.0 - 5e-13);

  EXPECT_TRUE(exactUnity == "1.000e+00" || exactUnity == "1.000e+000") << exactUnity;
  EXPECT_TRUE(withinTolerance == "1.000e+00" || withinTolerance == "1.000e+000") << withinTolerance;
}

////////////////////////////////////////////////////////////
/// @brief Scientific formatting of a value below one but not near it uses the default three digits.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ToScientificStringNonNearUnityBelowOneRemainsCompact) {
  const std::string result = ToScientificString(0.95);

  EXPECT_TRUE(result == "9.500e-01" || result == "9.500e-001") << result;
}

////////////////////////////////////////////////////////////
/// @brief Numeric text input/output (I/O) keeps the column dimensions and selected cells of a three-column fixture.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, WriteDataAndReadData) {
  std::vector<std::vector<double>> columns = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 9.0}};

  std::filesystem::path filename = testDir / "test_data.txt";

  EXPECT_NO_THROW(WriteData(filename, columns));
  EXPECT_TRUE(std::filesystem::exists(filename));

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
  const std::vector<std::vector<double>> columns = {{9999.0, 10000.0, 10001.0}, {0.1, 0.2, 0.3}};

  WriteData(filename, columns);
  const auto loaded = ReadData(filename);

  ASSERT_EQ(loaded.size(), columns.size());
  EXPECT_EQ(loaded[0], columns[0]);
  EXPECT_EQ(loaded[1], columns[1]);
}

////////////////////////////////////////////////////////////
/// @brief WriteData writes no file for empty columns.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, WriteDataEmptyColumns) {
  std::vector<std::vector<double>> empty;
  std::filesystem::path filename = testDir / "empty_data.txt";

  // WriteData returns early when columns is empty, so no file should be created
  EXPECT_NO_THROW(WriteData(filename, empty));
  EXPECT_FALSE(std::filesystem::exists(filename));
}

////////////////////////////////////////////////////////////
/// @brief WriteData rejects columns of different lengths.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, WriteDataMismatchedColumns) {
  std::vector<std::vector<double>> mismatched = {
      {1.0, 2.0}, {3.0, 4.0, 5.0}  // Different size
  };

  std::filesystem::path filename = testDir / "mismatched_data.txt";
  EXPECT_THROW(WriteData(filename, mismatched), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief ReadData rejects a missing file.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ReadDataNonexistentFile) {
  std::filesystem::path filename = testDir / "nonexistent.txt";
  EXPECT_THROW(ReadData(filename), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Statistics lookup returns stored values exactly and interpolates mean, variance and confidence bounds at a
///        midpoint.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, InterpolateFromFile) {
  std::filesystem::path filename = testDir / "interpolation_data.txt";
  std::ofstream file(filename);
  file << "0.0 1.0 0.01 0.8 1.2\n";
  file << "1.0 2.0 0.02 1.8 2.2\n";
  file << "2.0 4.0 0.04 3.8 4.2\n";
  file.close();

  auto result1 = InterpolateFromFile(filename, 1.0);
  EXPECT_DOUBLE_EQ(result1.mean, 2.0);
  EXPECT_DOUBLE_EQ(result1.variance, 0.02);
  EXPECT_DOUBLE_EQ(result1.lowerCI, 1.8);
  EXPECT_DOUBLE_EQ(result1.upperCI, 2.2);

  auto result2 = InterpolateFromFile(filename, 0.5);
  EXPECT_DOUBLE_EQ(result2.mean, 1.5);
  EXPECT_DOUBLE_EQ(result2.variance, 0.015);
  EXPECT_DOUBLE_EQ(result2.lowerCI, 1.3);
  EXPECT_DOUBLE_EQ(result2.upperCI, 1.7);
}

////////////////////////////////////////////////////////////
/// @brief InterpolateFromFile rejects coordinates outside the stored range.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, InterpolateFromFileOutOfRange) {
  std::filesystem::path filename = testDir / "interpolation_data.txt";
  std::ofstream file(filename);
  file << "1.0 2.0 0.02 1.8 2.2\n";
  file << "2.0 4.0 0.04 3.8 4.2\n";
  file.close();

  EXPECT_THROW(InterpolateFromFile(filename, 0.5), std::runtime_error);
  EXPECT_THROW(InterpolateFromFile(filename, 3.0), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Rounded singleton coordinates retain their stored estimator statistics.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Rounded boundary coordinates match rows without requiring extrapolation.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, InterpolateFromFileRoundedEndpoints) {
  const auto filename = testDir / "rounded_endpoints.txt";
  WriteData(
      filename,
      {{std::nextafter(1e-3, 1.0), std::nextafter(2e-3, 0.0)}, {0.6, 0.7}, {0.01, 0.02}, {0.4, 0.5}, {0.9, 0.95}});
  EXPECT_DOUBLE_EQ(InterpolateFromFile(filename, 1e-3).mean, 0.6);
  EXPECT_DOUBLE_EQ(InterpolateFromFile(filename, 2e-3).mean, 0.7);
  EXPECT_THROW(InterpolateFromFile(filename, 3e-3), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Stratified-statistics I/O keeps nested key counts and selected statistics fields.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, WriteAndReadStratifiedRejectionResults) {
  std::map<std::int64_t, std::map<std::size_t, ExperimentStats>> results;
  results[QuantizeDouble(0.1)][1] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 0.25, 0.75};
  results[QuantizeDouble(0.1)][2] = {2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0};
  results[QuantizeDouble(0.2)][1] = {3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0};

  std::filesystem::path filename = testDir / "stratified_results.bin";

  EXPECT_NO_THROW(WriteStratifiedRejectionResults(filename, results));
  EXPECT_TRUE(std::filesystem::exists(filename));

  auto loaded = ReadStratifiedRejectionResults(filename);
  EXPECT_EQ(loaded.size(), 2);
  EXPECT_EQ(loaded[QuantizeDouble(0.1)].size(), 2);
  EXPECT_EQ(loaded[QuantizeDouble(0.2)].size(), 1);

  const auto& stats = loaded[QuantizeDouble(0.1)][1];
  EXPECT_DOUBLE_EQ(stats.totalWeightSum, 1.0);
  EXPECT_DOUBLE_EQ(stats.totalNumTrials, 6.0);
  EXPECT_DOUBLE_EQ(stats.totalExpectationSum, 7.0);
  EXPECT_DOUBLE_EQ(stats.totalConfigurationAttempts, 8.0);
  EXPECT_DOUBLE_EQ(stats.minimumTrialExpectation, 0.25);
  EXPECT_DOUBLE_EQ(stats.maximumTrialExpectation, 0.75);
}

////////////////////////////////////////////////////////////
/// @brief ExperimentStats binary I/O keeps every named statistics field.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, WriteAndReadExperimentStats) {
  ExperimentStats data{1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8, 0.2, 0.9};
  std::filesystem::path filename = testDir / "tuple_data.bin";

  EXPECT_NO_THROW(WriteExperimentStatsToFile(filename, data));
  EXPECT_TRUE(std::filesystem::exists(filename));

  auto loaded = ReadExperimentStatsFromFile(filename);
  EXPECT_DOUBLE_EQ(loaded.totalWeightSum, 1.1);
  EXPECT_DOUBLE_EQ(loaded.totalSqrWeightSum, 2.2);
  EXPECT_DOUBLE_EQ(loaded.totalWeightExpectSum, 3.3);
  EXPECT_DOUBLE_EQ(loaded.totalSqrWeightExpectSum, 4.4);
  EXPECT_DOUBLE_EQ(loaded.totalSqrWeightSqrExpectSum, 5.5);
  EXPECT_DOUBLE_EQ(loaded.totalNumTrials, 6.6);
  EXPECT_DOUBLE_EQ(loaded.totalExpectationSum, 7.7);
  EXPECT_DOUBLE_EQ(loaded.totalConfigurationAttempts, 8.8);
  EXPECT_DOUBLE_EQ(loaded.minimumTrialExpectation, 0.2);
  EXPECT_DOUBLE_EQ(loaded.maximumTrialExpectation, 0.9);
}

////////////////////////////////////////////////////////////
/// @brief Statistics with a different record width require regeneration.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, RejectsExperimentStatsWithOtherRecordWidth) {
  std::filesystem::path filename = testDir / "short_record_stats.bin";
  const std::array<double, 7> shortRecordValues = {1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7};
  {
    std::ofstream out(filename, std::ios::binary);
    ASSERT_TRUE(out.is_open());
    for (const double value : shortRecordValues) {
      out.write(reinterpret_cast<const char*>(&value), sizeof(double));
    }
  }

  EXPECT_THROW(ReadExperimentStatsFromFile(filename), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Imported statistics with a different record width require regeneration.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, RejectsStratifiedResultsWithOtherRecordWidth) {
  const auto filename = testDir / "short_record_stratified_stats.bin";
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
  EXPECT_THROW(ReadStratifiedRejectionResults(filename), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief SumExperimentStats adds all eight named statistics fields across three records.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, SumExperimentStatsAddsEveryField) {
  std::vector<ExperimentStats> tuples = {
      {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0},
      {2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0},
      {3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0}};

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
/// @brief Representative operation labels belong to their expected operation sets.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ConstantSets) {
  EXPECT_TRUE(SQ_CLIFFORD_OPERATIONS.find("H") != SQ_CLIFFORD_OPERATIONS.end());
  EXPECT_TRUE(SQ_CLIFFORD_OPERATIONS.find("V") != SQ_CLIFFORD_OPERATIONS.end());

  EXPECT_TRUE(SINGLE_QUBIT_OPERATIONS.find("MX") != SINGLE_QUBIT_OPERATIONS.end());
  EXPECT_TRUE(SINGLE_QUBIT_OPERATIONS.find("MY") != SINGLE_QUBIT_OPERATIONS.end());
  EXPECT_TRUE(SINGLE_QUBIT_OPERATIONS.find("MZ") != SINGLE_QUBIT_OPERATIONS.end());

  EXPECT_TRUE(TWO_QUBIT_OPERATIONS.find("CNOT") != TWO_QUBIT_OPERATIONS.end());
  EXPECT_TRUE(TWO_QUBIT_OPERATIONS.find("CZ") != TWO_QUBIT_OPERATIONS.end());
  EXPECT_TRUE(TWO_QUBIT_OPERATIONS.find("XCY") != TWO_QUBIT_OPERATIONS.end());
}

////////////////////////////////////////////////////////////
/// @brief Clifford expansion preserves execution order independently of visual labels.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, CliffordPrimitiveExpansionUsesExecutionOrder) {
  const QubitCoordinates q0{0};
  const QubitCoordinates q1{1};
  const std::vector<QubitCoordinates> single{q0};
  const std::vector<QubitCoordinates> pair{q0, q1};
  const auto ExpectOperationCycle = [](const CircuitLayout& layout,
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

////////////////////////////////////////////////////////////
/// @brief Single-qubit Clifford expansion matches simulator tableau conjugation.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, SingleQubitCliffordPrimitiveExpansionMatchesStabilizerConjugation) {
  const QubitCoordinates q0{0};
  const std::vector<QubitCoordinates> qubits{q0};
  const auto BuildPauliOperator = [](const std::vector<std::pair<QubitCoordinates, char>>& terms) {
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
      const PauliOperator originalConjugated = StabilizerState::ConjugatePauliOperators({input}, original)[0];
      const PauliOperator expandedConjugated = StabilizerState::ConjugatePauliOperators({input}, expanded)[0];
      EXPECT_EQ(expandedConjugated, originalConjugated) << "label=" << label << " pauli=" << pauliLetter;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Two-qubit Clifford expansion matches simulator tableau conjugation.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, TwoQubitCliffordPrimitiveExpansionMatchesStabilizerConjugation) {
  const QubitCoordinates q0{0};
  const QubitCoordinates q1{1};
  const std::vector<QubitCoordinates> qubits{q0, q1};
  const auto BuildPauliOperator = [](const std::vector<std::pair<QubitCoordinates, char>>& terms) {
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
        const PauliOperator originalConjugated = StabilizerState::ConjugatePauliOperators({input}, original)[0];
        const PauliOperator expandedConjugated = StabilizerState::ConjugatePauliOperators({input}, expanded)[0];
        EXPECT_EQ(expandedConjugated, originalConjugated)
            << "label=" << label << " left=" << leftPauli << " right=" << rightPauli;
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Coordinate, instruction-cycle and circuit-layout aliases store their expected elements.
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
/// @brief The file-system-safe form of a parameterized identifier replaces path separators and punctuation, matching
///        SanitizeFilenameToken of the plain form.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, ConstructParameterizedIdentifierFilesystemSafeFlagSanitizesParameters) {
  const std::string raw = ConstructParameterizedIdentifier("CircuitFile", "/tmp/a/bell_pair.stim");
  const std::string safe = ConstructParameterizedIdentifier("CircuitFile", "/tmp/a/bell_pair.stim", "()", true);

  EXPECT_EQ(raw, "CircuitFile(/tmp/a/bell_pair.stim)");
  EXPECT_EQ(safe, "CircuitFile__tmp_a_bell_pair_stim_");
  EXPECT_EQ(SanitizeFilenameToken(raw), safe);
}

////////////////////////////////////////////////////////////
/// @brief PickRandomStabilizers samples without replacement.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, PickRandomStabilizersUniqueWithoutReplacement) {
  const PauliOperator a{false, {{{0}, 'X'}}};
  const PauliOperator b{false, {{{1}, 'Z'}}};
  const PauliOperator c{false, {{{0}, 'Y'}, {{1}, 'Y'}}};
  const std::vector<PauliOperator> pool = {a, b, c};

  std::mt19937_64 engine(7);
  const auto picked = PickRandomStabilizers(pool, 2, engine);
  ASSERT_EQ(picked.size(), 2u);
  EXPECT_NE(picked[0].second, picked[1].second);
  for (const auto& pauli : picked) {
    EXPECT_TRUE(std::find(pool.begin(), pool.end(), pauli) != pool.end());
  }
}

////////////////////////////////////////////////////////////
/// @brief PickRandomStabilizers takes the first steps of a forward Fisher-Yates shuffle drawn with DrawIndex(), so
///        the picks and the engine state after them match a step-by-step reference, and every ordered pair of
///        distinct pool entries is reached by some seed.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, PickRandomStabilizersFollowsPortableFisherYatesDraws) {
  const PauliOperator a{false, {{{0}, 'X'}}};
  const PauliOperator b{false, {{{1}, 'Z'}}};
  const PauliOperator c{false, {{{0}, 'Y'}, {{1}, 'Y'}}};
  const std::vector<PauliOperator> pool = {a, b, c};
  constexpr std::size_t pickCount = 2;
  constexpr std::size_t seedCount = 64;
  constexpr std::size_t orderedPairCount = 6;

  std::set<std::pair<std::size_t, std::size_t>> orderedPairs;
  for (std::size_t seed = 0; seed < seedCount; ++seed) {
    SCOPED_TRACE(seed);
    std::mt19937_64 engine(DeriveSeed("PickRandomStabilizers(" + std::to_string(seed) + ")"));
    std::mt19937_64 reference = engine;
    const auto picked = PickRandomStabilizers(pool, pickCount, engine);

    std::vector<std::size_t> order = {0, 1, 2};
    std::vector<PauliOperator> expected;
    for (std::size_t step = 0; step < pickCount; ++step) {
      std::swap(order[step], order[step + DrawIndex(reference, order.size() - step)]);
      expected.push_back(pool[order[step]]);
    }
    EXPECT_EQ(picked, expected);
    EXPECT_TRUE(engine == reference);
    orderedPairs.emplace(order[0], order[1]);
  }
  EXPECT_EQ(orderedPairs.size(), orderedPairCount);
}

////////////////////////////////////////////////////////////
/// @brief PickRandomStabilizers throws when count exceeds pool size.
////////////////////////////////////////////////////////////
TEST_F(UtilityTest, PickRandomStabilizersThrowsWhenCountExceedsPool) {
  const PauliOperator a{false, {{{0}, 'X'}}};
  std::mt19937_64 engine(1);
  EXPECT_THROW(PickRandomStabilizers({a}, 2, engine), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Standard parallel algorithms run a 256-element loop on several threads.
///
/// Trials, collation and rendering rely on `std::execution::par` and `par_unseq` over loops of a few
/// hundred elements. A standard library that runs such loops on one thread (libstdc++ without oneAPI Threading
/// Building Blocks (TBB), or libc++, which splits loops into 256-element chunks) must fail here. The thread that
/// runs element 0 waits up to 5 seconds until a second thread has run an element, so worker threads that start or
/// are scheduled late (under emulation or on a loaded machine) still take part. A library that runs the loop
/// on one thread waits the full 5 seconds and fails.
////////////////////////////////////////////////////////////
TEST(ParallelExecutionTest, StandardPoliciesUseSeveralThreads) {
  if (UsableCoreCount() < 2) {
    GTEST_SKIP() << "Needs at least two usable cores.";
  }
  const auto CountThreads = [](const auto& policy) {
    std::vector<std::size_t> indices(256);
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    std::vector<std::thread::id> owners(indices.size());
    std::atomic<std::thread::id> firstOwner{};
    std::atomic<bool> secondOwnerSeen{false};
    std::for_each(policy, indices.begin(), indices.end(), [&](std::size_t index) {
      const std::thread::id owner = std::this_thread::get_id();
      std::thread::id expected{};
      if (!firstOwner.compare_exchange_strong(expected, owner, std::memory_order_relaxed) && expected != owner) {
        secondOwnerSeen.store(true, std::memory_order_relaxed);
      }
      const auto wait = ((index == 0) ? std::chrono::microseconds(5000000) : std::chrono::microseconds(50));
      const auto until = std::chrono::steady_clock::now() + wait;
      while (std::chrono::steady_clock::now() < until &&
             !(index == 0 && secondOwnerSeen.load(std::memory_order_relaxed))) {
      }
      owners[index] = owner;
    });
    return std::set<std::thread::id>(owners.begin(), owners.end()).size();
  };
  EXPECT_GT(CountThreads(std::execution::par), 1U);
  EXPECT_GT(CountThreads(std::execution::par_unseq), 1U);
}
