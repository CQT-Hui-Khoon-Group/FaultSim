////////////////////////////////////////////////////////////
/// @file test_localization.cpp
/// @brief Tests for noise localization in FaultSim
///
/// This test file checks the localization infrastructure, including:
/// - Localization class construction and management
/// - LocalizationBase interface functionality
/// - CircuitLevel localization implementation
/// - GateLevel localization implementation
/// - CodeCapacity localization implementation
/// - Phenomenological localization implementation
/// - Localization identifier construction
/// - Error handling and validation
///
/// Additional cases cover fixed-count sampling laws, cached distributions and their recovery from damaged files,
/// encoded preparation/readout placement, and file-based channel assignments.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Noise/Channel/Channel.hpp>
#include <Simulation/Noise/Localization/CircuitLevel.hpp>
#include <Simulation/Noise/Localization/CodeCapacity.hpp>
#include <Simulation/Noise/Localization/GateLevel.hpp>
#include <Simulation/Noise/Localization/Localization.hpp>
#include <Simulation/Noise/Localization/LocalizationBase.hpp>
#include <Simulation/Noise/Localization/LocalizationFile.hpp>
#include <Simulation/Noise/Localization/Phenomenological.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Paths.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iostream>
#include <iterator>
#include <memory>
#include <numeric>
#include <sstream>
#include <test_paths.hpp>
#include <unordered_set>

////////////////////////////////////////////////////////////
/// @brief Allowance for closed-form and computed probabilities that agree up to accumulated rounding.
////////////////////////////////////////////////////////////
static constexpr double LOCALIZATION_TEST_EXACT_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Allowance between a fixed-count table log mass and the log of the enumerated mass.
////////////////////////////////////////////////////////////
static constexpr double LOCALIZATION_TEST_LOG_MASS_TOLERANCE = 1e-11;

////////////////////////////////////////////////////////////
/// @brief Allowance for import-envelope bounds and the masses checked against them.
////////////////////////////////////////////////////////////
static constexpr double LOCALIZATION_TEST_ENVELOPE_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Allowance between an import log envelope and its closed-form value.
////////////////////////////////////////////////////////////
static constexpr double LOCALIZATION_TEST_ENVELOPE_EXPECTATION_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Allowance between an empirical operation frequency and its probability.
////////////////////////////////////////////////////////////
static constexpr double LOCALIZATION_TEST_OPERATION_FREQUENCY_TOLERANCE = 0.025;

////////////////////////////////////////////////////////////
/// @brief Allowance between an empirical fixed-count subset frequency and its conditional probability.
////////////////////////////////////////////////////////////
static constexpr double LOCALIZATION_TEST_SUBSET_FREQUENCY_TOLERANCE = 0.012;

////////////////////////////////////////////////////////////
/// @brief Allowance between an empirical subset frequency and the uniform probability.
////////////////////////////////////////////////////////////
static constexpr double LOCALIZATION_TEST_UNIFORM_SUBSET_FREQUENCY_TOLERANCE = 0.01;

////////////////////////////////////////////////////////////
/// @brief Allowance between an empirical location frequency and its normalized odds.
////////////////////////////////////////////////////////////
static constexpr double LOCALIZATION_TEST_LOCATION_FREQUENCY_TOLERANCE = 0.015;

////////////////////////////////////////////////////////////
/// @brief Allowance between an empirical selection rate and its exact value.
////////////////////////////////////////////////////////////
static constexpr double LOCALIZATION_TEST_SAMPLED_RATE_TOLERANCE = 0.05;

////////////////////////////////////////////////////////////
/// @brief Smallest difference that counts two exact values as distinct.
////////////////////////////////////////////////////////////
static constexpr double LOCALIZATION_TEST_DISTINCT_VALUE_THRESHOLD = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Highest lower end allowed for the range one reference covers.
////////////////////////////////////////////////////////////
static constexpr double LOCALIZATION_TEST_COVERED_LOWER_BOUND = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Lowest upper end allowed for the range one reference covers.
////////////////////////////////////////////////////////////
static constexpr double LOCALIZATION_TEST_COVERED_UPPER_BOUND = 1e-2;

////////////////////////////////////////////////////////////
/// @brief Smallest acceptance the import envelope may give a target.
////////////////////////////////////////////////////////////
static constexpr double LOCALIZATION_TEST_MINIMUM_ACCEPTANCE = 0.85;

////////////////////////////////////////////////////////////
/// @brief Rounding allowance below the minimum acceptance.
////////////////////////////////////////////////////////////
static constexpr double LOCALIZATION_TEST_ACCEPTANCE_ROUNDING_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @class LocalizationCacheClearingTest
/// @brief Isolates localization-cache resources for the channel-clearing and damaged-cache tests, and keeps a
///        failed test's files for inspection.
////////////////////////////////////////////////////////////
class LocalizationCacheClearingTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Saves shared paths and selects a unique resource/configuration directory.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      savedResources = RESOURCES_PATH;
      savedConfigs = NOISE_CONFIG_DIR;
      savedClearTargets = CLEAR_DATA_TARGETS;
      directory = std::filesystem::absolute(GetTestResourcesPath()) / "LocalizationChannelClearing" /
          (std::string(::testing::UnitTest::GetInstance()->current_test_info()->name()) + "_" +
           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
      RESOURCES_PATH = directory / "resources";
      NOISE_CONFIG_DIR = directory / "configs";
      CLEAR_DATA_TARGETS.clear();
      std::filesystem::create_directories(NOISE_CONFIG_DIR);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restores the caller's paths and explicit-clear selection, and removes the test's directory unless the
    ///        test failed.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      RESOURCES_PATH = savedResources;
      NOISE_CONFIG_DIR = savedConfigs;
      CLEAR_DATA_TARGETS = savedClearTargets;
      if (!HasFailure()) {
        std::error_code error;
        std::filesystem::remove_all(directory, error);
        std::filesystem::remove(directory.parent_path(), error);
      }
    }

    ////////////////////////////////////////////////////////////
    /// @brief Writes a one-qubit physical-noise configuration without constructing channels.
    ///
    /// @param channel Canonical channel identifier used at identity gates.
    ////////////////////////////////////////////////////////////
    void WriteConfig(const std::string& channel) const {
      std::ofstream file(NOISE_CONFIG_DIR / "clearing.json");
      const auto rules = nlohmann::json::array({{{"gateType", "I"}, {"channel", channel}, {"channelInfidelity", 1.0}}});
      file << nlohmann::json{
          {"useTwoQubitChannels", false},
          {"relativePhysicalMetricValues", true},
          {"logicalNoise", {{"gates", "ALL"}, {"initialization", false}, {"measurement", false}}},
          {"physicalNoise", rules}};
      ASSERT_TRUE(file);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Builds a localized single-qubit memory and checks cached probabilities against calculation.
    ///
    /// @param scheme Noise identifier or configuration filename.
    /// @return The noise model's localization-cache root.
    ////////////////////////////////////////////////////////////
    std::filesystem::path CheckDistribution(const std::string& scheme) const {
      Noise noise(scheme, {0.01, 0.1, 2});
      Encoding encoding("None");
      const std::unordered_map<std::string, CircuitLayout> layouts = {{"ClearingMemory", {{{"I", {{0}}}}}}};
      const PauliEigenstate initial{{{0}, {'Z', true}}};
      const CircuitConfigurationMap contexts = {{initial, {{{false, {{{0}, 'Z'}}}, "ClearingMemory"}}}};
      encoding().Initialize(layouts, contexts, noise, false, false);
      noise.localization().Initialize(encoding, noise);
      const auto cached = noise.localization().GetFaultDistribution("ClearingMemory", noise, encoding, 0.05);
      const auto fresh = noise.localization().CalculateFaultDistribution(noise, 0.05);
      const std::map<std::size_t, double> expected(fresh.begin(), fresh.end());
      EXPECT_EQ(cached.size(), expected.size());
      for (const auto& [count, probability] : cached) {
        EXPECT_NEAR(probability, expected.at(count), LOCALIZATION_TEST_EXACT_TOLERANCE);
      }
      return GetLocalizationDir() / noise.localization().GetLocalizationIdentifier(true) /
          noise.GetNoiseCacheIdentifier(true);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Parent directory retaining this test's isolated evidence.
    ////////////////////////////////////////////////////////////
    std::filesystem::path directory;

    ////////////////////////////////////////////////////////////
    /// @brief Resource path to restore after the test.
    ////////////////////////////////////////////////////////////
    std::filesystem::path savedResources;

    ////////////////////////////////////////////////////////////
    /// @brief Noise-configuration path to restore after the test.
    ////////////////////////////////////////////////////////////
    std::filesystem::path savedConfigs;

    ////////////////////////////////////////////////////////////
    /// @brief Explicit-clear targets to restore after the test.
    ////////////////////////////////////////////////////////////
    std::unordered_set<std::string> savedClearTargets;
};

////////////////////////////////////////////////////////////
/// @brief Clearing a channel's data removes the localization probabilities and coverage of the noise models that use
///        it, keeps other noise models, simulation data and results, and keeps caches rebuilt later in the process.
////////////////////////////////////////////////////////////
TEST_F(LocalizationCacheClearingTest, BaseClearRegeneratesOnlyDependentProbabilities) {
  const std::string base = "Nonunitary(2|89101)";
  WriteConfig(base);
  const auto direct = CheckDistribution(base + "[CodeCapacity]");
  const auto file = CheckDistribution("clearing.json");
  const auto unrelated = CheckDistribution("Depolarizing[CodeCapacity]");
  for (const auto& path :
       {direct / "coverage",
        file / "LocalizedGroupSampling",
        unrelated / "keep",
        directory / "simulation-data" / "keep",
        directory / "results" / "keep"}) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream(path) << "preserve unless dependent cache";
  }
  CLEAR_DATA_TARGETS = {base};
  {
    Channel regenerated(base, {0.01, 0.1, 2});
  }
  CLEAR_DATA_TARGETS.clear();
  EXPECT_FALSE(std::filesystem::exists(direct));
  EXPECT_FALSE(std::filesystem::exists(file));
  EXPECT_TRUE(std::filesystem::exists(unrelated / "keep"));
  EXPECT_TRUE(std::filesystem::exists(directory / "simulation-data" / "keep"));
  EXPECT_TRUE(std::filesystem::exists(directory / "results" / "keep"));
  CheckDistribution(base + "[CodeCapacity]");
  CheckDistribution("clearing.json");
  // The same clear request must preserve caches regenerated earlier in this invocation.
  ClearChannelDependentLocalizationCaches(base);
  EXPECT_TRUE(std::filesystem::exists(direct / "ChannelDependencies.json"));
  EXPECT_TRUE(std::filesystem::exists(file / "ChannelDependencies.json"));
}

////////////////////////////////////////////////////////////
/// @brief Variant invalidation handles wrappers and recorded file-backed dependencies without clearing siblings.
////////////////////////////////////////////////////////////
TEST_F(LocalizationCacheClearingTest, VariantClearUsesExactDependencies) {
  for (const std::string family : {"Nonunitary", "NonunitaryWithFixedRatios"}) {
    const auto base = family + "(2|89102)";
    const auto variant = family + "(2|89102|2|1|4)";
    const auto sibling = family + "(2|89102|3|1|4)";
    const auto other = family + "(2|891020|2|1|4)";
    const auto root = GetLocalizationDir() / "CodeCapacity";
    const auto wrapped = root / SanitizeFilenameToken("PauliTwirling(" + variant + ")[CodeCapacity]");
    for (const auto& identifier : {base, variant, sibling, other}) {
      const auto path = root / SanitizeFilenameToken(identifier + "[CodeCapacity]");
      std::filesystem::create_directories(path);
      std::ofstream(path / "keep") << identifier;
    }
    std::filesystem::create_directories(wrapped);
    std::ofstream(wrapped / "keep") << variant;
    const auto recorded = GetLocalizationDir() / "LocalizationFile_clearing_json_" / (family + "_recorded");
    std::filesystem::create_directories(recorded);
    std::ofstream(recorded / "ChannelDependencies.json") << nlohmann::json::array({variant});
    ClearChannelDependentLocalizationCaches(variant);
    EXPECT_FALSE(std::filesystem::exists(root / SanitizeFilenameToken(variant + "[CodeCapacity]")));
    EXPECT_FALSE(std::filesystem::exists(wrapped));
    EXPECT_FALSE(std::filesystem::exists(recorded));
    for (const auto& identifier : {base, sibling, other}) {
      EXPECT_TRUE(std::filesystem::exists(root / SanitizeFilenameToken(identifier + "[CodeCapacity]") / "keep"));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Clearing the data of each other generated channel family removes the localization cache folder of the
///        noise model that records it as a dependency.
////////////////////////////////////////////////////////////
TEST_F(LocalizationCacheClearingTest, OtherRandomFamiliesInvalidateTheirLocalizationDependencies) {
  for (const std::string base :
       {"Unitary(89103)",
        "NonunitaryWithFixedRatios(2|89103)",
        "NonunitaryWithUnitaryKraus(2|89103)",
        "NonunitaryWithDilutedUnitaryKraus(2|89103)",
        "StochasticStabilizer(2|89103)"}) {
    SCOPED_TRACE(base);
    const Noise original(base + "[CodeCapacity]", {0.01, 0.1, 2});
    const auto path = GetLocalizationDir() / "CodeCapacity" / original.GetNoiseCacheIdentifier(true);
    ASSERT_TRUE(std::filesystem::exists(path / "ChannelDependencies.json"));
    CLEAR_DATA_TARGETS = {base};
    {
      Channel regenerated(base, {0.01, 0.1, 2});
    }
    CLEAR_DATA_TARGETS.clear();
    EXPECT_FALSE(std::filesystem::exists(path));
  }
}

////////////////////////////////////////////////////////////
/// @brief A truncated, an empty and a non-normalized fault-distribution cache file are each recomputed: the
///        returned distribution equals a fresh calculation, the file is rewritten byte for byte as first saved
///        and then loads unchanged, nothing is printed to standard error outside verbose logging, and no
///        temporary file remains.
////////////////////////////////////////////////////////////
TEST_F(LocalizationCacheClearingTest, DamagedFaultDistributionCachesAreRecomputed) {
  constexpr double noiseParameter = 0.05;
  Noise noise("Depolarizing[CodeCapacity]", {0.01, 0.1, 2});
  Encoding encoding("None");
  const std::unordered_map<std::string, CircuitLayout> layouts = {{"DamagedMemory", {{{"I", {{0}}}}}}};
  const PauliEigenstate initial{{{0}, {'Z', true}}};
  const CircuitConfigurationMap contexts = {{initial, {{{false, {{{0}, 'Z'}}}, "DamagedMemory"}}}};
  encoding().Initialize(layouts, contexts, noise, false, false);
  noise.localization().Initialize(encoding, noise);

  const auto expected = noise.localization().CalculateFaultDistribution(noise, noiseParameter);
  ASSERT_EQ(noise.localization().GetFaultDistribution("DamagedMemory", noise, encoding, noiseParameter), expected);
  std::vector<std::filesystem::path> cacheFiles;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(GetLocalizationDir())) {
    if (entry.is_regular_file() && entry.path().filename().string().starts_with("FaultDistribution_")) {
      cacheFiles.push_back(entry.path());
    }
  }
  ASSERT_EQ(cacheFiles.size(), 1u);
  const std::filesystem::path cacheFile = cacheFiles.front();

  const auto ReadBytes = [&cacheFile]() {
    std::ifstream input(cacheFile, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
  };
  const std::string savedBytes = ReadBytes();
  constexpr std::size_t entryBytes = sizeof(std::size_t) + sizeof(double);
  ASSERT_EQ(savedBytes.size(), sizeof(std::size_t) + expected.size() * entryBytes);

  std::string nonNormalized = savedBytes;
  for (std::size_t entry = 0; entry < expected.size(); ++entry) {
    const std::size_t offset = sizeof(std::size_t) + entry * entryBytes + sizeof(std::size_t);
    double probability = 0.0;
    std::memcpy(&probability, nonNormalized.data() + offset, sizeof(double));
    probability /= 2.0;
    std::memcpy(nonNormalized.data() + offset, &probability, sizeof(double));
  }
  const std::vector<std::pair<std::string, std::string>> damagedFiles = {
      {"truncated", savedBytes.substr(0, savedBytes.size() - sizeof(double))},
      {"empty", std::string()},
      {"non-normalized", nonNormalized}};

  for (const auto& [label, damagedBytes] : damagedFiles) {
    SCOPED_TRACE(label);
    {
      std::ofstream output(cacheFile, std::ios::binary | std::ios::trunc);
      output.write(damagedBytes.data(), static_cast<std::streamsize>(damagedBytes.size()));
      ASSERT_TRUE(output);
    }
    testing::internal::CaptureStderr();
    const auto recomputed = noise.localization().GetFaultDistribution("DamagedMemory", noise, encoding, noiseParameter);
    const std::string printed = testing::internal::GetCapturedStderr();
    EXPECT_EQ(recomputed, expected);
    EXPECT_EQ(ReadBytes(), savedBytes);
    EXPECT_EQ(noise.localization().GetFaultDistribution("DamagedMemory", noise, encoding, noiseParameter), expected);
    if (!Verbose()) {
      EXPECT_EQ(printed, "");
    }
  }

  for (const auto& entry : std::filesystem::recursive_directory_iterator(GetLocalizationDir())) {
    EXPECT_EQ(entry.path().filename().string().find(".tmp-"), std::string::npos) << entry.path();
  }
}

////////////////////////////////////////////////////////////
/// @brief A truncated rejection-coverage partition is deleted and rebuilt: the selected references equal the first
///        selection, the damaged file is gone, the one rebuilt partition holds the bytes first saved, and nothing
///        is printed to standard error outside verbose logging.
////////////////////////////////////////////////////////////
TEST_F(LocalizationCacheClearingTest, DamagedCoveragePartitionIsRebuilt) {
  constexpr double acceptance = 0.85;
  WriteConfig("Depolarizing");
  Noise noise("clearing.json", {1e-4, 1e-2, 3});
  Encoding encoding("None");
  const std::unordered_map<std::string, CircuitLayout> layouts = {{"CoverageMemory", {{{"I", {{0}}}}}}};
  const PauliEigenstate initial{{{0}, {'Z', true}}};
  const CircuitConfigurationMap contexts = {{initial, {{{false, {{{0}, 'Z'}}}, "CoverageMemory"}}}};
  encoding().Initialize(layouts, contexts, noise, false, false);
  noise.localization().Initialize(encoding, noise);

  const auto expected = noise.localization().GetNoiseParameters("CoverageMemory", noise, encoding, acceptance);
  const auto Partitions = []() {
    std::vector<std::filesystem::path> found;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(GetLocalizationDir())) {
      if (entry.is_regular_file() && entry.path().extension() == ".bin" &&
          entry.path().parent_path().filename().string().starts_with("Acceptance_")) {
        found.push_back(entry.path());
      }
    }
    return found;
  };
  const auto ReadBytes = [](const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
  };
  const auto savedPartitions = Partitions();
  ASSERT_EQ(savedPartitions.size(), 1u);
  const std::filesystem::path damagedPartition = savedPartitions.front();
  const std::string savedBytes = ReadBytes(damagedPartition);
  {
    std::ofstream output(damagedPartition, std::ios::binary | std::ios::trunc);
    output.write(savedBytes.data(), static_cast<std::streamsize>(savedBytes.size() / 2));
    ASSERT_TRUE(output);
  }

  testing::internal::CaptureStderr();
  const auto rebuilt = noise.localization().GetNoiseParameters("CoverageMemory", noise, encoding, acceptance);
  const std::string printed = testing::internal::GetCapturedStderr();
  EXPECT_EQ(rebuilt, expected);
  EXPECT_FALSE(std::filesystem::exists(damagedPartition));
  const auto rebuiltPartitions = Partitions();
  ASSERT_EQ(rebuiltPartitions.size(), 1u);
  EXPECT_EQ(ReadBytes(rebuiltPartitions.front()), savedBytes);
  if (!Verbose()) {
    EXPECT_EQ(printed, "");
  }
}

////////////////////////////////////////////////////////////
/// @brief Worst-case channel-infidelity metric used by these tests.
////////////////////////////////////////////////////////////
constexpr const char* DEFAULT_PHYSICAL_METRIC = "ChannelInfidelity(WRST)";

////////////////////////////////////////////////////////////
/// @class TestLocalizationInspectableGateLevel
/// @brief GateLevel probe exposing synthetic localized probabilities and fixed-count sampling state.
////////////////////////////////////////////////////////////
class TestLocalizationInspectableGateLevel : public GateLevel {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a GateLevel probe exposing fixed-count sampling state.
    ////////////////////////////////////////////////////////////
    TestLocalizationInspectableGateLevel() : GateLevel("0") {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Replaces the probe's localized sites and resets its fixed-count sampling caches.
    ///
    /// @param faultProbabilities Bernoulli fault probabilities for the synthetic localized sites.
    ////////////////////////////////////////////////////////////
    void ConfigureFaultLocationProbabilities(const std::vector<double>& faultProbabilities) {
      encodedLocalizedInfo.clear();
      encodedLocalizedFaultProbabilities.resize(faultProbabilities.size());
      localizedEqualFaultProbabilityGroups.clear();
      localizedGroupFaultProbabilityLanes.clear();
      localizedFaultLocationSamplingState = {};
      localizedFaultLocationSamplingCacheFile.clear();
      localizedAlwaysFaultCount = 0;
      localizedAlwaysFaultLocations.clear();
      localizedAlwaysNonFaultCount = 0;

      std::unordered_map<std::int64_t, std::size_t> groupByLane;
      for (std::size_t index = 0; index < faultProbabilities.size(); ++index) {
        const std::int64_t lane = QuantizeDouble(faultProbabilities[index]);
        const double canonicalProbability = std::clamp(RepresentativeDouble(lane), 0.0, 1.0);
        encodedLocalizedFaultProbabilities[index] = canonicalProbability;
        encodedLocalizedInfo.push_back({{index, "H", {{static_cast<std::uint16_t>(index)}}}, 0});

        if (canonicalProbability == 0.0) {
          ++localizedAlwaysNonFaultCount;
        } else if (canonicalProbability == 1.0) {
          ++localizedAlwaysFaultCount;
          localizedAlwaysFaultLocations.push_back(index);
        } else {
          if (!groupByLane.contains(lane)) {
            groupByLane[lane] = localizedEqualFaultProbabilityGroups.size();
            localizedEqualFaultProbabilityGroups.emplace_back();
            localizedGroupFaultProbabilityLanes.push_back(lane);
          }
          localizedEqualFaultProbabilityGroups[groupByLane.at(lane)].push_back(index);
        }
      }

      std::vector<std::size_t> order(localizedEqualFaultProbabilityGroups.size());
      std::iota(order.begin(), order.end(), std::size_t{0});
      std::sort(order.begin(), order.end(), [&](std::size_t first, std::size_t second) {
        const std::size_t firstSize = localizedEqualFaultProbabilityGroups[first].size();
        const std::size_t secondSize = localizedEqualFaultProbabilityGroups[second].size();
        if (firstSize != secondSize) {
          return firstSize > secondSize;
        }
        return localizedGroupFaultProbabilityLanes[first] < localizedGroupFaultProbabilityLanes[second];
      });

      std::vector<std::vector<std::size_t>> groups;
      std::vector<std::int64_t> lanes;
      for (const std::size_t groupIndex : order) {
        groups.push_back(localizedEqualFaultProbabilityGroups[groupIndex]);
        lanes.push_back(localizedGroupFaultProbabilityLanes[groupIndex]);
      }
      localizedEqualFaultProbabilityGroups = std::move(groups);
      localizedGroupFaultProbabilityLanes = std::move(lanes);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Sets the probe's requested number of sampled faults.
    ///
    /// @param sampledFaultCount Requested fault count for the probe.
    ////////////////////////////////////////////////////////////
    void SetSampledFaultCount(std::size_t sampledFaultCount) {
      faultCount = sampledFaultCount;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Configures repeated and distinct distribution keys for event-probability tests.
    ///
    /// @param noise Noise model resolving identifiers to their actual channel indices.
    /// @param relative Whether location values multiply the supplied physical metric.
    ////////////////////////////////////////////////////////////
    void ConfigureEventLocations(const Noise& noise, bool relative) {
      const auto isotropicChannel = noise.GetChannelIndex(Channel::ConstructChannelIdentifier("Depolarizing"));
      const auto biasedChannel =
          noise.GetChannelIndex(Channel::ConstructChannelIdentifier("Depolarizing(X:1|Y:0|Z:0)"));
      encodedLocalizedInfo = {
          {{0, "H", {{0}}}, isotropicChannel},
          {{1, "H", {{0}}}, isotropicChannel},
          {{2, "H", {{0}}}, biasedChannel},
          {{3, "CNOT", {{0}, {1}}}, isotropicChannel},
          {{4, "H", {{0}}}, isotropicChannel}};
      encodedLocalizedMultipliers =
          (relative ? std::vector<double>{1, 1, 1, 1, 3} : std::vector<double>{0.001, 0.001, 0.001, 0.001, 0.003});
      relativePhysicalMetricValues = relative;
      useTwoQubitChannels = true;
      eventLogProbabilityData.clear();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Exposes event log-probability lookup for independent probability checks.
    ///
    /// @copydetails LocalizationBase::GetEventLogProbabilityData
    ////////////////////////////////////////////////////////////
    using LocalizationBase::GetEventLogProbabilityData;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes prepared operation tables and importance weights for sampling assertions.
    ////////////////////////////////////////////////////////////
    using LocalizationBase::OperationSamplingData;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes the deduplicated operation samplers for independent distribution checks.
    ////////////////////////////////////////////////////////////
    using LocalizationBase::operationSamplingData;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes resolved per-location sampler indices and placement.
    ////////////////////////////////////////////////////////////
    using LocalizationBase::samplingLocations;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes signed importance weights indexed by operation label.
    ////////////////////////////////////////////////////////////
    using LocalizationBase::operationWeights;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes location strength multipliers for synthetic sampling schedules.
    ////////////////////////////////////////////////////////////
    using LocalizationBase::encodedLocalizedMultipliers;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes sampling-cache loading for round-trip and invalid-cache tests.
    ///
    /// @copydetails LocalizationBase::LoadLocalizedFaultLocationSamplingCache
    ////////////////////////////////////////////////////////////
    using LocalizationBase::LoadLocalizedFaultLocationSamplingCache;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes the number of probability-one sites.
    ////////////////////////////////////////////////////////////
    using LocalizationBase::localizedAlwaysFaultCount;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes the number of probability-zero sites.
    ////////////////////////////////////////////////////////////
    using LocalizationBase::localizedAlwaysNonFaultCount;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes groups of sites sharing a canonical fault probability.
    ////////////////////////////////////////////////////////////
    using LocalizationBase::localizedEqualFaultProbabilityGroups;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes the sampling-cache path for isolated persistence tests.
    ////////////////////////////////////////////////////////////
    using LocalizationBase::localizedFaultLocationSamplingCacheFile;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes prepared fixed-count probability tables for exact-law comparisons.
    ////////////////////////////////////////////////////////////
    using LocalizationBase::localizedFaultLocationSamplingState;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes canonical probability lanes aligned with the location groups.
    ////////////////////////////////////////////////////////////
    using LocalizationBase::localizedGroupFaultProbabilityLanes;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes fixed-count table preparation for synthetic schedules.
    ///
    /// @copydetails LocalizationBase::PrepareFaultLocationSampling
    ////////////////////////////////////////////////////////////
    using LocalizationBase::PrepareFaultLocationSampling;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes conditioned location draws for subset-distribution tests.
    ///
    /// @copydetails LocalizationBase::SampleFaultLocations
    ////////////////////////////////////////////////////////////
    using LocalizationBase::SampleFaultLocations;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes sampling-cache writing for persistence tests.
    ///
    /// @copydetails LocalizationBase::SaveLocalizedFaultLocationSamplingCache
    ////////////////////////////////////////////////////////////
    using LocalizationBase::SaveLocalizedFaultLocationSamplingCache;
};

////////////////////////////////////////////////////////////
/// @brief Builds the cache path used by Random::GetRandomCircuit in localization tests.
///
/// @param randomConfig Random-circuit argument string whose parsed fields form the cache filename.
/// @return Path to the binary random-circuit cache file.
////////////////////////////////////////////////////////////
static std::filesystem::path TestLocalizationGetRandomCachePathForLocalizationTest(const std::string& randomConfig) {
  const auto attributes = Random::ParseAttributes(randomConfig);
  std::string filename;
  for (const auto& [attributeName, value] : attributes) {
    (void)(attributeName);
    if (!filename.empty()) {
      filename += "_";
    }
    filename += value;
  }
  return GetRandomCircuitDir() / (filename + ".bin");
}

////////////////////////////////////////////////////////////
/// @brief Persists a deterministic Random circuit body for localization tests.
///
/// @param randomConfig Random-circuit argument string used to derive the cache path.
/// @param circuitLayout Circuit body written to the derived cache path.
////////////////////////////////////////////////////////////
static void TestLocalizationSaveLocalizationTestRandomCircuit(
    const std::string& randomConfig,
    const CircuitLayout& circuitLayout) {
  SaveCircuitLayout(circuitLayout, TestLocalizationGetRandomCachePathForLocalizationTest(randomConfig));
}

////////////////////////////////////////////////////////////
/// @brief Builds a one-cycle single-operation circuit layout.
///
/// @param operation Operation name stored in the generated cycle.
/// @param qubits Qubits assigned to @p operation.
/// @return Circuit layout containing one instruction cycle.
////////////////////////////////////////////////////////////
static CircuitLayout TestLocalizationBuildSingleOperationLayout(
    const std::string& operation,
    const std::vector<QubitCoordinates>& qubits) {
  return {{{{operation, qubits}}}};
}

////////////////////////////////////////////////////////////
/// @brief Returns the first schedule index encountered while traversing a sampled configuration.
///
/// @param faultConfiguration Sampled fault configuration returned by localization.
/// @return An encoded schedule index; traversal order need not be chronological.
/// @throws std::runtime_error If the configuration contains no sampled location.
////////////////////////////////////////////////////////////
static std::size_t TestLocalizationFirstSampledScheduleIndex(const SampledFaultConfiguration& faultConfiguration) {
  for (const auto& [cycleIndex, cycleFaultConfiguration] : faultConfiguration) {
    (void)(cycleIndex);
    if (!cycleFaultConfiguration.first.first.empty()) {
      return cycleFaultConfiguration.first.first.front();
    }
    if (!cycleFaultConfiguration.second.first.empty()) {
      return cycleFaultConfiguration.second.first.front();
    }
  }
  throw std::runtime_error("FirstSampledScheduleIndex: empty fault configuration");
}

////////////////////////////////////////////////////////////
/// @brief Computes per-location fault probabilities from exact channel distributions.
///
/// Resolves channel arities and relative or absolute strengths from the schedule.
/// This reference calculation does not apply localization probability quantization
/// or channel-approximation tolerances.
///
/// @param localization Initialized localization object whose schedule and weights are inspected.
/// @param noise Noise object that owns the channel distributions referenced by the schedule.
/// @param noiseParameter Global noise parameter used when weights are relative.
/// @return Per-schedule-location probability of drawing a non-identity channel outcome.
////////////////////////////////////////////////////////////
static std::vector<double> TestLocalizationCollectPerLocationFaultProbabilities(
    const LocalizationBase& localization,
    const Noise& noise,
    double noiseParameter) {
  const auto& schedule = localization.GetEncodedLocalizedSchedule();
  const auto& weights = localization.GetEncodedLocalizedMultipliers();
  const bool relativePhysicalMetricValues = localization.RelativePhysicalMetricValues();
  const bool useTwoQubitChannels = localization.UseTwoQubitChannels();

  std::vector<double> faultProbabilities(schedule.size(), 0.0);
  std::unordered_map<uint8_t, std::unordered_map<std::size_t, std::unordered_map<std::int64_t, double>>>
      cachedFaultProbabilities;

  for (std::size_t index = 0; index < schedule.size(); ++index) {
    const auto& [circuitLocation, channelIndex] = schedule[index];
    const double configuredPhysicalMetricValue = weights[index];
    const double effectivePhysicalMetricValue =
        (relativePhysicalMetricValues ? (configuredPhysicalMetricValue * noiseParameter)
                                      : configuredPhysicalMetricValue);

    std::size_t numQubits = circuitLocation.qubits.size();
    if (numQubits == 2 && useTwoQubitChannels && TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
      numQubits = 2;
    } else {
      numQubits = 1;
    }

    const std::int64_t effectiveLane = QuantizeDouble(effectivePhysicalMetricValue);
    const std::size_t channelQubitArity = numQubits;
    if (!cachedFaultProbabilities.contains(channelIndex) ||
        !cachedFaultProbabilities[channelIndex].contains(numQubits) ||
        !cachedFaultProbabilities[channelIndex][numQubits].contains(effectiveLane)) {
      const auto& channel = noise.GetChannel(channelIndex);
      const double channelInfidelity = channel().ResolveChannelInfidelity(
          effectivePhysicalMetricValue, channelQubitArity, noise.GetPhysicalMetric());
      const auto& samplingDistribution = channel().GetSamplingDistribution(channelInfidelity, channelQubitArity);
      double faultProbability = 1.0;
      if (samplingDistribution.contains("I")) {
        faultProbability -= samplingDistribution.at("I");
      }
      cachedFaultProbabilities[channelIndex][numQubits][effectiveLane] = faultProbability;
    }
    faultProbabilities[index] = cachedFaultProbabilities.at(channelIndex).at(numQubits).at(effectiveLane);
  }

  return faultProbabilities;
}

////////////////////////////////////////////////////////////
/// @brief Builds a None-encoded Random circuit and returns per-location fault probabilities.
///
/// @param randomConfig Random-circuit argument string used for the circuit cache and Circuit config.
/// @param circuitLayout Deterministic random-circuit body saved before construction.
/// @param localizationScheme Localization scheme placed in the noise identifier.
/// @param channelInfidelity Fixed channel infidelity used for the one-point noise range.
/// @return Per-location non-identity fault probabilities for the constructed circuit.
////////////////////////////////////////////////////////////
static std::vector<double> TestLocalizationCollectNoneRandomCircuitFaultProbabilities(
    const std::string& randomConfig,
    const CircuitLayout& circuitLayout,
    const std::string& localizationScheme,
    double channelInfidelity) {
  TestLocalizationSaveLocalizationTestRandomCircuit(randomConfig, circuitLayout);
  const std::tuple<double, double, std::size_t> noiseRange = {channelInfidelity, channelInfidelity, 1};
  Circuit circuit(
      "Random(" + randomConfig + ")",
      "Depolarizing[" + localizationScheme + "]",
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      std::vector<std::string>{"Native"},
      "StabilizerState",
      false);
  return TestLocalizationCollectPerLocationFaultProbabilities(
      circuit().noise.localization(), circuit().noise, channelInfidelity);
}

////////////////////////////////////////////////////////////
/// @brief True when every entry matches within tolerance and vectors share length.
///
/// @param left First probability vector.
/// @param right Second probability vector.
/// @param tolerance Maximum allowed absolute difference per entry.
/// @return True if vectors have equal length and all paired entries match within @p tolerance.
////////////////////////////////////////////////////////////
static bool TestLocalizationProbabilityVectorsApproximatelyEqual(
    const std::vector<double>& left,
    const std::vector<double>& right,
    double tolerance = 1e-12) {
  if (left.size() != right.size()) {
    return false;
  }
  for (std::size_t index = 0; index < left.size(); ++index) {
    if (std::abs(left[index] - right[index]) > tolerance) {
      return false;
    }
  }
  return true;
}

////////////////////////////////////////////////////////////
/// @brief True when not all per-location fault probabilities are equal.
///
/// @param faultProbabilities Per-location probabilities to compare.
/// @param tolerance Minimum max-min spread treated as heterogeneous.
/// @return True if at least two probabilities differ by more than @p tolerance.
////////////////////////////////////////////////////////////
static bool TestLocalizationFaultProbabilitiesAreHeterogeneous(
    const std::vector<double>& faultProbabilities,
    double tolerance = 1e-12) {
  if (faultProbabilities.size() < 2) {
    return false;
  }
  const auto [minIt, maxIt] = std::minmax_element(faultProbabilities.begin(), faultProbabilities.end());
  return (*maxIt - *minIt) > tolerance;
}

////////////////////////////////////////////////////////////
/// @class LocalizationTest
/// @brief Test fixture for localization management tests
///
/// Creates example files in a fixed temporary directory and removes that directory
/// and registered noise files during teardown. Channel/resource caches are not
/// isolated or cleared by this fixture.
////////////////////////////////////////////////////////////
class LocalizationTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initializes the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      testDir = GetTestScratchPath() / "FaultSimLocalizationTest";
      std::filesystem::create_directories(testDir);

      CreateTestConfigs();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Removes the temporary directory and registered noise configuration files.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      std::filesystem::remove_all(testDir);
      for (const auto& noisePath : createdNoiseFiles) {
        std::filesystem::remove(noisePath);
      }
    }

    ////////////////////////////////////////////////////////////
    /// @brief Writes the fixture's configuration example files.
    ////////////////////////////////////////////////////////////
    void CreateTestConfigs() {
      std::filesystem::path localizationConfigPath = testDir / "test_localization_config.txt";
      std::ofstream localizationFile(localizationConfigPath);
      localizationFile << "CircuitLevel\n";
      localizationFile << "CodeCapacity\n";
      localizationFile << "Phenomenological\n";
      localizationFile.close();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Writes a test noise configuration and registers its path for fixture cleanup.
    ///
    /// @param filename Fixture filename.
    /// @param contents Complete configuration text.
    /// @return Path returned by WriteTestNoiseConfigFile.
    ////////////////////////////////////////////////////////////
    std::string CreateNoiseFile(const std::string& filename, const std::string& contents) {
      const std::string writtenPath = WriteTestNoiseConfigFile(filename, contents);
      createdNoiseFiles.push_back(writtenPath);
      return writtenPath;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Directory holding per-test fixture files.
    ////////////////////////////////////////////////////////////
    std::filesystem::path testDir;

    ////////////////////////////////////////////////////////////
    /// @brief Noise fixture paths retained for teardown cleanup.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> createdNoiseFiles;
};

////////////////////////////////////////////////////////////
/// @brief Built-in, default and empty schemes construct without initializing schedules; an unknown scheme throws
/// std::invalid_argument.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, LocalizationConstruction) {
  EXPECT_NO_THROW({ Localization localization; }) << "Default constructor should work";

  EXPECT_NO_THROW({ Localization circuitLevel("CircuitLevel"); }) << "CircuitLevel constructor should work";

  EXPECT_NO_THROW({ Localization gateLevel("GateLevel"); }) << "GateLevel constructor should work";

  EXPECT_NO_THROW({ Localization codeCapacity("CodeCapacity"); }) << "CodeCapacity constructor should work";

  EXPECT_NO_THROW({ Localization phenomenological("Phenomenological"); }) << "Phenomenological constructor should work";

  EXPECT_THROW(
      { Localization invalid("InvalidScheme"); }, std::invalid_argument)
      << "Invalid scheme should throw exception";

  EXPECT_NO_THROW({ Localization empty(""); }) << "Empty scheme should default to CircuitLevel";
}

////////////////////////////////////////////////////////////
/// @brief Identifiers carry each scheme's normalized boolean argument (none for CodeCapacity), differ between
/// schemes, repeat for equal input, and map the empty scheme to CircuitLevel(0).
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, LocalizationIdentifierConstruction) {
  std::string circuitLevelId = Localization::ConstructLocalizationIdentifier("CircuitLevel");
  EXPECT_FALSE(circuitLevelId.empty()) << "CircuitLevel identifier should not be empty";
  EXPECT_EQ(circuitLevelId, "CircuitLevel(0)") << "CircuitLevel identifier should include default boolean parameter";

  std::string codeCapacityId = Localization::ConstructLocalizationIdentifier("CodeCapacity");
  EXPECT_FALSE(codeCapacityId.empty()) << "CodeCapacity identifier should not be empty";
  EXPECT_EQ(codeCapacityId, "CodeCapacity") << "CodeCapacity identifier should not include any arguments";

  std::string gateLevelId = Localization::ConstructLocalizationIdentifier("GateLevel");
  EXPECT_FALSE(gateLevelId.empty()) << "GateLevel identifier should not be empty";
  EXPECT_EQ(gateLevelId, "GateLevel(0)") << "GateLevel identifier should include default boolean parameter";

  std::string phenomenologicalId = Localization::ConstructLocalizationIdentifier("Phenomenological");
  EXPECT_FALSE(phenomenologicalId.empty()) << "Phenomenological identifier should not be empty";
  EXPECT_EQ(phenomenologicalId, "Phenomenological(0)")
      << "Phenomenological identifier should include default boolean parameter";

  EXPECT_NE(circuitLevelId, codeCapacityId) << "Different schemes should have different identifiers";
  EXPECT_NE(circuitLevelId, phenomenologicalId) << "Different schemes should have different identifiers";
  EXPECT_NE(codeCapacityId, phenomenologicalId) << "Different schemes should have different identifiers";
  EXPECT_NE(circuitLevelId, gateLevelId) << "Different schemes should have different identifiers";

  std::string circuitLevelId2 = Localization::ConstructLocalizationIdentifier("CircuitLevel");
  EXPECT_EQ(circuitLevelId, circuitLevelId2) << "Same scheme should produce same identifier";

  std::string emptyId = Localization::ConstructLocalizationIdentifier("");
  EXPECT_FALSE(emptyId.empty()) << "Empty input should produce default identifier";
  EXPECT_EQ(emptyId, "CircuitLevel(0)")
      << "Empty input should default to the same normalized form as explicit \"CircuitLevel\"";
  EXPECT_EQ(emptyId, circuitLevelId)
      << "Empty input must match the explicit CircuitLevel scheme to keep noise identifiers stable";

  std::string circuitLevel1 = Localization::ConstructLocalizationIdentifier("CircuitLevel(1)");
  EXPECT_FALSE(circuitLevel1.empty()) << "CircuitLevel(1) identifier should not be empty";
  EXPECT_EQ(circuitLevel1, "CircuitLevel(1)") << "CircuitLevel(1) identifier should preserve boolean parameter";

  std::string codeCapacity1 = Localization::ConstructLocalizationIdentifier("CodeCapacity");
  EXPECT_FALSE(codeCapacity1.empty()) << "CodeCapacity identifier should not be empty";
  EXPECT_EQ(codeCapacity1, "CodeCapacity") << "CodeCapacity identifier should have no arguments";

  std::string gateLevel1 = Localization::ConstructLocalizationIdentifier("GateLevel(1)");
  EXPECT_FALSE(gateLevel1.empty()) << "GateLevel(1) identifier should not be empty";
  EXPECT_EQ(gateLevel1, "GateLevel(1)") << "GateLevel(1) identifier should preserve boolean parameter";

  std::string phenomenological1 = Localization::ConstructLocalizationIdentifier("Phenomenological(1)");
  EXPECT_FALSE(phenomenological1.empty()) << "Phenomenological(1) identifier should not be empty";
  EXPECT_EQ(phenomenological1, "Phenomenological(1)")
      << "Phenomenological(1) identifier should preserve boolean parameter";
}

////////////////////////////////////////////////////////////
/// @brief Copied, assigned, self-assigned, moved and move-assigned Localization objects hold the localization they
/// were given, and a copy owns a base object separate from its source.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, LocalizationCopySemantics) {
  Localization original("CircuitLevel");
  const std::string originalIdentifier = original().GetLocalizationIdentifier();
  Localization copy(original);
  EXPECT_EQ(copy().GetLocalizationIdentifier(), originalIdentifier);
  EXPECT_NE(&copy(), &original()) << "A copy should own its own base object";

  Localization assigned("CodeCapacity");
  assigned = original;
  EXPECT_EQ(assigned().GetLocalizationIdentifier(), originalIdentifier);
  EXPECT_NE(&assigned(), &original()) << "An assigned copy should own its own base object";

  Localization& selfAssigned = original;
  original = selfAssigned;
  EXPECT_EQ(original().GetLocalizationIdentifier(), originalIdentifier) << "Self-assignment should keep the object";

  Localization moved(std::move(original));
  EXPECT_EQ(moved().GetLocalizationIdentifier(), originalIdentifier);

  Localization moveAssigned("Phenomenological");
  moveAssigned = std::move(copy);
  EXPECT_EQ(moveAssigned().GetLocalizationIdentifier(), originalIdentifier);
}

////////////////////////////////////////////////////////////
/// @brief Const and non-const operator() return the base object; both throw std::runtime_error on a
/// default-constructed Localization.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, LocalizationOperatorAccess) {
  Localization localization("CircuitLevel");
  EXPECT_NO_THROW({
    auto& base = localization();
    (void)base;
  }) << "Non-const operator()() should work";

  const Localization constLocalization("CodeCapacity");
  EXPECT_NO_THROW({
    const auto& base = constLocalization();
    (void)base;
  }) << "Const operator()() should work";

  Localization uninitialized;
  EXPECT_THROW(
      {
        auto& base = uninitialized();
        (void)base;
      },
      std::runtime_error)
      << "Uninitialized object should throw exception";

  EXPECT_THROW(
      {
        const auto& base = uninitialized();
        (void)base;
      },
      std::runtime_error)
      << "Uninitialized const object should throw exception";
}

////////////////////////////////////////////////////////////
/// @brief Each built-in localization exposes its base object, and different localizations own different objects.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, BuiltInLocalizationsExposeDistinctBaseObjects) {
  Localization circuitLevel("CircuitLevel");
  Localization gateLevel("GateLevel");
  Localization codeCapacity("CodeCapacity");
  Localization phenomenological("Phenomenological");

  EXPECT_NO_THROW({
    auto& circuitBase = circuitLevel();
    auto& gateBase = gateLevel();
    auto& codeBase = codeCapacity();
    auto& phenomBase = phenomenological();
    (void)circuitBase;
    (void)gateBase;
    (void)codeBase;
    (void)phenomBase;
  }) << "All localization types should be accessible through base interface";

  EXPECT_NE(&circuitLevel(), &codeCapacity()) << "Different localization types should be different objects";
  EXPECT_NE(&circuitLevel(), &phenomenological()) << "Different localization types should be different objects";
  EXPECT_NE(&circuitLevel(), &gateLevel()) << "Different localization types should be different objects";
  EXPECT_NE(&codeCapacity(), &phenomenological()) << "Different localization types should be different objects";
}

////////////////////////////////////////////////////////////
/// @brief GateLevel arguments normalize to their canonical form and malformed ones are rejected; gates and explicit
/// identities are noisy, while resets and measurements are ideal at both the logical and encoded levels when state
/// preparation and measurement (SPAM) noise is not enabled.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, GateLevelNormalizationAndFiltering) {
  EXPECT_EQ(GateLevel::NormalizeArgumentFormat(""), "0")
      << "Empty GateLevel args should default to single-qubit channels";
  EXPECT_EQ(GateLevel::NormalizeArgumentFormat("1"), "1") << "GateLevel(1) should preserve the two-qubit channel flag";
  EXPECT_EQ(GateLevel::NormalizeArgumentFormat("1|1"), "1")
      << "Equal unit multipliers should collapse to the unit form";
  EXPECT_EQ(GateLevel::NormalizeArgumentFormat("1|1|1"), "1")
      << "Explicit equal unit multipliers should collapse to the unit form";
  EXPECT_EQ(GateLevel::NormalizeArgumentFormat("1|10"), "1|0.1|1")
      << "GateLevel(1|10) should max-normalize its physical-metric multipliers";
  EXPECT_EQ(CircuitLevel::NormalizeArgumentFormat("1|10"), "1|0.1|1")
      << "CircuitLevel should share the max-normalized argument format";
  EXPECT_EQ(Phenomenological::NormalizeArgumentFormat("1|10"), "1|0.1|1")
      << "Phenomenological should share the max-normalized argument format";
  EXPECT_EQ(GateLevel::NormalizeArgumentFormat("1|0.1"), "1|1|0.1");
  EXPECT_EQ(GateLevel::NormalizeArgumentFormat("1|0"), "1|1|0");
  EXPECT_EQ(GateLevel::NormalizeArgumentFormat("1|0|1"), "1|0|1");
  EXPECT_EQ(GateLevel::NormalizeArgumentFormat("1|0|7"), "1|0|1");
  EXPECT_EQ(GateLevel::NormalizeArgumentFormat("1|9|0"), "1|1|0");
  EXPECT_EQ(GateLevel::NormalizeArgumentFormat("1|4|4"), "1");
  EXPECT_EQ(GateLevel::NormalizeArgumentFormat("1|0.1|10"), "1|0.01|1");
  EXPECT_EQ(GateLevel::NormalizeArgumentFormat("1|1|100"), "1|0.01|1");
  EXPECT_EQ(GateLevel::NormalizeArgumentFormat("1|3|1"), "1|1|0.333");
  EXPECT_EQ(GateLevel::NormalizeArgumentFormat("1|1|3"), "1|0.333|1");
  EXPECT_EQ(GateLevel::NormalizeArgumentFormat("1|7|1"), "1|1|0.143");
  EXPECT_EQ(GateLevel::NormalizeArgumentFormat("7"), "0") << "Non-one integer args should normalize to 0";
  EXPECT_THROW(GateLevel::NormalizeArgumentFormat("0|10"), std::invalid_argument)
      << "Physical-metric multipliers require the two-qubit channel flag";
  EXPECT_THROW(GateLevel::NormalizeArgumentFormat("0|0|1"), std::invalid_argument);
  EXPECT_THROW(GateLevel::NormalizeArgumentFormat("1|0|0"), std::invalid_argument);
  EXPECT_THROW(GateLevel::NormalizeArgumentFormat("1|-1|1"), std::invalid_argument);
  EXPECT_THROW(GateLevel::NormalizeArgumentFormat("1|1|-1"), std::invalid_argument);
  EXPECT_THROW(GateLevel::NormalizeArgumentFormat("1|nan|1"), std::invalid_argument);
  EXPECT_THROW(GateLevel::NormalizeArgumentFormat("1|inf|1"), std::invalid_argument);
  EXPECT_THROW(GateLevel::NormalizeArgumentFormat("1|1|2|3"), std::invalid_argument);
  EXPECT_THROW(GateLevel::NormalizeArgumentFormat("invalid"), std::invalid_argument)
      << "Malformed GateLevel args should throw";

  const std::vector<std::string> acceptedArguments = {
      "0",
      "1",
      "1|1",
      "1|1|1",
      "1|10",
      "1|0.1",
      "1|0",
      "1|0|1",
      "1|0|7",
      "1|9|0",
      "1|4|4",
      "1|0.1|10",
      "1|1|100",
      "1|3|1",
      "1|1|3",
      "1|7|1"};
  for (const auto& arguments : acceptedArguments) {
    const std::string normalized = GateLevel::NormalizeArgumentFormat(arguments);
    EXPECT_EQ(GateLevel::NormalizeArgumentFormat(normalized), normalized) << arguments;
  }

  EXPECT_EQ(Localization::ConstructLocalizationIdentifier("CircuitLevel(1|10)"), "CircuitLevel(1|0.1|1)");
  EXPECT_EQ(
      Localization::ConstructLocalizationIdentifier("CircuitLevel(1|0.1|10)"),
      Localization::ConstructLocalizationIdentifier("CircuitLevel(1|1|100)"))
      << "Equivalent physical-metric ratios should share one canonical identifier";
  EXPECT_NE(
      Localization::ConstructLocalizationIdentifier("GateLevel(0)"),
      Localization::ConstructLocalizationIdentifier("GateLevel(1|0)"))
      << "Independent 1Q noise on 2Q gates must remain distinct from ideal 2Q gates";

  GateLevel gateLevel("");
  EXPECT_TRUE(gateLevel.IsNoisyOperation({0, "H", {{0}}}, "Logical"))
      << "Active logical gates should remain noisy under GateLevel";
  EXPECT_FALSE(gateLevel.IsNoisyOperation({0, "RZ", {{0}}}, "Logical"))
      << "Logical resets should not be noisy under GateLevel";
  EXPECT_FALSE(gateLevel.IsNoisyOperation({0, "MZ", {{0}}}, "Logical"))
      << "Logical measurements should not be noisy under GateLevel";
  EXPECT_TRUE(gateLevel.IsNoisyOperation({0, "I", {{0}}}, "Encoded"))
      << "Explicit identities should remain noisy under GateLevel";
  EXPECT_FALSE(gateLevel.IsNoisyOperation({0, "RZ", {{0}}}, "Encoded"))
      << "Encoded resets should not be noisy under GateLevel";
  EXPECT_FALSE(gateLevel.IsNoisyOperation({0, "MZ", {{0}}}, "Encoded"))
      << "Encoded measurements should not be noisy under GateLevel";
  EXPECT_TRUE(gateLevel.IsNoisyOperation({0, "CNOT", {{0}, {1}}}, "Encoded"))
      << "Active encoded gates should remain noisy under GateLevel";
}

////////////////////////////////////////////////////////////
/// @brief Encoded SPAM survives normalization and cloning without changing logical filtering.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, GateLevelSPAMNormalizationAndFiltering) {
  EXPECT_EQ(GateLevel::NormalizeArgumentFormat(" 1 | 10 | SPAM "), "1|0.1|1|SPAM");
  for (const std::string arguments : {"0|SPAM", "1|SPAM", "1|10|SPAM", "1|0|1|SPAM", "1|1|0|SPAM"}) {
    const std::string normalized = GateLevel::NormalizeArgumentFormat(arguments);
    EXPECT_EQ(GateLevel::NormalizeArgumentFormat(normalized), normalized);
    EXPECT_EQ(
        Localization::ConstructLocalizationIdentifier("GateLevel(" + arguments + ")"), "GateLevel(" + normalized + ")");
  }
  for (const std::string arguments : {"SPAM", "1|SPAM|10", "1|10|SPAM|SPAM", "1|10|spam", "0|10|SPAM", "1|0|0|SPAM"}) {
    EXPECT_THROW(GateLevel::NormalizeArgumentFormat(arguments), std::invalid_argument) << arguments;
  }

  GateLevel ordinary("1|10");
  GateLevel spam("1|10|SPAM");
  const auto clone = spam.Clone();
  EXPECT_NE(ordinary.GetLocalizationIdentifier(), spam.GetLocalizationIdentifier());
  EXPECT_EQ(clone->GetLocalizationIdentifier(), "GateLevel(1|0.1|1|SPAM)");
  std::vector<std::string> spamOperations;
  for (const auto& [operation, eigenstate] : SINGLE_QUBIT_RESET_PRIMITIVE_TO_PAULI_EIGENSTATE) {
    (void)eigenstate;
    spamOperations.push_back(operation);
  }
  for (const auto& [operation, basis] : SINGLE_QUBIT_MEASUREMENT_PRIMITIVE_TO_BASIS) {
    (void)basis;
    spamOperations.push_back(operation);
  }
  for (const auto& operation : spamOperations) {
    const CircuitLocation location{0, operation, {{0}}};
    EXPECT_FALSE(ordinary.IsNoisyOperation(location, "Logical")) << operation;
    EXPECT_FALSE(ordinary.IsNoisyOperation(location, "Encoded")) << operation;
    EXPECT_FALSE(spam.IsNoisyOperation(location, "Logical")) << operation;
    EXPECT_TRUE(spam.IsNoisyOperation(location, "Encoded")) << operation;
    EXPECT_TRUE(spam.IsNoisyOperation(location)) << operation;
    EXPECT_FALSE(clone->IsNoisyOperation(location, "Logical")) << operation;
    EXPECT_TRUE(clone->IsNoisyOperation(location, "Encoded")) << operation;
  }
  for (const std::string operation : {"H", "CNOT", "I"}) {
    for (const std::string level : {"Logical", "Encoded"}) {
      EXPECT_TRUE(spam.IsNoisyOperation({0, operation, {{0}}}, level));
      EXPECT_TRUE(ordinary.IsNoisyOperation({0, operation, {{0}}}, level));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Encoded SPAM uses ordinary one-qubit strength and fixed reset/readout placement.
///
/// Exact Pauli probabilities check the outcome-flip rate in all three measurement bases.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, GateLevelSPAMStrengthAndPlacement) {
  const CircuitLayout layout = {
      {{"RX", {{0}}}, {"RY", {{1}}}, {"RZ", {{2}}}},
      {{"H", {{0}, {1}, {2}}}},
      {{"CNOT", {{0}, {1}}}, {"I", {{2}}}},
      {{"MX", {{0}}}, {"MY", {{1}}}, {"MZ", {{2}}}}};
  const std::unordered_map<std::string, CircuitLayout> layouts = {{"SPAMPlacement", layout}};
  const CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "SPAMPlacement"}}}};
  const double physicalMetricValue = 1e-3;
  for (const std::string physicalMetric : {"ChannelInfidelity(WRST)", "ChannelInfidelity(AVG)"}) {
    for (const auto placement : {NoisePlacement::BEFORE, NoisePlacement::AFTER}) {
      Noise noise(
          "Depolarizing[GateLevel(1|10|SPAM)]",
          {physicalMetricValue, physicalMetricValue, 1},
          physicalMetric,
          placement);
      Encoding encoding("None");
      encoding().Initialize(layouts, initObs, noise, false, false);
      noise.localization().Initialize(encoding, noise);
      ASSERT_EQ(encoding().GetEncodedCircuit().size(), 1u);
      EXPECT_EQ(encoding().GetEncodedCircuit().front().front(), layout);
      const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
      const auto& multipliers = noise.localization().GetEncodedLocalizedMultipliers();
      ASSERT_EQ(schedule.size(), 11u);
      ASSERT_EQ(multipliers.size(), schedule.size());
      std::size_t resetCount = 0;
      std::size_t measurementCount = 0;
      for (std::size_t index = 0; index < schedule.size(); ++index) {
        const auto& [location, channelIndex] = schedule[index];
        const auto& operation = location.operationType;
        EXPECT_DOUBLE_EQ(multipliers[index], (operation == "CNOT") ? 1.0 : 0.1);
        NoisePlacement expectedPlacement = placement;
        if (SINGLE_QUBIT_RESET_PRIMITIVE_TO_PAULI_EIGENSTATE.contains(operation)) {
          expectedPlacement = NoisePlacement::AFTER;
          ++resetCount;
        } else if (SINGLE_QUBIT_MEASUREMENT_PRIMITIVE_TO_BASIS.contains(operation)) {
          expectedPlacement = NoisePlacement::BEFORE;
          ++measurementCount;
          const auto& channel = noise.GetChannel(channelIndex);
          const double channelInfidelity =
              channel().ResolveChannelInfidelity(multipliers[index] * physicalMetricValue, 1, physicalMetric);
          const auto distribution = channel().GetSamplingDistribution(channelInfidelity, 1);
          double flipProbability = 0.0;
          for (const auto& [pauli, probability] : distribution) {
            if (pauli != "I" && pauli != operation.substr(1)) {
              flipProbability += probability;
            }
          }
          EXPECT_NEAR(flipProbability, 1e-4, LOCALIZATION_TEST_EXACT_TOLERANCE) << operation << " " << physicalMetric;
        }
        EXPECT_EQ(noise.localization().GetEncodedLocalizedNoisePlacement(index), expectedPlacement) << operation;
      }
      EXPECT_EQ(resetCount, 3u);
      EXPECT_EQ(measurementCount, 3u);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Code-capacity noise distinguishes input data from later-prepared workspace.
///
/// A later measurement must not remove input-data faults. Disjoint targets with
/// the same gate label are filtered individually, and an idle data site remains
/// eligible while first-use reset/readout ancillas are excluded. Unmeasured
/// prepared data retain their preparation noise.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, CodeCapacityRetainsLaterMeasuredInputData) {
  const CircuitLayout layout{
      {{"H", {{0}, {1}}}, {"I", {{3}}}, {"RZ", {{2}, {5}}}, {"MZ", {{4}}}},
      {{"CNOT", {{0}, {2}}}},
      {{"MZ", {{0}, {1}, {2}}}}};
  Noise noise("Depolarizing[CodeCapacity]", {1e-3, 1e-3, 1});
  Encoding encoding("None");
  encoding().Initialize(
      {{"MovingData", layout}},
      {{PauliEigenstate{}, {{PauliOperator{false, {{{3}, 'Z'}}}, "MovingData"}}}},
      noise,
      false,
      false);
  noise.localization().Initialize(encoding, noise);
  std::set<QubitCoordinates> actual;
  for (const auto& [location, channel] : noise.localization().GetEncodedLocalizedSchedule()) {
    EXPECT_EQ(location.cycleIndex, 0U);
    ASSERT_EQ(location.qubits.size(), 1U);
    EXPECT_TRUE(actual.insert(location.qubits.front()).second);
  }
  EXPECT_EQ(actual, (std::set<QubitCoordinates>{{0}, {1}, {3}, {5}}));
}

////////////////////////////////////////////////////////////
/// @brief Max-normalized arity multipliers control retained fault locations.
///
/// This test distinguishes disabled dedicated two-qubit channels from enabled
/// dedicated channels with a zero multiplier, and verifies the same behavior
/// for every localization class that uses the shared argument parser.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, PhysicalMetricMultipliersControlRetainedLocations) {
  const CircuitLayout mixedLayout = {{{"H", {{0}}}, {"CNOT", {{1}, {2}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"MixedArityCircuit", mixedLayout}};
  const CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "MixedArityCircuit"}}}};
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
  const std::vector<std::string> localizationTypes = {"GateLevel", "CircuitLevel", "Phenomenological"};

  for (const auto& localizationType : localizationTypes) {
    Noise independentOneQNoise("Depolarizing[" + localizationType + "(0)]", noiseRange, DEFAULT_PHYSICAL_METRIC);
    Encoding independentOneQEncoding("None");
    independentOneQEncoding().Initialize(circuitLayouts, initObs, independentOneQNoise, false, false);
    independentOneQNoise.localization().Initialize(independentOneQEncoding, independentOneQNoise);

    const auto& independentSchedule = independentOneQNoise.localization().GetEncodedLocalizedSchedule();
    const auto& independentWeights = independentOneQNoise.localization().GetEncodedLocalizedMultipliers();
    ASSERT_EQ(independentSchedule.size(), 3u) << localizationType;
    ASSERT_EQ(independentWeights.size(), independentSchedule.size()) << localizationType;
    for (std::size_t index = 0; index < independentSchedule.size(); ++index) {
      EXPECT_EQ(independentSchedule[index].first.qubits.size(), 1u) << localizationType;
      EXPECT_DOUBLE_EQ(independentWeights[index], 1.0) << localizationType;
    }

    Noise oneQOnlyNoise("Depolarizing[" + localizationType + "(1|0)]", noiseRange, DEFAULT_PHYSICAL_METRIC);
    Encoding oneQOnlyEncoding("None");
    oneQOnlyEncoding().Initialize(circuitLayouts, initObs, oneQOnlyNoise, false, false);
    oneQOnlyNoise.localization().Initialize(oneQOnlyEncoding, oneQOnlyNoise);

    const auto& oneQOnlySchedule = oneQOnlyNoise.localization().GetEncodedLocalizedSchedule();
    const auto& oneQOnlyWeights = oneQOnlyNoise.localization().GetEncodedLocalizedMultipliers();
    ASSERT_EQ(oneQOnlySchedule.size(), 1u) << localizationType;
    ASSERT_EQ(oneQOnlyWeights.size(), 1u) << localizationType;
    EXPECT_EQ(oneQOnlySchedule.front().first.operationType, "H") << localizationType;
    EXPECT_EQ(oneQOnlySchedule.front().first.qubits.size(), 1u) << localizationType;
    EXPECT_DOUBLE_EQ(oneQOnlyWeights.front(), 1.0) << localizationType;

    Noise twoQOnlyNoise("Depolarizing[" + localizationType + "(1|0|1)]", noiseRange, DEFAULT_PHYSICAL_METRIC);
    Encoding twoQOnlyEncoding("None");
    twoQOnlyEncoding().Initialize(circuitLayouts, initObs, twoQOnlyNoise, false, false);
    twoQOnlyNoise.localization().Initialize(twoQOnlyEncoding, twoQOnlyNoise);

    const auto& twoQOnlySchedule = twoQOnlyNoise.localization().GetEncodedLocalizedSchedule();
    const auto& twoQOnlyWeights = twoQOnlyNoise.localization().GetEncodedLocalizedMultipliers();
    ASSERT_EQ(twoQOnlySchedule.size(), 1u) << localizationType;
    ASSERT_EQ(twoQOnlyWeights.size(), 1u) << localizationType;
    EXPECT_EQ(twoQOnlySchedule.front().first.operationType, "CNOT") << localizationType;
    EXPECT_EQ(twoQOnlySchedule.front().first.qubits.size(), 2u) << localizationType;
    EXPECT_DOUBLE_EQ(twoQOnlyWeights.front(), 1.0) << localizationType;
  }
}

////////////////////////////////////////////////////////////
/// @brief Canonical fractional multipliers become the scheduled weights.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, FractionalPhysicalMetricMultipliersUseCanonicalPrecision) {
  const CircuitLayout mixedLayout = {{{"H", {{0}}}, {"CNOT", {{1}, {2}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"FractionalMultiplierCircuit", mixedLayout}};
  const CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "FractionalMultiplierCircuit"}}}};
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
  const std::vector<std::tuple<std::string, double, double>> configurations = {
      {"1|3|1", 1.0, 0.333}, {"1|1|3", 0.333, 1.0}, {"1|0.1|10", 0.01, 1.0}};

  for (const auto& [arguments, expectedOneQMultiplier, expectedTwoQMultiplier] : configurations) {
    Noise noise("Depolarizing[GateLevel(" + arguments + ")]", noiseRange, DEFAULT_PHYSICAL_METRIC);
    Encoding encoding("None");
    encoding().Initialize(circuitLayouts, initObs, noise, false, false);
    noise.localization().Initialize(encoding, noise);
    noise.localization().UpdateNoiseParameter(1e-3, 0);
    EXPECT_NO_THROW(noise.localization().ConstructNoiseMap(encoding, noise)) << arguments;

    const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
    const auto& weights = noise.localization().GetEncodedLocalizedMultipliers();
    const auto faultProbabilities =
        TestLocalizationCollectPerLocationFaultProbabilities(noise.localization(), noise, 1e-3);
    ASSERT_EQ(schedule.size(), 2u) << arguments;
    ASSERT_EQ(weights.size(), schedule.size()) << arguments;
    ASSERT_EQ(faultProbabilities.size(), schedule.size()) << arguments;

    for (std::size_t index = 0; index < schedule.size(); ++index) {
      const auto& circuitLocation = schedule[index].first;
      if (circuitLocation.qubits.size() == 2) {
        EXPECT_DOUBLE_EQ(weights[index], expectedTwoQMultiplier) << arguments;
      } else {
        EXPECT_DOUBLE_EQ(weights[index], expectedOneQMultiplier) << arguments;
      }
      EXPECT_TRUE(std::isfinite(faultProbabilities[index])) << arguments;
      EXPECT_GT(faultProbabilities[index], 0.0) << arguments;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A circuit with no retained noisy locations is exactly ideal.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, ZeroMultiplierCanProduceIdealEmptySchedule) {
  const CircuitLayout oneQubitLayout = {{{"H", {{0}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"OneQubitCircuit", oneQubitLayout}};
  const CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "OneQubitCircuit"}}}};
  Noise noise("Depolarizing[GateLevel(1|0|1)]", std::make_tuple(1e-3, 1e-3, 1), DEFAULT_PHYSICAL_METRIC);
  Encoding encoding("None");
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);

  EXPECT_EQ(noise.localization().GetFaultLocationCount(), 0u);

  const auto faultDistribution = noise.localization().CalculateFaultDistribution(noise, 1e-3);
  ASSERT_EQ(faultDistribution.size(), 1u);
  EXPECT_EQ(faultDistribution.front().first, 0u);
  EXPECT_DOUBLE_EQ(faultDistribution.front().second, 1.0);

  noise.localization().UpdateNoiseParameter(1e-3, 0);
  EXPECT_NO_THROW(noise.localization().ConstructNoiseMap(encoding, noise));
  const auto [faultConfiguration, sampleWeight] = noise.localization().SampleCircuit();
  EXPECT_TRUE(faultConfiguration.empty());
  EXPECT_DOUBLE_EQ(sampleWeight, 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Localization samples the tolerance-selected distribution.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, ApproximationTolerancePropagatesIntoLocalizedFaultSampling) {
  const CircuitLayout oneQubitLayout = {{{"H", {{0}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"OneQubitCircuit", oneQubitLayout}};
  const CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "OneQubitCircuit"}}}};
  const auto SampleFaultLabels = [&](const double approximationTolerance) {
    Noise noise(
        "Depolarizing[GateLevel]",
        std::make_tuple(0.1, 0.1, 1),
        DEFAULT_PHYSICAL_METRIC,
        NoisePlacement::AFTER,
        approximationTolerance);
    Encoding encoding("None");
    encoding().Initialize(circuitLayouts, initObs, noise, false, false);
    noise.localization().Initialize(encoding, noise);
    noise.localization().UpdateNoiseParameter(0.1, 1);
    noise.localization().ConstructNoiseMap(encoding, noise);

    std::unordered_set<std::string> labels;
    for (std::size_t sample = 0; sample < 256; ++sample) {
      const auto [faultConfiguration, trialWeight] = noise.localization().SampleCircuit();
      (void)trialWeight;
      EXPECT_EQ(faultConfiguration.size(), 1u);
      if (!faultConfiguration.empty()) {
        const auto& labelTable = GetSerializedFaultOperationLabelTable();
        const auto& [beforeFaults, afterFaults] = faultConfiguration.begin()->second;
        for (const auto labelIndex : beforeFaults.second) {
          labels.insert(labelTable.at(labelIndex));
        }
        for (const auto labelIndex : afterFaults.second) {
          labels.insert(labelTable.at(labelIndex));
        }
      }
    }
    return labels;
  };

  const auto exactLabels = SampleFaultLabels(0.0);
  const auto approximateLabels = SampleFaultLabels(0.1);
  EXPECT_GT(exactLabels.size(), 1u);
  EXPECT_FALSE(approximateLabels.empty());
  EXPECT_LT(approximateLabels.size(), exactLabels.size());
}

////////////////////////////////////////////////////////////
/// @brief Prepared categorical parameters reproduce fresh-distribution draws and preserve stored weights.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, PreparedOperationParametersMatchFreshDistributions) {
  for (const std::vector<double>& weights : {std::vector<double>{0.3}, {0.1, 0.2, 0.0, 0.7}}) {
    TestLocalizationInspectableGateLevel::OperationSamplingData data{
        {}, weights, std::discrete_distribution<std::size_t>::param_type(weights.begin(), weights.end()), {}, {}};
    std::mt19937 preparedRng(937);
    std::mt19937 freshRng(937);
    std::discrete_distribution<std::size_t> preparedSampler;
    for (std::size_t sample = 0; sample < 10000; ++sample) {
      std::discrete_distribution<std::size_t> freshSampler(weights.begin(), weights.end());
      EXPECT_EQ(preparedSampler(preparedRng, data.parameters), freshSampler(freshRng));
    }
    EXPECT_EQ(data.probabilities, weights);
  }
}

////////////////////////////////////////////////////////////
/// @brief Cached operation draws preserve per-location laws across channels, arities, strengths, and copies.
///
/// Every site is selected so operation frequencies can be compared independently of location selection.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, PreparedOperationSamplingPreservesLocationDistributions) {
  const auto noiseFile = CreateNoiseFile("prepared_operation_sampling.json", R"json({
      "useTwoQubitChannels": true,
      "relativePhysicalMetricValues": true,
      "logicalNoise": {"gates": "ALL", "initialization": false, "measurement": false},
      "physicalNoise": [
        {"gateType": "H", "channel": "Depolarizing", "channelInfidelity": 1.0},
        {"gateType": "S", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 1.0}
      ]
    })json");
  Noise noise(noiseFile, {1e-3, 2e-3, 2}, DEFAULT_PHYSICAL_METRIC);
  Encoding encoding("None");
  for (const bool relative : {false, true}) {
    TestLocalizationInspectableGateLevel localization;
    localization.ConfigureEventLocations(noise, relative);
    for (const double physicalMetric : {1e-3, 2e-3}) {
      localization.UpdateNoiseParameter(physicalMetric, 5);
      localization.ConstructNoiseMap(encoding, noise);
      TestLocalizationInspectableGateLevel copied = localization;
      const auto& schedule = localization.GetEncodedLocalizedSchedule();
      const auto& multipliers = localization.GetEncodedLocalizedMultipliers();
      std::vector<std::unordered_map<std::string, std::size_t>> counts(schedule.size());
      constexpr std::size_t sampleCount = 12000;
      for (std::size_t sample = 0; sample < sampleCount; ++sample) {
        const auto [configuration, weight] = ((sample % 2 == 0) ? localization : copied).SampleCircuit();
        std::size_t faultCount = 0;
        double expectedWeight = 1.0;
        for (const auto& [cycle, placements] : configuration) {
          for (const auto& faults : {placements.first, placements.second}) {
            ASSERT_EQ(faults.first.size(), faults.second.size());
            for (std::size_t index = 0; index < faults.first.size(); ++index) {
              const auto site = faults.first[index];
              const auto& [location, channel] = schedule.at(site);
              EXPECT_EQ(cycle, location.cycleIndex);
              const auto& label = GetSerializedFaultOperationLabelTable().at(faults.second[index]);
              ++counts[site][label];
              ++faultCount;
              const auto lane = QuantizeDouble(relative ? physicalMetric * multipliers[site] : multipliers[site]);
              expectedWeight *= localization.operationWeights.at(channel).at(location.qubits.size()).at(lane).at(label);
            }
          }
        }
        EXPECT_EQ(faultCount, schedule.size());
        EXPECT_DOUBLE_EQ(weight, expectedWeight);
      }
      for (std::size_t site = 0; site < schedule.size(); ++site) {
        const auto& [location, channel] = schedule[site];
        const auto lane = QuantizeDouble(relative ? physicalMetric * multipliers[site] : multipliers[site]);
        const auto& resolved = localization.samplingLocations.at(site);
        EXPECT_EQ(resolved.cycleIndex, location.cycleIndex);
        EXPECT_EQ(resolved.placement, localization.GetEncodedLocalizedNoisePlacement(site));
        const auto& data = localization.operationSamplingData.at(resolved.samplerIndex);
        const auto probabilities = data.parameters.probabilities();
        ASSERT_EQ(data.operations.size(), probabilities.size());
        const double total = std::accumulate(data.probabilities.begin(), data.probabilities.end(), 0.0);
        for (std::size_t index = 0; index < data.operations.size(); ++index) {
          EXPECT_NEAR(probabilities[index], data.probabilities[index] / total, LOCALIZATION_TEST_EXACT_TOLERANCE);
          EXPECT_DOUBLE_EQ(
              data.importanceWeights.at(index),
              localization.operationWeights.at(channel).at(location.qubits.size()).at(lane).at(data.operations[index]));
          EXPECT_EQ(GetSerializedFaultOperationLabelTable().at(data.operationLabels.at(index)), data.operations[index]);
          const double observed = counts[site][data.operations[index]] / double(sampleCount);
          EXPECT_NEAR(observed, probabilities[index], LOCALIZATION_TEST_OPERATION_FREQUENCY_TOLERANCE);
        }
      }
      EXPECT_EQ(localization.samplingLocations.size(), schedule.size());
      EXPECT_EQ(localization.operationSamplingData.size(), 4u);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Strength refresh preserves signed operation weights and empty pools reject requested draws.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, PreparedOperationSamplingRefreshesSignedDistributions) {
  Noise noise("Unitary(Z)[GateLevel]", {0.001, 0.02, 2}, DEFAULT_PHYSICAL_METRIC);
  Encoding encoding("None");
  TestLocalizationInspectableGateLevel localization;
  localization.ConfigureFaultLocationProbabilities({0.1});
  localization.encodedLocalizedMultipliers = {1.0};
  std::unordered_map<std::string, double> previousProbabilities;
  for (const double strength : {0.001, 0.02}) {
    localization.UpdateNoiseParameter(strength, 1);
    localization.ConstructNoiseMap(encoding, noise);
    ASSERT_EQ(localization.operationSamplingData.size(), 1u);
    auto& data = localization.operationSamplingData.front();
    const auto probabilities = data.parameters.probabilities();
    std::unordered_map<std::string, double> byLabel;
    for (std::size_t index = 0; index < data.operations.size(); ++index) {
      byLabel[data.operations[index]] = probabilities[index];
    }
    if (!previousProbabilities.empty()) {
      EXPECT_NE(byLabel, previousProbabilities);
    }
    previousProbabilities = byLabel;
    bool observedNegative = false;
    for (std::size_t sample = 0; sample < 1000; ++sample) {
      const auto [configuration, weight] = localization.SampleCircuit();
      ASSERT_EQ(configuration.size(), 1u);
      const auto& faults = configuration.begin()->second.second;
      ASSERT_EQ(faults.second.size(), 1u);
      const auto& label = GetSerializedFaultOperationLabelTable().at(faults.second[0]);
      EXPECT_DOUBLE_EQ(weight, localization.operationWeights.at(0).at(1).at(QuantizeDouble(strength)).at(label));
      observedNegative |= (weight < 0);
    }
    EXPECT_TRUE(observedNegative);
    const auto copied = localization;
    data.operations.clear();
    EXPECT_THROW(localization.SampleCircuit(), std::invalid_argument);
    const auto [copiedConfiguration, copiedWeight] = copied.SampleCircuit();
    ASSERT_EQ(copiedConfiguration.size(), 1u);
    const auto copiedLabel = copiedConfiguration.begin()->second.second.second.at(0);
    EXPECT_DOUBLE_EQ(
        copiedWeight,
        copied.operationWeights.at(0)
            .at(1)
            .at(QuantizeDouble(strength))
            .at(GetSerializedFaultOperationLabelTable().at(copiedLabel)));
    localization.SetSampledFaultCount(0);
    const auto [configuration, weight] = localization.SampleCircuit();
    EXPECT_TRUE(configuration.empty());
    EXPECT_EQ(weight, 1.0);
    localization.UpdateNoiseParameter(strength * 1.1, 1);
    EXPECT_TRUE(localization.samplingLocations.empty());
    EXPECT_TRUE(localization.operationSamplingData.empty());
    EXPECT_THROW(localization.SampleCircuit(), std::out_of_range);
  }
}

////////////////////////////////////////////////////////////
/// @brief Call-local reuse preserves per-location log factors across channels, arities, and strengths.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, EventDistributionReuseMatchesIndependentLocationEvaluation) {
  const auto noiseFile = CreateNoiseFile("event_distribution_reuse.json", R"json({
      "useTwoQubitChannels": true,
      "relativePhysicalMetricValues": true,
      "logicalNoise": {"gates": "ALL", "initialization": false, "measurement": false},
      "physicalNoise": [
        {"gateType": "H", "channel": "Depolarizing", "channelInfidelity": 1.0},
        {"gateType": "S", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 1.0}
      ]
    })json");
  Noise noise(noiseFile, {1e-3, 2e-3, 2}, DEFAULT_PHYSICAL_METRIC);
  const auto& labels = GetSerializedFaultOperationLabelIndexMap();
  for (bool relative : {false, true}) {
    TestLocalizationInspectableGateLevel localization;
    localization.ConfigureEventLocations(noise, relative);
    for (double physicalMetric : {1e-3, 2e-3}) {
      const auto& factors = localization.GetEventLogProbabilityData(noise, physicalMetric);
      const auto& schedule = localization.GetEncodedLocalizedSchedule();
      const auto& multipliers = localization.GetEncodedLocalizedMultipliers();
      double expectedIdentityLog = 0.0;
      ASSERT_EQ(factors.faultLogRatios.size(), schedule.size());
      for (std::size_t index = 0; index < schedule.size(); ++index) {
        const auto& [location, channelIndex] = schedule[index];
        const auto& channel = noise.GetChannel(channelIndex)();
        const double value = multipliers[index] * (relative ? physicalMetric : 1.0);
        const double infidelity =
            channel.ResolveChannelInfidelity(value, location.qubits.size(), noise.GetPhysicalMetric());
        const auto& distribution = channel.GetSamplingDistribution(infidelity, location.qubits.size(), 0.0);
        const double identityLog = std::log(distribution.at("I"));
        expectedIdentityLog += identityLog;
        std::unordered_map<std::uint16_t, double> expected;
        for (const auto& [label, probability] : distribution) {
          if (label != "I" && probability > 0.0 && labels.contains(label)) {
            expected[labels.at(label)] = std::log(probability) - identityLog;
          }
        }
        EXPECT_EQ(factors.faultLogRatios[index], expected);
      }
      EXPECT_DOUBLE_EQ(factors.allIdentityLogProbability, expectedIdentityLog);
      EXPECT_EQ(factors.faultLogRatios[0], factors.faultLogRatios[1]);
      EXPECT_NE(factors.faultLogRatios[0], factors.faultLogRatios[2]);
      EXPECT_NE(factors.faultLogRatios[0], factors.faultLogRatios[4]);
      EXPECT_EQ(&factors, &localization.GetEventLogProbabilityData(noise, physicalMetric));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Locations with probability zero or one are counted apart, and the others are grouped by quantized
/// probability lane, with equal lanes sharing a group.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, SamplingProbeGroupsQuantizedProbabilities) {
  const std::int64_t sharedLane = QuantizeDouble(0.2);
  TestLocalizationInspectableGateLevel localization;
  localization.ConfigureFaultLocationProbabilities(
      {0.0,
       1.0,
       RepresentativeDouble(sharedLane),
       RepresentativeDouble(sharedLane),
       RepresentativeDouble(sharedLane + 1),
       0.7});

  EXPECT_EQ(localization.localizedAlwaysNonFaultCount, 1u);
  EXPECT_EQ(localization.localizedAlwaysFaultCount, 1u);
  ASSERT_EQ(localization.localizedEqualFaultProbabilityGroups.size(), 3u);
  ASSERT_EQ(localization.localizedGroupFaultProbabilityLanes.size(), 3u);
  EXPECT_EQ(localization.localizedEqualFaultProbabilityGroups[0].size(), 2u);
  EXPECT_EQ(localization.localizedGroupFaultProbabilityLanes[0], sharedLane);
  EXPECT_EQ(localization.localizedGroupFaultProbabilityLanes[1], sharedLane + 1);
  EXPECT_EQ(localization.localizedGroupFaultProbabilityLanes[2], QuantizeDouble(0.7));
}

////////////////////////////////////////////////////////////
/// @brief Fixed-count sampling tables and samples follow the conditional Bernoulli law: the probability of a set of
/// locations given the fault count.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, FixedCountTablesAndSamplesMatchConditionalBernoulliLaw) {
  const std::vector<std::tuple<std::vector<double>, std::size_t, std::size_t>> cases = {
      {{0.1, 0.3, 0.8}, 1, 40000},
      {{0.1, 0.25, 0.55, 0.8}, 2, 50000},
      {{0.1, 0.2, 0.4, 0.65, 0.85}, 4, 50000},
      {{0.1, 0.1, 0.3, 0.3, 0.8, 0.8}, 2, 50000},
      {{0.1, 0.1, 0.3, 0.3, 0.8, 0.8}, 4, 50000}};

  for (const auto& [probabilities, selectedCount, trialCount] : cases) {
    TestLocalizationInspectableGateLevel localization;
    localization.ConfigureFaultLocationProbabilities(probabilities);
    localization.PrepareFaultLocationSampling(selectedCount);

    const bool sampleFaults = (selectedCount <= probabilities.size() - selectedCount);
    const std::size_t tableDepth = (sampleFaults ? selectedCount : probabilities.size() - selectedCount);
    const auto& groupMasses =
        (sampleFaults ? localization.localizedFaultLocationSamplingState.faultGroupLogMasses
                      : localization.localizedFaultLocationSamplingState.nonFaultGroupLogMasses);
    const auto& suffixMasses =
        (sampleFaults ? localization.localizedFaultLocationSamplingState.faultSuffixLogMasses
                      : localization.localizedFaultLocationSamplingState.nonFaultSuffixLogMasses);

    double maximumTableLogMass = -std::numeric_limits<double>::infinity();
    std::vector<double> firstGroupCandidateMasses;
    const std::size_t maximumFirstGroupSelection =
        std::min(localization.localizedEqualFaultProbabilityGroups.front().size(), tableDepth);
    for (std::size_t firstGroupSelection = 0; firstGroupSelection <= maximumFirstGroupSelection;
         ++firstGroupSelection) {
      const double followingMass = suffixMasses.front()[tableDepth - firstGroupSelection];
      if (std::bit_cast<std::uint64_t>(followingMass) == 0xfff0000000000000ULL) {
        continue;
      }
      const double candidateMass = groupMasses.front()[firstGroupSelection] + followingMass;
      firstGroupCandidateMasses.push_back(candidateMass);
      maximumTableLogMass = std::max(maximumTableLogMass, candidateMass);
    }
    double scaledTableMass = 0.0;
    for (const double candidateMass : firstGroupCandidateMasses) {
      scaledTableMass += std::exp(candidateMass - maximumTableLogMass);
    }
    const double tableLogMass = maximumTableLogMass + std::log(scaledTableMass);

    double enumeratedSelectionMass = 0.0;
    const std::size_t subsetCount = std::size_t{1} << probabilities.size();
    for (std::size_t subset = 0; subset < subsetCount; ++subset) {
      std::size_t subsetSize = 0;
      double subsetMass = 1.0;
      for (std::size_t index = 0; index < probabilities.size(); ++index) {
        if ((subset & (std::size_t{1} << index)) == 0) {
          continue;
        }
        ++subsetSize;
        const double odds = probabilities[index] / (1.0 - probabilities[index]);
        subsetMass *= (sampleFaults ? odds : 1.0 / odds);
      }
      if (subsetSize == tableDepth) {
        enumeratedSelectionMass += subsetMass;
      }
    }
    EXPECT_NEAR(tableLogMass, std::log(enumeratedSelectionMass), LOCALIZATION_TEST_LOG_MASS_TOLERANCE);

    std::unordered_map<std::size_t, double> expectedProbabilities;
    double normalization = 0.0;
    for (std::size_t subset = 0; subset < subsetCount; ++subset) {
      std::size_t subsetSize = 0;
      double probability = 1.0;
      for (std::size_t index = 0; index < probabilities.size(); ++index) {
        const bool selected = ((subset & (std::size_t{1} << index)) != 0);
        subsetSize += (selected ? 1 : 0);
        probability *= (selected ? probabilities[index] : 1.0 - probabilities[index]);
      }
      if (subsetSize == selectedCount) {
        expectedProbabilities[subset] = probability;
        normalization += probability;
      }
    }
    for (auto& [subset, probability] : expectedProbabilities) {
      (void)(subset);
      probability /= normalization;
    }

    std::unordered_map<std::size_t, std::size_t> observedCounts;
    for (std::size_t trial = 0; trial < trialCount; ++trial) {
      const auto sampledLocations = localization.SampleFaultLocations(selectedCount);
      std::size_t subset = 0;
      for (const std::size_t locationIndex : sampledLocations) {
        subset |= std::size_t{1} << locationIndex;
      }
      ++observedCounts[subset];
    }

    for (const auto& [subset, expectedProbability] : expectedProbabilities) {
      const double observedProbability = static_cast<double>(observedCounts[subset]) / trialCount;
      EXPECT_NEAR(observedProbability, expectedProbability, LOCALIZATION_TEST_SUBSET_FREQUENCY_TOLERANCE)
          << "N=" << probabilities.size() << " k=" << selectedCount << " subset=" << subset;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Uniform group selection covers every fixed-size subset without duplicates, including complements.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, UniformLocationSubsetsMatchExactLaw) {
  for (const std::size_t count : {1u, 3u, 5u, 7u}) {
    TestLocalizationInspectableGateLevel localization;
    localization.ConfigureFaultLocationProbabilities(std::vector<double>(8, 0.25));
    localization.PrepareFaultLocationSampling(count);
    std::unordered_map<std::size_t, std::size_t> observed;
    constexpr std::size_t trials = 28000;
    for (std::size_t trial = 0; trial < trials; ++trial) {
      const auto locations = localization.SampleFaultLocations(count);
      ASSERT_EQ(locations.size(), count);
      EXPECT_TRUE(std::is_sorted(locations.begin(), locations.end()));
      EXPECT_EQ(std::adjacent_find(locations.begin(), locations.end()), locations.end());
      std::size_t mask = 0;
      for (const auto location : locations) {
        ASSERT_LT(location, 8u);
        mask |= std::size_t{1} << location;
      }
      ++observed[mask];
    }
    const std::size_t subsetCount = ((count == 1 || count == 7) ? 8 : 56);
    EXPECT_EQ(observed.size(), subsetCount);
    for (const auto& [mask, frequency] : observed) {
      EXPECT_EQ(std::popcount(mask), count);
      EXPECT_NEAR(double(frequency) / trials, 1.0 / subsetCount, LOCALIZATION_TEST_UNIFORM_SUBSET_FREQUENCY_TOLERANCE);
    }
  }
  TestLocalizationInspectableGateLevel sparse;
  sparse.ConfigureFaultLocationProbabilities(std::vector<double>(10000, 0.25));
  sparse.PrepareFaultLocationSampling(50);
  for (std::size_t trial = 0; trial < 100; ++trial) {
    const auto locations = sparse.SampleFaultLocations(50);
    ASSERT_EQ(locations.size(), 50u);
    EXPECT_EQ(std::adjacent_find(locations.begin(), locations.end()), locations.end());
    EXPECT_LT(locations.back(), 10000u);
  }
}

////////////////////////////////////////////////////////////
/// @brief Fixed-count sampling always selects locations with probability one, never selects those with probability
/// zero, and rejects counts the deterministic locations make impossible.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, FixedCountSamplingHandlesDeterministicEndpoints) {
  TestLocalizationInspectableGateLevel localization;
  localization.ConfigureFaultLocationProbabilities({1.0, 0.0, 0.2, 0.2, 0.7});

  EXPECT_THROW(localization.PrepareFaultLocationSampling(0), std::runtime_error);
  localization.SetSampledFaultCount(0);
  EXPECT_THROW(localization.SampleCircuit(), std::runtime_error);
  EXPECT_THROW(localization.PrepareFaultLocationSampling(5), std::runtime_error);

  localization.PrepareFaultLocationSampling(1);
  EXPECT_EQ(localization.SampleFaultLocations(1), std::vector<std::size_t>({0}));

  localization.PrepareFaultLocationSampling(4);
  const auto sampledLocations = localization.SampleFaultLocations(4);
  EXPECT_EQ(sampledLocations.size(), 4u);
  EXPECT_EQ(sampledLocations.front(), 0u);
  EXPECT_EQ(std::find(sampledLocations.begin(), sampledLocations.end(), 1u), sampledLocations.end());
}

////////////////////////////////////////////////////////////
/// @brief Preparing a deeper fault count keeps the tables already built, and a copied localization extends its own
/// tables without changing the original.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, FixedCountSamplingExtendsAndCopiesStateIndependently) {
  TestLocalizationInspectableGateLevel localization;
  localization.ConfigureFaultLocationProbabilities({0.1, 0.2, 0.3, 0.4, 0.6, 0.8});
  localization.PrepareFaultLocationSampling(1);
  const auto originalColumn = localization.localizedFaultLocationSamplingState.faultSuffixLogMasses;

  localization.PrepareFaultLocationSampling(3);
  ASSERT_EQ(localization.localizedFaultLocationSamplingState.preparedFaultDepth, 3u);
  for (std::size_t row = 0; row < originalColumn.size(); ++row) {
    ASSERT_FALSE(originalColumn[row].empty());
    EXPECT_DOUBLE_EQ(
        localization.localizedFaultLocationSamplingState.faultSuffixLogMasses[row][0], originalColumn[row][0]);
    EXPECT_DOUBLE_EQ(
        localization.localizedFaultLocationSamplingState.faultSuffixLogMasses[row][1], originalColumn[row][1]);
  }

  TestLocalizationInspectableGateLevel copiedLocalization = localization;
  copiedLocalization.PrepareFaultLocationSampling(5);
  EXPECT_EQ(localization.localizedFaultLocationSamplingState.preparedNonFaultDepth, 0u);
  EXPECT_EQ(copiedLocalization.localizedFaultLocationSamplingState.preparedNonFaultDepth, 1u);
}

////////////////////////////////////////////////////////////
/// @brief A saved fixed-count sampling cache loads back with the same tables, a truncated cache is rejected and then
/// rewritten, and no cache is written when it is not needed.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, FixedCountSamplingCacheRoundTripsAndRejectsCorruption) {
  const std::filesystem::path cacheFile = testDir / "Tables_test.bin";
  const std::vector<double> probabilities = {0.1, 0.2, 0.4, 0.7};

  TestLocalizationInspectableGateLevel localization;
  localization.ConfigureFaultLocationProbabilities(probabilities);
  localization.localizedFaultLocationSamplingCacheFile = cacheFile;
  localization.PrepareFaultLocationSampling(2);
  ASSERT_TRUE(std::filesystem::exists(cacheFile));

  TestLocalizationInspectableGateLevel loadedLocalization;
  loadedLocalization.ConfigureFaultLocationProbabilities(probabilities);
  LocalizedFaultLocationSamplingState loadedState;
  ASSERT_TRUE(loadedLocalization.LoadLocalizedFaultLocationSamplingCache(cacheFile, loadedState));
  EXPECT_EQ(loadedState.preparedFaultDepth, 2u);
  EXPECT_EQ(loadedState.faultSuffixLogMasses, localization.localizedFaultLocationSamplingState.faultSuffixLogMasses);

  {
    std::ofstream truncatedFile(cacheFile, std::ios::binary | std::ios::trunc);
    truncatedFile << "bad";
  }
  EXPECT_FALSE(loadedLocalization.LoadLocalizedFaultLocationSamplingCache(cacheFile, loadedState));

  loadedLocalization.localizedFaultLocationSamplingCacheFile = cacheFile;
  loadedLocalization.PrepareFaultLocationSampling(2);
  EXPECT_TRUE(loadedLocalization.LoadLocalizedFaultLocationSamplingCache(cacheFile, loadedState));

  const std::filesystem::path unnecessaryCache = testDir / "Tables_one_group.bin";
  TestLocalizationInspectableGateLevel oneGroupLocalization;
  oneGroupLocalization.ConfigureFaultLocationProbabilities({0.2, 0.2, 0.2});
  oneGroupLocalization.localizedFaultLocationSamplingCacheFile = unnecessaryCache;
  oneGroupLocalization.PrepareFaultLocationSampling(1);
  EXPECT_FALSE(std::filesystem::exists(unnecessaryCache));
}

////////////////////////////////////////////////////////////
/// @brief The fault-count distribution is built from the location probabilities resolved for each physical metric.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, FaultDistributionUsesResolvedLocationProbabilities) {
  const std::string noiseFile = CreateNoiseFile(
      "test_fault_distribution_resolved_probabilities.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": false,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 0.01 },
    { "gateType": "I", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 0.04 }
  ]
})json");
  const CircuitLayout layout = {{{"H", {{0}}}, {"I", {{1}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"TwoProbabilityCircuit", layout}};
  const CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}}, "TwoProbabilityCircuit"}}}};
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
  const std::vector<std::string> physicalMetrics = {"ChannelInfidelity(WRST)", "ChannelInfidelity(AVG)"};

  for (const auto& physicalMetric : physicalMetrics) {
    Noise noise(noiseFile, noiseRange, physicalMetric);
    Encoding encoding("None");
    encoding().Initialize(circuitLayouts, initObs, noise, false, false);
    noise.localization().Initialize(encoding, noise);

    const auto faultProbabilities =
        TestLocalizationCollectPerLocationFaultProbabilities(noise.localization(), noise, 1e-3);
    ASSERT_EQ(faultProbabilities.size(), 2u) << physicalMetric;
    ASSERT_TRUE(TestLocalizationFaultProbabilitiesAreHeterogeneous(faultProbabilities)) << physicalMetric;

    const double firstProbability = faultProbabilities[0];
    const double secondProbability = faultProbabilities[1];
    const std::unordered_map<std::size_t, double> expected = {
        {0, (1.0 - firstProbability) * (1.0 - secondProbability)},
        {1, firstProbability * (1.0 - secondProbability) + (1.0 - firstProbability) * secondProbability},
        {2, firstProbability * secondProbability}};
    const auto distribution = noise.localization().CalculateFaultDistribution(noise, 1e-3);

    ASSERT_EQ(distribution.size(), expected.size()) << physicalMetric;
    for (const auto& [faultCount, probability] : distribution) {
      ASSERT_TRUE(expected.contains(faultCount)) << physicalMetric;
      EXPECT_NEAR(probability, expected.at(faultCount), LOCALIZATION_TEST_EXACT_TOLERANCE)
          << physicalMetric << " fault count " << faultCount;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Equal gate and idle probabilities produce a binomial law over the padded locations.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, EqualLocationProbabilitiesMatchBinomialDistribution) {
  const CircuitLayout layout = {{{"H", {{0}}}}, {{"X", {{1}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"EqualProbabilityCircuit", layout}};
  const CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}}, "EqualProbabilityCircuit"}}}};
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
  Noise noise("Depolarizing[GateLevel]", noiseRange, DEFAULT_PHYSICAL_METRIC);
  Encoding encoding("None");
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);

  const auto faultProbabilities =
      TestLocalizationCollectPerLocationFaultProbabilities(noise.localization(), noise, 1e-3);
  ASSERT_EQ(faultProbabilities.size(), 4u);
  for (const double probability : faultProbabilities) {
    ASSERT_NEAR(probability, faultProbabilities[0], LOCALIZATION_TEST_EXACT_TOLERANCE);
  }

  const double faultProbability = faultProbabilities[0];
  const std::unordered_map<std::size_t, double> expected = {
      {0, std::pow(1.0 - faultProbability, 4)},
      {1, 4.0 * faultProbability * std::pow(1.0 - faultProbability, 3)},
      {2, 6.0 * std::pow(faultProbability, 2) * std::pow(1.0 - faultProbability, 2)},
      {3, 4.0 * std::pow(faultProbability, 3) * (1.0 - faultProbability)},
      {4, std::pow(faultProbability, 4)}};
  const auto distribution = noise.localization().CalculateFaultDistribution(noise, 1e-3);

  ASSERT_EQ(distribution.size(), expected.size());
  for (const auto& [faultCount, probability] : distribution) {
    ASSERT_TRUE(expected.contains(faultCount));
    EXPECT_NEAR(probability, expected.at(faultCount), LOCALIZATION_TEST_EXACT_TOLERANCE)
        << "fault count " << faultCount;
  }
}

////////////////////////////////////////////////////////////
/// @brief Noise placement before or after operations changes only which sites carry noise, not the localized
/// probabilities or sampled faults of the shared sites.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, NoisePlacementPartitionsSitesWithoutChangingLocalizationData) {
  const CircuitLayout layout = {
      {{"H", {{0}}}, {"I", {{1}}}},
      {{"CNOT", {{0}, {1}}}},
      {{"RZ", {{0}}}, {"I", {{1}}}},
      {{"MZ", {{0}}}, {"I", {{1}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"MixedPlacementCircuit", layout}};
  const CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "MixedPlacementCircuit"}}}};

  ////////////////////////////////////////////////////////////
  /// @struct PlacementSnapshot
  /// @brief Localized schedule, probabilities, and sampled faults captured for a placement comparison.
  ////////////////////////////////////////////////////////////
  struct PlacementSnapshot {
      ////////////////////////////////////////////////////////////
      /// @brief Localized circuit locations paired with noise-registry channel indices.
      ////////////////////////////////////////////////////////////
      std::vector<std::pair<CircuitLocation, uint8_t>> schedule;

      ////////////////////////////////////////////////////////////
      /// @brief Relative physical-metric multipliers in schedule order.
      ////////////////////////////////////////////////////////////
      std::vector<double> multipliers;

      ////////////////////////////////////////////////////////////
      /// @brief Fault-count/probability pairs at the test physical parameter.
      ////////////////////////////////////////////////////////////
      std::vector<std::pair<std::size_t, double>> distribution;

      ////////////////////////////////////////////////////////////
      /// @brief Resolved pre/post placement for each scheduled location.
      ////////////////////////////////////////////////////////////
      std::vector<NoisePlacement> placements;

      ////////////////////////////////////////////////////////////
      /// @brief Sampled site and label indices in pre/post slots.
      ////////////////////////////////////////////////////////////
      SampledFaultConfiguration sampledFaults;
  };

  const auto BuildSnapshot = [&](NoisePlacement configuredPlacement) {
    Noise noise("Depolarizing[CircuitLevel(1)]", {1e-3, 1e-3, 1}, DEFAULT_PHYSICAL_METRIC, configuredPlacement);
    Encoding encoding("None");
    encoding().Initialize(circuitLayouts, initObs, noise, false, false);
    noise.localization().Initialize(encoding, noise);

    std::vector<NoisePlacement> initializedPlacements;
    for (std::size_t siteIndex = 0; siteIndex < noise.localization().GetEncodedLocalizedSchedule().size();
         ++siteIndex) {
      initializedPlacements.push_back(noise.localization().GetEncodedLocalizedNoisePlacement(siteIndex));
    }

    const std::size_t locationCount = noise.localization().GetFaultLocationCount();
    noise.localization().UpdateNoiseParameter(1e-3, locationCount);
    noise.localization().ConstructNoiseMap(encoding, noise);

    PlacementSnapshot snapshot;
    snapshot.schedule = noise.localization().GetEncodedLocalizedSchedule();
    snapshot.multipliers = noise.localization().GetEncodedLocalizedMultipliers();
    snapshot.distribution = noise.localization().CalculateFaultDistribution(noise, 1e-3);
    for (std::size_t siteIndex = 0; siteIndex < snapshot.schedule.size(); ++siteIndex) {
      const auto resolvedPlacement = noise.localization().GetEncodedLocalizedNoisePlacement(siteIndex);
      snapshot.placements.push_back(resolvedPlacement);
      EXPECT_EQ(resolvedPlacement, initializedPlacements[siteIndex]);

      const auto& [location, channelIndex] = snapshot.schedule[siteIndex];
      (void)(channelIndex);
      if (SINGLE_QUBIT_RESET_PRIMITIVE_TO_PAULI_EIGENSTATE.contains(location.operationType)) {
        EXPECT_EQ(resolvedPlacement, NoisePlacement::AFTER);
      } else if (SINGLE_QUBIT_MEASUREMENT_PRIMITIVE_TO_BASIS.contains(location.operationType)) {
        EXPECT_EQ(resolvedPlacement, NoisePlacement::BEFORE);
      } else {
        EXPECT_EQ(resolvedPlacement, configuredPlacement);
      }

      const auto& [preIdeal, postIdeal] = noise.localization().GetEncodedLocalizedScheduleIndices(location.cycleIndex);
      const auto& expectedSlot = ((resolvedPlacement == NoisePlacement::BEFORE) ? preIdeal : postIdeal);
      const auto& otherSlot = ((resolvedPlacement == NoisePlacement::BEFORE) ? postIdeal : preIdeal);
      EXPECT_NE(std::find(expectedSlot.begin(), expectedSlot.end(), siteIndex), expectedSlot.end());
      EXPECT_EQ(std::find(otherSlot.begin(), otherSlot.end(), siteIndex), otherSlot.end());
    }

    std::tie(snapshot.sampledFaults, std::ignore) = noise.localization().SampleCircuit();
    return snapshot;
  };

  const PlacementSnapshot before = BuildSnapshot(NoisePlacement::BEFORE);
  const PlacementSnapshot after = BuildSnapshot(NoisePlacement::AFTER);
  ASSERT_EQ(before.schedule.size(), after.schedule.size());
  EXPECT_EQ(before.multipliers, after.multipliers);
  ASSERT_EQ(before.distribution.size(), after.distribution.size());
  for (std::size_t index = 0; index < before.schedule.size(); ++index) {
    EXPECT_EQ(before.schedule[index].first.cycleIndex, after.schedule[index].first.cycleIndex);
    EXPECT_EQ(before.schedule[index].first.operationType, after.schedule[index].first.operationType);
    EXPECT_EQ(before.schedule[index].first.qubits, after.schedule[index].first.qubits);
    EXPECT_EQ(before.schedule[index].second, after.schedule[index].second);
  }
  for (std::size_t index = 0; index < before.distribution.size(); ++index) {
    EXPECT_EQ(before.distribution[index].first, after.distribution[index].first);
    EXPECT_NEAR(before.distribution[index].second, after.distribution[index].second, LOCALIZATION_TEST_EXACT_TOLERANCE);
  }

  const auto AssertSampleMatchesPlacement = [](const PlacementSnapshot& snapshot) {
    std::size_t sampledSiteCount = 0;
    for (const auto& [cycleIndex, cycleFaults] : snapshot.sampledFaults) {
      for (const auto siteIndex : cycleFaults.first.first) {
        EXPECT_EQ(snapshot.schedule[siteIndex].first.cycleIndex, cycleIndex);
        EXPECT_EQ(snapshot.placements[siteIndex], NoisePlacement::BEFORE);
        ++sampledSiteCount;
      }
      for (const auto siteIndex : cycleFaults.second.first) {
        EXPECT_EQ(snapshot.schedule[siteIndex].first.cycleIndex, cycleIndex);
        EXPECT_EQ(snapshot.placements[siteIndex], NoisePlacement::AFTER);
        ++sampledSiteCount;
      }
    }
    EXPECT_EQ(sampledSiteCount, snapshot.schedule.size());
  };
  AssertSampleMatchesPlacement(before);
  AssertSampleMatchesPlacement(after);
}

////////////////////////////////////////////////////////////
/// @brief With one- and two-qubit channels, the fault-count distribution treats the two locations as independent
/// with their own probabilities.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, MixedArityFaultDistributionUsesIndependentProbabilities) {
  const CircuitLayout layout = {{{"H", {{0}}}, {"CNOT", {{1}, {2}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {"MixedArityFaultDistributionCircuit", layout}};
  const CircuitConfigurationMap initObs = {
      {PauliEigenstate{},
       {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}, {{2}, 'Z'}}}, "MixedArityFaultDistributionCircuit"}}}};
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
  Noise noise("Depolarizing[GateLevel(1|1|0.5)]", noiseRange, DEFAULT_PHYSICAL_METRIC);
  Encoding encoding("None");
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);

  const auto faultProbabilities =
      TestLocalizationCollectPerLocationFaultProbabilities(noise.localization(), noise, 1e-3);
  ASSERT_EQ(faultProbabilities.size(), 2u);
  ASSERT_TRUE(TestLocalizationFaultProbabilitiesAreHeterogeneous(faultProbabilities));

  const double firstProbability = faultProbabilities[0];
  const double secondProbability = faultProbabilities[1];
  const std::unordered_map<std::size_t, double> expected = {
      {0, (1.0 - firstProbability) * (1.0 - secondProbability)},
      {1, firstProbability * (1.0 - secondProbability) + (1.0 - firstProbability) * secondProbability},
      {2, firstProbability * secondProbability}};
  const auto distribution = noise.localization().CalculateFaultDistribution(noise, 1e-3);

  ASSERT_EQ(distribution.size(), expected.size());
  for (const auto& [faultCount, probability] : distribution) {
    ASSERT_TRUE(expected.contains(faultCount));
    EXPECT_NEAR(probability, expected.at(faultCount), LOCALIZATION_TEST_EXACT_TOLERANCE)
        << "fault count " << faultCount;
  }
}

////////////////////////////////////////////////////////////
/// @brief With one- and two-qubit channels, one-fault sampling picks each location with frequency matching its
/// normalized odds p / (1 - p).
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, MixedArityFixedCountSamplingUsesConditionalOdds) {
  const CircuitLayout layout = {{{"H", {{0}}}, {"CNOT", {{1}, {2}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"MixedArityFixedCountCircuit", layout}};
  const CircuitConfigurationMap initObs = {
      {PauliEigenstate{},
       {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}, {{2}, 'Z'}}}, "MixedArityFixedCountCircuit"}}}};
  Noise noise("Depolarizing[GateLevel(1|1|3)]", std::make_tuple(1e-3, 1e-3, 1), DEFAULT_PHYSICAL_METRIC);
  Encoding encoding("None");
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);

  const auto faultProbabilities =
      TestLocalizationCollectPerLocationFaultProbabilities(noise.localization(), noise, 1e-3);
  ASSERT_EQ(faultProbabilities.size(), 2u);
  ASSERT_TRUE(TestLocalizationFaultProbabilitiesAreHeterogeneous(faultProbabilities));

  noise.localization().UpdateNoiseParameter(1e-3, 1);
  noise.localization().ConstructNoiseMap(encoding, noise);

  const double firstOdds = faultProbabilities[0] / (1.0 - faultProbabilities[0]);
  const double secondOdds = faultProbabilities[1] / (1.0 - faultProbabilities[1]);
  const double expectedFirstProbability = firstOdds / (firstOdds + secondOdds);

  std::size_t firstLocationSelections = 0;
  constexpr std::size_t trialCount = 30000;
  for (std::size_t trial = 0; trial < trialCount; ++trial) {
    const auto [faultConfiguration, trialWeight] = noise.localization().SampleCircuit();
    (void)(trialWeight);
    if (TestLocalizationFirstSampledScheduleIndex(faultConfiguration) == 0) {
      ++firstLocationSelections;
    }
  }

  EXPECT_NEAR(
      static_cast<double>(firstLocationSelections) / trialCount,
      expectedFirstProbability,
      LOCALIZATION_TEST_LOCATION_FREQUENCY_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief None exposes body idles to GateLevel without duplicating CircuitLevel locations.
///
/// This test constructs the same deterministic cached Random circuit under both
/// GateLevel and CircuitLevel localizations. None makes the idle qubit in its second
/// cycle explicit, so both one-qubit localizations must contain six fault locations.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, NoneMaterializesIdleLocationsForGateLevel) {
  const std::string randomConfig = "Brickwork|3|2|920001";
  const auto cachePath = TestLocalizationGetRandomCachePathForLocalizationTest(randomConfig);
  TestLocalizationSaveLocalizationTestRandomCircuit(randomConfig, {{{"H", {{0}, {1}, {2}}}}, {{"CNOT", {{0}, {1}}}}});

  Circuit gateLevelCircuit(
      "Random(" + randomConfig + ")",
      "Depolarizing[GateLevel]",
      std::make_tuple(0.001, 0.001, 1),
      DEFAULT_PHYSICAL_METRIC,
      "None",
      std::vector<std::string>{"Native"},
      "StabilizerState",
      false);
  Circuit circuitLevelCircuit(
      "Random(" + randomConfig + ")",
      "Depolarizing[CircuitLevel]",
      std::make_tuple(0.001, 0.001, 1),
      DEFAULT_PHYSICAL_METRIC,
      "None",
      std::vector<std::string>{"Native"},
      "StabilizerState",
      false);

  const std::size_t gateLevelCount = gateLevelCircuit().noise.localization().GetFaultLocationCount();
  const std::size_t circuitLevelCount = circuitLevelCircuit().noise.localization().GetFaultLocationCount();
  EXPECT_EQ(gateLevelCount, 6U);
  EXPECT_EQ(circuitLevelCount, 6U);

  std::filesystem::remove(cachePath);
}

////////////////////////////////////////////////////////////
/// @brief None + Random: physical-metric-localized fault probabilities are heterogeneous.
///
/// For None encoding on a cached Random circuit with both single- and two-qubit gates,
/// GateLevel(1|10) and CircuitLevel(1|10) assign a lower physical metric to single-qubit locations
/// while retaining the maximum configured physical metric at dedicated
/// two-qubit locations. Per-location fault probabilities should therefore vary across the
/// schedule, with two-qubit sites above single-qubit sites, and differ from the
/// homogeneous GateLevel baseline at the same global channel infidelity.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, NoneRandomCircuitStrengthLocalizedFaultProbabilitiesAreHeterogeneous) {
  const std::string randomConfig = "Unitary|5|930010";
  const CircuitLayout circuitLayout = {
      {{{"H", {{0}, {1}, {2}}}}},
      {{{"CNOT", {{0}, {1}}}, {"H", {{2}}}}},
      {{{"CZ", {{0}, {1}}}}},
  };
  const auto cachePath = TestLocalizationGetRandomCachePathForLocalizationTest(randomConfig);
  const double channelInfidelity = 1e-3;

  const auto gateLevelProbabilities = TestLocalizationCollectNoneRandomCircuitFaultProbabilities(
      randomConfig, circuitLayout, "GateLevel", channelInfidelity);
  const auto gateLevelStrengthProbabilities = TestLocalizationCollectNoneRandomCircuitFaultProbabilities(
      randomConfig, circuitLayout, "GateLevel(1|10)", channelInfidelity);
  const auto circuitLevelStrengthProbabilities = TestLocalizationCollectNoneRandomCircuitFaultProbabilities(
      randomConfig, circuitLayout, "CircuitLevel(1|10)", channelInfidelity);

  ASSERT_GT(gateLevelStrengthProbabilities.size(), 1u);
  ASSERT_GT(circuitLevelStrengthProbabilities.size(), 1u);

  EXPECT_TRUE(TestLocalizationFaultProbabilitiesAreHeterogeneous(gateLevelStrengthProbabilities))
      << "GateLevel(1|10) should yield heterogeneous per-location fault probabilities";
  EXPECT_TRUE(TestLocalizationFaultProbabilitiesAreHeterogeneous(circuitLevelStrengthProbabilities))
      << "CircuitLevel(1|10) should yield heterogeneous per-location fault probabilities";

  EXPECT_FALSE(
      TestLocalizationProbabilityVectorsApproximatelyEqual(gateLevelProbabilities, gateLevelStrengthProbabilities))
      << "GateLevel and GateLevel(1|10) should produce different per-location fault-probability profiles";

  TestLocalizationSaveLocalizationTestRandomCircuit(randomConfig, circuitLayout);
  Circuit gateLevelStrengthCircuit(
      "Random(" + randomConfig + ")",
      "Depolarizing[GateLevel(1|10)]",
      std::make_tuple(channelInfidelity, channelInfidelity, 1),
      DEFAULT_PHYSICAL_METRIC,
      "None",
      std::vector<std::string>{"Native"},
      "StabilizerState",
      false);
  const auto& gateLevelStrengthSchedule = gateLevelStrengthCircuit().noise.localization().GetEncodedLocalizedSchedule();
  const auto& gateLevelStrengthWeights =
      gateLevelStrengthCircuit().noise.localization().GetEncodedLocalizedMultipliers();

  std::vector<double> strengthenedProbabilities;
  std::vector<double> singleQubitBaselineProbabilities;
  for (std::size_t index = 0; index < gateLevelStrengthProbabilities.size(); ++index) {
    const auto& circuitLocation = gateLevelStrengthSchedule[index].first;
    const bool usesDedicatedTwoQubitChannel =
        (gateLevelStrengthCircuit().noise.UseTwoQubitChannels() && circuitLocation.qubits.size() == 2 &&
         TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType));
    if (usesDedicatedTwoQubitChannel) {
      strengthenedProbabilities.push_back(gateLevelStrengthProbabilities[index]);
      EXPECT_NEAR(gateLevelStrengthWeights[index], 1.0, LOCALIZATION_TEST_EXACT_TOLERANCE)
          << "Dedicated two-qubit locations should carry the maximum physical-metric multiplier";
    } else if (circuitLocation.qubits.size() == 1) {
      singleQubitBaselineProbabilities.push_back(gateLevelStrengthProbabilities[index]);
      EXPECT_NEAR(gateLevelStrengthWeights[index], 0.1, LOCALIZATION_TEST_EXACT_TOLERANCE)
          << "Single-qubit locations should carry the max-normalized physical-metric multiplier";
    }
  }

  ASSERT_FALSE(strengthenedProbabilities.empty());
  ASSERT_FALSE(singleQubitBaselineProbabilities.empty());

  const double maxSingleQubitProbability =
      *std::max_element(singleQubitBaselineProbabilities.begin(), singleQubitBaselineProbabilities.end());
  const double minStrengthenedProbability =
      *std::min_element(strengthenedProbabilities.begin(), strengthenedProbabilities.end());
  EXPECT_GT(minStrengthenedProbability, maxSingleQubitProbability)
      << "Two-qubit locations should have higher local fault probability than 0.1x single-qubit locations";

  std::filesystem::remove(cachePath);
}

////////////////////////////////////////////////////////////
/// @brief Unknown and malformed schemes throw std::invalid_argument, the empty scheme is accepted, and accessing a
/// default-constructed Localization throws std::runtime_error; messages are not inspected.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, LocalizationErrorHandling) {
  EXPECT_THROW(
      { Localization invalid("InvalidScheme"); }, std::invalid_argument)
      << "Invalid scheme should throw std::invalid_argument";

  EXPECT_NO_THROW({ Localization empty(""); }) << "Empty scheme should default to CircuitLevel";

  EXPECT_THROW(
      { Localization malformed("CircuitLevel("); }, std::invalid_argument)
      << "Malformed scheme should throw std::invalid_argument";

  EXPECT_THROW(
      { Localization malformed2("CodeCapacity)"); }, std::invalid_argument)
      << "Malformed scheme should throw std::invalid_argument";

  Localization uninitialized;
  EXPECT_THROW(
      {
        auto& base = uninitialized();
        (void)base;
      },
      std::runtime_error)
      << "Uninitialized object should throw std::runtime_error";
}

////////////////////////////////////////////////////////////
/// @brief Very long names and names with special characters are rejected, surrounding whitespace is trimmed, and
/// identifiers are case-sensitive.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, LocalizationEdgeCases) {
  std::string longScheme = "CircuitLevel" + std::string(1000, 'X');
  EXPECT_THROW(
      { Localization longLocalization(longScheme); }, std::invalid_argument)
      << "Very long scheme name should throw exception";

  EXPECT_THROW(
      { Localization special("CircuitLevel@#$%"); }, std::invalid_argument)
      << "Special characters should throw exception";

  // Test with whitespace - should be trimmed by ParseParameterizedIdentifier
  EXPECT_NO_THROW({ Localization whitespace(" CircuitLevel "); }) << "Whitespace should be trimmed";

  // Test with case sensitivity - these should throw because they don't match exactly
  EXPECT_THROW(
      { Localization lowercase("circuitlevel"); }, std::invalid_argument)
      << "Lowercase should throw exception";

  // Test with mixed case - this should work if it matches exactly
  EXPECT_NO_THROW({ Localization mixed("CircuitLevel"); }) << "Exact case should work";
}

////////////////////////////////////////////////////////////
/// @brief LocalizationFile reads its logical selectors and physical rules into the configured channels and flags.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, LocalizationFileParsesLogicalAndPhysicalRules) {
  const std::string noiseFile = CreateNoiseFile(
      "test_localization_file_rules.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": ["H", "CZ"],
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 0.5 }
  ]
})json");

  Localization localization("LocalizationFile(" + noiseFile + ")");
  EXPECT_EQ(
      Localization::ConstructLocalizationIdentifier("LocalizationFile(" + noiseFile + ")"),
      "LocalizationFile(" + noiseFile + ")");

  EXPECT_TRUE(localization().IsNoisyOperation({0, "H", {{0}}}, "Logical"));
  EXPECT_TRUE(localization().IsNoisyOperation({0, "CZ", {{0}, {1}}}, "Logical"));
  EXPECT_FALSE(localization().IsNoisyOperation({0, "RZ", {{0}}}, "Logical"));
  EXPECT_FALSE(localization().IsNoisyOperation({0, "MZ", {{0}}}, "Logical"));
  EXPECT_FALSE(localization().IsNoisyOperation({0, "X", {{0}}}, "Logical"));

  EXPECT_TRUE(localization().IsNoisyOperation({0, "H", {{0}}}, "Encoded"));
  EXPECT_FALSE(localization().IsNoisyOperation({0, "X", {{0}}}, "Encoded"));
}

////////////////////////////////////////////////////////////
/// @brief LocalizationFile assigns the configured channel and absolute infidelity to a measurement location.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, LocalizationFileAssignsExpectedChannelMetadata) {
  const std::string noiseFile = CreateNoiseFile(
      "test_localization_file_assignment.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": false,
  "logicalNoise": {
    "gates": "NONE",
    "initialization": false,
    "measurement": true
  },
  "physicalNoise": [
    { "gateType": "MZ", "channel": "AmplitudeDamping", "channelInfidelity": 0.25 },
    { "gateType": "I", "channel": "Depolarizing(X:1|Y:1|Z:1)", "channelInfidelity": 0.1 }
  ]
})json");

  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Noise noise(noiseFile, noiseRange);
  Encoding encoding("None");
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {"MeasuredCircuit", TestLocalizationBuildSingleOperationLayout("MZ", {{0}})}};
  CircuitConfigurationMap initObs = {{PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "MeasuredCircuit"}}}};
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(1e-3, 1);
  noise.localization().ConstructNoiseMap(encoding, noise);

  const auto& [faultConfiguration, trialWeight] = noise.localization().SampleCircuit();
  (void)(trialWeight);
  ASSERT_EQ(noise.localization().GetFaultLocationCount(), 1);
  ASSERT_EQ(faultConfiguration.size(), 1u);

  const auto& encodedLocalizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& encodedLocalizedMultipliers = noise.localization().GetEncodedLocalizedMultipliers();
  const std::size_t scheduleIndex = TestLocalizationFirstSampledScheduleIndex(faultConfiguration);
  EXPECT_EQ(
      encodedLocalizedSchedule[scheduleIndex].second,
      noise.GetChannelIndex(Channel::ConstructChannelIdentifier("AmplitudeDamping")));
  EXPECT_DOUBLE_EQ(encodedLocalizedMultipliers[scheduleIndex], 0.25);
}

////////////////////////////////////////////////////////////
/// @brief Built-in localizations reject a multi-channel registry.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, BuiltInLocalizationsRequireExactlyOneChannel) {
  const std::string noiseFile = CreateNoiseFile(
      "test_builtin_localization_multiple_channels.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing", "channelInfidelity": 1.0 },
    { "gateType": "I", "channel": "AmplitudeDamping", "channelInfidelity": 1.0 }
  ]
})json");

  Noise noise(noiseFile, {1e-4, 1e-2, 3});
  ASSERT_EQ(noise.GetChannelCount(), 2u);
  Encoding encoding("None");
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {"SingleGate", TestLocalizationBuildSingleOperationLayout("H", {{0}})}};
  const CircuitConfigurationMap initObs = {{PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "SingleGate"}}}};
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);

  std::vector<std::unique_ptr<LocalizationBase>> localizations;
  localizations.push_back(std::make_unique<GateLevel>("0"));
  localizations.push_back(std::make_unique<CircuitLevel>("0"));
  localizations.push_back(std::make_unique<Phenomenological>("0"));
  localizations.push_back(std::make_unique<CodeCapacity>(""));

  for (auto& localization : localizations) {
    try {
      localization->Initialize(encoding, noise);
      FAIL() << localization->GetLocalizationIdentifier();
    } catch (const std::invalid_argument& exception) {
      EXPECT_NE(std::string(exception.what()).find("LocalizationFile"), std::string::npos);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief LocalizationFile applies two-qubit channels to two-qubit gates only when useTwoQubitChannels is true.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, LocalizationFileRespectsTwoQubitChannelToggle) {
  const std::string oneQubitFile = CreateNoiseFile(
      "test_localization_file_two_qubit_off.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "CNOT", "channel": "Depolarizing(X:1|Y:1|Z:1)", "channelInfidelity": 1.0 }
  ]
})json");
  const std::string twoQubitFile = CreateNoiseFile(
      "test_localization_file_two_qubit_on.json",
      R"json({
  "useTwoQubitChannels": true,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "CNOT", "channel": "Depolarizing(X:1|Y:1|Z:1)", "channelInfidelity": 1.0 }
  ]
})json");

  const CircuitLayout cnotLayout = TestLocalizationBuildSingleOperationLayout("CNOT", {{0}, {1}});
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"CnotCircuit", cnotLayout}};
  CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}}, "CnotCircuit"}}}};
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};

  Noise oneQubitNoise(oneQubitFile, noiseRange);
  Encoding oneQubitEncoding("None");
  oneQubitEncoding().Initialize(circuitLayouts, initObs, oneQubitNoise, false, false);
  oneQubitNoise.localization().Initialize(oneQubitEncoding, oneQubitNoise);
  EXPECT_EQ(oneQubitNoise.localization().GetFaultLocationCount(), 2);

  Noise twoQubitNoise(twoQubitFile, noiseRange);
  Encoding twoQubitEncoding("None");
  twoQubitEncoding().Initialize(circuitLayouts, initObs, twoQubitNoise, false, false);
  twoQubitNoise.localization().Initialize(twoQubitEncoding, twoQubitNoise);
  EXPECT_EQ(twoQubitNoise.localization().GetFaultLocationCount(), 1);
}

////////////////////////////////////////////////////////////
/// @brief LocalizationFile sampling follows the refreshed fault probabilities after noise-parameter updates.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, LocalizationFileSamplingRefreshesWithNoiseParameter) {
  const std::string noiseFile = CreateNoiseFile(
      "test_localization_file_sampling_refresh.json",
      R"json({
  "useTwoQubitChannels": true,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 1.0 },
    { "gateType": "I", "channel": "AmplitudeDamping", "channelInfidelity": 1.0 }
  ]
})json");

  const CircuitLayout layout = {{{"H", {{0}}}, {"I", {{1}}}}};
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"TwoLocationCircuit", layout}};
  CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}}, "TwoLocationCircuit"}}}};
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Noise noise(noiseFile, noiseRange);
  Encoding encoding("None");
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);

  auto EstimateSelectionProbability = [&](double noiseParameter) -> double {
    noise.localization().UpdateNoiseParameter(noiseParameter, 1);
    noise.localization().ConstructNoiseMap(encoding, noise);

    const std::size_t numTrials = 8000;
    int hSelections = 0;
    for (std::size_t trial = 0; trial < numTrials; ++trial) {
      const auto& [faultConfiguration, trialWeight] = noise.localization().SampleCircuit();
      (void)(trialWeight);
      if (faultConfiguration.empty()) {
        return 0.0;
      }
      const auto& encodedLocalizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
      const auto& sampledLocation =
          encodedLocalizedSchedule.at(TestLocalizationFirstSampledScheduleIndex(faultConfiguration)).first;
      if (sampledLocation.operationType == "H") {
        ++hSelections;
      }
    }
    return static_cast<double>(hSelections) / numTrials;
  };

  auto ExpectedSelectionProbability = [&](double noiseParameter) {
    const auto& depolarizingChannel =
        noise.GetChannel(noise.GetChannelIndex(Channel::ConstructChannelIdentifier("Depolarizing(X:1|Y:0|Z:0)")));
    const auto& amplitudeChannel =
        noise.GetChannel(noise.GetChannelIndex(Channel::ConstructChannelIdentifier("AmplitudeDamping")));
    const double pH = 1.0 - depolarizingChannel().GetSamplingDistribution(noiseParameter, 1).at("I");
    const double pI = 1.0 - amplitudeChannel().GetSamplingDistribution(noiseParameter, 1).at("I");
    const double hOdds = pH / (1.0 - pH);
    const double iOdds = pI / (1.0 - pI);
    return hOdds / (hOdds + iOdds);
  };

  const double lowNoise = 1e-3;
  const double highNoise = 1e-2;
  const double empiricalLow = EstimateSelectionProbability(lowNoise);
  const double empiricalHigh = EstimateSelectionProbability(highNoise);
  const double expectedLow = ExpectedSelectionProbability(lowNoise);
  const double expectedHigh = ExpectedSelectionProbability(highNoise);

  EXPECT_NEAR(empiricalLow, expectedLow, LOCALIZATION_TEST_SAMPLED_RATE_TOLERANCE);
  EXPECT_NEAR(empiricalHigh, expectedHigh, LOCALIZATION_TEST_SAMPLED_RATE_TOLERANCE);
  EXPECT_GT(std::abs(expectedHigh - expectedLow), LOCALIZATION_TEST_DISTINCT_VALUE_THRESHOLD);
}

////////////////////////////////////////////////////////////
/// @brief Sampled fault metadata keeps each location aligned with its channel and configured infidelity.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, LocalizationFileSampledMetadataAlignment) {
  const std::string noiseFile = CreateNoiseFile(
      "test_localization_file_metadata_alignment.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": false,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 0.75 },
    { "gateType": "I", "channel": "AmplitudeDamping", "channelInfidelity": 0.2 }
  ]
})json");

  const CircuitLayout layout = {{{"H", {{0}}}, {"I", {{1}}}}};
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"TwoLocationCircuit", layout}};
  CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}}, "TwoLocationCircuit"}}}};
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Noise noise(noiseFile, noiseRange);
  Encoding encoding("None");
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(1e-3, 1);
  noise.localization().ConstructNoiseMap(encoding, noise);

  const uint8_t expectedHChannel =
      noise.GetChannelIndex(Channel::ConstructChannelIdentifier("Depolarizing(X:1|Y:0|Z:0)"));
  const uint8_t expectedIChannel = noise.GetChannelIndex(Channel::ConstructChannelIdentifier("AmplitudeDamping"));

  bool sawH = false;
  bool sawI = false;
  const std::size_t numTrials = 4000;
  for (std::size_t trial = 0; trial < numTrials; ++trial) {
    const auto& [faultConfiguration, trialWeight] = noise.localization().SampleCircuit();
    (void)(trialWeight);
    ASSERT_FALSE(faultConfiguration.empty());
    const auto& encodedLocalizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
    const auto& encodedLocalizedMultipliers = noise.localization().GetEncodedLocalizedMultipliers();
    const std::size_t scheduleIndex = TestLocalizationFirstSampledScheduleIndex(faultConfiguration);
    const auto& sampledLocation = encodedLocalizedSchedule[scheduleIndex].first;
    const uint8_t sampledChannel = encodedLocalizedSchedule[scheduleIndex].second;
    const double sampledInfidelity = encodedLocalizedMultipliers[scheduleIndex];
    if (sampledLocation.operationType == "H") {
      sawH = true;
      EXPECT_EQ(sampledChannel, expectedHChannel);
      EXPECT_DOUBLE_EQ(sampledInfidelity, 0.75);
    } else if (sampledLocation.operationType == "I") {
      sawI = true;
      EXPECT_EQ(sampledChannel, expectedIChannel);
      EXPECT_DOUBLE_EQ(sampledInfidelity, 0.2);
    } else {
      FAIL() << "Unexpected sampled operation type: " << sampledLocation.operationType;
    }
  }

  EXPECT_TRUE(sawH);
  EXPECT_TRUE(sawI);
}

////////////////////////////////////////////////////////////
/// @brief LocalizationFile rejects malformed logical-noise selectors.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, LocalizationFileRejectsMalformedLogicalNoiseSelectors) {
  const std::string invalidTypeFile = CreateNoiseFile(
      "test_localization_file_invalid_logical_type.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": 5,
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing", "channelInfidelity": 0.5 }
  ]
})json");
  const std::string invalidBooleanFile = CreateNoiseFile(
      "test_localization_file_invalid_boolean.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": "NONE",
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing", "channelInfidelity": 0.5 }
  ]
})json");
  const std::string invalidGateFile = CreateNoiseFile(
      "test_localization_file_invalid_gate.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": ["H", "NOT_A_GATE"],
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing", "channelInfidelity": 0.5 }
  ]
})json");

  EXPECT_THROW(
      {
        Localization localization("LocalizationFile(" + invalidTypeFile + ")");
        (void)(localization);
      },
      std::invalid_argument);
  EXPECT_THROW(
      {
        Localization localization("LocalizationFile(" + invalidBooleanFile + ")");
        (void)(localization);
      },
      std::invalid_argument);
  EXPECT_THROW(
      {
        Localization localization("LocalizationFile(" + invalidGateFile + ")");
        (void)(localization);
      },
      std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief LocalizationFile rejects non-boolean top-level flags with its own message.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, LocalizationFileRejectsNonBooleanFlags) {
  const std::string twoQubitFlagFile = CreateNoiseFile(
      "test_localization_file_string_two_qubit_flag.json",
      R"json({
  "useTwoQubitChannels": "yes",
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing", "channelInfidelity": 0.5 }
  ]
})json");
  const std::string relativeFlagFile = CreateNoiseFile(
      "test_localization_file_numeric_relative_flag.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": 1,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing", "channelInfidelity": 0.5 }
  ]
})json");

  for (const auto& [file, flag] : std::vector<std::pair<std::string, std::string>>{
           {twoQubitFlagFile, "useTwoQubitChannels"}, {relativeFlagFile, "relativePhysicalMetricValues"}}) {
    SCOPED_TRACE(flag);
    try {
      Localization localization("LocalizationFile(" + file + ")");
      (void)(localization);
      FAIL() << "Expected a non-boolean " << flag << " to be rejected";
    } catch (const std::invalid_argument& error) {
      EXPECT_NE(std::string(error.what()).find(flag + " must be a boolean"), std::string::npos) << error.what();
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief LocalizationFile rejects duplicate and invalid physical rules.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, LocalizationFileRejectsInvalidPhysicalRules) {
  const std::string duplicateGateFile = CreateNoiseFile(
      "test_localization_file_duplicate_gate.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing", "channelInfidelity": 0.5 },
    { "gateType": "H", "channel": "AmplitudeDamping", "channelInfidelity": 0.25 }
  ]
})json");
  const std::string invalidPhysicalGateFile = CreateNoiseFile(
      "test_localization_file_invalid_physical_gate.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "NOT_A_GATE", "channel": "Depolarizing", "channelInfidelity": 0.5 }
  ]
})json");

  EXPECT_THROW(
      {
        Localization localization("LocalizationFile(" + duplicateGateFile + ")");
        (void)(localization);
      },
      std::invalid_argument);
  EXPECT_THROW(
      {
        Localization localization("LocalizationFile(" + invalidPhysicalGateFile + ")");
        (void)(localization);
      },
      std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Per-location, per-channel model equality: same global scale matches in heterogeneous file localization.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, LocalizedChannelSamplingModelsEqualHeterogeneousSameGlobalParameter) {
  const std::string noiseFile = CreateNoiseFile(
      "test_localized_equiv_hetero_same.json",
      R"json({
  "useTwoQubitChannels": true,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 1.0 },
    { "gateType": "I", "channel": "AmplitudeDamping", "channelInfidelity": 1.0 }
  ]
})json");

  const CircuitLayout layout = {{{"H", {{0}}}, {"I", {{1}}}}};
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"HeteroTwoLocCircuit", layout}};
  CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}}, "HeteroTwoLocCircuit"}}}};
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Noise noise(noiseFile, noiseRange);
  Encoding encoding("None");
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);

  const double p = 1e-3;
  EXPECT_TRUE(
      noise.localization().CheckLocalizedSamplingDistributionEquality(noise, p, p, LOCALIZATION_TEST_EXACT_TOLERANCE));
}

////////////////////////////////////////////////////////////
/// @brief Different global scales fail the equality check for a file localization mixing a bit-flip and an
/// amplitude-damping channel.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, LocalizedChannelSamplingModelsRejectDifferentHeterogeneousParameters) {
  const std::string noiseFile = CreateNoiseFile(
      "test_localized_equiv_hetero_diff.json",
      R"json({
  "useTwoQubitChannels": true,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 1.0 },
    { "gateType": "I", "channel": "AmplitudeDamping", "channelInfidelity": 1.0 }
  ]
})json");

  const CircuitLayout layout = {{{"H", {{0}}}, {"I", {{1}}}}};
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"HeteroTwoLocCircuit2", layout}};
  CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}}, "HeteroTwoLocCircuit2"}}}};
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Noise noise(noiseFile, noiseRange);
  Encoding encoding("None");
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);

  EXPECT_FALSE(noise.localization().CheckLocalizedSamplingDistributionEquality(
      noise, 1e-3, 1e-2, LOCALIZATION_TEST_EXACT_TOLERANCE));
}

////////////////////////////////////////////////////////////
/// @brief Equal conditional operations are insufficient when location fault odds scale differently.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, LocalizedChannelSamplingModelsRejectNonproportionalFaultOdds) {
  const std::string noiseFile = CreateNoiseFile(
      "test_localized_equiv_nonproportional_odds.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 1.0 },
    { "gateType": "I", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 0.5 }
  ]
})json");

  const CircuitLayout layout = {{{"H", {{0}}}, {"I", {{1}}}}};
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"NonproportionalOddsCircuit", layout}};
  CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}}, "NonproportionalOddsCircuit"}}}};
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Noise noise(noiseFile, noiseRange);
  Encoding encoding("None");
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);

  EXPECT_FALSE(noise.localization().CheckLocalizedSamplingDistributionEquality(
      noise, 1e-3, 1e-2, LOCALIZATION_TEST_EXACT_TOLERANCE));
}

////////////////////////////////////////////////////////////
/// @brief A common odds multiplier preserves the fixed-count law at different parameters.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, LocalizedChannelSamplingModelsAcceptCommonFaultOddsRatio) {
  const std::string noiseFile = CreateNoiseFile(
      "test_localized_equiv_common_odds.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 1.0 },
    { "gateType": "I", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 1.0 }
  ]
})json");

  const CircuitLayout layout = {{{"H", {{0}}}, {"I", {{1}}}}};
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"CommonOddsCircuit", layout}};
  CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}}, "CommonOddsCircuit"}}}};
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Noise noise(noiseFile, noiseRange);
  Encoding encoding("None");
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);

  EXPECT_TRUE(noise.localization().CheckLocalizedSamplingDistributionEquality(
      noise, 1e-3, 1e-2, LOCALIZATION_TEST_EXACT_TOLERANCE));
}

////////////////////////////////////////////////////////////
/// @brief Identical parameters agree across mixed channels, arities, and localization multipliers.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, LocalizedChannelSamplingModelsEqualMixedAritySameParameter) {
  const std::string noiseFile = CreateNoiseFile(
      "test_localized_equiv_mixed_arity.json",
      R"json({
  "useTwoQubitChannels": true,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 0.5 },
    { "gateType": "CNOT", "channel": "Depolarizing(X:1|Y:1|Z:1)", "channelInfidelity": 1.0 }
  ]
})json");

  const CircuitLayout layout = {{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}};
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"MixedArityEqualityCircuit", layout}};
  CircuitConfigurationMap initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}}, "MixedArityEqualityCircuit"}}}};
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Noise noise(noiseFile, noiseRange);
  Encoding encoding("None");
  encoding().Initialize(circuitLayouts, initObs, noise, false, false);
  noise.localization().Initialize(encoding, noise);

  EXPECT_TRUE(noise.localization().CheckLocalizedSamplingDistributionEquality(
      noise, 1e-3, 1e-3, LOCALIZATION_TEST_EXACT_TOLERANCE));
}

////////////////////////////////////////////////////////////
/// @brief The supported composed-Pauli example retains every k=5 class, including the low-probability tail.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, ImportEnvelopePreservesComposedPauliTargetLaw) {
  Noise noise(
      "ScaledComposition(1|Depolarizing(X:1)|2|Depolarizing(Z:1))[GateLevel]",
      {0.001, 0.002, 3},
      DEFAULT_PHYSICAL_METRIC);
  Encoding encoding("None");
  CircuitLayout layout(1000, {{"I", {{0}}}});
  const std::unordered_map<std::string, CircuitLayout> layouts = {{"ImportPauli", layout}};
  const CircuitConfigurationMap observables = {
      {PauliEigenstate{{{0}, {'Z', false}}}, {{PauliOperator{false, {{{0}, 'Z'}}}, "ImportPauli"}}}};
  encoding().Initialize(layouts, observables, noise, false, false);
  auto& localization = noise.localization();
  localization.Initialize(encoding, noise);
  const auto references = localization.CalculateNoiseParameters(noise, encoding, 0.85);
  ASSERT_EQ(references.size(), 1U);
  const double reference = references.front();
  const double target = 0.001;
  auto& channel = noise.GetChannel(0)();
  const auto Distribution = [&](double value) {
    return channel.GetSamplingDistribution(channel.ResolveChannelInfidelity(value, 1, noise.GetPhysicalMetric()), 1);
  };
  const auto pr = Distribution(reference);
  const auto pt = Distribution(target);
  const auto& labels = GetSerializedFaultOperationLabelIndexMap();
  for (std::size_t k : {0U, 1U, 5U, 1000U}) {
    double maximumFaultRatio = -std::numeric_limits<double>::infinity();
    for (const auto& label : {"X", "Y", "Z"}) {
      maximumFaultRatio = std::max(maximumFaultRatio, std::log(pt.at(label) / pr.at(label)));
    }
    const double expected = (1000 - k) * std::log(pt.at("I") / pr.at("I")) + k * maximumFaultRatio;
    EXPECT_NEAR(
        localization.GetImportLogEnvelope(noise, reference, target, k),
        expected,
        LOCALIZATION_TEST_ENVELOPE_EXPECTATION_TOLERANCE);
    EXPECT_NEAR(localization.GetImportLogEnvelope(noise, target, target, k), 0.0, LOCALIZATION_TEST_EXACT_TOLERANCE);
  }
  const double bound = localization.GetImportLogEnvelope(noise, reference, target, 5);
  double retainedMass = 0.0;
  double targetMass = 0.0;
  double acceptedFailure = 0.0;
  double targetFailure = 0.0;
  for (std::size_t x = 0; x <= 5; ++x) {
    for (std::size_t y = 0; y <= 5 - x; ++y) {
      const std::size_t z = 5 - x - y;
      const double multiplicity =
          std::tgamma(6.0) / (std::tgamma(x + 1.0) * std::tgamma(y + 1.0) * std::tgamma(z + 1.0));
      const auto Mass = [&](const auto& p) {
        return multiplicity * std::pow(p.at("X") / (1.0 - p.at("I")), x) * std::pow(p.at("Y") / (1.0 - p.at("I")), y) *
            std::pow(p.at("Z") / (1.0 - p.at("I")), z);
      };
      TrialData trial{};
      SampledFaultConfiguration configuration;
      for (std::size_t index = 0; index < 5; ++index) {
        configuration[index].second.first.push_back(index);
        configuration[index].second.second.push_back(labels.at((index < x) ? "X" : (index < x + y) ? "Y" : "Z"));
      }
      trial.SetFaultConfiguration(configuration);
      const double ratio = localization.GetEventLogProbability(noise, target, trial) -
          localization.GetEventLogProbability(noise, reference, trial);
      EXPECT_LE(ratio, bound + LOCALIZATION_TEST_ENVELOPE_TOLERANCE);
      const double retained = Mass(pr) * std::exp(ratio - bound);
      retainedMass += retained;
      targetMass += Mass(pt);
      acceptedFailure += retained * ((x + y) % 2);
      targetFailure += Mass(pt) * ((x + y) % 2);
      if (x == 5) {
        EXPECT_NEAR(Mass(pt), 0.00408784635264452, LOCALIZATION_TEST_ENVELOPE_TOLERANCE);
        EXPECT_NEAR(ratio, bound, LOCALIZATION_TEST_ENVELOPE_TOLERANCE);
      }
    }
  }
  EXPECT_NEAR(targetMass, 1.0, LOCALIZATION_TEST_EXACT_TOLERANCE);
  double maximumConditionalRatio = 0.0;
  for (const auto& label : {"X", "Y", "Z"}) {
    maximumConditionalRatio =
        std::max(maximumConditionalRatio, (pt.at(label) / (1.0 - pt.at("I"))) / (pr.at(label) / (1.0 - pr.at("I"))));
  }
  EXPECT_NEAR(retainedMass, std::pow(maximumConditionalRatio, -5.0), LOCALIZATION_TEST_ENVELOPE_EXPECTATION_TOLERANCE);
  EXPECT_NEAR(acceptedFailure / retainedMass, targetFailure, LOCALIZATION_TEST_EXACT_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Target weights (quasi-probability coefficient over sampling probability) reproduce enumeration for the
/// supported heterogeneous coherent/Pauli circuit.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, ImportedMixedChannelWeightsMatchTargetEnumeration) {
  const auto filename = WriteTestNoiseConfigFile("import_mixed_weights.json", R"json({
    "useTwoQubitChannels":false,"relativePhysicalMetricValues":true,
    "logicalNoise":{"gates":"ALL","initialization":false,"measurement":false},
    "physicalNoise":[
      {"gateType":"X","channel":"Unitary(Z)","channelInfidelity":1},
      {"gateType":"I","channel":"Depolarizing(Z:1)","channelInfidelity":20}]
  })json");
  const double low = std::pow(std::sin(0.05), 2), high = std::pow(std::sin(0.055), 2);
  Noise noise(filename, {low, high, 3}, DEFAULT_PHYSICAL_METRIC);
  Encoding encoding("None");
  const std::unordered_map<std::string, CircuitLayout> layouts = {{"ImportMixed", {{{"X", {{0}}}}, {{"I", {{0}}}}}}};
  const CircuitConfigurationMap observables = {
      {PauliEigenstate{{{0}, {'X', false}}}, {{PauliOperator{false, {{{0}, 'X'}}}, "ImportMixed"}}}};
  encoding().Initialize(layouts, observables, noise, false, false);
  auto& localization = noise.localization();
  localization.Initialize(encoding, noise);
  const auto references = localization.CalculateNoiseParameters(noise, encoding, 0.85);
  ASSERT_EQ(references.size(), 1U);
  const double reference = references.front();
  localization.UpdateNoiseParameter(reference, 1);
  localization.ConstructNoiseMap(encoding, noise);
  const auto sites = localization.GetEncodedLocalizedSchedule();
  const auto multipliers = localization.GetEncodedLocalizedMultipliers();
  ASSERT_EQ(sites.size(), 2U);
  const auto& labels = GetSerializedFaultOperationLabelIndexMap();
  for (double target : {low, high}) {
    std::vector<std::unordered_map<std::string, double>> probabilities;
    std::vector<std::unordered_map<std::string, double>> coefficients;
    double maximum = 0.0;
    for (std::size_t i = 0; i < sites.size(); ++i) {
      auto& channel = noise.GetChannel(sites[i].second)();
      const double value = channel.ResolveChannelInfidelity(target * multipliers[i], 1, noise.GetPhysicalMetric());
      probabilities.push_back(channel.GetSamplingDistribution(value, 1));
      coefficients.push_back(channel.GetQuasiDistribution(value, 1));
      for (const auto& [label, p] : probabilities.back()) {
        if (label != "I" && p > 0) {
          maximum = std::max(maximum, std::abs(coefficients.back().at(label) / p));
        }
      }
    }
    EXPECT_NEAR(
        localization.GetTrialWeightDenormalizationFactor(noise, target, 1), maximum, LOCALIZATION_TEST_EXACT_TOLERANCE);
    EXPECT_FALSE(localization.CheckLocalizedNormalizedWeightEquality(
        noise, reference, target, LOCALIZATION_TEST_EXACT_TOLERANCE));
    const double pk = (1 - probabilities[0].at("I")) * probabilities[1].at("I") +
        (1 - probabilities[1].at("I")) * probabilities[0].at("I");
    double numerator = 0.0;
    double denominator = 0.0;
    double expected = 0.0;
    double oldNumerator = 0.0;
    double oldDenominator = 0.0;
    std::vector<TrialData> savedTrials;
    for (std::size_t i = 0; i < sites.size(); ++i) {
      for (const auto& [label, p] : probabilities[i]) {
        if (label == "I" || p == 0.0) {
          continue;
        }
        TrialData trial{};
        SampledFaultConfiguration configuration;
        configuration[i].second = {{i}, {labels.at(label)}};
        trial.SetFaultConfiguration(configuration);
        const double weight = localization.GetNormalizedTrialWeight(noise, target, trial);
        EXPECT_NEAR(weight * maximum, coefficients[i].at(label) / p, LOCALIZATION_TEST_EXACT_TOLERANCE);
        const double mass = p * probabilities[1 - i].at("I") / pk;
        const double expectation = 0.5 * (1.0 + GetStabilizerChannelPTMs(1).at(label)(1, 1));
        numerator += mass * weight * expectation;
        denominator += mass * weight;
        expected += mass * coefficients[i].at(label) / p * expectation;
        const double oldWeight = localization.GetNormalizedTrialWeight(noise, reference, trial);
        oldNumerator += mass * oldWeight * expectation;
        oldDenominator += mass * oldWeight;
        trial.trialWeight = oldWeight;
        trial.trialExpectation = expectation;
        savedTrials.push_back(trial);
      }
    }
    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    WriteCompressedTrialDataBatch(stream, savedTrials);
    stream.seekg(0);
    std::vector<TrialData> restored;
    ASSERT_TRUE(ReadCompressedTrialDataBatch(stream, restored));
    std::vector<double> expectations;
    std::vector<double> referenceLogs;
    std::vector<double> targetLogs;
    std::vector<double> targetWeights;
    std::vector<std::uint8_t> accepted;
    for (auto& restoredTrial : restored) {
      std::vector<TrialData> batch = {restoredTrial};
      AppendImportTrialBatch(
          batch,
          2,
          {reference, target},
          reference,
          localization,
          noise,
          expectations,
          accepted,
          referenceLogs,
          targetLogs,
          targetWeights);
      EXPECT_TRUE(batch.empty());
    }
    ASSERT_EQ(targetWeights.size(), 2 * savedTrials.size());
    for (std::size_t row = 0; row < savedTrials.size(); ++row) {
      EXPECT_DOUBLE_EQ(expectations[row], savedTrials[row].trialExpectation);
      EXPECT_NEAR(targetWeights[2 * row], savedTrials[row].trialWeight, LOCALIZATION_TEST_EXACT_TOLERANCE);
      EXPECT_NEAR(
          targetWeights[2 * row + 1],
          localization.GetNormalizedTrialWeight(noise, target, savedTrials[row]),
          LOCALIZATION_TEST_EXACT_TOLERANCE);
    }
    std::vector<RejectedTrialData> rejected = {{savedTrials.front().trialFaultConfiguration.front(), 0}};
    AppendImportRejectedConfigurationBatch(
        rejected,
        2,
        {reference, target},
        reference,
        localization,
        noise,
        expectations,
        accepted,
        referenceLogs,
        targetLogs,
        targetWeights);
    EXPECT_EQ(accepted.back(), 0);
    EXPECT_DOUBLE_EQ(targetWeights[targetWeights.size() - 1], 0.0);
    EXPECT_DOUBLE_EQ(targetWeights[targetWeights.size() - 2], 0.0);
    EXPECT_NEAR(numerator * maximum, expected, LOCALIZATION_TEST_EXACT_TOLERANCE);
    EXPECT_NEAR(numerator / denominator, expected, LOCALIZATION_TEST_EXACT_TOLERANCE);
    EXPECT_GT(std::abs(oldNumerator / oldDenominator - expected), LOCALIZATION_TEST_DISTINCT_VALUE_THRESHOLD);
    EXPECT_DOUBLE_EQ(std::get<0>(localization.GetNoiseParameter()), reference);
  }
  EXPECT_TRUE(localization.CheckLocalizedNormalizedWeightEquality(
      noise, reference, reference, LOCALIZATION_TEST_EXACT_TOLERANCE));
  for (std::size_t k : {0U, 1U, 2U}) {
    EXPECT_NEAR(
        localization.GetTrialWeightDenormalizationFactor(noise, reference, k),
        localization.GetTrialWeightDenormalizationFactor(k),
        LOCALIZATION_TEST_EXACT_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief Certified low-noise damping support supports one reference for either or both arities.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, ApproximateDampingReusesOneReferenceAcrossWeakNoiseTargets) {
  for (const std::string scheme : {"GateLevel(1)", "GateLevel(1|1|0)", "GateLevel(1|0|1)"}) {
    SCOPED_TRACE(scheme);
    Circuit circuit(
        "Memory(+Z)",
        "AmplitudeDamping[" + scheme + "]",
        {1e-9, 1e-2, 9},
        "ChannelInfidelity(WRST)",
        "SteaneCode",
        {"Native"},
        "StabilizerState",
        true,
        NoisePlacement::AFTER,
        0.1);
    const auto& localization = circuit().noise.localization();
    const auto references = localization.CalculateNoiseParameters(circuit().noise, circuit().encoding, 0.85);
    ASSERT_EQ(references.size(), 1U);
    const double reference = references.front();
    const auto [lower, upper] = localization.GetCoveredRange(reference);
    EXPECT_LE(lower, LOCALIZATION_TEST_COVERED_LOWER_BOUND);
    EXPECT_GE(upper, LOCALIZATION_TEST_COVERED_UPPER_BOUND);
    const auto FaultMass = [&](double parameter) {
      for (const auto& [count, probability] : localization.CalculateFaultDistribution(circuit().noise, parameter)) {
        if (count == 2) {
          return probability;
        }
      }
      return 0.0;
    };
    const double referenceMass = FaultMass(reference);
    ASSERT_GT(referenceMass, 0.0);
    for (double target : {1e-9, 1.0193734859388716e-9, 1.7782794100388792e-9, 5.1e-6, 1e-5, 2e-5, 1e-3, 1e-2}) {
      SCOPED_TRACE(target);
      const double targetMass = FaultMass(target);
      ASSERT_GT(targetMass, 0.0);
      const double conditionalLogEnvelope = localization.GetImportLogEnvelope(circuit().noise, reference, target, 2) +
          std::log(referenceMass) - std::log(targetMass);
      EXPECT_GE(
          std::exp(-conditionalLogEnvelope),
          LOCALIZATION_TEST_MINIMUM_ACCEPTANCE - LOCALIZATION_TEST_ACCEPTANCE_ROUNDING_TOLERANCE);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A random unitary retains a valid finite target cover with bounded reference count.
////////////////////////////////////////////////////////////
TEST_F(LocalizationTest, RandomUnitaryReferencePlanningCoversRequestedTargets) {
  for (const std::string scheme : {"GateLevel(1)", "GateLevel(1|1|0)"}) {
    SCOPED_TRACE(scheme);
    Circuit circuit(
        "Memory(+Z)",
        "Unitary(930101)[" + scheme + "]",
        {1e-9, 1e-2, 9},
        "ChannelInfidelity(WRST)",
        "SteaneCode",
        {"Native"},
        "StabilizerState",
        true,
        NoisePlacement::AFTER,
        0.0);
    const auto& localization = circuit().noise.localization();
    const auto references = localization.CalculateNoiseParameters(circuit().noise, circuit().encoding, 0.85);
    ASSERT_FALSE(references.empty());
    EXPECT_LE(references.size(), 9u);
    const auto Acceptance = [&](double reference, double target) {
      std::size_t faultCount = 0;
      double targetMass = 0.0;
      double referenceMass = 0.0;
      for (const auto& [count, mass] : localization.CalculateFaultDistribution(circuit().noise, target)) {
        if (count >= 2) {
          faultCount = count;
          targetMass = mass;
          break;
        }
      }
      for (const auto& [count, mass] : localization.CalculateFaultDistribution(circuit().noise, reference)) {
        if (count == faultCount) {
          referenceMass = mass;
        }
      }
      if (!(targetMass > 0.0 && referenceMass > 0.0)) {
        return 0.0;
      }
      try {
        const double logEnvelope = localization.GetImportLogEnvelope(circuit().noise, reference, target, faultCount) +
            std::log(referenceMass) - std::log(targetMass);
        return std::min(1.0, std::exp(-logEnvelope));
      } catch (const std::runtime_error&) {
        return 0.0;
      }
    };
    for (const double target : GenerateRange(1e-9, 1e-2, 9, true)) {
      double bestAcceptance = 0.0;
      for (const double reference : references) {
        bestAcceptance = std::max(bestAcceptance, Acceptance(reference, target));
      }
      EXPECT_GE(bestAcceptance, LOCALIZATION_TEST_MINIMUM_ACCEPTANCE - LOCALIZATION_TEST_ACCEPTANCE_ROUNDING_TOLERANCE)
          << target;
    }
    for (const double reference : references) {
      const auto [lower, upper] = localization.GetCoveredRange(reference);
      const double first = std::max(1e-9, lower), last = std::min(1e-2, upper);
      if (first > last) {
        continue;
      }
      auto probes = GenerateRange(first, last, 11, true);
      probes.insert(probes.end(), {first, last});
      for (const double target : probes) {
        EXPECT_GE(
            Acceptance(reference, target),
            LOCALIZATION_TEST_MINIMUM_ACCEPTANCE - LOCALIZATION_TEST_ACCEPTANCE_ROUNDING_TOLERANCE)
            << reference << " -> " << target;
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief When a location always produces a nonidentity operation, its sampled faults have event probability one, the
/// all-identity and empty events have probability zero, and the import envelope rejects the configuration.
////////////////////////////////////////////////////////////
TEST(FaultEventProbability, DeterministicFaultHasZeroIdentityEventProbability) {
  RESOURCES_PATH /= "DeterministicFaultHasZeroIdentityEventProbability";
  Encoding encoding("None");
  Noise noise("Depolarizing(X:1|Y:0|Z:0)[GateLevel]", {1.0, 1.0, 1});
  const PauliEigenstate init{{{0}, {'Z', true}}};
  encoding().Initialize(
      {{"one", {{{"I", {{0}}}}}}}, {{init, {{{false, {{{0}, 'Z'}}}, "one"}}}}, noise, false, false, "StabilizerState");
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(1.0, 1);
  noise.localization().ConstructNoiseMap(encoding, noise);
  const auto [faults, weight] = noise.localization().SampleCircuit();
  EXPECT_DOUBLE_EQ(std::exp(noise.localization().GetEventLogProbability(noise, 1.0, faults)), 1.0);
  const SampledFaultConfiguration empty;
  const double identityLog = noise.localization().GetAllIdentityLogProbability(noise, 1.0);
  const double emptyLog = noise.localization().GetEventLogProbability(noise, 1.0, empty);
  std::cout << "deterministic X: identity probability=" << std::exp(identityLog)
            << " empty event probability=" << std::exp(emptyLog) << '\n';
  EXPECT_DOUBLE_EQ(std::exp(identityLog), 0.0);
  EXPECT_DOUBLE_EQ(std::exp(emptyLog), 0.0);
  TrialData trial;
  trial.SetFaultConfiguration(faults);
  EXPECT_DOUBLE_EQ(noise.localization().GetEventLogProbability(noise, 1.0, trial, identityLog), 0.0);
  trial.SetFaultConfiguration(empty);
  EXPECT_DOUBLE_EQ(std::exp(noise.localization().GetEventLogProbability(noise, 1.0, trial)), 0.0);
  EXPECT_THROW(noise.localization().GetImportLogEnvelope(noise, 1.0, 1.0, 0), std::runtime_error);
  EXPECT_THROW(noise.localization().GetImportLogEnvelope(noise, 1.0, 0.1, 1), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Configuration probabilities with forced and stochastic faults sum to one.
////////////////////////////////////////////////////////////
TEST(FaultEventProbability, MixedDeterministicAndStochasticEventProbabilitiesNormalize) {
  RESOURCES_PATH /= "MixedDeterministicAndStochasticEventProbabilitiesNormalize";
  const auto filename = WriteTestNoiseConfigFile("deterministic_and_stochastic.json", R"json({
    "useTwoQubitChannels":false,"relativePhysicalMetricValues":true,
    "logicalNoise":{"gates":"ALL","initialization":false,"measurement":false},
    "physicalNoise":[
      {"gateType":"I","channel":"Depolarizing(X:1)","channelInfidelity":1},
      {"gateType":"X","channel":"Depolarizing(X:1)","channelInfidelity":0.25}]
  })json");
  Noise noise(filename, {1.0, 1.0, 1});
  Encoding encoding("None");
  const PauliEigenstate init{{{0}, {'Z', true}}};
  encoding().Initialize(
      {{"mixed", {{{"I", {{0}}}}, {{"X", {{0}}}}}}},
      {{init, {{{false, {{{0}, 'Z'}}}, "mixed"}}}},
      noise,
      false,
      false,
      "StabilizerState");
  auto& localization = noise.localization();
  localization.Initialize(encoding, noise);
  const auto sites = localization.GetEncodedLocalizedSchedule();
  const auto multipliers = localization.GetEncodedLocalizedMultipliers();
  ASSERT_EQ(sites.size(), 2U);
  const auto label = GetSerializedFaultOperationLabelIndexMap().at("X");
  const double identityLog = localization.GetAllIdentityLogProbability(noise, 1.0);
  double total = 0.0;
  for (unsigned mask = 0; mask < 4; ++mask) {
    SampledFaultConfiguration configuration;
    double expected = 1.0;
    for (std::size_t i = 0; i < sites.size(); ++i) {
      const bool fault = ((mask & (1U << i)) != 0);
      expected *= (fault ? multipliers[i] : 1.0 - multipliers[i]);
      if (fault) {
        configuration[i].second = {{i}, {label}};
      }
    }
    TrialData trial;
    trial.SetFaultConfiguration(configuration);
    const double actual = std::exp(localization.GetEventLogProbability(noise, 1.0, configuration));
    EXPECT_NEAR(actual, expected, LOCALIZATION_TEST_EXACT_TOLERANCE);
    EXPECT_NEAR(
        std::exp(localization.GetEventLogProbability(noise, 1.0, trial, identityLog)),
        expected,
        LOCALIZATION_TEST_EXACT_TOLERANCE);
    total += actual;
  }
  EXPECT_NEAR(total, 1.0, LOCALIZATION_TEST_EXACT_TOLERANCE);
}
