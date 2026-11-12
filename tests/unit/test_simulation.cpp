////////////////////////////////////////////////////////////
/// @file test_simulation.cpp
/// @brief Tests for the main Simulation orchestration in FaultSim
///
/// Covers noise-identifier construction, composite circuit expansion and resolution, and direct-simulation batch
/// persistence.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulation.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <filesystem>
#include <gtest/gtest.h>
#include <test_paths.hpp>

////////////////////////////////////////////////////////////
/// @brief Worst-case channel-infidelity metric used by these tests.
////////////////////////////////////////////////////////////
constexpr const char* DEFAULT_PHYSICAL_METRIC = "ChannelInfidelity(WRST)";

////////////////////////////////////////////////////////////
/// @brief Builds the Random cache file path used by simulation helpers.
///
/// @param randomConfig Random-circuit argument string whose parsed fields form the cache filename.
/// @return Path to the binary random-circuit cache file.
////////////////////////////////////////////////////////////
static std::filesystem::path TestSimulationGetRandomCachePathForSimulationTest(const std::string& randomConfig) {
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
/// @brief Persists a deterministic Random circuit body for composite-resolution tests.
///
/// @param randomConfig Random-circuit argument string used to derive the cache path.
/// @param circuitLayout Circuit body written to the derived cache path.
////////////////////////////////////////////////////////////
static void TestSimulationSaveSimulationTestRandomCircuit(
    const std::string& randomConfig,
    const CircuitLayout& circuitLayout) {
  SaveCircuitLayout(circuitLayout, TestSimulationGetRandomCachePathForSimulationTest(randomConfig));
}

////////////////////////////////////////////////////////////
/// @brief Test fixture for simulation-related tests; individual tests manage their own cache and runtime paths.
////////////////////////////////////////////////////////////
class SimulationTest : public ::testing::Test {};

////////////////////////////////////////////////////////////
/// @brief Constructs several noise schemes and ranges and checks their identifiers.
////////////////////////////////////////////////////////////
TEST_F(SimulationTest, NoiseSchemesConstructWithExpectedIdentifiers) {
  std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
  (void)noiseRange;

  std::vector<std::string> noiseSchemes = {
      "Depolarizing(X:1|Y:1|Z:1)",
      "AmplitudeDamping",
      "Unitary(Z)",
      "Nonunitary(2|0)",
      "NonunitaryWithFixedRatios(3|0)"};

  for (const auto& scheme : noiseSchemes) {
    Noise noise(scheme, noiseRange);
    std::string identifier = noise.GetNoiseIdentifier();
    EXPECT_FALSE(identifier.empty());

    auto [noiseType, noiseArgs] = ParseParameterizedIdentifier(scheme);
    EXPECT_TRUE(identifier.find(noiseType) != std::string::npos);
  }

  std::vector<std::tuple<double, double, std::size_t>> testRanges = {
      {0.001, 0.01, 5}, {0.01, 0.1, 10}, {0.1, 1.0, 20}, {0.0, 1.0, 100}};

  for (const auto& range : testRanges) {
    auto [min, max, resolution] = range;
    EXPECT_GE(min, 0.0);
    EXPECT_LE(max, 1.0);
    EXPECT_GT(resolution, 0);
    EXPECT_LE(min, max);

    EXPECT_NO_THROW(
        Noise noise("Depolarizing", range); std::string identifier = noise.GetNoiseIdentifier();
        EXPECT_FALSE(identifier.empty()););
  }
}

////////////////////////////////////////////////////////////
/// @brief A composite Memory configuration whose components have no noisy logical state preparation and measurement
///        (SPAM) stays one configuration, because Memory components always share one circuit body.
////////////////////////////////////////////////////////////
TEST_F(SimulationTest, ResolveCompositeCircuitConfigurationsKeepsEquivalentMemoryComposite) {
  Noise noise("Depolarizing[CircuitLevel]", std::make_tuple(0.001, 0.001, 1));
  const auto resolvedConfigs = Circuit::ResolveCompositeCircuitConfigurations("Memory(" + MEMORY_AVG + ")", noise);

  ASSERT_EQ(resolvedConfigs.size(), 1u) << "Memory components without noisy SPAM should stay grouped";
  EXPECT_EQ(resolvedConfigs[0], "Memory(" + MEMORY_AVG + ")")
      << "Resolver should keep the original composite config for Memory components";
}

////////////////////////////////////////////////////////////
/// @brief A composite Random configuration whose components have no noisy SPAM is split into its component
///        configurations, because Random components never share a circuit body.
///
/// The component circuits are written to the cache first, so the test does not depend on random generation.
////////////////////////////////////////////////////////////
TEST_F(SimulationTest, ResolveCompositeCircuitConfigurationsSplitsDistinctRandomComposite) {
  const std::string randomConfigA = "Brickwork|2|1|910001";
  const std::string randomConfigB = "Brickwork|2|1|910002";
  const auto cachePathA = TestSimulationGetRandomCachePathForSimulationTest(randomConfigA);
  const auto cachePathB = TestSimulationGetRandomCachePathForSimulationTest(randomConfigB);
  TestSimulationSaveSimulationTestRandomCircuit(randomConfigA, {{{"H", {{0}, {1}}}}});
  TestSimulationSaveSimulationTestRandomCircuit(randomConfigB, {{{"S", {{0}, {1}}}}});

  Noise noise("Depolarizing[GateLevel]", std::make_tuple(0.001, 0.001, 1));
  const auto resolvedConfigs =
      Circuit::ResolveCompositeCircuitConfigurations("Random(Brickwork|2|1|910001:910002)", noise);

  const std::vector<std::string> expectedConfigs = {"Random(" + randomConfigA + ")", "Random(" + randomConfigB + ")"};
  EXPECT_EQ(resolvedConfigs, expectedConfigs)
      << "Random components should be simulated individually";

  std::filesystem::remove(cachePathA);
  std::filesystem::remove(cachePathB);
}

////////////////////////////////////////////////////////////
/// @brief Random config expansion forms Cartesian product of qubit/count and identifier (ID) ranges.
///
/// This fails if only one field range is expanded.
////////////////////////////////////////////////////////////
TEST_F(SimulationTest, RandomComponentConfigExpansionUsesQubitAndIDCartesianProduct) {
  const auto componentConfigs = Random::GetComponentCircuitConfigurations("Unitary|5:50:5|1:10");

  ASSERT_EQ(componentConfigs.size(), 100u) << "Expected 10 qubit-count values x 10 circuit IDs";

  std::set<std::string> uniqueConfigs(componentConfigs.begin(), componentConfigs.end());
  EXPECT_EQ(uniqueConfigs.size(), 100u) << "Each expanded random circuit config should be unique";

  for (std::size_t qubitCount = 5; qubitCount <= 50; qubitCount += 5) {
    for (std::size_t circuitID = 1; circuitID <= 10; circuitID++) {
      const std::string expectedConfig =
          "Random(Unitary|" + std::to_string(qubitCount) + "|" + std::to_string(circuitID) + ")";
      EXPECT_TRUE(uniqueConfigs.contains(expectedConfig)) << "Missing expanded config: " << expectedConfig;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Uniform random config expansion forms Cartesian product of qubit and ID ranges.
///
/// Checks that Uniform keeps nearest-neighbor/depth fixed while expanding
/// all qubit-count and circuit-ID combinations.
////////////////////////////////////////////////////////////
TEST_F(SimulationTest, RandomUniformExpansionUsesQubitAndIDCartesianProduct) {
  const auto componentConfigs = Random::GetComponentCircuitConfigurations("Uniform|3:7:2|4|1|8:10");

  ASSERT_EQ(componentConfigs.size(), 9u) << "Expected 3 qubit-count values x 3 circuit IDs";

  std::set<std::string> uniqueConfigs(componentConfigs.begin(), componentConfigs.end());
  EXPECT_EQ(uniqueConfigs.size(), 9u) << "Each expanded Uniform config should be unique";

  for (std::size_t qubitCount = 3; qubitCount <= 7; qubitCount += 2) {
    for (std::size_t circuitID = 8; circuitID <= 10; circuitID++) {
      const std::string expectedConfig =
          "Random(Uniform|" + std::to_string(qubitCount) + "|4|1|" + std::to_string(circuitID) + ")";
      EXPECT_TRUE(uniqueConfigs.contains(expectedConfig)) << "Missing expanded config: " << expectedConfig;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Preloaded converged direct stats still run one do/while batch.
////////////////////////////////////////////////////////////
TEST_F(SimulationTest, DirectSimulationRunsOneBatchAfterPreloadedConvergenceStats) {
  RESET_CACHE = false;
  LOGGING = Logging::NONE;
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::create_directories(DATA_PATH);

  const std::string circuitName = "Memory(+Z)";
  const std::string encodingScheme = "None";
  const std::string noiseScheme = "Unitary(Z)";
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-3, 1};
  const std::vector<std::string> decoderNames = {"Native"};
  const std::string simulatorIdentifier = "StateVector";
  Experiment probe(
      circuitName, noiseScheme, noiseRange, DEFAULT_PHYSICAL_METRIC, encodingScheme, decoderNames, simulatorIdentifier);
  const double noiseParameter = probe.GetNoiseParameters().front();
  const std::filesystem::path statsFilePath =
      DATA_PATH /
      Experiment::GetExperimentPath(
          circuitName, encodingScheme, noiseScheme, DEFAULT_PHYSICAL_METRIC, simulatorIdentifier, "Native") /
      ToScientificString(noiseParameter) / TrialStorageFile(simulatorIdentifier, 0, "cumulative_stats.bin");
  std::filesystem::create_directories(statsFilePath.parent_path());
  WriteExperimentStatsToFile(statsFilePath, {7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 0.0});

  DirectSimulation(
      circuitName,
      encodingScheme,
      noiseScheme,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      decoderNames,
      simulatorIdentifier,
      1,
      0.0,
      95.0,
      {"NIS"},
      false);

  const auto stats = ReadExperimentStatsFromFile(statsFilePath);
  EXPECT_DOUBLE_EQ(stats.totalNumTrials, 8.0);
}

////////////////////////////////////////////////////////////
/// @brief Direct backends retain separate placement data, including parallel factored trajectories.
////////////////////////////////////////////////////////////
TEST_F(SimulationTest, DirectSimulationKeepsBeforeAndAfterRawDataSeparate) {
  RESET_CACHE = false;
  LOGGING = Logging::NONE;
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::create_directories(DATA_PATH);

  const std::string circuitName = "Memory(+X)";
  const std::string encodingScheme = "None";
  const std::string noiseScheme = "Unitary(X)";
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
  for (const std::string simulatorIdentifier : {"StateVector", "FrameFactoredStateVector"}) {
    const bool parallel = (simulatorIdentifier == "FrameFactoredStateVector");
    const std::size_t batchSize = (parallel ? 4 : 1);
    for (const NoisePlacement placement : {NoisePlacement::BEFORE, NoisePlacement::AFTER}) {
      DirectSimulation(
          circuitName,
          encodingScheme,
          noiseScheme,
          noiseRange,
          DEFAULT_PHYSICAL_METRIC,
          {"Native"},
          simulatorIdentifier,
          batchSize,
          0.0,
          95.0,
          {"NIS"},
          parallel,
          placement);
    }

    const auto BuildStatsPath = [&](NoisePlacement placement) {
      return DATA_PATH /
          Experiment::GetExperimentPath(
                 circuitName,
                 encodingScheme,
                 noiseScheme,
                 DEFAULT_PHYSICAL_METRIC,
                 simulatorIdentifier,
                 "Native",
                 placement) /
          ToScientificString(1e-3) / TrialStorageFile(simulatorIdentifier, 0, "cumulative_stats.bin");
    };
    const std::filesystem::path beforeStats = BuildStatsPath(NoisePlacement::BEFORE);
    const std::filesystem::path afterStats = BuildStatsPath(NoisePlacement::AFTER);
    EXPECT_NE(beforeStats, afterStats);
    ASSERT_TRUE(std::filesystem::exists(beforeStats));
    ASSERT_TRUE(std::filesystem::exists(afterStats));
    EXPECT_DOUBLE_EQ(ReadExperimentStatsFromFile(beforeStats).totalNumTrials, batchSize);
    EXPECT_DOUBLE_EQ(ReadExperimentStatsFromFile(afterStats).totalNumTrials, batchSize);
  }
}

////////////////////////////////////////////////////////////
/// @brief Brickwork random config expansion forms Cartesian product of qubit and ID ranges.
///
/// Checks that Brickwork keeps depth fixed while expanding all qubit-count
/// and circuit-ID combinations.
////////////////////////////////////////////////////////////
TEST_F(SimulationTest, RandomBrickworkExpansionUsesQubitAndIDCartesianProduct) {
  const auto componentConfigs = Random::GetComponentCircuitConfigurations("Brickwork|4:10:3|6|20:22");

  ASSERT_EQ(componentConfigs.size(), 9u) << "Expected 3 qubit-count values x 3 circuit IDs";

  std::set<std::string> uniqueConfigs(componentConfigs.begin(), componentConfigs.end());
  EXPECT_EQ(uniqueConfigs.size(), 9u) << "Each expanded Brickwork config should be unique";

  for (std::size_t qubitCount = 4; qubitCount <= 10; qubitCount += 3) {
    for (std::size_t circuitID = 20; circuitID <= 22; circuitID++) {
      const std::string expectedConfig =
          "Random(Brickwork|" + std::to_string(qubitCount) + "|6|" + std::to_string(circuitID) + ")";
      EXPECT_TRUE(uniqueConfigs.contains(expectedConfig)) << "Missing expanded config: " << expectedConfig;
    }
  }
}
