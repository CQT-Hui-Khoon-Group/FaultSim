////////////////////////////////////////////////////////////
/// @file test_collation.cpp
/// @brief Tests for data collation functionality in FaultSim
///
/// This test file checks the collation infrastructure, including:
/// - Data collation and aggregation operations
/// - Statistical data processing and analysis
/// - File input/output (I/O) operations for collated data
/// - Data validation and error handling
/// - Integration with simulation results
/// - Endpoint recovery and estimator-specific output files
/// - Same-run concrete-result reuse, invalidation, and separate parent aggregates
/// - Collation settings records that a failed rebuild removes
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Collation/Collation.hpp>
#include <Simulation/Collation/FaultCountData.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/Types.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <test_paths.hpp>

////////////////////////////////////////////////////////////
/// @brief Worst-case channel-infidelity metric used by this fixture.
////////////////////////////////////////////////////////////
constexpr const char* DEFAULT_PHYSICAL_METRIC = "ChannelInfidelity(WRST)";

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for results that equal their expected value up to floating-point rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values computed along different but equivalent floating-point paths, such as a
///        fitted curve against a direct evaluation of its model.
////////////////////////////////////////////////////////////
constexpr double EVALUATION_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @class TestCollationScopedStreamSilencer
/// @brief Resource-acquisition-is-initialization (RAII) redirect of `std::cout` and `std::cerr` to in-memory string
///        streams.
///
/// Restores the original buffers on destruction. While active, the redirection
/// affects all code writing to these process-wide C++ streams.
////////////////////////////////////////////////////////////
class TestCollationScopedStreamSilencer {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Redirects stdout and stderr into this scope's capture buffers.
    ////////////////////////////////////////////////////////////
    TestCollationScopedStreamSilencer()
        : oldCout(std::cout.rdbuf(coutSink.rdbuf())), oldCerr(std::cerr.rdbuf(cerrSink.rdbuf())) {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restores the original stdout and stderr stream buffers.
    ////////////////////////////////////////////////////////////
    ~TestCollationScopedStreamSilencer() {
      std::cout.rdbuf(oldCout);
      std::cerr.rdbuf(oldCerr);
    }

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Buffer receiving redirected standard output.
    ////////////////////////////////////////////////////////////
    std::ostringstream coutSink;

    ////////////////////////////////////////////////////////////
    /// @brief Buffer receiving redirected standard error.
    ////////////////////////////////////////////////////////////
    std::ostringstream cerrSink;

    ////////////////////////////////////////////////////////////
    /// @brief Original standard-output stream buffer, restored at scope exit.
    ////////////////////////////////////////////////////////////
    std::streambuf* oldCout;

    ////////////////////////////////////////////////////////////
    /// @brief Original standard-error stream buffer, restored at scope exit.
    ////////////////////////////////////////////////////////////
    std::streambuf* oldCerr;
};

////////////////////////////////////////////////////////////
/// @brief Writes the mixed reset/body/measurement noise fixture for direct collation.
///
/// @param filename Fixture filename.
/// @return Path to the generated JavaScript Object Notation (JSON) file.
////////////////////////////////////////////////////////////
static std::string TestCollationWriteDirectCollationNoiseConfig(const std::string& filename) {
  return WriteTestNoiseConfigFile(
      filename,
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": true,
    "measurement": true
  },
  "physicalNoise": [
    { "gateType": "RZ", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 0.5 },
    { "gateType": "I", "channel": "Depolarizing(X:1|Y:1|Z:1)", "channelInfidelity": 1.0 },
    { "gateType": "MZ", "channel": "AmplitudeDamping", "channelInfidelity": 0.25 }
  ]
})json");
}

////////////////////////////////////////////////////////////
/// @brief Logical infidelity at the median of a stored point's draws.
///
/// @param pointFile Stored `<estimator>_Point.txt`.
/// @return One minus the median drawn fidelity, or not-a-number (NaN) when the point stores fewer than two draws.
////////////////////////////////////////////////////////////
static double TestCollationMedianDrawInfidelity(const std::filesystem::path& pointFile) {
  std::ifstream in(pointFile);
  std::string line;
  std::getline(in, line);
  std::getline(in, line);
  std::vector<double> draws;
  if (std::getline(in, line)) {
    std::istringstream values(line);
    for (double fidelity; values >> fidelity;) {
      draws.push_back(fidelity);
    }
  }
  if (draws.size() < 2) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  std::sort(draws.begin(), draws.end());
  const std::size_t middle = draws.size() / 2;
  return 1.0 - ((draws.size() % 2) ? draws[middle] : 0.5 * (draws[middle - 1] + draws[middle]));
}

////////////////////////////////////////////////////////////
/// @brief Overwrites a compressed direct-trial fixture with unit-weight expectations.
///
/// @param dataFile Trial fixture file path.
/// @param expectations Trial expectations to store.
////////////////////////////////////////////////////////////
static void TestCollationWriteDirectTrialFile(
    const std::filesystem::path& dataFile,
    const std::vector<double>& expectations) {
  std::filesystem::create_directories(dataFile.parent_path());
  std::ofstream out(dataFile, std::ios::binary);
  ASSERT_TRUE(out.is_open());
  std::vector<TrialData> trials;
  trials.reserve(expectations.size());
  for (const double expectation : expectations) {
    TrialData trial;
    trial.trialWeight = 1.0;
    trial.trialExpectation = expectation;
    trial.configurationAcceptanceProbability = 1.0;
    trials.push_back(std::move(trial));
  }
  WriteCompressedTrialDataBatch(out, trials);
}

////////////////////////////////////////////////////////////
/// @class CollationTest
/// @brief Fixture that writes importance-sampling (IS) and normalized importance-sampling (NIS) tabular files to a
///        temporary directory and removes it after each test.
////////////////////////////////////////////////////////////
class CollationTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initializes the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      testDir = GetTestScratchPath() / "FaultSimCollationTest";
      std::filesystem::create_directories(testDir);

      setupTestData();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Removes the temporary fixture directory.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      std::filesystem::remove_all(testDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Writes the IS and NIS tabular fixtures used by collation tests.
    ////////////////////////////////////////////////////////////
    void setupTestData() {
      createTestDataFile(
          "test_is_data.txt",
          {{1, 0.1, 0.01, 0.08, 0.12, 0.09, 0.11, 100},
           {2, 0.2, 0.04, 0.16, 0.24, 0.18, 0.22, 100},
           {3, 0.3, 0.09, 0.24, 0.36, 0.27, 0.33, 100}});

      createTestDataFile(
          "test_nis_data.txt",
          {{1, 0.1, 0.01, 0.08, 0.12, 0.09, 0.11, 100},
           {2, 0.2, 0.04, 0.16, 0.24, 0.18, 0.22, 100},
           {3, 0.3, 0.09, 0.24, 0.36, 0.27, 0.33, 100}});
    }

    ////////////////////////////////////////////////////////////
    /// @brief Writes eight fixture columns: fault count, mean, variance, confidence-interval (CI) bounds,
    ///        weight sums, and trial count.
    ///
    /// @param filename Fixture filename.
    /// @param data Tabular records written by the fixture.
    ////////////////////////////////////////////////////////////
    void createTestDataFile(
        const std::string& filename,
        const std::vector<std::tuple<int, double, double, double, double, double, double, double>>& data) {
      std::filesystem::path filepath = testDir / filename;
      std::ofstream file(filepath);

      for (const auto& [faultCount, mean, variance, lowerCI, upperCI, weightSum, weightSqrSum, numTrials] : data) {
        file << faultCount << " " << mean << " " << variance << " " << lowerCI << " " << upperCI << " " << weightSum
             << " " << weightSqrSum << " " << numTrials << "\n";
      }
      file.close();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Directory holding per-test fixture files.
    ////////////////////////////////////////////////////////////
    std::filesystem::path testDir;
};

////////////////////////////////////////////////////////////
/// @brief HillFunction evaluates y = A*(x/B)^C * [1 + (x/B)^(1/D)]^(-C*D); A = B = C = D = 1 at x = 0.5 gives 1/3.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, HillFunction) {
  alglib::real_1d_array coeffs;
  coeffs.setlength(4);
  coeffs[0] = 1.0;  // A
  coeffs[1] = 1.0;  // B
  coeffs[2] = 1.0;  // C
  coeffs[3] = 1.0;  // D

  alglib::real_1d_array x;
  x.setlength(1);
  x[0] = 0.5;

  double y;
  HillFunction(coeffs, x, y, nullptr);

  // With our coefficients: y = 1.0*(0.5/1.0)^1.0 * [1 + (0.5/1.0)^1.0]^(-1.0*1.0)
  // y = 0.5 * [1 + 0.5]^(-1) = 0.5 * 1.5^(-1) = 0.5 / 1.5 = 1/3.
  EXPECT_NEAR(y, 1.0 / 3.0, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Stratified collation is never recorded as completed, so each forced call in a run rebuilds its output;
///        missing inputs fail, and a failed rebuild leaves no collation settings record.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, StratifiedCollationAlwaysValidatesInputsWithinRun) {
  const std::string circuitConfig = "Random(Brickwork|2|5|9217)";
  const std::string noiseScheme = "Depolarizing[GateLevel]";
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
  Experiment experiment(
      circuitConfig,
      noiseScheme,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      false);
  const auto path = experiment.GetExperimentPaths().at("NATIVE");
  const auto dataDirectory = DATA_PATH / path / ToScientificString(1e-3);
  const auto collatedDirectory = RESULTS_PATH / "CollatedData" / path;
  std::filesystem::remove_all(dataDirectory);
  std::filesystem::remove_all(collatedDirectory);
  CompletedCollations completed;

  ////////////////////////////////////////////////////////////
  /// @brief Collates the fixture with one invocation's completion records and a selected endpoint threshold.
  ////////////////////////////////////////////////////////////
  const auto CollateFixture = [&](double convergenceThreshold = 0.01) {
    Collation(
        circuitConfig,
        "None",
        noiseScheme,
        noiseRange,
        DEFAULT_PHYSICAL_METRIC,
        "StabilizerState",
        "Native",
        95.0,
        false,
        "None",
        {"NIS"},
        100,
        false,
        0.85,
        true,
        true,
        1,
        2,
        true,
        NoisePlacement::AFTER,
        0.0,
        convergenceThreshold,
        &completed);
  };
  EXPECT_THROW(CollateFixture(), std::runtime_error);
  EXPECT_TRUE(completed.empty());
  // Identical observations keep the nominal fit deterministic; uncertainty draws may vary on refits.
  TestCollationWriteDirectTrialFile(dataDirectory / "1_data.bin.zst", std::vector<double>(100, 1.0));
  TestCollationWriteDirectTrialFile(dataDirectory / "2_data.bin.zst", std::vector<double>(100, 1.0));
  ASSERT_NO_THROW(CollateFixture());
  ASSERT_TRUE(completed.empty());
  const auto outputFile = collatedDirectory / "NIS_Collated_Data.txt";
  const auto original = ReadData(outputFile);
  auto marker = std::filesystem::file_time_type::clock::now() - std::chrono::hours(24);
  std::filesystem::last_write_time(outputFile, marker);
  marker = std::filesystem::last_write_time(outputFile);
  ASSERT_FALSE(experiment.CollationUpToDate(circuitConfig, "None", noiseScheme, "Native"));
  ASSERT_NO_THROW(CollateFixture());
  EXPECT_NE(std::filesystem::last_write_time(outputFile), marker);
  const auto repeated = ReadData(outputFile);
  ASSERT_EQ(repeated.size(), original.size());
  EXPECT_EQ(repeated[0], original[0]);
  EXPECT_EQ(repeated[1], original[1]);
  // Each forced call refits; bootstrap variances differ between fits, so only their bounds are checked.
  for (std::size_t index = 0; index < repeated[0].size(); ++index) {
    EXPECT_GE(repeated[2][index], 0.0);
    EXPECT_LE(repeated[3][index], repeated[1][index]);
    EXPECT_GE(repeated[4][index], repeated[1][index]);
  }

  const auto otherRawFile = dataDirectory / "2_data.bin.zst";
  std::filesystem::last_write_time(outputFile, marker);
  std::filesystem::last_write_time(
      otherRawFile, std::filesystem::last_write_time(otherRawFile) + std::chrono::seconds(2));
  ASSERT_NO_THROW(CollateFixture());
  EXPECT_NE(std::filesystem::last_write_time(outputFile), marker);
  std::filesystem::last_write_time(outputFile, marker);
  ASSERT_NO_THROW(CollateFixture(0.02));
  EXPECT_NE(std::filesystem::last_write_time(outputFile), marker);
  std::filesystem::last_write_time(outputFile, marker);
  {
    std::ofstream addedInput(dataDirectory / "additional_input.txt");
    addedInput << "new input entry";
  }
  ASSERT_NO_THROW(CollateFixture(0.02));
  EXPECT_NE(std::filesystem::last_write_time(outputFile), marker);
  std::filesystem::remove(dataDirectory / "additional_input.txt");

  const auto rawFile = dataDirectory / "1_data.bin.zst";
  std::filesystem::last_write_time(outputFile, marker);
  std::filesystem::last_write_time(rawFile, std::filesystem::last_write_time(rawFile) + std::chrono::seconds(2));
  ASSERT_NO_THROW(CollateFixture());
  EXPECT_NE(std::filesystem::last_write_time(outputFile), marker);

  ASSERT_TRUE(std::filesystem::exists(collatedDirectory / COLLATION_SETTINGS_FILE));
  // Removing every raw trial file makes the rebuild fail.
  std::filesystem::remove(rawFile);
  std::filesystem::remove(dataDirectory / "2_data.bin.zst");
  EXPECT_THROW(CollateFixture(), std::runtime_error);
  EXPECT_TRUE(completed.empty());
  EXPECT_FALSE(std::filesystem::exists(collatedDirectory / COLLATION_SETTINGS_FILE));
  TestCollationWriteDirectTrialFile(rawFile, std::vector<double>(100, 1.0));
  TestCollationWriteDirectTrialFile(dataDirectory / "2_data.bin.zst", std::vector<double>(100, 1.0));
  ASSERT_NO_THROW(CollateFixture());

  std::filesystem::remove(outputFile);
  ASSERT_NO_THROW(CollateFixture());
  const auto regenerated = ReadData(outputFile);
  ASSERT_EQ(regenerated.size(), original.size());
  EXPECT_EQ(regenerated[0], original[0]);
  EXPECT_EQ(regenerated[1], original[1]);
  for (std::size_t i = 0; i < regenerated[0].size(); ++i) {
    EXPECT_GE(regenerated[2][i], 0.0);
    EXPECT_LE(regenerated[3][i], regenerated[1][i]);
    EXPECT_GE(regenerated[4][i], regenerated[1][i]);
  }

  completed.clear();
  std::filesystem::last_write_time(outputFile, marker);
  ASSERT_NO_THROW(CollateFixture());
  EXPECT_NE(std::filesystem::last_write_time(outputFile), marker);
}

////////////////////////////////////////////////////////////
/// @brief Stratified concrete data are revalidated while both overhead parents are aggregated; each parent folder
///        records the current collation settings, and a failed rebuild removes the parent's and the leaf's records.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, OverheadParentsRevalidateStratifiedCollationAndKeepBothAggregates) {
  const std::string circuitConfig = "Random(Brickwork|2|5|9218)";
  const std::string noiseScheme = "Depolarizing[GateLevel]";
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
  Experiment experiment(
      circuitConfig,
      noiseScheme,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "CliNR(1|1)",
      {"Native"},
      "StabilizerState",
      false,
      false);
  const auto path = experiment.GetExperimentPaths().at("NATIVE");
  const auto dataDirectory = DATA_PATH / path / ToScientificString(1e-3);
  const auto collatedDirectory = RESULTS_PATH / "CollatedData" / path;
  std::filesystem::remove_all(dataDirectory);
  std::filesystem::remove_all(collatedDirectory);
  for (std::size_t k : {1u, 2u}) {
    TestCollationWriteDirectTrialFile(
        dataDirectory / (std::to_string(k) + "_data.bin.zst"), std::vector<double>(100, 1.0));
    std::ofstream rejected(dataDirectory / (std::to_string(k) + "_rejected_configurations.bin.zst"), std::ios::binary);
    ASSERT_TRUE(rejected.is_open());
  }
  CompletedCollations completed;
  auto marker = std::filesystem::file_time_type::clock::now() - std::chrono::hours(24);
  const auto outputFile = collatedDirectory / "NIS_Collated_Data.txt";
  std::vector<std::vector<double>> firstParentSeries;
  for (const auto& parent : {std::string("CliNR(2|1:1)"), std::string("CliNR(4|1:1)")}) {
    SCOPED_TRACE(parent);
    ASSERT_NO_THROW(Collation(
        circuitConfig,
        parent,
        noiseScheme,
        noiseRange,
        DEFAULT_PHYSICAL_METRIC,
        "StabilizerState",
        "Native",
        95.0,
        false,
        "None",
        {"NIS"},
        100,
        false,
        0.85,
        true,
        true,
        1,
        2,
        true,
        NoisePlacement::AFTER,
        0.0,
        0.01,
        &completed));
    ASSERT_TRUE(completed.empty());
    const auto parentDirectory =
        RESULTS_PATH / "CollatedData" /
        Experiment::GetExperimentPath(
            circuitConfig, parent, noiseScheme, DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native");
    ASSERT_TRUE(std::filesystem::exists(parentDirectory / "NIS_Collated_Data.txt"));
    const auto parentSeries = ReadData(parentDirectory / "NIS_Collated_Data.txt");
    if (firstParentSeries.empty()) {
      firstParentSeries = parentSeries;
      std::filesystem::last_write_time(outputFile, marker);
      marker = std::filesystem::last_write_time(outputFile);
    } else {
      ASSERT_EQ(parentSeries.size(), firstParentSeries.size());
      EXPECT_EQ(parentSeries[0], firstParentSeries[0]);
      EXPECT_EQ(parentSeries[1], firstParentSeries[1]);
      for (std::size_t index = 0; index < parentSeries[0].size(); ++index) {
        EXPECT_GE(parentSeries[2][index], 0.0);
        EXPECT_LE(parentSeries[3][index], parentSeries[1][index]);
        EXPECT_GE(parentSeries[4][index], parentSeries[1][index]);
      }
      EXPECT_NE(std::filesystem::last_write_time(outputFile), marker);
    }
    EXPECT_TRUE(CollationSettingsMatch(
        parentDirectory,
        BuildCollationSettings(
            noiseRange, "StabilizerState", 95.0, false, "None", {"NIS"}, false, 0.85, true, true, 1, 2, 0.01)));
  }
  // Removing every raw trial file makes the rebuild fail.
  for (std::size_t k : {1u, 2u}) {
    std::filesystem::remove(dataDirectory / (std::to_string(k) + "_data.bin.zst"));
  }
  EXPECT_THROW(
      Collation(
          circuitConfig,
          "CliNR(2|1:1)",
          noiseScheme,
          noiseRange,
          DEFAULT_PHYSICAL_METRIC,
          "StabilizerState",
          "Native",
          95.0,
          false,
          "None",
          {"NIS"},
          100,
          false,
          0.85,
          true,
          true,
          1,
          2,
          true,
          NoisePlacement::AFTER,
          0.0,
          0.01,
          &completed),
      std::runtime_error);
  const auto parentDirectory =
      RESULTS_PATH / "CollatedData" /
      Experiment::GetExperimentPath(
          circuitConfig, "CliNR(2|1:1)", noiseScheme, DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native");
  EXPECT_FALSE(std::filesystem::exists(parentDirectory / COLLATION_SETTINGS_FILE));
  EXPECT_FALSE(std::filesystem::exists(collatedDirectory / COLLATION_SETTINGS_FILE));
}

////////////////////////////////////////////////////////////
/// @brief A direct collation completed earlier in the same run is reused without rewriting its output.
////////////////////////////////////////////////////////////
TEST(CompletedCollationTest, DirectCollationReusesCompletedOutputWithinRun) {
  const auto unique = "direct-cache-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  DATA_PATH /= unique;
  RESULTS_PATH /= unique;
  const std::string circuit = "Memory(+Z|+Z)";
  const std::string noise = "Depolarizing[GateLevel]";
  const auto path = Experiment::GetExperimentPath(
      circuit, "None", noise, DEFAULT_PHYSICAL_METRIC, "FrameFactoredStateVector", "Native");
  TestCollationWriteDirectTrialFile(
      DATA_PATH / path / ToScientificString(1e-3) / TrialStorageFile("FrameFactoredStateVector", 0, "data.bin.zst"),
      {1., .5, 1., .5});
  CompletedCollations completed;
  const auto output = RESULTS_PATH / "CollatedData" / path / "Collated_Data.txt";
  auto marker = std::filesystem::file_time_type::clock::now() - std::chrono::hours(24);
  for (const bool repeat : {false, true}) {
    ASSERT_NO_THROW(Collation(
        circuit,
        "None",
        noise,
        {1e-3, 1e-3, 1},
        DEFAULT_PHYSICAL_METRIC,
        "FrameFactoredStateVector",
        "Native",
        95.,
        false,
        "None",
        {"NIS"},
        100,
        false,
        .85,
        false,
        false,
        1,
        2,
        true,
        NoisePlacement::AFTER,
        0.,
        .01,
        &completed));
    ASSERT_EQ(completed.size(), 1u);
    if (repeat) {
      EXPECT_EQ(std::filesystem::last_write_time(output), marker);
    } else {
      std::filesystem::last_write_time(output, marker);
      marker = std::filesystem::last_write_time(output);
    }
  }
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::remove_all(RESULTS_PATH);
}

////////////////////////////////////////////////////////////
/// @brief A completed direct collation records its settings; a recollation that fails removes the record and leaves
///        the earlier outputs in place, so they match no settings.
////////////////////////////////////////////////////////////
TEST(CompletedCollationTest, FailedRecollationLeavesNoCollationSettings) {
  const auto savedDataPath = DATA_PATH;
  const auto savedResultsPath = RESULTS_PATH;
  const auto unique =
      "failed-recollation-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  DATA_PATH /= unique;
  RESULTS_PATH /= unique;
  const std::string circuit = "Memory(+Z|+Z)";
  const std::string noise = "Depolarizing[GateLevel]";
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
  const auto path = Experiment::GetExperimentPath(
      circuit, "None", noise, DEFAULT_PHYSICAL_METRIC, "FrameFactoredStateVector", "Native");
  const auto trialFile =
      DATA_PATH / path / ToScientificString(1e-3) / TrialStorageFile("FrameFactoredStateVector", 0, "data.bin.zst");
  TestCollationWriteDirectTrialFile(trialFile, {1., .5, 1., .5});
  const auto folder = RESULTS_PATH / "CollatedData" / path;

  ////////////////////////////////////////////////////////////
  /// @brief Forces a direct collation of the fixture without same-run reuse records.
  ////////////////////////////////////////////////////////////
  const auto CollateFixture = [&]() {
    Collation(
        circuit,
        "None",
        noise,
        noiseRange,
        DEFAULT_PHYSICAL_METRIC,
        "FrameFactoredStateVector",
        "Native",
        95.,
        false,
        "None",
        {"NIS"},
        100,
        false,
        .85,
        false,
        false,
        1,
        2,
        true,
        NoisePlacement::AFTER,
        0.,
        .01);
  };
  const auto settings = BuildCollationSettings(
      noiseRange, "FrameFactoredStateVector", 95., false, "None", {"NIS"}, false, .85, false, false, 1, 2, .01);
  ASSERT_NO_THROW(CollateFixture());
  EXPECT_TRUE(CollationSettingsMatch(folder, settings));
  std::filesystem::remove(trialFile);
  EXPECT_THROW(CollateFixture(), std::runtime_error);
  EXPECT_FALSE(std::filesystem::exists(folder / COLLATION_SETTINGS_FILE));
  EXPECT_FALSE(CollationSettingsMatch(folder, settings));
  EXPECT_TRUE(std::filesystem::exists(folder / "Fit_Data.txt"));
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::remove_all(RESULTS_PATH);
  DATA_PATH = savedDataPath;
  RESULTS_PATH = savedResultsPath;
}

////////////////////////////////////////////////////////////
/// @brief Damaged stored series are deleted and recollated without an error or a message, both when a same-run
///        completion record would reuse them and when their stored settings still match.
////////////////////////////////////////////////////////////
TEST(CompletedCollationTest, DamagedCollatedSeriesAreRecollated) {
  const auto savedDataPath = DATA_PATH;
  const auto savedResultsPath = RESULTS_PATH;
  const auto unique = "damaged-series-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  DATA_PATH /= unique;
  RESULTS_PATH /= unique;
  const std::string circuit = "Memory(+Z|+Z)";
  const std::string noise = "Depolarizing[GateLevel]";
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
  const auto path = Experiment::GetExperimentPath(
      circuit, "None", noise, DEFAULT_PHYSICAL_METRIC, "FrameFactoredStateVector", "Native");
  TestCollationWriteDirectTrialFile(
      DATA_PATH / path / ToScientificString(1e-3) / TrialStorageFile("FrameFactoredStateVector", 0, "data.bin.zst"),
      {1., .5, 1., .5});
  const auto folder = RESULTS_PATH / "CollatedData" / path;

  ////////////////////////////////////////////////////////////
  /// @brief Collates the fixture without forcing, with or without same-run completion records.
  ////////////////////////////////////////////////////////////
  const auto CollateFixture = [&](CompletedCollations* completed) {
    Collation(
        circuit,
        "None",
        noise,
        noiseRange,
        DEFAULT_PHYSICAL_METRIC,
        "FrameFactoredStateVector",
        "Native",
        95.,
        false,
        "None",
        {"NIS"},
        100,
        false,
        .85,
        false,
        false,
        1,
        2,
        false,
        NoisePlacement::AFTER,
        0.,
        .01,
        completed);
  };

  ////////////////////////////////////////////////////////////
  /// @brief Replaces a stored series with an unreadable one.
  ////////////////////////////////////////////////////////////
  const auto Damage = [&](const std::string& filename) {
    std::ofstream damaged(folder / filename, std::ios::trunc);
    damaged << "0.001 damaged\n";
  };
  CompletedCollations completed;
  ASSERT_NO_THROW(CollateFixture(&completed));
  const auto original = ReadData(folder / "Fit_Data.txt");
  ASSERT_EQ(original.size(), COLLATED_SERIES_COLUMNS);
  Damage("Fit_Data.txt");
  testing::internal::CaptureStderr();
  EXPECT_NO_THROW(CollateFixture(&completed));
  EXPECT_EQ(testing::internal::GetCapturedStderr().find("Fit_Data"), std::string::npos);
  EXPECT_EQ(ReadData(folder / "Fit_Data.txt"), original);
  Damage("Collated_Data.txt");
  EXPECT_NO_THROW(CollateFixture(nullptr));
  EXPECT_EQ(ReadData(folder / "Collated_Data.txt").size(), COLLATED_SERIES_COLUMNS);
  {
    std::ofstream shortened(folder / "Fit_Data.txt", std::ios::trunc);
    shortened << "0.001 0.1\n";
  }
  EXPECT_NO_THROW(CollateFixture(nullptr));
  EXPECT_EQ(ReadData(folder / "Fit_Data.txt"), original);
  EXPECT_TRUE(CollationSettingsMatch(
      folder,
      BuildCollationSettings(
          noiseRange,
          "FrameFactoredStateVector",
          95.,
          false,
          "None",
          {"NIS"},
          false,
          .85,
          false,
          false,
          1,
          2,
          .01)));
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::remove_all(RESULTS_PATH);
  DATA_PATH = savedDataPath;
  RESULTS_PATH = savedResultsPath;
}

////////////////////////////////////////////////////////////
/// @brief A stored fault-count product cut short by one byte is not reused: unforced collation refits its point and
///        rewrites a complete product.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, DamagedFaultCountProductIsRecollated) {
  const std::string circuitConfig = "Random(Brickwork|2|5|9219)";
  const std::string noiseScheme = "Depolarizing[GateLevel]";
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
  Experiment experiment(
      circuitConfig,
      noiseScheme,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      false);
  const auto path = experiment.GetExperimentPaths().at("NATIVE");
  const auto dataDirectory = DATA_PATH / path / ToScientificString(1e-3);
  const auto collatedDirectory = RESULTS_PATH / "CollatedData" / path;
  std::filesystem::remove_all(dataDirectory);
  std::filesystem::remove_all(collatedDirectory);
  TestCollationWriteDirectTrialFile(dataDirectory / "1_data.bin.zst", std::vector<double>(100, 1.0));
  TestCollationWriteDirectTrialFile(dataDirectory / "2_data.bin.zst", std::vector<double>(100, 1.0));

  ////////////////////////////////////////////////////////////
  /// @brief Collates the fixture without forcing, so intact stored points are reused.
  ////////////////////////////////////////////////////////////
  const auto CollateFixture = [&]() {
    Collation(
        circuitConfig,
        "None",
        noiseScheme,
        noiseRange,
        DEFAULT_PHYSICAL_METRIC,
        "StabilizerState",
        "Native",
        95.0,
        false,
        "None",
        {"NIS"},
        100,
        false,
        0.85,
        true,
        true,
        1,
        2,
        false,
        NoisePlacement::AFTER,
        0.0,
        0.01);
  };
  ASSERT_NO_THROW(CollateFixture());
  const auto product = collatedDirectory / ToScientificString(1e-3) / "NIS_FaultCount.bin";
  ASSERT_TRUE(FaultCountDataMatches(product, 95.0));
  std::filesystem::resize_file(product, std::filesystem::file_size(product) - 1);
  EXPECT_FALSE(FaultCountDataMatches(product, 95.0));
  EXPECT_NO_THROW(CollateFixture());
  EXPECT_TRUE(FaultCountDataMatches(product, 95.0));
  EXPECT_NO_THROW(ReadFaultCountData(product, 95.0));
  std::filesystem::remove_all(dataDirectory);
  std::filesystem::remove_all(collatedDirectory);
}

////////////////////////////////////////////////////////////
/// @brief A Hill fit of five points has four parameters, predicts near the data and reports positive uncertainty.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, FitHill) {
  std::vector<double> xData = {0.1, 0.2, 0.3, 0.4, 0.5};
  std::vector<double> yData = {0.05, 0.1, 0.15, 0.18, 0.2};
  std::vector<double> variances = {0.001, 0.004, 0.009, 0.016, 0.025};

  TestCollationScopedStreamSilencer silence;
  auto result = FitHill(xData, yData, variances);

  auto predictor = std::get<0>(result);
  auto parameters = std::get<1>(result);

  EXPECT_EQ(parameters.size(), 4);  // A, B, C, D parameters

  double y_pred = std::get<0>(predictor(0.3));
  double halfCI = std::get<1>(predictor(0.3));

  constexpr double predictionTolerance = 0.1;
  EXPECT_NEAR(y_pred, 0.15, predictionTolerance);
  EXPECT_GT(halfCI, 0.0);
}

////////////////////////////////////////////////////////////
/// @brief A Hill fit recovers an exact rational Hill curve at training and held-out coordinates.
///
/// The curve matches the fitter's initial parameters, isolating prediction and fit-result
/// handling from optimizer basin selection. General parameter identifiability is outside this test.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, FitHillRecoversExactRationalCurve) {
  const std::vector<double> x = {0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0};
  std::vector<double> y;
  for (const double value : x) {
    y.push_back(0.5 * value / (1.0 + value));
  }
  TestCollationScopedStreamSilencer silence;
  const auto [predictor, parameters] = FitHill(x, y, std::vector<double>(x.size(), 1e-4));
  ASSERT_EQ(parameters.size(), 4u);
  constexpr double recoveryTolerance = 1e-6;
  for (const double value : {0.05, 0.15, 0.5, 0.75, 1.5, 3.0, 10.0}) {
    const auto [mean, variance] = predictor(value);
    EXPECT_NEAR(mean, 0.5 * value / (1.0 + value), recoveryTolerance);
    EXPECT_TRUE(std::isfinite(variance));
    EXPECT_GE(variance, -ROUNDING_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief Restricting component results to a common x grid keeps only the x values every component has.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, RestrictComponentResultsToCommonXGridKeepsOnlySharedXValues) {
  std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults = {
      {"A", {{1e-5, 2e-5}, {0.10, 0.20}, {0.09, 0.19}, {0.11, 0.21}}},
      {"B", {{2e-5, 3e-5}, {0.30, 0.40}, {0.29, 0.39}, {0.31, 0.41}}},
  };

  const auto restricted = RestrictComponentResultsToCommonXGrid(componentResults, "unit-test common grid");

  ASSERT_EQ(restricted.at("A")[0].size(), 1u);
  ASSERT_EQ(restricted.at("B")[0].size(), 1u);
  EXPECT_DOUBLE_EQ(restricted.at("A")[0][0], 2e-5);
  EXPECT_DOUBLE_EQ(restricted.at("A")[1][0], 0.20);
  EXPECT_DOUBLE_EQ(restricted.at("B")[0][0], 2e-5);
  EXPECT_DOUBLE_EQ(restricted.at("B")[1][0], 0.30);
}

////////////////////////////////////////////////////////////
/// @brief Restricting component results with the same large fault counts keeps every count.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, RestrictComponentResultsToCommonXGridHandlesLargeFaultCounts) {
  const std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults = {
      {"a", {{9999.0, 10000.0, 10001.0}, {0.1, 0.2, 0.3}}}, {"b", {{9999.0, 10000.0, 10001.0}, {0.4, 0.5, 0.6}}}};

  const auto restricted = RestrictComponentResultsToCommonXGrid(componentResults, "large fault counts");

  EXPECT_EQ(restricted.at("a")[0], componentResults.at("a")[0]);
  EXPECT_EQ(restricted.at("b")[0], componentResults.at("b")[0]);
}

////////////////////////////////////////////////////////////
/// @brief Identical component means retain only propagated estimator uncertainty.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, UniformAveragePropagatesWithinComponentVariance) {
  constexpr double confidenceLevel = 95.0;
  const double zScore = NormalDistributionQuantile(confidenceLevel);
  const double componentVariance = 0.01;
  const double componentHalfCI = zScore * std::sqrt(componentVariance);
  const std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults = {
      {"A", {{1e-3}, {0.5}, {componentVariance}, {0.5 - componentHalfCI}, {0.5 + componentHalfCI}}},
      {"B", {{1e-3}, {0.5}, {componentVariance}, {0.5 - componentHalfCI}, {0.5 + componentHalfCI}}}};

  const auto averaged =
      UniformAverageKeyedDataVectors(componentResults, std::tuple<int, int, int>{2, 3, 4}, confidenceLevel);

  const double expectedVariance = componentVariance / 2.0;
  EXPECT_NEAR(averaged[1][0], 0.5, ROUNDING_TOLERANCE);
  EXPECT_NEAR(averaged[2][0], expectedVariance, ROUNDING_TOLERANCE);
  EXPECT_NEAR(averaged[3][0], 0.5 - zScore * std::sqrt(expectedVariance), ROUNDING_TOLERANCE);
  EXPECT_NEAR(averaged[4][0], 0.5 + zScore * std::sqrt(expectedVariance), ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Component dispersion adds uncertainty after removing known estimator variance.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, UniformAverageAddsBetweenComponentVariance) {
  constexpr double confidenceLevel = 95.0;
  const double zScore = NormalDistributionQuantile(confidenceLevel);
  const double componentVariance = 0.01;
  const double componentHalfCI = zScore * std::sqrt(componentVariance);
  const std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults = {
      {"A", {{1e-3}, {0.3}, {componentVariance}, {0.3 - componentHalfCI}, {0.3 + componentHalfCI}}},
      {"B", {{1e-3}, {0.7}, {componentVariance}, {0.7 - componentHalfCI}, {0.7 + componentHalfCI}}}};

  const auto averaged =
      UniformAverageKeyedDataVectors(componentResults, std::tuple<int, int, int>{2, 3, 4}, confidenceLevel);

  const double observedComponentVariance = 0.08;
  const double expectedBetweenMeanVariance = (observedComponentVariance - componentVariance) / 2.0;
  const double expectedVariance = componentVariance / 2.0 + expectedBetweenMeanVariance;
  EXPECT_NEAR(averaged[1][0], 0.5, ROUNDING_TOLERANCE);
  EXPECT_NEAR(averaged[2][0], expectedVariance, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Lower and upper component confidence widths remain asymmetric after averaging.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, UniformAveragePropagatesAsymmetricConfidenceWidths) {
  constexpr double confidenceLevel = 95.0;
  const double zScore = NormalDistributionQuantile(confidenceLevel);
  const double lowerVariance = 0.0025;
  const double upperVariance = 0.01;
  const double reportedVariance = 0.5 * (lowerVariance + upperVariance);
  const std::vector<std::vector<double>> component = {
      {1e-3},
      {0.5},
      {reportedVariance},
      {0.5 - zScore * std::sqrt(lowerVariance)},
      {0.5 + zScore * std::sqrt(upperVariance)}};
  const std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults = {
      {"A", component}, {"B", component}};

  const auto averaged =
      UniformAverageKeyedDataVectors(componentResults, std::tuple<int, int, int>{2, 3, 4}, confidenceLevel);

  EXPECT_NEAR(0.5 - averaged[3][0], zScore * std::sqrt(lowerVariance / 2.0), ROUNDING_TOLERANCE);
  EXPECT_NEAR(averaged[4][0] - 0.5, zScore * std::sqrt(upperVariance / 2.0), ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief A one-component aggregate preserves every stored statistic exactly.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, UniformAveragePreservesSingleComponent) {
  const std::vector<std::vector<double>> component = {{1e-3}, {0.4}, {0.02}, {0.31}, {0.52}};
  const std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults = {{"only", component}};

  EXPECT_EQ(UniformAverageKeyedDataVectors(componentResults, std::tuple<int, int, int>{2, 3, 4}, 95.0), component);
}

////////////////////////////////////////////////////////////
/// @brief Nested component averaging propagates both ensemble levels.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, UniformAverageNestedAggregationMatchesHandCalculation) {
  constexpr double confidenceLevel = 95.0;
  const double zScore = NormalDistributionQuantile(confidenceLevel);
  const auto AggregateCircuit = [zScore, confidenceLevel](double firstMean, double secondMean) {
    const std::unordered_map<std::string, std::vector<std::vector<double>>> components = {
        {"first", {{1e-3}, {firstMean}, {0.0}, {firstMean}, {firstMean}}},
        {"second", {{1e-3}, {secondMean}, {0.0}, {secondMean}, {secondMean}}}};
    return UniformAverageKeyedDataVectors(components, std::tuple<int, int, int>{2, 3, 4}, confidenceLevel);
  };

  const auto firstCircuit = AggregateCircuit(0.2, 0.4);
  const auto secondCircuit = AggregateCircuit(0.6, 0.8);
  ASSERT_NEAR(firstCircuit[2][0], 0.01, ROUNDING_TOLERANCE);
  ASSERT_NEAR(secondCircuit[2][0], 0.01, ROUNDING_TOLERANCE);

  const std::unordered_map<std::string, std::vector<std::vector<double>>> circuits = {
      {"first", firstCircuit}, {"second", secondCircuit}};
  const auto averaged = UniformAverageKeyedDataVectors(circuits, std::tuple<int, int, int>{2, 3, 4}, confidenceLevel);

  constexpr double expectedVariance = 0.04;
  EXPECT_NEAR(averaged[1][0], 0.5, ROUNDING_TOLERANCE);
  EXPECT_NEAR(averaged[2][0], expectedVariance, ROUNDING_TOLERANCE);
  EXPECT_NEAR(averaged[3][0], 0.5 - zScore * std::sqrt(expectedVariance), ROUNDING_TOLERANCE);
  EXPECT_NEAR(averaged[4][0], 0.5 + zScore * std::sqrt(expectedVariance), ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Direct-data discovery finds strengths off the configured grid, per noise placement, and skips empty files
///        and folders that are not strengths.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, DiscoverDirectChannelInfidelitiesFindsOffGridDataFiles) {
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::create_directories(DATA_PATH);

  const std::string circuitConfig = "Memory(+Z)";
  const std::string encodingScheme = "None";
  const std::string noiseScheme = "Depolarizing";
  const std::string simulatorIdentifier = "StateVector";
  const std::string decoderName = "NATIVE";
  const auto experimentPath = Experiment::GetExperimentPath(
      circuitConfig, encodingScheme, noiseScheme, DEFAULT_PHYSICAL_METRIC, simulatorIdentifier, decoderName);
  const auto experimentDir = DATA_PATH / experimentPath;
  const auto beforeExperimentDir = DATA_PATH /
      Experiment::GetExperimentPath(circuitConfig,
                                    encodingScheme,
                                    noiseScheme,
                                    DEFAULT_PHYSICAL_METRIC,
                                    simulatorIdentifier,
                                    decoderName,
                                    NoisePlacement::BEFORE);

  TestCollationWriteDirectTrialFile(
      experimentDir / "2.000e-05" / TrialStorageFile("StateVector", 0, "data.bin.zst"), {0.999});
  TestCollationWriteDirectTrialFile(
      experimentDir / "3.000e-05" / TrialStorageFile("StateVector", 0, "data.bin.zst"), {0.998});
  TestCollationWriteDirectTrialFile(
      beforeExperimentDir / "2.500e-05" / TrialStorageFile("StateVector", 0, "data.bin.zst"), {0.997});
  std::filesystem::create_directories(experimentDir / "4.000e-05" / "Direct");
  std::ofstream emptyDataFile(
      experimentDir / "4.000e-05" / TrialStorageFile("StateVector", 0, "data.bin.zst"), std::ios::binary);
  ASSERT_TRUE(emptyDataFile.is_open());
  std::filesystem::create_directories(experimentDir / "not-a-number");

  const auto channelInfidelities = DiscoverDirectChannelInfidelitiesWithDataOnDisk(
      circuitConfig,
      encodingScheme,
      noiseScheme,
      DEFAULT_PHYSICAL_METRIC,
      simulatorIdentifier,
      decoderName,
      1e-5,
      3.5e-5);

  ASSERT_EQ(channelInfidelities.size(), 2u);
  EXPECT_DOUBLE_EQ(channelInfidelities[0], 2e-5);
  EXPECT_DOUBLE_EQ(channelInfidelities[1], 3e-5);

  const auto beforeChannelInfidelities = DiscoverDirectChannelInfidelitiesWithDataOnDisk(
      circuitConfig,
      encodingScheme,
      noiseScheme,
      DEFAULT_PHYSICAL_METRIC,
      simulatorIdentifier,
      decoderName,
      1e-5,
      3.5e-5,
      NoisePlacement::BEFORE);
  ASSERT_EQ(beforeChannelInfidelities.size(), 1u);
  EXPECT_DOUBLE_EQ(beforeChannelInfidelities.front(), 2.5e-5);
}

////////////////////////////////////////////////////////////
/// @brief Direct collation fits the strengths that have data, including ones off the configured grid.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, DirectCollationUsesAvailableOffGridDataFiles) {
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::create_directories(DATA_PATH);
  std::filesystem::create_directories(RESULTS_PATH);

  const std::string circuitConfig = "Memory(+Z)";
  const std::string encodingScheme = "None";
  const std::string noiseFile = TestCollationWriteDirectCollationNoiseConfig("test_direct_off_grid_collation.json");
  const std::string simulatorIdentifier = "StateVector";
  const std::string decoderName = "NATIVE";
  const std::tuple<double, double, std::size_t> noiseRange = {1e-5, 4e-5, 4};
  const auto experimentPath = Experiment::GetExperimentPath(
      circuitConfig, encodingScheme, noiseFile, DEFAULT_PHYSICAL_METRIC, simulatorIdentifier, decoderName);
  std::filesystem::remove_all(RESULTS_PATH / "CollatedData" / experimentPath);
  Experiment experiment(
      circuitConfig,
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      encodingScheme,
      {decoderName},
      simulatorIdentifier,
      false);
  const auto experimentDir = DATA_PATH / experimentPath;

  TestCollationWriteDirectTrialFile(
      experimentDir / "2.000e-05" / TrialStorageFile("StateVector", 0, "data.bin.zst"), {0.9990, 0.9988});
  TestCollationWriteDirectTrialFile(
      experimentDir / "3.000e-05" / TrialStorageFile("StateVector", 0, "data.bin.zst"), {0.9980, 0.9978});

  TestCollationScopedStreamSilencer silence;
  ASSERT_NO_THROW(
      CollateData(experiment, circuitConfig, encodingScheme, noiseRange, decoderName, 95.0, "None", {"NIS"}, 2));

  const auto fitData = ReadData(RESULTS_PATH / "CollatedData" / experimentPath / "Fit_Data.txt");
  ASSERT_EQ(fitData.size(), 5u);
  ASSERT_EQ(fitData[0].size(), 2u);
  EXPECT_DOUBLE_EQ(fitData[0][0], 2e-5);
  EXPECT_DOUBLE_EQ(fitData[0][1], 3e-5);
}

////////////////////////////////////////////////////////////
/// @class MWPMWorkflowTest
/// @brief Isolates minimum-weight perfect matching (MWPM) workflow data and caches while exercising both simulator
///        storage formats.
///
/// Each test uses fresh directories under Testing and retains its generated evidence.
////////////////////////////////////////////////////////////
class MWPMWorkflowTest : public ::testing::TestWithParam<std::string> {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Gives each workflow a fresh test-only output and resource directory.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      const auto suffix = "MWPMWorkflow-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
      DATA_PATH /= suffix;
      RESULTS_PATH /= suffix;
      RESOURCES_PATH /= suffix;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restores test roots.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      ApplyTestPathRedirects();
    }
};

////////////////////////////////////////////////////////////
/// @brief All modes survive selection, run/export, warm append, import, and collation with separate paths.
///
/// Z-only noise preserves Memory(+Z), providing an exact zero-infidelity check for both backends.
////////////////////////////////////////////////////////////
TEST_P(MWPMWorkflowTest, ExportReloadAndCollateAllModes) {
  const std::string simulator = GetParam();
  const std::string circuitConfig = "Memory(+Z)";
  const std::string encodingScheme = "RepetitionCode(Z|3)";
  const std::string noiseScheme = "Depolarizing(X:0|Y:0|Z:1)[CodeCapacity]";
  const std::string metric = "ChannelInfidelity(AVG)";
  const std::tuple<double, double, std::size_t> noiseRange = {0.01, 0.02, 2};
  const std::vector<std::string> requested = {"MWPM(Adaptive)", "MWPM(UniformGeneral)", "MWPM(UniformPauli)"};
  Encoding encoding(encodingScheme);
  const auto selected = Encoding::FilterSupportedDecoders(encoding(), requested);
  ASSERT_EQ(selected, requested);
  std::set<std::filesystem::path> paths;
  for (std::size_t modeIndex = 0; modeIndex < selected.size(); ++modeIndex) {
    const auto& mode = selected[modeIndex];
    SCOPED_TRACE(simulator + " / " + mode);
    const auto canonical = Decoding::ConstructDecoderIdentifier(mode);
    const auto safe = Decoding::ConstructDecoderIdentifier(mode, true);
    const std::size_t initialTrials = 16 + modeIndex;
    const std::size_t extraTrials = 4 + modeIndex;
    std::filesystem::path relativePath;
    std::set<std::size_t> faultCounts;
    {
      Experiment experiment(circuitConfig, noiseScheme, noiseRange, metric, encodingScheme, {mode}, simulator);
      const auto experimentPaths = experiment.GetExperimentPaths();
      ASSERT_EQ(experimentPaths.size(), 1u);
      EXPECT_FALSE(experimentPaths.contains(NATIVE_DECODER_IDENTIFIER));
      ASSERT_TRUE(experimentPaths.contains(canonical));
      relativePath = experimentPaths.at(canonical);
      EXPECT_EQ(relativePath.filename(), safe);
      EXPECT_EQ(
          relativePath,
          Experiment::GetExperimentPath(circuitConfig, encodingScheme, noiseScheme, metric, simulator, mode));
      EXPECT_TRUE(paths.insert(relativePath).second);
      if (simulator == "StabilizerState") {
        for (std::size_t k = 0; k <= experiment.GetFaultLocationCount(); ++k) {
          faultCounts.insert(k);
        }
      } else {
        faultCounts.insert(0);
      }
      for (const double p : {0.01, 0.02}) {
        for (const auto k : faultCounts) {
          ASSERT_NO_THROW(experiment.UpdateNoiseParameter(p, k));
          ASSERT_NO_THROW(experiment.Run(initialTrials, false));
          ASSERT_NO_THROW(experiment.Export());
        }
      }
    }
    Experiment reloaded(circuitConfig, noiseScheme, noiseRange, metric, encodingScheme, {mode}, simulator);
    for (const double p : {0.01, 0.02}) {
      for (const auto k : faultCounts) {
        const auto directory = DATA_PATH / relativePath / ToScientificString(p);
        const auto statsPath = directory / TrialStorageFile(simulator, k, "cumulative_stats.bin");
        ASSERT_TRUE(std::filesystem::exists(statsPath));
        EXPECT_EQ(ReadExperimentStatsFromFile(statsPath).totalNumTrials, initialTrials);
        ASSERT_NO_THROW(reloaded.UpdateNoiseParameter(p, k));
        ASSERT_NO_THROW(reloaded.Run(extraTrials, false));
        ASSERT_NO_THROW(reloaded.Export());
        const auto stats = ReadExperimentStatsFromFile(statsPath);
        EXPECT_EQ(stats.totalNumTrials, initialTrials + extraTrials);
        std::ifstream input(directory / TrialStorageFile(simulator, k, "data.bin.zst"), std::ios::binary);
        ASSERT_TRUE(input.is_open());
        std::vector<TrialData> trials;
        std::size_t count = 0;
        while (ReadCompressedTrialDataBatch(input, trials)) {
          count += trials.size();
        }
        EXPECT_EQ(count, initialTrials + extraTrials);
      }
    }
    ASSERT_NO_THROW(CollateData(reloaded, circuitConfig, encodingScheme, noiseRange, mode, 95.0, "None", {"NIS"}, 64));
    for (const double p : {0.01, 0.02}) {
      const auto imported = reloaded.Import(p, {p}, faultCounts, canonical, 64, false);
      for (const auto k : faultCounts) {
        EXPECT_EQ(imported.at(QuantizeDouble(p)).at(k).totalNumTrials, initialTrials + extraTrials);
      }
    }
    const auto filename = ((simulator == "StabilizerState") ? "NIS_Collated_Data.txt" : "Collated_Data.txt");
    const auto collated = ReadData(RESULTS_PATH / "CollatedData" / relativePath / filename);
    ASSERT_EQ(collated.size(), 5u);
    ASSERT_EQ(collated[0].size(), 2u);
    EXPECT_DOUBLE_EQ(collated[0][0], 0.01);
    EXPECT_DOUBLE_EQ(collated[0][1], 0.02);
    EXPECT_NEAR(collated[1][0], 0.0, ROUNDING_TOLERANCE);
    EXPECT_NEAR(collated[1][1], 0.0, ROUNDING_TOLERANCE);
    for (const auto& column : collated) {
      ASSERT_EQ(column.size(), 2u);
      for (const double value : column) {
        EXPECT_TRUE(std::isfinite(value));
      }
    }
    if (simulator == "StabilizerState") {
      // Retain the endpoint moments while exercising reference-only endpoint recovery.
      const auto endpoint = reloaded.GetFaultLocationCount();
      for (const double p : {0.01, 0.02}) {
        const auto raw =
            DATA_PATH / relativePath / ToScientificString(p) / TrialStorageFile(simulator, endpoint, "data.bin.zst");
        std::filesystem::rename(raw, raw.string() + ".retained");
      }
      EXPECT_NO_THROW(
          CollateData(reloaded, circuitConfig, encodingScheme, noiseRange, mode, 95.0, "None", {"NIS"}, 64));
      for (const double p : {0.01, 0.02}) {
        const auto raw =
            DATA_PATH / relativePath / ToScientificString(p) / TrialStorageFile(simulator, endpoint, "data.bin.zst");
        std::filesystem::rename(raw.string() + ".retained", raw);
        const auto fit =
            ReadData(RESULTS_PATH / "CollatedData" / relativePath / ToScientificString(p) / "NIS_Data_Fit.txt");
        ASSERT_EQ(fit.size(), 5u);
        ASSERT_FALSE(fit[1].empty());
        EXPECT_NEAR(fit[1].back(), 1.0, ROUNDING_TOLERANCE);
      }
    }
  }
  EXPECT_EQ(paths.size(), 3u);
}

////////////////////////////////////////////////////////////
/// @brief Runs the MWPM workflow on the stabilizer and frame-factored backends.
////////////////////////////////////////////////////////////
INSTANTIATE_TEST_SUITE_P(MWPMModes, MWPMWorkflowTest, ::testing::Values("StabilizerState", "FrameFactoredStateVector"));

////////////////////////////////////////////////////////////
/// @brief Collation rejects inconsistent counts but retains genuine zero-acceptance observations.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, AcceptanceAccountingDistinguishesInvalidAndZeroCounts) {
  const std::string circuitConfig = "Memory(+X)";
  const std::string encodingScheme = "FourTwoTwoCode";
  const std::string noiseScheme = "Depolarizing[GateLevel]";
  const double channelInfidelity = 1e-2;
  const std::tuple<double, double, std::size_t> noiseRange = {channelInfidelity, channelInfidelity, 1};
  Experiment experiment(
      circuitConfig,
      noiseScheme,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      encodingScheme,
      {"NATIVE"},
      "StabilizerState",
      false,
      false,
      0.85,
      false,
      true,
      1,
      2,
      99.0);
  const auto experimentPath = experiment.GetExperimentPaths().at("NATIVE");
  const auto directory = DATA_PATH / experimentPath / ToScientificString(channelInfidelity);
  const auto collatedDirectory = RESULTS_PATH / "CollatedData" / experimentPath;
  std::filesystem::create_directories(directory);

  for (const auto& [accepted, attempts, valid] : std::vector<std::tuple<std::size_t, double, bool>>{
           {4, 2.0, false},
           {0, -1.0, false},
           {4, std::numeric_limits<double>::infinity(), false},
           {0, 8.0, true},
           {0, 0.0, true},
           {4, 8.0, true}}) {
    SCOPED_TRACE("accepted=" + std::to_string(accepted) + ", attempted=" + std::to_string(attempts));
    std::filesystem::remove_all(collatedDirectory);
    for (const std::size_t k : {1u, 2u, 3u}) {
      const std::size_t count = ((k == 2) ? accepted : 64);
      ExperimentStats stats;
      std::vector<TrialData> trials;
      for (std::size_t i = 0; i < count; ++i) {
        TrialData trial;
        trial.trialWeight = 1.0;
        trial.trialExpectation = ((k == 1) ? 0.9 : 0.4);
        trial.SetFaultConfiguration({});
        AccumulateExperimentStats(stats, 1.0, trial.trialExpectation, 1.0, 1.0);
        trials.push_back(std::move(trial));
      }
      std::ofstream raw(directory / (std::to_string(k) + "_data.bin.zst"), std::ios::binary);
      ASSERT_TRUE(raw.is_open());
      WriteCompressedTrialDataBatch(raw, trials);
      std::ofstream rejected(directory / (std::to_string(k) + "_rejected_configurations.bin.zst"), std::ios::binary);
      ASSERT_TRUE(rejected.is_open());
      const std::size_t rejectedCount = ((k == 2 && valid && attempts >= accepted) ? attempts - accepted : 0);
      WriteCompressedRejectedConfigurationBatch(rejected, std::vector<RejectedTrialData>(rejectedCount));
      if (k == 2) {
        stats.totalConfigurationAttempts = attempts;
      }
      WriteExperimentStatsToFile(directory / (std::to_string(k) + "_cumulative_stats.bin"), stats);
    }
    TestCollationScopedStreamSilencer silence;
    if (!valid) {
      try {
        CollateData(experiment, circuitConfig, encodingScheme, noiseRange, "NATIVE", 99.0, "None", {"NIS"}, 64);
        FAIL() << "Inconsistent acceptance accounting was not rejected";
      } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("inconsistent acceptance accounting at k=2"), std::string::npos);
      }
      continue;
    }
    ASSERT_NO_THROW(
        CollateData(experiment, circuitConfig, encodingScheme, noiseRange, "NATIVE", 99.0, "None", {"NIS"}, 64));
    const auto observations =
        ReadData(collatedDirectory / ToScientificString(channelInfidelity) / "Acceptance_Data_Real.txt");
    ASSERT_GE(observations.size(), 2u);
    const auto position = std::find(observations[0].begin(), observations[0].end(), 2.0);
    if (attempts == 0.0) {
      EXPECT_EQ(position, observations[0].end());
    } else {
      ASSERT_NE(position, observations[0].end());
      EXPECT_DOUBLE_EQ(observations[1][position - observations[0].begin()], accepted / attempts);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief FourTwoTwo collation weights fitted strata by the acceptance-conditioned fault distribution.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, FourTwoTwoCollationUsesConditionalFaultDistribution) {
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::remove_all(RESULTS_PATH / "CollatedData");
  std::filesystem::create_directories(DATA_PATH);
  std::filesystem::create_directories(RESULTS_PATH);

  const std::string circuitConfig = "Memory(+X)";
  const std::string encodingScheme = "FourTwoTwoCode";
  const std::string noiseScheme = "Depolarizing[GateLevel]";
  const std::string simulatorIdentifier = "StabilizerState";
  const std::string decoderName = "NATIVE";
  const double channelInfidelity = 1e-2;
  const std::tuple<double, double, std::size_t> noiseRange = {channelInfidelity, channelInfidelity, 1};
  Experiment experiment(
      circuitConfig,
      noiseScheme,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      encodingScheme,
      {decoderName},
      simulatorIdentifier,
      false,
      false,
      0.85,
      false,
      true,
      1,
      2,
      99.0);
  const auto experimentPath =
      experiment.GetExperimentPaths().at(Decoding::ConstructDecoderIdentifier(decoderName, true));

  constexpr std::size_t acceptedTrials = 64;
  const auto WriteRejectionStratum =
      [&](const std::size_t faultCount, const double expectation, const std::size_t rejectionsPerAcceptedTrial) {
        const std::filesystem::path directory = DATA_PATH / experimentPath / ToScientificString(channelInfidelity);
        std::filesystem::create_directories(directory);
        std::ofstream rawTrials(directory / (std::to_string(faultCount) + "_data.bin.zst"), std::ios::binary);
        ASSERT_TRUE(rawTrials.is_open());
        ExperimentStats stats;
        std::vector<TrialData> trials;
        for (std::size_t trialIndex = 0; trialIndex < acceptedTrials; ++trialIndex) {
          TrialData trial;
          trial.trialWeight = 1.0;
          trial.trialExpectation = expectation;
          trial.configurationAcceptanceProbability = 1.0 / (1.0 + rejectionsPerAcceptedTrial);
          trial.SetFaultConfiguration({});
          AccumulateExperimentStats(stats, trial.trialWeight, trial.trialExpectation, 1.0, 1.0);
          trials.push_back(std::move(trial));
        }
        WriteCompressedTrialDataBatch(rawTrials, trials);
        rawTrials.close();
        const std::vector<RejectedTrialData> rejectedConfigurations(acceptedTrials * rejectionsPerAcceptedTrial);
        std::ofstream rejectedOut(
            directory / (std::to_string(faultCount) + "_rejected_configurations.bin.zst"), std::ios::binary);
        ASSERT_TRUE(rejectedOut.is_open());
        WriteCompressedRejectedConfigurationBatch(rejectedOut, rejectedConfigurations);
        rejectedOut.close();
        stats.totalConfigurationAttempts += rejectedConfigurations.size();
        WriteExperimentStatsToFile(directory / (std::to_string(faultCount) + "_cumulative_stats.bin"), stats);
      };
  WriteRejectionStratum(1, 0.9, 1);
  WriteRejectionStratum(2, 0.4, 3);

  TestCollationScopedStreamSilencer silence;
  ASSERT_NO_THROW(CollateData(
      experiment, circuitConfig, encodingScheme, noiseRange, decoderName, 99.0, "None", {"NIS"}, acceptedTrials));

  const std::filesystem::path collatedDirectory = RESULTS_PATH / "CollatedData" / experimentPath;
  const auto acceptanceData =
      ReadData(collatedDirectory / ToScientificString(channelInfidelity) / "Acceptance_Data_Real.txt");
  ASSERT_GE(acceptanceData.size(), 3u);
  ASSERT_EQ(acceptanceData[0].size(), 2u);
  EXPECT_DOUBLE_EQ(acceptanceData[1][0], 0.5);
  EXPECT_DOUBLE_EQ(acceptanceData[1][1], 0.25);

  const auto fittedStrata = ReadData(collatedDirectory / ToScientificString(channelInfidelity) / "NIS_Data_Fit.txt");
  ASSERT_GE(fittedStrata.size(), 2u);
  ASSERT_EQ(fittedStrata[0].size(), fittedStrata[1].size());
  std::map<std::size_t, double> fittedFidelityByFaultCount;
  for (std::size_t index = 0; index < fittedStrata[0].size(); ++index) {
    fittedFidelityByFaultCount[static_cast<std::size_t>(std::llround(fittedStrata[0][index]))] = fittedStrata[1][index];
  }

  const auto acceptancePredictor = Encoding::GetAcceptancePredictor(
      encodingScheme,
      circuitConfig,
      {{1, acceptedTrials}, {2, acceptedTrials}},
      {{1, 2 * acceptedTrials}, {2, 4 * acceptedTrials}});
  const auto unconditionalDistribution = experiment.GetFaultDistribution(channelInfidelity);
  const auto conditionalDistribution =
      BuildConditionalFaultDistribution(unconditionalDistribution, acceptancePredictor);
  EXPECT_DOUBLE_EQ(fittedFidelityByFaultCount.at(0), 1.0);
  EXPECT_DOUBLE_EQ(fittedFidelityByFaultCount.at(1), 1.0);
  double expectedFaultCount = 0.0;
  for (const auto& [k, probability] : unconditionalDistribution) {
    expectedFaultCount += k * probability;
  }
  FidelityFitRequest request;
  request.meanFaultProbability = expectedFaultCount / experiment.GetFaultLocationCount();
  request.faultScalingExponent = experiment.GetCollationFaultProbabilityScalingExponent(channelInfidelity);
  request.faultData = {{1, {0.9, 0}}, {2, {0.4, 0}}};
  request.faultCountFitWeights = conditionalDistribution;
  request.explicitEndpointFaultCount = {2, true};
  const auto predictor = Encoding::GetFidelityPredictor(encodingScheme, request);
  for (const auto& [k, fitted] : fittedFidelityByFaultCount) {
    EXPECT_NEAR(fitted, predictor.mean(k), EVALUATION_TOLERANCE);
  }
  double conditionalFidelity = 0.0;
  double unconditionalFidelity = 0.0;
  for (const auto& [faultCount, probability] : conditionalDistribution) {
    ASSERT_TRUE(fittedFidelityByFaultCount.contains(faultCount));
    conditionalFidelity += probability * fittedFidelityByFaultCount.at(faultCount);
  }
  for (const auto& [faultCount, probability] : unconditionalDistribution) {
    ASSERT_TRUE(fittedFidelityByFaultCount.contains(faultCount));
    unconditionalFidelity += probability * fittedFidelityByFaultCount.at(faultCount);
  }

  const auto collatedData = ReadData(collatedDirectory / "NIS_Collated_Data.txt");
  ASSERT_GE(collatedData.size(), 2u);
  ASSERT_EQ(collatedData[1].size(), 1u);
  EXPECT_NEAR(
      collatedData[1][0],
      TestCollationMedianDrawInfidelity(collatedDirectory / ToScientificString(channelInfidelity) / "NIS_Point.txt"),
      ROUNDING_TOLERANCE)
      << "the reported point is the median of its projected draws";
  EXPECT_LT(
      std::abs(collatedData[1][0] - (1.0 - conditionalFidelity)),
      std::abs(collatedData[1][0] - (1.0 - unconditionalFidelity)))
      << "the draws are projected over P(k|A), not P(k)";
}

////////////////////////////////////////////////////////////
/// @brief Rejecting collation projects Clifford Noise Reduction (CliNR) strata with their signed accepted mass and
///        FourTwoTwo strata with P(A|k).
///
/// With signed trial weight w, acceptance event A and fault count K, mixed-sign accepted weights make the signed
/// accepted mass E[w*1_A | K=k] = P(A|k) E[w | A, K=k] differ from P(A|k), as amplitude damping does for CliNR. For
/// CliNR each estimator's fitted conditional fidelity F(k) must project onto
/// sum P(k) E[w*1_A | K=k] F(k) / sum P(k) E[w*1_A | K=k], including a stratum with negative signed mass; FourTwoTwo
/// projects with P(k) P(A|k). Acceptance diagnostics use P(A|k). The reference values reuse the collated fits; for
/// FourTwoTwo the fit is also compared with a predictor rebuilt from the imported strata.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, RejectingCollationUsesEncodingAcceptanceProjection) {
  const std::string circuitConfig = "Memory(+X)";
  const std::string noiseScheme = "AmplitudeDamping[GateLevel]";
  const std::string decoderName = "NATIVE";
  const double channelInfidelity = 1e-2;
  const std::tuple<double, double, std::size_t> noiseRange = {channelInfidelity, channelInfidelity, 1};

  ////////////////////////////////////////////////////////////
  /// @struct SignedStratum
  /// @brief Synthetic accepted trials of each weight sign and the stratum's rejected attempts.
  ////////////////////////////////////////////////////////////
  struct SignedStratum {
      ////////////////////////////////////////////////////////////
      /// @brief Accepted trials with stored weight +1.
      ////////////////////////////////////////////////////////////
      std::size_t positiveTrials = 0;

      ////////////////////////////////////////////////////////////
      /// @brief Accepted trials with stored weight -1.
      ////////////////////////////////////////////////////////////
      std::size_t negativeTrials = 0;

      ////////////////////////////////////////////////////////////
      /// @brief Expectation recorded by positive-weight trials.
      ////////////////////////////////////////////////////////////
      double positiveExpectation = 0.0;

      ////////////////////////////////////////////////////////////
      /// @brief Expectation recorded by negative-weight trials.
      ////////////////////////////////////////////////////////////
      double negativeExpectation = 0.0;

      ////////////////////////////////////////////////////////////
      /// @brief Rejected configuration attempts.
      ////////////////////////////////////////////////////////////
      std::size_t rejectedAttempts = 0;
  };
  const std::map<std::size_t, SignedStratum> strata = {{1, {96, 32, 0.92, 0.98, 128}}, {2, {40, 88, 0.55, 0.70, 384}}};

  for (const std::string encodingScheme : {"FourTwoTwoCode", "CliNR(1|1)"}) {
    SCOPED_TRACE(encodingScheme);
    Experiment experiment(
        circuitConfig,
        noiseScheme,
        noiseRange,
        DEFAULT_PHYSICAL_METRIC,
        encodingScheme,
        {decoderName},
        "StabilizerState",
        false,
        false,
        0.85,
        false,
        true,
        1,
        2,
        99.0);
    ASSERT_TRUE(Encoding::CheckRejectionSupport(encodingScheme));
    const auto experimentPath =
        experiment.GetExperimentPaths().at(Decoding::ConstructDecoderIdentifier(decoderName, true));
    const auto directory = DATA_PATH / experimentPath / ToScientificString(channelInfidelity);
    const auto collatedDirectory = RESULTS_PATH / "CollatedData" / experimentPath;
    std::filesystem::remove_all(DATA_PATH / experimentPath);
    std::filesystem::remove_all(collatedDirectory);
    std::filesystem::create_directories(directory);

    std::vector<std::pair<std::size_t, double>> acceptedByFaultCount;
    std::vector<std::pair<std::size_t, double>> attemptsByFaultCount;
    std::map<std::size_t, double> acceptedWeightMeans;
    for (const auto& [faultCount, stratum] : strata) {
      ExperimentStats stats;
      std::vector<TrialData> trials;
      const std::size_t acceptedTrials = stratum.positiveTrials + stratum.negativeTrials;
      for (std::size_t trialIndex = 0; trialIndex < acceptedTrials; ++trialIndex) {
        const bool positive = (trialIndex < stratum.positiveTrials);
        TrialData trial;
        trial.trialWeight = (positive ? 1.0 : -1.0);
        trial.trialExpectation = (positive ? stratum.positiveExpectation : stratum.negativeExpectation);
        trial.configurationAcceptanceProbability =
            acceptedTrials / static_cast<double>(acceptedTrials + stratum.rejectedAttempts);
        trial.SetFaultConfiguration({});
        AccumulateExperimentStats(stats, trial.trialWeight, trial.trialExpectation, 1.0, 1.0);
        trials.push_back(std::move(trial));
      }
      std::ofstream rawTrials(directory / (std::to_string(faultCount) + "_data.bin.zst"), std::ios::binary);
      ASSERT_TRUE(rawTrials.is_open());
      WriteCompressedTrialDataBatch(rawTrials, trials);
      rawTrials.close();
      std::ofstream rejectedOut(
          directory / (std::to_string(faultCount) + "_rejected_configurations.bin.zst"), std::ios::binary);
      ASSERT_TRUE(rejectedOut.is_open());
      WriteCompressedRejectedConfigurationBatch(rejectedOut, std::vector<RejectedTrialData>(stratum.rejectedAttempts));
      rejectedOut.close();
      stats.totalConfigurationAttempts += stratum.rejectedAttempts;
      WriteExperimentStatsToFile(directory / (std::to_string(faultCount) + "_cumulative_stats.bin"), stats);
      acceptedByFaultCount.emplace_back(faultCount, acceptedTrials);
      attemptsByFaultCount.emplace_back(faultCount, stats.totalConfigurationAttempts);
      const double denormalization = experiment.GetTrialWeightDenormalizationFactor(channelInfidelity, faultCount);
      ASSERT_GT(denormalization, 1.0) << "Amplitude damping should require signed weight denormalization.";
      acceptedWeightMeans[faultCount] = denormalization * stats.totalWeightSum / stats.totalNumTrials;
    }

    {
      TestCollationScopedStreamSilencer silence;
      ASSERT_NO_THROW(CollateData(
          experiment, circuitConfig, encodingScheme, noiseRange, decoderName, 99.0, "None", {"NIS", "IS"}, 128));
    }

    const auto acceptancePredictor =
        Encoding::GetAcceptancePredictor(encodingScheme, circuitConfig, acceptedByFaultCount, attemptsByFaultCount);
    const auto pointDirectory = collatedDirectory / ToScientificString(channelInfidelity);
    const auto acceptanceData = ReadData(pointDirectory / "Acceptance_Data_Real.txt");
    ASSERT_EQ(acceptanceData.size(), 3u);
    ASSERT_EQ(acceptanceData[0], (std::vector<double>{1.0, 2.0}));
    EXPECT_DOUBLE_EQ(acceptanceData[1][0], 0.5);
    EXPECT_DOUBLE_EQ(acceptanceData[1][1], 0.25);
    EXPECT_DOUBLE_EQ(acceptanceData[2][0], acceptancePredictor(1));
    EXPECT_DOUBLE_EQ(acceptanceData[2][1], acceptancePredictor(2));

    const auto SignedAcceptance = [&](const std::size_t faultCount) {
      const double acceptedWeightMean =
          ((faultCount == 0) ? 1.0 : acceptedWeightMeans.at(std::min<std::size_t>(faultCount, 2)));
      return acceptancePredictor(faultCount) * acceptedWeightMean;
    };
    EXPECT_GT(std::abs(SignedAcceptance(1) / acceptancePredictor(1) - 1.0), 0.05);
    EXPECT_LT(SignedAcceptance(2), 0.0);
    const bool signedProjection = Encoding::UsesSignedAcceptanceProjection(encodingScheme);
    EXPECT_EQ(signedProjection, (encodingScheme != "FourTwoTwoCode"));
    const auto ProjectionWeight = [&](const std::size_t faultCount) {
      return (signedProjection ? SignedAcceptance(faultCount) : acceptancePredictor(faultCount));
    };
    const auto ReadFitByFaultCount = [&](const std::string& estimator) {
      const auto fit = ReadData(pointDirectory / (estimator + "_Data_Fit.txt"));
      std::map<std::size_t, double> fidelityByFaultCount;
      for (std::size_t index = 0; index < fit[0].size(); ++index) {
        fidelityByFaultCount[static_cast<std::size_t>(std::llround(fit[0][index]))] = fit[1][index];
      }
      return fidelityByFaultCount;
    };
    const auto nisFit = ReadFitByFaultCount("NIS");
    const auto isFit = ReadFitByFaultCount("IS");
    const auto faultDistribution = experiment.GetFaultDistribution(channelInfidelity);
    double proposalMass = 0.0;
    double signedMass = 0.0;
    double nisJointMass = 0.0;
    double isJointMass = 0.0;
    double proposalNormalizedNIS = 0.0;
    for (const auto& [faultCount, probability] : faultDistribution) {
      ASSERT_TRUE(nisFit.contains(faultCount));
      ASSERT_TRUE(isFit.contains(faultCount));
      proposalMass += probability * acceptancePredictor(faultCount);
      signedMass += probability * ProjectionWeight(faultCount);
      nisJointMass += probability * ProjectionWeight(faultCount) * nisFit.at(faultCount);
      isJointMass += probability * ProjectionWeight(faultCount) * isFit.at(faultCount);
      proposalNormalizedNIS += probability * acceptancePredictor(faultCount) * nisFit.at(faultCount);
    }
    proposalNormalizedNIS /= proposalMass;
    const double expectedNIS = nisJointMass / signedMass;
    const double expectedIS = isJointMass / signedMass;

    const auto nisCollated = ReadData(collatedDirectory / "NIS_Collated_Data.txt");
    const auto isCollated = ReadData(collatedDirectory / "IS_Collated_Data.txt");
    ASSERT_EQ(nisCollated[1].size(), 1u);
    ASSERT_EQ(isCollated[1].size(), 1u);
    for (const auto& [estimator, collated, expected] :
         {std::tuple{std::string("NIS"), nisCollated[1][0], expectedNIS},
          std::tuple{std::string("IS"), isCollated[1][0], expectedIS}}) {
      const double median = TestCollationMedianDrawInfidelity(pointDirectory / (estimator + "_Point.txt"));
      EXPECT_NEAR(collated, (std::isnan(median) ? 1.0 - expected : median), ROUNDING_TOLERANCE) << estimator;
    }
    constexpr double normalizationEffect = 1e-4;
    constexpr double projectionTolerance = 1e-14;
    if (signedProjection) {
      EXPECT_GT(std::abs(expectedNIS - proposalNormalizedNIS), normalizationEffect)
          << "P(A|k) normalization must give a different result for this signed fixture.";
    } else {
      EXPECT_NEAR(expectedNIS, proposalNormalizedNIS, projectionTolerance);
    }

    const auto product = ReadFaultCountData(pointDirectory / "NIS_FaultCount.bin", 99.0, {}, false);
    ASSERT_EQ(product.probability.size(), 2u);
    ASSERT_EQ(product.probability[0].size(), faultDistribution.size());
    for (std::size_t index = 0; index < faultDistribution.size(); ++index) {
      const auto [faultCount, probability] = faultDistribution[index];
      EXPECT_DOUBLE_EQ(product.probability[0][index], static_cast<double>(faultCount));
      EXPECT_NEAR(
          product.probability[1][index], probability * ProjectionWeight(faultCount) / signedMass, projectionTolerance);
    }
    if (signedProjection) {
      EXPECT_LT(product.probability[1][2], 0.0) << "Signed P(k|A) entries are retained, not clipped.";
    }

    if (encodingScheme == "FourTwoTwoCode") {
      double expectedFaultCount = 0.0;
      for (const auto& [faultCount, probability] : faultDistribution) {
        expectedFaultCount += faultCount * probability;
      }
      const auto imported = experiment.Import(channelInfidelity, {channelInfidelity}, {1, 2}, decoderName, 128, false);
      auto [nisData, nisColumns] = ComputeNISEstimators(imported.at(QuantizeDouble(channelInfidelity)), 99.0);
      (void)nisColumns;
      FidelityFitRequest request;
      request.meanFaultProbability = expectedFaultCount / experiment.GetFaultLocationCount();
      request.faultScalingExponent = experiment.GetCollationFaultProbabilityScalingExponent(channelInfidelity);
      request.faultData = nisData;
      request.faultCountFitWeights = BuildConditionalFaultDistribution(faultDistribution, acceptancePredictor);
      request.explicitEndpointFaultCount = {2, true};
      const auto predictor = Encoding::GetFidelityPredictor(encodingScheme, request);
      for (const auto& [faultCount, fitted] : nisFit) {
        EXPECT_NEAR(fitted, predictor.mean(faultCount), EVALUATION_TOLERANCE);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Importance-sampling (IS) collation of one stored trial reports its expectation times the trial-weight
///        denormalization factor and writes the collated and fitted series.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, ISCollationInitializesTrialWeightDenormalization) {
  const std::string circuitConfig = "Memory(+Z)";
  const std::string encodingScheme = "RotatedSurfaceCode(3)";
  const std::string noiseScheme = "AmplitudeDamping";
  const std::string simulatorIdentifier = "StabilizerState";
  const std::string decoderName = "MWPM";
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
  constexpr std::size_t faultCount = 2;

  const auto experimentPath = Experiment::GetExperimentPath(
      circuitConfig, encodingScheme, noiseScheme, DEFAULT_PHYSICAL_METRIC, simulatorIdentifier, decoderName);
  std::filesystem::remove_all(DATA_PATH / experimentPath);
  std::filesystem::remove_all(RESULTS_PATH / "CollatedData" / experimentPath);

  Experiment experiment(
      circuitConfig,
      noiseScheme,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      encodingScheme,
      {decoderName},
      simulatorIdentifier,
      true,
      false,
      0.85,
      true,
      true,
      faultCount,
      faultCount,
      95.0);
  const auto dataFile = DATA_PATH / experimentPath / "1.000e-03" / "2_data.bin.zst";
  std::filesystem::create_directories(dataFile.parent_path());
  {
    std::ofstream out(dataFile, std::ios::binary);
    ASSERT_TRUE(out.is_open());
    std::vector<TrialData> trials(1);
    TrialData& trial = trials.front();
    trial.trialWeight = 1.0;
    trial.trialExpectation = 0.95;
    trial.configurationAcceptanceProbability = 1.0;
    WriteCompressedTrialDataBatch(out, trials);
  }

  TestCollationScopedStreamSilencer silence;
  // Sparse shape information is regularized; the exact IS observation keeps its denormalization.
  EXPECT_NO_THROW(
      CollateData(experiment, circuitConfig, encodingScheme, noiseRange, decoderName, 95.0, "None", {"IS"}, 1));

  const auto isData = ReadData(RESULTS_PATH / "CollatedData" / experimentPath / "1.000e-03" / "IS_Data_Real.txt");
  ASSERT_GE(isData.size(), 2U);
  ASSERT_EQ(isData[0].size(), 1U);
  EXPECT_DOUBLE_EQ(isData[0][0], static_cast<double>(faultCount));
  const double weightMagnitude = experiment.GetTrialWeightDenormalizationFactor(faultCount);
  ASSERT_GT(weightMagnitude, 1.0);
  const double expectedFidelity = weightMagnitude * 0.95;
  EXPECT_NEAR(isData[1][0], expectedFidelity, ROUNDING_TOLERANCE)
      << "Both one-trial variances are zero; the tie retains direct IS with its denormalized weight.";

  const auto collatedRoot = RESULTS_PATH / "CollatedData" / experimentPath;
  EXPECT_TRUE(std::filesystem::exists(collatedRoot / "IS_Collated_Data.txt"));
  EXPECT_TRUE(std::filesystem::exists(collatedRoot / "IS_Fit_Data.txt"));
  EXPECT_TRUE(std::filesystem::exists(collatedRoot / "Collated_Data.txt"));
  EXPECT_TRUE(std::filesystem::exists(collatedRoot / "Fit_Data.txt"));
}

////////////////////////////////////////////////////////////
/// @brief The integer-grid predictor uses the supplied half-widths as bounds and their squares as variances.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, ApplyPredictorFaultCountMonteCarloHalfWidth) {
  std::function<std::tuple<double, double>(std::size_t)> Predictor =
      [](const std::size_t faultCount) -> std::tuple<double, double> {
    return {1.0 - 0.1 * faultCount, 0.05 + 0.01 * faultCount};
  };

  const auto [means, variances, lowerCI, upperCI] = ApplyPredictor(Predictor, std::vector<std::size_t>{0, 1, 2}, 99.0);

  ASSERT_EQ(means.size(), 3u);
  EXPECT_NEAR(means[1], 0.9, ROUNDING_TOLERANCE);
  EXPECT_NEAR(lowerCI[1], 0.84, ROUNDING_TOLERANCE);
  EXPECT_NEAR(upperCI[1], 0.96, ROUNDING_TOLERANCE);
  EXPECT_NEAR(variances[1], (0.05 + 0.01) * (0.05 + 0.01), ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief The floating-point predictor keeps its variances and builds normal bounds clipped to [0, 1].
////////////////////////////////////////////////////////////
TEST_F(CollationTest, ApplyPredictor) {
  std::function<std::tuple<double, double>(double)> Predictor = [](double x) -> std::tuple<double, double> {
    return {0.1 + 0.2 * x, 0.01 + 0.005 * x};
  };

  std::vector<double> inputValues = {0.0, 1.0, 2.0};
  double confidenceLevel = 95.0;  // Confidence levels are expressed as percentages.

  auto result = ApplyPredictor(Predictor, inputValues, confidenceLevel);

  auto means = std::get<0>(result);
  auto variances = std::get<1>(result);
  auto lowerCI = std::get<2>(result);
  auto upperCI = std::get<3>(result);

  EXPECT_EQ(means.size(), 3);
  EXPECT_EQ(variances.size(), 3);
  EXPECT_EQ(lowerCI.size(), 3);
  EXPECT_EQ(upperCI.size(), 3);

  EXPECT_DOUBLE_EQ(means[0], 0.1);
  EXPECT_DOUBLE_EQ(means[1], 0.3);
  EXPECT_DOUBLE_EQ(means[2], 0.5);

  EXPECT_DOUBLE_EQ(variances[0], 0.01);
  EXPECT_DOUBLE_EQ(variances[1], 0.015);
  EXPECT_DOUBLE_EQ(variances[2], 0.02);

  // Check confidence intervals (should be symmetric around mean when not clamped)
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_GT(upperCI[i], means[i]);
    EXPECT_LT(lowerCI[i], means[i]);
    // For values well within [0, 1] range, confidence intervals should be symmetric
    if (means[i] > 0.1 && means[i] < 0.9) {
      EXPECT_NEAR(upperCI[i] - means[i], means[i] - lowerCI[i], EVALUATION_TOLERANCE);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief The stratified estimator weights stratum means and bounds by probability and stratum variances by squared
///        probability.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, ComputeStratifiedEstimator) {
  std::function<std::tuple<double, double>(std::size_t)> StrataPredictor =
      [](const std::size_t faultCount) -> std::tuple<double, double> {
    return {faultCount * 0.1, faultCount * 0.01};  // mean = 0.1*faultCount, variance = 0.01*faultCount
  };

  std::vector<std::pair<std::size_t, double>> faultDistribution = {{1, 0.5}, {2, 0.3}, {3, 0.2}};

  double confidenceLevel = 95.0;  // Confidence levels are expressed as percentages.

  auto result = ComputeStratifiedEstimator(StrataPredictor, faultDistribution, confidenceLevel);

  double mean = std::get<0>(result);
  double variance = std::get<1>(result);
  double lowerCI = std::get<2>(result);
  double upperCI = std::get<3>(result);

  const double zScore = NormalDistributionQuantile(confidenceLevel);
  const double expectedMean = 0.5 * 0.1 + 0.3 * 0.2 + 0.2 * 0.3;
  const double expectedVariance = 0.5 * 0.5 * 0.01 + 0.3 * 0.3 * 0.02 + 0.2 * 0.2 * 0.03;
  const double expectedLowerCI = 0.5 * (0.1 - zScore * std::sqrt(0.01)) + 0.3 * (0.2 - zScore * std::sqrt(0.02)) +
      0.2 * (0.3 - zScore * std::sqrt(0.03));
  const double expectedUpperCI = 0.5 * (0.1 + zScore * std::sqrt(0.01)) + 0.3 * (0.2 + zScore * std::sqrt(0.02)) +
      0.2 * (0.3 + zScore * std::sqrt(0.03));

  EXPECT_NEAR(mean, expectedMean, ROUNDING_TOLERANCE);
  EXPECT_NEAR(variance, expectedVariance, ROUNDING_TOLERANCE);
  EXPECT_NEAR(lowerCI, expectedLowerCI, ROUNDING_TOLERANCE);
  EXPECT_NEAR(upperCI, expectedUpperCI, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Stratified estimation sums over the complete fault-count distribution.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, ComputeStratifiedEstimatorUsesFullFaultDistribution) {
  const std::function<std::tuple<double, double>(std::size_t)> StrataPredictor =
      [](const std::size_t faultCount) -> std::tuple<double, double> {
    (void)(faultCount);
    return {1.0, 0.0};
  };
  const std::vector<std::pair<std::size_t, double>> faultDistribution = {{0, 0.99998}, {1, 0.00001}, {2, 0.00001}};

  const auto [mean, variance, lowerCI, upperCI] = ComputeStratifiedEstimator(StrataPredictor, faultDistribution, 99.0);

  EXPECT_DOUBLE_EQ(mean, 1.0);
  EXPECT_DOUBLE_EQ(variance, 0.0);
  EXPECT_DOUBLE_EQ(lowerCI, 1.0);
  EXPECT_DOUBLE_EQ(upperCI, 1.0);
}

////////////////////////////////////////////////////////////
/// @brief The stratified estimator keeps signed IS stratum values.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, StratifiedEstimatorRetainsSignedISStratumValues) {
  const std::function<std::tuple<double, double>(std::size_t)> Predictor = [](const std::size_t faultCount) {
    if (faultCount == 5) {
      return std::make_tuple(-2.0, 0.25);
    }
    return std::make_tuple(1.0, 0.0);
  };
  const std::vector<std::pair<std::size_t, double>> faultDistribution = {{0, 0.9}, {5, 0.1}};

  const auto [mean, variance, lowerCI, upperCI] = ComputeStratifiedEstimator(Predictor, faultDistribution, 95.0);

  EXPECT_NEAR(mean, 0.7, ROUNDING_TOLERANCE);
  EXPECT_NEAR(variance, 0.0025, ROUNDING_TOLERANCE);
  EXPECT_LT(lowerCI, mean);
  EXPECT_GT(upperCI, mean);
}

////////////////////////////////////////////////////////////
/// @brief NIS reference moments retain the endpoint mean and variance through collation.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, NISEndpointRecoveryRetainsMeasuredStatistics) {
  const std::string circuitConfig = "Memory(+Z)";
  const std::string noiseScheme = "Depolarizing[GateLevel]";
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
  Experiment experiment(
      circuitConfig,
      noiseScheme,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|3)",
      {"Native"},
      "StabilizerState",
      false,
      false);
  const auto path = experiment.GetExperimentPaths().at("NATIVE");
  const auto dataDirectory = DATA_PATH / path;
  const auto collatedDirectory = RESULTS_PATH / "CollatedData" / path;
  std::filesystem::remove_all(dataDirectory);
  std::filesystem::remove_all(collatedDirectory);
  const auto endpoint = experiment.GetFaultLocationCount();
  ASSERT_GT(endpoint, 4u);
  for (std::size_t k : {1u, 2u, 3u, 4u}) {
    const double mean = ((k == 1) ? 1.0 : 0.5 + 0.5 * std::exp(-std::pow((k - 1.0) / 2.0, 2.0)));
    std::vector<double> observations(100, mean);
    if (k > 1) {
      for (std::size_t i = 0; i < observations.size(); ++i) {
        observations[i] += (i % 2 ? 0.01 : -0.01);
      }
    }
    TestCollationWriteDirectTrialFile(
        dataDirectory / ToScientificString(1e-3) / (std::to_string(k) + "_data.bin.zst"), observations);
  }
  ExperimentStats referenceStats;
  referenceStats.totalNumTrials = 1000.0;
  referenceStats.totalWeightSum = 1000.0;
  referenceStats.totalSqrWeightSum = 1000.0;
  referenceStats.totalWeightExpectSum = 720.0;
  referenceStats.totalSqrWeightExpectSum = 720.0;
  referenceStats.totalSqrWeightSqrExpectSum = 518.41;
  referenceStats.totalExpectationSum = 720.0;
  const auto referenceDirectory = dataDirectory / ToScientificString(1e-3);
  WriteExperimentStatsToFile(referenceDirectory / (std::to_string(endpoint) + "_cumulative_stats.bin"), referenceStats);
  EXPECT_FALSE(std::filesystem::exists(referenceDirectory / (std::to_string(endpoint) + "_data.bin.zst")));
  std::filesystem::create_directories(collatedDirectory);
  const auto imported = experiment.Import(1e-3, {1e-3}, {1, 2, 3, 4}, "Native", 32, false);
  auto [faultData, realSeries] = ComputeNISEstimators(imported.at(QuantizeDouble(1e-3)), 95.0);
  const auto [endpointMean, endpointVariance, lowerCI, upperCI] = ComputeNISEstimators(
      referenceStats.totalWeightSum,
      referenceStats.totalWeightExpectSum,
      referenceStats.totalSqrWeightExpectSum,
      referenceStats.totalSqrWeightSqrExpectSum,
      referenceStats.totalSqrWeightSum,
      95.0);
  EXPECT_NEAR(endpointMean, 0.72, ROUNDING_TOLERANCE);
  EXPECT_NEAR(endpointVariance, 1e-8, ROUNDING_TOLERANCE);
  faultData[endpoint] = {endpointMean, endpointVariance};
  const std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>> distribution = {
      {1e-3, experiment.GetFaultDistribution(1e-3)}};
  const double alpha = experiment.GetWeakNoiseFaultProbabilityScalingExponent();
  const auto [expectedStats, parameters, expectedFit] = experiment.ModelData(
      faultData,
      95.0,
      circuitConfig,
      NATIVE_DECODER_IDENTIFIER,
      {endpoint},
      {},
      {endpoint, true},
      distribution,
      0.01,
      alpha);
  CollateData(experiment, circuitConfig, "SteaneCode(1|3)", noiseRange, "Native", 95.0, "None", {"NIS"}, 32, 0.01);
  const auto fit = ReadData(collatedDirectory / ToScientificString(1e-3) / "NIS_Data_Fit.txt");
  ASSERT_EQ(fit.size(), 5u);
  EXPECT_NEAR(fit[1].back(), expectedFit[1].back(), EVALUATION_TOLERANCE);
  EXPECT_GT(fit[1].back(), 0.5) << "the measured endpoint row counts like every other stratum";
  EXPECT_LT(fit[1].back(), endpointMean) << "the bounded decay still runs toward the 1/2 tail";

  CollateData(experiment, circuitConfig, "SteaneCode(1|3)", noiseRange, "Native", 95.0, "None", {"NIS"}, 32, 0.0);
  const auto absoluteFit = ReadData(collatedDirectory / ToScientificString(1e-3) / "NIS_Data_Fit.txt");
  EXPECT_NEAR(absoluteFit[1].back(), fit[1].back(), EVALUATION_TOLERANCE);
  const auto [halfStats, halfParameters, halfFit] = experiment.ModelData(
      faultData,
      95.0,
      circuitConfig,
      NATIVE_DECODER_IDENTIFIER,
      {endpoint},
      {},
      {endpoint, true},
      distribution,
      0.01,
      alpha,
      true);
  constexpr double tailTolerance = 0.01;
  EXPECT_NEAR(halfFit[1].back(), 0.5, tailTolerance);

  // The same reference-only recovery path must retain evidence of accepted, cancelling trials.
  referenceStats.totalWeightSum = 0.0;
  WriteExperimentStatsToFile(referenceDirectory / (std::to_string(endpoint) + "_cumulative_stats.bin"), referenceStats);
  ASSERT_NO_THROW(
      CollateData(experiment, circuitConfig, "SteaneCode(1|3)", noiseRange, "Native", 95.0, "None", {"NIS"}, 32, 0.01));
  const auto zeroWeightFit = ReadData(collatedDirectory / ToScientificString(1e-3) / "NIS_Data_Fit.txt");
  EXPECT_NEAR(zeroWeightFit[1].back(), 0.5, tailTolerance) << "an undefined endpoint is represented by the 1/2 tail";
}

////////////////////////////////////////////////////////////
/// @brief Collation retains a resolved sampled endpoint below the full evaluation-grid limit.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, NISCollationUsesMeasuredEndpointBelowTotalFaultLocations) {
  const std::string circuitConfig = "Random(Brickwork|4|20|179)";
  const std::string noiseScheme = "Depolarizing[GateLevel]";
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
  Experiment experiment(
      circuitConfig,
      noiseScheme,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      false,
      0.85,
      true,
      true,
      1,
      50,
      99.0);
  const auto path = experiment.GetExperimentPaths().at("NATIVE");
  const auto dataDirectory = DATA_PATH / path / ToScientificString(1e-3);
  const auto collatedDirectory = RESULTS_PATH / "CollatedData" / path;
  std::filesystem::remove_all(dataDirectory);
  std::filesystem::remove_all(collatedDirectory);
  const std::size_t totalFaultLocations = experiment.GetFaultLocationCount();
  ASSERT_GT(totalFaultLocations, 50u);

  TestCollationWriteDirectTrialFile(dataDirectory / "50_data.bin.zst", std::vector<double>(100, 0.0));
  const double exponent = std::log(std::log(0.05) / std::log(0.23)) / std::log(2.0);
  for (const std::size_t k : {1U, 2U, 3U, 4U}) {
    const double mean = std::exp(std::log(0.23) * std::pow(k, exponent));
    std::vector<double> observations(100, mean);
    for (std::size_t i = 0; i < observations.size(); ++i) {
      observations[i] += (i % 2 ? 0.001 : -0.001);
    }
    TestCollationWriteDirectTrialFile(dataDirectory / (std::to_string(k) + "_data.bin.zst"), observations);
  }
  ASSERT_FALSE(
      std::filesystem::exists(dataDirectory / (std::to_string(totalFaultLocations) + "_cumulative_stats.bin")));

  CollateData(experiment, circuitConfig, "None", noiseRange, "Native", 99.0, "None", {"NIS"}, 100, 0.0);
  const auto fit = ReadData(collatedDirectory / ToScientificString(1e-3) / "NIS_Data_Fit.txt");
  ASSERT_EQ(fit.size(), 5u);
  ASSERT_EQ(fit[0].size(), totalFaultLocations + 1);
  EXPECT_DOUBLE_EQ(fit[0].back(), totalFaultLocations);
  EXPECT_DOUBLE_EQ(fit[1].front(), 1.0);
  constexpr double fitTolerance = 1e-3;
  constexpr double zeroTailTolerance = 1e-9;
  EXPECT_NEAR(fit[1][1], 0.23, fitTolerance);
  EXPECT_NEAR(fit[1][2], 0.05, fitTolerance);
  EXPECT_LT(fit[1][50], 1e-3);
  EXPECT_NEAR(fit[1].back(), 0.0, zeroTailTolerance);
  const auto raw = ReadData(collatedDirectory / ToScientificString(1e-3) / "NIS_Data_Real.txt");
  ASSERT_EQ(raw.size(), 6u);
  EXPECT_EQ(raw[0], (std::vector<double>{1.0, 2.0, 3.0, 4.0, 50.0}));
  EXPECT_DOUBLE_EQ(raw[1].back(), 0.0);

  std::vector<double> unresolvedEndpointTrials(100, 0.0);
  std::fill_n(unresolvedEndpointTrials.begin(), 4, 1.0);
  TestCollationWriteDirectTrialFile(dataDirectory / "50_data.bin.zst", unresolvedEndpointTrials);
  ASSERT_FALSE(IsResolvedFidelityEndpoint(0.04, 0.04 * 0.96 / 100, 99.0, 0.01));
  // None retains the uncertain measured row without inventing a synthetic 0.5 anchor.
  EXPECT_NO_THROW(
      CollateData(experiment, circuitConfig, "None", noiseRange, "Native", 99.0, "None", {"NIS"}, 100, 0.01));
  const auto unchangedRaw = ReadData(collatedDirectory / ToScientificString(1e-3) / "NIS_Data_Real.txt");
  EXPECT_DOUBLE_EQ(unchangedRaw[1].back(), 0.04);
  EXPECT_GT(unchangedRaw[2].back(), 0.0);
}

////////////////////////////////////////////////////////////
/// @brief Cancelling accepted weights do not produce a falsely precise exported zero observation.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, NISOmitUndefinedAcceptedObservation) {
  std::map<std::size_t, ExperimentStats> faultData;
  faultData[2] = {10.0, 10.0, 8.0, 8.0, 6.4, 10.0, 8.0, 10.0};
  faultData[50] = {0.0, 2.0, -0.5, 0.9, 0.53, 2.0, 0.9, 2.0};
  faultData[3] = {-10.0, 10.0, -8.0, 8.0, 6.4, 10.0, 8.0, 10.0};
  const auto [modelData, columns] = ComputeNISEstimators(faultData, 95.0);
  EXPECT_TRUE(modelData.contains(2));
  EXPECT_FALSE(modelData.contains(50));
  EXPECT_TRUE(modelData.contains(3));
  EXPECT_NEAR(std::get<0>(modelData.at(3)), 0.8, ROUNDING_TOLERANCE);
  EXPECT_EQ(columns.front(), (std::vector<double>{2.0, 3.0}));
  EXPECT_DOUBLE_EQ(faultData.at(50).totalNumTrials, 2.0);
}

////////////////////////////////////////////////////////////
/// @brief Saved accepted trials with cancelling endpoint weights reach the assumed-anchor fitting path.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, NISCollationAssumesHalfForCancellingEndpointWeights) {
  const std::string circuitConfig = "Memory(+Z)";
  const std::string noiseScheme = "Depolarizing[GateLevel]";
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
  Experiment experiment(
      circuitConfig,
      noiseScheme,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|3)",
      {"Native"},
      "StabilizerState",
      false,
      false,
      0.85,
      true,
      true,
      1,
      50,
      99.0);
  const auto path = experiment.GetExperimentPaths().at("NATIVE");
  const auto dataDirectory = DATA_PATH / path / ToScientificString(1e-3);
  const auto collatedDirectory = RESULTS_PATH / "CollatedData" / path / ToScientificString(1e-3);
  std::filesystem::remove_all(dataDirectory);
  std::filesystem::remove_all(collatedDirectory);
  ASSERT_GT(experiment.GetFaultLocationCount(), 50u);

  for (const auto& [k, mean] : std::map<std::size_t, double>{{1, 0.9}, {2, 0.8}, {4, 0.65}, {8, 0.55}}) {
    std::vector<double> observations(100, mean);
    for (std::size_t i = 0; i < observations.size(); ++i) {
      observations[i] += (i % 2 ? 0.01 : -0.01);
    }
    TestCollationWriteDirectTrialFile(dataDirectory / (std::to_string(k) + "_data.bin.zst"), observations);
  }
  {
    std::ofstream out(dataDirectory / "50_data.bin.zst", std::ios::binary);
    ASSERT_TRUE(out.is_open());
    std::vector<TrialData> trials(2);
    trials[0].trialWeight = 1.0;
    trials[0].trialExpectation = 0.2;
    trials[1].trialWeight = -1.0;
    trials[1].trialExpectation = 0.7;
    for (auto& trial : trials) {
      trial.configurationAcceptanceProbability = 1.0;
    }
    WriteCompressedTrialDataBatch(out, trials);
  }
  ASSERT_NO_THROW(CollateData(
      experiment, circuitConfig, "SteaneCode(1|3)", noiseRange, "Native", 99.0, "None", {"NIS"}, 100, 0.01));
  const auto fit = ReadData(collatedDirectory / "NIS_Data_Fit.txt");
  ASSERT_EQ(fit.size(), 5u);
  // A finite-grid tail need not equal its asymptote exactly.
  constexpr double finiteGridTailTolerance = 2e-3;
  EXPECT_NEAR(fit[1].back(), 0.5, finiteGridTailTolerance);
  const auto observations = ReadData(collatedDirectory / "NIS_Data_Real.txt");
  EXPECT_EQ(observations.front(), (std::vector<double>{1.0, 2.0, 4.0, 8.0}));
  EXPECT_TRUE(std::filesystem::exists(dataDirectory / "50_data.bin.zst"));
}

////////////////////////////////////////////////////////////
/// @brief Zero-trial NIS strata neither seed fitted model data nor appear as F(k|A) rows.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, DiagnosticNISOmitsZeroTrialEndpointFromModelData) {
  std::map<std::size_t, ExperimentStats> faultData;
  faultData[2] = {10.0, 10.0, 8.0, 8.0, 6.4, 10.0, 8.0, 10.0};
  faultData[100] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

  auto [modelData, valueVectors] = ComputeNISEstimators(faultData, 95.0);

  EXPECT_TRUE(modelData.contains(2));
  EXPECT_FALSE(modelData.contains(100))
      << "Diagnostic: a zero-trial NIS endpoint is being returned as fitted model data. "
      << "That can anchor interpolation/fitting to a synthetic mean=0 row.";
  ASSERT_EQ(valueVectors.size(), 6U);
  EXPECT_EQ(valueVectors.front(), std::vector<double>{2.0}) << "a stratum without accepted trials has no F(k|A) value";
}

////////////////////////////////////////////////////////////
/// @brief Direct estimator uses exact expectation moments.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, ComputeDirectEstimatorUsesExactExpectationMoments) {
  constexpr double confidenceLevel = 95.0;

  // Five exact direct trials, each with expectation 0.8, have zero variance.
  ExperimentStats repeatedExactStats = {5.0, 5.0, 4.0, 4.0, 3.2, 5.0, 4.0, 0.0};
  auto [meanRepeated, varianceRepeated, lowerRepeated, upperRepeated] =
      ComputeDirectEstimator(repeatedExactStats, confidenceLevel);
  EXPECT_NEAR(meanRepeated, 0.8, ROUNDING_TOLERANCE);
  EXPECT_NEAR(varianceRepeated, 0.0, ROUNDING_TOLERANCE);
  EXPECT_NEAR(lowerRepeated, 0.8, ROUNDING_TOLERANCE);
  EXPECT_NEAR(upperRepeated, 0.8, ROUNDING_TOLERANCE);

  // Two exact direct trials: 0.9 and 1.0. The estimator variance is the sample
  // variance divided by N: (((0.9-0.95)^2 + (1.0-0.95)^2)/(2-1))/2 = 0.0025.
  ExperimentStats variedExactStats = {2.0, 2.0, 1.9, 1.9, 1.81, 2.0, 1.9, 0.0};
  auto [meanVaried, varianceVaried, lowerVaried, upperVaried] =
      ComputeDirectEstimator(variedExactStats, confidenceLevel);
  EXPECT_NEAR(meanVaried, 0.95, ROUNDING_TOLERANCE);
  EXPECT_NEAR(varianceVaried, 0.0025, ROUNDING_TOLERANCE);
  EXPECT_LT(lowerVaried, meanVaried);
  EXPECT_GT(upperVaried, meanVaried);
}

////////////////////////////////////////////////////////////
/// @brief Direct estimator accepts exactly ideal trials whose fidelity sum rounds just above the trial count.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, ComputeDirectEstimatorAcceptsRoundedIdealTrials) {
  ExperimentStats stats;
  stats.totalNumTrials = 3000.0;
  stats.totalWeightSum = 3000.0;
  stats.totalExpectationSum = 3000.0000000000005;
  stats.totalWeightExpectSum = stats.totalExpectationSum;
  stats.totalSqrWeightSqrExpectSum = stats.totalExpectationSum;
  const auto [mean, variance, lower, upper] = ComputeDirectEstimator(stats, 95.0);
  EXPECT_EQ(mean, 1.0);
  EXPECT_EQ(variance, 0.0);
  EXPECT_EQ(lower, 1.0);
  EXPECT_EQ(upper, 1.0);
}

////////////////////////////////////////////////////////////
/// @brief ComputeStratifiedEstimator returns the probability-weighted stratum mean for one-, two- and three-count
///        distributions.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, ComputeStratifiedEstimatorWeightsStratumMeans) {
  std::vector<std::pair<std::size_t, double>> distribution1 = {{1, 1.0}};
  std::vector<std::pair<std::size_t, double>> distribution2 = {{1, 0.5}, {2, 0.5}};
  std::vector<std::pair<std::size_t, double>> distribution3 = {{1, 0.25}, {2, 0.5}, {3, 0.25}};

  std::function<std::tuple<double, double>(std::size_t)> StrataPredictor =
      [](const std::size_t faultCount) -> std::tuple<double, double> { return {faultCount * 0.1, faultCount * 0.01}; };

  double confidenceLevel = 95.0;  // Confidence levels are expressed as percentages.

  constexpr double meanTolerance = 0.01;
  auto result1 = ComputeStratifiedEstimator(StrataPredictor, distribution1, confidenceLevel);
  EXPECT_NEAR(std::get<0>(result1), 0.1, meanTolerance);  // mean = 1 * 0.1

  auto result2 = ComputeStratifiedEstimator(StrataPredictor, distribution2, confidenceLevel);
  EXPECT_NEAR(std::get<0>(result2), 0.15, meanTolerance);  // mean = 0.5*0.1 + 0.5*0.2 = 0.15

  auto result3 = ComputeStratifiedEstimator(StrataPredictor, distribution3, confidenceLevel);
  EXPECT_NEAR(std::get<0>(result3), 0.2, meanTolerance);  // mean = 0.25*0.1 + 0.5*0.2 + 0.25*0.3 = 0.2
}

////////////////////////////////////////////////////////////
/// @brief Predictor bounds match independent normal quantiles and are clipped at 0 and 1.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, ApplyPredictorMatchesNormalQuantilesAndClipsBounds) {
  const std::function<std::tuple<double, double>(double)> Predictor = [](double mean) {
    return std::make_tuple(mean, 0.01);
  };
  const std::vector<std::pair<double, double>> confidenceQuantiles = {
      {90.0, 1.6448536269514722}, {95.0, 1.959963984540054}, {99.0, 2.5758293035489004}};
  double previousWidth = 0.0;
  for (const auto& [confidence, quantile] : confidenceQuantiles) {
    const auto [means, variances, lower, upper] =
        ApplyPredictor(Predictor, std::vector<double>{0.5, 0.0, 1.0}, confidence);
    ASSERT_EQ(means.size(), 3u);
    ASSERT_EQ(variances.size(), 3u);
    ASSERT_EQ(lower.size(), 3u);
    ASSERT_EQ(upper.size(), 3u);
    for (const double variance : variances) {
      EXPECT_DOUBLE_EQ(variance, 0.01);
    }
    EXPECT_DOUBLE_EQ(means[0], 0.5);
    EXPECT_DOUBLE_EQ(means[1], 0.0);
    EXPECT_DOUBLE_EQ(means[2], 1.0);
    EXPECT_NEAR(lower[0], 0.5 - quantile * 0.1, EVALUATION_TOLERANCE);
    EXPECT_NEAR(upper[0], 0.5 + quantile * 0.1, EVALUATION_TOLERANCE);
    EXPECT_DOUBLE_EQ(lower[1], 0.0);
    EXPECT_NEAR(upper[1], quantile * 0.1, EVALUATION_TOLERANCE);
    EXPECT_NEAR(lower[2], 1.0 - quantile * 0.1, EVALUATION_TOLERANCE);
    EXPECT_DOUBLE_EQ(upper[2], 1.0);
    EXPECT_GT(upper[0] - lower[0], previousWidth);
    previousWidth = upper[0] - lower[0];
  }
}

////////////////////////////////////////////////////////////
/// @brief FitHill throws for empty, single-point, and mismatched-length inputs.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, FitHillRejectsInsufficientOrMismatchedInputs) {
  std::vector<double> emptyX;
  std::vector<double> emptyY;
  std::vector<double> emptyVar;
  EXPECT_THROW(FitHill(emptyX, emptyY, emptyVar), std::exception);

  std::vector<double> singleX = {1.0};
  std::vector<double> singleY = {2.0};
  std::vector<double> singleVar = {0.1};
  EXPECT_THROW(FitHill(singleX, singleY, singleVar), std::exception);

  std::vector<double> x = {1.0, 2.0}, y = {1.0}, var = {0.1, 0.2};
  EXPECT_THROW(FitHill(x, y, var), std::exception);
}

////////////////////////////////////////////////////////////
/// @brief The predictor keeps positive variances and ordered bounds for three inputs.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, ApplyPredictorPreservesPositiveVariancesAndOrderedBounds) {
  std::function<std::tuple<double, double>(double)> Predictor = [](double x) -> std::tuple<double, double> {
    return {x, std::abs(x) + 0.1};  // Ensure positive variance
  };

  std::vector<double> inputValues = {0.1, 0.5, 0.9};
  double confidenceLevel = 95.0;  // Confidence levels are expressed as percentages.

  auto result = ApplyPredictor(Predictor, inputValues, confidenceLevel);
  auto variances = std::get<1>(result);

  for (double var : variances) {
    EXPECT_GT(var, 0.0);
  }

  auto means = std::get<0>(result);
  auto lowerCI = std::get<2>(result);
  auto upperCI = std::get<3>(result);

  for (std::size_t i = 0; i < means.size(); ++i) {
    EXPECT_LT(lowerCI[i], means[i]);
    EXPECT_GT(upperCI[i], means[i]);
    EXPECT_LT(lowerCI[i], upperCI[i]);
  }
}

////////////////////////////////////////////////////////////
/// @brief HillFunction does not throw at very small and very large coefficients; the result need not be finite.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, HillFunctionExtremeCoefficientsDoNotThrow) {
  alglib::real_1d_array coeffs;
  coeffs.setlength(4);

  coeffs[0] = 1e-10;  // A
  coeffs[1] = 1e-10;  // B
  coeffs[2] = 1e-10;  // C
  coeffs[3] = 1e-10;  // D

  alglib::real_1d_array x;
  x.setlength(1);
  x[0] = 1.0;

  double y;
  EXPECT_NO_THROW(HillFunction(coeffs, x, y, nullptr));

  coeffs[0] = 1e10;
  coeffs[1] = 1e10;
  coeffs[2] = 1e10;
  coeffs[3] = 1e10;

  EXPECT_NO_THROW(HillFunction(coeffs, x, y, nullptr));
}

////////////////////////////////////////////////////////////
/// @brief Collation rejects confidence levels 0 and 100.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, CollationRejectsZeroAndHundredPercentConfidence) {
  const std::tuple<double, double, std::size_t> validNoiseRange = {0.001, 0.1, 10};

  EXPECT_THROW(
      Collation(
          "Memory(+X)",
          "None",
          "Depolarizing",
          validNoiseRange,
          DEFAULT_PHYSICAL_METRIC,
          "StabilizerState",
          "MWPM",
          0.0,
          true,
          "None",
          {"IS", "NIS"}),
      std::invalid_argument);
  EXPECT_THROW(
      Collation(
          "Memory(+X)",
          "None",
          "Depolarizing",
          validNoiseRange,
          DEFAULT_PHYSICAL_METRIC,
          "StabilizerState",
          "MWPM",
          100.0,
          true,
          "None",
          {"IS", "NIS"}),
      std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief IS and regression importance-sampling (RIS) estimators use target denormalization while the experiment
///        retains reference calibration.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, ImportedEstimatorsUseTargetWeightDenormalization) {
  const double reference = std::pow(std::sin(0.05), 2), target = std::pow(std::sin(0.055), 2);
  Experiment experiment(
      "Memory(+X|+X)",
      "Unitary(Z)[GateLevel]",
      {reference, target, 3},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false);
  experiment.UpdateNoiseParameter(reference, 1);
  const double referenceScale = experiment.GetTrialWeightDenormalizationFactor(1);
  const double targetScale = experiment.GetTrialWeightDenormalizationFactor(target, 1);
  EXPECT_GT(std::abs(referenceScale - targetScale), 0.001);
  ExperimentStats stats;
  AccumulateExperimentStats(stats, 1.0, 0.5);
  const std::map<std::size_t, ExperimentStats> strata = {{1, stats}};
  const auto [is, isValues] = ComputeISEstimators(experiment, target, strata, 95.0);
  const auto [ris, risValues] = ComputeRISEstimators(experiment, target, strata, 95.0);
  EXPECT_NEAR(std::get<0>(is.at(1)), targetScale * 0.5, ROUNDING_TOLERANCE);
  EXPECT_NEAR(std::get<0>(ris.at(1)), targetScale * 0.5, ROUNDING_TOLERANCE);
  EXPECT_DOUBLE_EQ(experiment.GetTrialWeightDenormalizationFactor(1), referenceScale);
}

////////////////////////////////////////////////////////////
/// @brief Each sampled logical curve is made nondecreasing in log infidelity; untouched draws keep their values, a
///        point without draws enters as its mean, and every point is summarized from its draws.
////////////////////////////////////////////////////////////
TEST(LogicalDrawProjectionTest, DrawsBecomeMonotoneAndSummarizePoints) {
  std::map<std::int64_t, EstimatorStats> stats = {
      {1, {0.984375, 0.0, 0.984375, 0.984375}},
      {2, {0.96875, 0.0, 0.96875, 0.96875}},
      {3, {0.875, 0.0, 0.875, 0.875}},
      {4, {0.5, 0.0, 0.5, 0.5}}};
  std::map<std::int64_t, std::vector<double>> draws = {
      {1, {0.984375, 0.984375, 0.984375, 0.984375}},
      {2, {0.96875, 0.9921875, 0.96875, 0.96875}},
      {3, {0.875, 0.875, 0.875, 0.875}}};
  const auto changed = ProjectLogicalDrawsMonotone(stats, draws, 95.0);
  const double pooled = 1.0 - std::sqrt(0.015625 * 0.0078125);
  EXPECT_NEAR(draws.at(1)[1], pooled, ROUNDING_TOLERANCE);
  EXPECT_NEAR(draws.at(2)[1], pooled, ROUNDING_TOLERANCE);
  EXPECT_EQ(draws.at(1)[0], 0.984375) << "draws outside a pooled block keep their exact values";
  EXPECT_EQ(draws.at(3), (std::vector<double>{0.875, 0.875, 0.875, 0.875}));
  EXPECT_EQ(draws.at(4), (std::vector<double>{0.5, 0.5, 0.5, 0.5})) << "a point without draws enters as its mean";
  EXPECT_EQ(stats.at(1).mean, 0.984375);
  EXPECT_EQ(stats.at(1).lowerCI, 0.984375);
  EXPECT_NEAR(stats.at(1).upperCI, pooled, ROUNDING_TOLERANCE);
  EXPECT_GT(stats.at(1).variance, 0.0);
  EXPECT_EQ(stats.at(2).mean, 0.96875);
  EXPECT_NEAR(stats.at(2).upperCI, pooled, ROUNDING_TOLERANCE);
  EXPECT_EQ(changed, (std::set<std::int64_t>{1, 2, 4}));
  std::map<std::int64_t, std::vector<double>> again = draws;
  EXPECT_TRUE(ProjectLogicalDrawsMonotone(stats, again, 95.0).empty()) << "a second pass changes nothing";
}
