////////////////////////////////////////////////////////////
/// @file test_collation.cpp
/// @brief Tests for data collation functionality in FaultSim
///
/// This test file checks the collation infrastructure, including:
/// - Data collation and aggregation operations
/// - Statistical data processing and analysis
/// - File I/O operations for collated data
/// - Data validation and error handling
/// - Integration with simulation results
/// - Endpoint recovery and estimator-specific output files
///
/// The tests are designed to check data collation for quantum
/// error correction research, covering both theoretical correctness and
/// practical implementation details for statistical analysis.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Simulation/Collation/Collation.hpp>
#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/Types.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <test_paths.hpp>
#include <filesystem>
#include <cmath>
#include <memory>
#include <fstream>
#include <iostream>
#include <sstream>

namespace {

////////////////////////////////////////////////////////////
/// @brief Worst-case channel-infidelity metric used by this fixture.
////////////////////////////////////////////////////////////
constexpr const char* DEFAULT_PHYSICAL_METRIC = "ChannelInfidelity(WRST)";

////////////////////////////////////////////////////////////
/// @class ScopedStreamSilencer
/// @brief RAII redirect of `std::cout` and `std::cerr` to in-memory string streams.
///
/// Restores the original buffers on destruction. While active, the redirection
/// affects all code writing to these process-wide C++ streams.
////////////////////////////////////////////////////////////
class ScopedStreamSilencer {
public:
    ////////////////////////////////////////////////////////////
    /// @brief Redirect stdout and stderr into this scope's capture buffers.
    ////////////////////////////////////////////////////////////
    ScopedStreamSilencer()
        : oldCout_(std::cout.rdbuf(coutSink_.rdbuf())),
          oldCerr_(std::cerr.rdbuf(cerrSink_.rdbuf())) {}

    ////////////////////////////////////////////////////////////
    /// @brief Restore the original stdout and stderr stream buffers.
    ////////////////////////////////////////////////////////////
    ~ScopedStreamSilencer() {
        std::cout.rdbuf(oldCout_);
        std::cerr.rdbuf(oldCerr_);
    }

private:
    ////////////////////////////////////////////////////////////
    /// @brief Buffer receiving redirected standard output.
    ////////////////////////////////////////////////////////////
    std::ostringstream coutSink_;
    ////////////////////////////////////////////////////////////
    /// @brief Buffer receiving redirected standard error.
    ////////////////////////////////////////////////////////////
    std::ostringstream cerrSink_;
    ////////////////////////////////////////////////////////////
    /// @brief Original standard-output stream buffer, restored at scope exit.
    ////////////////////////////////////////////////////////////
    std::streambuf* oldCout_;
    ////////////////////////////////////////////////////////////
    /// @brief Original standard-error stream buffer, restored at scope exit.
    ////////////////////////////////////////////////////////////
    std::streambuf* oldCerr_;
};

////////////////////////////////////////////////////////////
/// @brief Evaluate the force-or-stale decision used by freshness tests.
///
/// @param forceCollation Whether collation is explicitly forced.
/// @param timestampsUpToDate Whether existing outputs are current.
/// @return True when forced or when timestamps are not current.
////////////////////////////////////////////////////////////
bool ShouldRunCollationForFreshnessTest(
    const bool forceCollation,
    const bool timestampsUpToDate) {
    return forceCollation || !timestampsUpToDate;
}

////////////////////////////////////////////////////////////
/// @brief Write the mixed reset/body/measurement noise fixture for direct collation.
///
/// @param filename Fixture filename.
/// @return Path to the generated JSON file.
////////////////////////////////////////////////////////////
std::string WriteDirectCollationNoiseConfig(
    const std::string& filename) {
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
/// @brief Overwrite a compressed direct-trial fixture with unit-weight expectations.
///
/// @param dataFile Trial fixture file path.
/// @param expectations Trial expectations to store.
////////////////////////////////////////////////////////////
void WriteDirectTrialFile(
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

}  // namespace

///////////////////////////////////////////
/// @brief Test fixture for data collation tests
///
/// This fixture provides a controlled testing environment with:
/// - Temporary directory creation for collated data files
/// - Standardized test data sets for various collation scenarios
/// - Proper cleanup to prevent test interference
///
/// The fixture ensures each test starts with a clean state and has access
/// to consistent test data, making tests reproducible and isolated.
/// The temporary directory is used for testing file-based collation operations.
///////////////////////////////////////////
class CollationTest : public ::testing::Test {
protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initialize the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
        // Create temporary test directory
        testDir = std::filesystem::temp_directory_path() / "FaultSimCollationTest";
        std::filesystem::create_directories(testDir);
        
        // Create basic test data
        setupTestData();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Remove the temporary fixture directory.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
        // Clean up test directory
        std::filesystem::remove_all(testDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Write the IS and NIS tabular fixtures used by collation tests.
    ////////////////////////////////////////////////////////////
    void setupTestData() {
        // Create test data files
        createTestDataFile("test_is_data.txt", {
            {1, 0.1, 0.01, 0.08, 0.12, 0.09, 0.11, 100},
            {2, 0.2, 0.04, 0.16, 0.24, 0.18, 0.22, 100},
            {3, 0.3, 0.09, 0.24, 0.36, 0.27, 0.33, 100}
        });
        
        createTestDataFile("test_nis_data.txt", {
            {1, 0.1, 0.01, 0.08, 0.12, 0.09, 0.11, 100},
            {2, 0.2, 0.04, 0.16, 0.24, 0.18, 0.22, 100},
            {3, 0.3, 0.09, 0.24, 0.36, 0.27, 0.33, 100}
        });
    }

    ////////////////////////////////////////////////////////////
    /// @brief Write eight fixture columns: fault count, mean, variance, CI bounds, weight sums, and trial count.
    ///
    /// @param filename Fixture filename.
    /// @param data Tabular records written by the fixture.
    ////////////////////////////////////////////////////////////
    void createTestDataFile(const std::string& filename, 
                           const std::vector<std::tuple<int, double, double, double, double, double, double, double>>& data) {
        std::filesystem::path filepath = testDir / filename;
        std::ofstream file(filepath);
        
        for (const auto& [faultCount, mean, variance, lowerCI, upperCI, weightSum, weightSqrSum, numTrials] : data) {
            file << faultCount << " " << mean << " " << variance << " " 
                 << lowerCI << " " << upperCI << " " << weightSum << " " 
                 << weightSqrSum << " " << numTrials << "\n";
        }
        file.close();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Directory holding per-test fixture files.
    ////////////////////////////////////////////////////////////
    std::filesystem::path testDir;
};

///////////////////////////////////////////
/// @brief Test for HillFunction mathematical callback
///
/// This test checks the HillFunction mathematical callback used in
/// curve fitting operations. It tests:
/// - Correct computation of the Hill function formula
/// - Parameter handling and coefficient processing
/// - Mathematical accuracy with known test values
///
/// The test checks that the HillFunction correctly implements the
/// mathematical formula: y = A*(x/B)^C * [1 + (x/B)^(1/D)]^(-C*D)
/// which is used for fitting error correction performance curves.
///////////////////////////////////////////
TEST_F(CollationTest, HillFunction) {
    alglib::real_1d_array coeffs;
    coeffs.setlength(4);
    coeffs[0] = 1.0;  // A
    coeffs[1] = 1.0;  // B
    coeffs[2] = 1.0;  // C
    coeffs[3] = 1.0;  // D
    
    alglib::real_1d_array x;
    x.setlength(1);
    x[0] = 0.5;  // Test x value
    
    double y;
    HillFunction(coeffs, x, y, nullptr);
    
    // Should compute y = A*(x/B)^C * [1 + (x/B)^(1/D)]^(-C*D)
    // With our coefficients: y = 1.0*(0.5/1.0)^1.0 * [1 + (0.5/1.0)^1.0]^(-1.0*1.0)
    // y = 0.5 * [1 + 0.5]^(-1) = 0.5 * 1.5^(-1) = 0.5 / 1.5 = 0.333...
    EXPECT_NEAR(y, 0.333, 0.01);
}

///////////////////////////////////////////
/// @brief Fit a five-point dataset and check parameter count, a prediction, and positive uncertainty.
///////////////////////////////////////////
TEST_F(CollationTest, FitHill) {
    std::vector<double> xData = {0.1, 0.2, 0.3, 0.4, 0.5};
    std::vector<double> yData = {0.05, 0.1, 0.15, 0.18, 0.2};
    std::vector<double> variances = {0.001, 0.004, 0.009, 0.016, 0.025};
    
    ScopedStreamSilencer silence;
    auto result = FitHill(xData, yData, variances);
    
    auto predictor = std::get<0>(result);
    auto parameters = std::get<1>(result);
    
    EXPECT_EQ(parameters.size(), 4);  // A, B, C, D parameters
    
    // Test predictor function
    double y_pred = std::get<0>(predictor(0.3));
    double halfCI = std::get<1>(predictor(0.3));
    
    EXPECT_NEAR(y_pred, 0.15, 0.1);  // Should be close to input data
    EXPECT_GT(halfCI, 0.0);  // Confidence interval should be positive
}

////////////////////////////////////////////////////////////
/// @brief Verify restrict component results to common x grid keeps only shared x values.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, RestrictComponentResultsToCommonXGridKeepsOnlySharedXValues) {
    std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults = {
        {"A", {{1e-5, 2e-5}, {0.10, 0.20}, {0.09, 0.19}, {0.11, 0.21}}},
        {"B", {{2e-5, 3e-5}, {0.30, 0.40}, {0.29, 0.39}, {0.31, 0.41}}},
    };

    const auto restricted =
        RestrictComponentResultsToCommonXGrid(componentResults, "unit-test common grid");

    ASSERT_EQ(restricted.at("A")[0].size(), 1u);
    ASSERT_EQ(restricted.at("B")[0].size(), 1u);
    EXPECT_DOUBLE_EQ(restricted.at("A")[0][0], 2e-5);
    EXPECT_DOUBLE_EQ(restricted.at("A")[1][0], 0.20);
    EXPECT_DOUBLE_EQ(restricted.at("B")[0][0], 2e-5);
    EXPECT_DOUBLE_EQ(restricted.at("B")[1][0], 0.30);
}

////////////////////////////////////////////////////////////
/// @brief Verify restrict component results to common x grid handles large fault counts.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, RestrictComponentResultsToCommonXGridHandlesLargeFaultCounts) {
  const std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults = {
      {"a", {{9999.0, 10000.0, 10001.0}, {0.1, 0.2, 0.3}}},
      {"b", {{9999.0, 10000.0, 10001.0}, {0.4, 0.5, 0.6}}}};

  const auto restricted =
      RestrictComponentResultsToCommonXGrid(componentResults, "large fault counts");

  EXPECT_EQ(restricted.at("a")[0], componentResults.at("a")[0]);
  EXPECT_EQ(restricted.at("b")[0], componentResults.at("b")[0]);
}

///////////////////////////////////////////
/// @brief Identical component means retain only propagated estimator uncertainty.
///////////////////////////////////////////
TEST_F(CollationTest, UniformAveragePropagatesWithinComponentVariance) {
    constexpr double confidenceLevel = 95.0;
    const double zScore = NormalDistributionQuantile(confidenceLevel);
    const double componentVariance = 0.01;
    const double componentHalfCI = zScore * std::sqrt(componentVariance);
    const std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults = {
        {"A", {{1e-3}, {0.5}, {componentVariance}, {0.5 - componentHalfCI}, {0.5 + componentHalfCI}}},
        {"B", {{1e-3}, {0.5}, {componentVariance}, {0.5 - componentHalfCI}, {0.5 + componentHalfCI}}}};

    const auto averaged = UniformAverageKeyedDataVectors(
        componentResults,
        std::tuple<int, int, int>{2, 3, 4},
        confidenceLevel);

    const double expectedVariance = componentVariance / 2.0;
    EXPECT_NEAR(averaged[1][0], 0.5, 1e-12);
    EXPECT_NEAR(averaged[2][0], expectedVariance, 1e-12);
    EXPECT_NEAR(averaged[3][0], 0.5 - zScore * std::sqrt(expectedVariance), 1e-12);
    EXPECT_NEAR(averaged[4][0], 0.5 + zScore * std::sqrt(expectedVariance), 1e-12);
}

///////////////////////////////////////////
/// @brief Component dispersion adds uncertainty after removing known estimator variance.
///////////////////////////////////////////
TEST_F(CollationTest, UniformAverageAddsBetweenComponentVariance) {
    constexpr double confidenceLevel = 95.0;
    const double zScore = NormalDistributionQuantile(confidenceLevel);
    const double componentVariance = 0.01;
    const double componentHalfCI = zScore * std::sqrt(componentVariance);
    const std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults = {
        {"A", {{1e-3}, {0.3}, {componentVariance}, {0.3 - componentHalfCI}, {0.3 + componentHalfCI}}},
        {"B", {{1e-3}, {0.7}, {componentVariance}, {0.7 - componentHalfCI}, {0.7 + componentHalfCI}}}};

    const auto averaged = UniformAverageKeyedDataVectors(
        componentResults,
        std::tuple<int, int, int>{2, 3, 4},
        confidenceLevel);

    const double observedComponentVariance = 0.08;
    const double expectedBetweenMeanVariance =
        (observedComponentVariance - componentVariance) / 2.0;
    const double expectedVariance = componentVariance / 2.0 + expectedBetweenMeanVariance;
    EXPECT_NEAR(averaged[1][0], 0.5, 1e-12);
    EXPECT_NEAR(averaged[2][0], expectedVariance, 1e-12);
}

///////////////////////////////////////////
/// @brief Lower and upper component confidence widths remain asymmetric after averaging.
///////////////////////////////////////////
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
        {"A", component},
        {"B", component}};

    const auto averaged = UniformAverageKeyedDataVectors(
        componentResults,
        std::tuple<int, int, int>{2, 3, 4},
        confidenceLevel);

    EXPECT_NEAR(
        0.5 - averaged[3][0],
        zScore * std::sqrt(lowerVariance / 2.0),
        1e-12);
    EXPECT_NEAR(
        averaged[4][0] - 0.5,
        zScore * std::sqrt(upperVariance / 2.0),
        1e-12);
}

///////////////////////////////////////////
/// @brief A one-component aggregate preserves every stored statistic exactly.
///////////////////////////////////////////
TEST_F(CollationTest, UniformAveragePreservesSingleComponent) {
    const std::vector<std::vector<double>> component = {
        {1e-3}, {0.4}, {0.02}, {0.31}, {0.52}};
    const std::unordered_map<std::string, std::vector<std::vector<double>>> componentResults = {
        {"only", component}};

    EXPECT_EQ(
        UniformAverageKeyedDataVectors(
            componentResults,
            std::tuple<int, int, int>{2, 3, 4},
            95.0),
        component);
}

///////////////////////////////////////////
/// @brief Nested component averaging propagates both ensemble levels.
///////////////////////////////////////////
TEST_F(CollationTest, UniformAverageNestedAggregationMatchesHandCalculation) {
    constexpr double confidenceLevel = 95.0;
    const double zScore = NormalDistributionQuantile(confidenceLevel);
    const auto AggregateCircuit = [zScore, confidenceLevel](double firstMean, double secondMean) {
        const std::unordered_map<std::string, std::vector<std::vector<double>>> components = {
            {"first", {{1e-3}, {firstMean}, {0.0}, {firstMean}, {firstMean}}},
            {"second", {{1e-3}, {secondMean}, {0.0}, {secondMean}, {secondMean}}}};
        return UniformAverageKeyedDataVectors(
            components,
            std::tuple<int, int, int>{2, 3, 4},
            confidenceLevel);
    };

    const auto firstCircuit = AggregateCircuit(0.2, 0.4);
    const auto secondCircuit = AggregateCircuit(0.6, 0.8);
    ASSERT_NEAR(firstCircuit[2][0], 0.01, 1e-12);
    ASSERT_NEAR(secondCircuit[2][0], 0.01, 1e-12);

    const std::unordered_map<std::string, std::vector<std::vector<double>>> circuits = {
        {"first", firstCircuit},
        {"second", secondCircuit}};
    const auto averaged = UniformAverageKeyedDataVectors(
        circuits,
        std::tuple<int, int, int>{2, 3, 4},
        confidenceLevel);

    constexpr double expectedVariance = 0.04;
    EXPECT_NEAR(averaged[1][0], 0.5, 1e-12);
    EXPECT_NEAR(averaged[2][0], expectedVariance, 1e-12);
    EXPECT_NEAR(averaged[3][0], 0.5 - zScore * std::sqrt(expectedVariance), 1e-12);
    EXPECT_NEAR(averaged[4][0], 0.5 + zScore * std::sqrt(expectedVariance), 1e-12);
}

////////////////////////////////////////////////////////////
/// @brief Verify discover direct channel infidelities finds off grid data files.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, DiscoverDirectChannelInfidelitiesFindsOffGridDataFiles) {
    ApplyTestPathRedirects();
    std::filesystem::remove_all(DATA_PATH);
    std::filesystem::create_directories(DATA_PATH);

    const std::string circuitConfig = "Memory(+Z)";
    const std::string encodingScheme = "None";
    const std::string noiseScheme = "Depolarizing";
    const std::string simulatorIdentifier = "StateVector";
    const std::string decoderName = "NATIVE";
    const auto experimentPath = Experiment::GetExperimentPath(
        circuitConfig,
        encodingScheme,
        noiseScheme,
        DEFAULT_PHYSICAL_METRIC,
        simulatorIdentifier,
        decoderName);
    const auto experimentDir = DATA_PATH / experimentPath;
    const auto beforeExperimentDir = DATA_PATH / Experiment::GetExperimentPath(
        circuitConfig,
        encodingScheme,
        noiseScheme,
        DEFAULT_PHYSICAL_METRIC,
        simulatorIdentifier,
        decoderName,
        NoisePlacement::before);

    WriteDirectTrialFile(experimentDir / "2.000e-05" / "0_data.bin.zst", {0.999});
    WriteDirectTrialFile(experimentDir / "3.000e-05" / "0_data.bin.zst", {0.998});
    WriteDirectTrialFile(beforeExperimentDir / "2.500e-05" / "0_data.bin.zst", {0.997});
    std::filesystem::create_directories(experimentDir / "4.000e-05");
    std::ofstream emptyDataFile(experimentDir / "4.000e-05" / "0_data.bin.zst", std::ios::binary);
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
        NoisePlacement::before);
    ASSERT_EQ(beforeChannelInfidelities.size(), 1u);
    EXPECT_DOUBLE_EQ(beforeChannelInfidelities.front(), 2.5e-5);
}

////////////////////////////////////////////////////////////
/// @brief Verify direct collation uses available off grid data files.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, DirectCollationUsesAvailableOffGridDataFiles) {
    ApplyTestPathRedirects();
    std::filesystem::remove_all(DATA_PATH);
    std::filesystem::create_directories(DATA_PATH);
    std::filesystem::create_directories(RESULTS_PATH);

    const std::string circuitConfig = "Memory(+Z)";
    const std::string encodingScheme = "None";
    const std::string noiseFile = WriteDirectCollationNoiseConfig("test_direct_off_grid_collation.json");
    const std::string simulatorIdentifier = "StateVector";
    const std::string decoderName = "NATIVE";
    const std::tuple<double, double, std::size_t> noiseRange = {1e-5, 4e-5, 4};
    const auto experimentPath = Experiment::GetExperimentPath(
        circuitConfig,
        encodingScheme,
        noiseFile,
        DEFAULT_PHYSICAL_METRIC,
        simulatorIdentifier,
        decoderName);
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

    WriteDirectTrialFile(experimentDir / "2.000e-05" / "0_data.bin.zst", {0.9990, 0.9988});
    WriteDirectTrialFile(experimentDir / "3.000e-05" / "0_data.bin.zst", {0.9980, 0.9978});

    ScopedStreamSilencer silence;
    ASSERT_NO_THROW(CollateData(
        experiment,
        circuitConfig,
        encodingScheme,
        noiseFile,
        noiseRange,
        decoderName,
        95.0,
        "None",
        {"NIS"},
        "png",
        2));

    const auto fitData = ReadData(RESULTS_PATH / "CollatedData" / experimentPath / "Fit_Data.txt");
    ASSERT_EQ(fitData.size(), 5u);
    ASSERT_EQ(fitData[0].size(), 2u);
    EXPECT_DOUBLE_EQ(fitData[0][0], 2e-5);
    EXPECT_DOUBLE_EQ(fitData[0][1], 3e-5);
}

////////////////////////////////////////////////////////////
/// @brief Verify IS collation initializes trial weight denormalization.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, ISCollationInitializesTrialWeightDenormalization) {
    ApplyTestPathRedirects();
    std::filesystem::remove_all(DATA_PATH);
    std::filesystem::remove_all(RESULTS_PATH / "CollatedData");
    std::filesystem::create_directories(DATA_PATH);
    std::filesystem::create_directories(RESULTS_PATH);

    const std::string circuitConfig = "Memory(+Z)";
    const std::string encodingScheme = "RotatedSurfaceCode(3)";
    const std::string noiseScheme = "AmplitudeDamping";
    const std::string simulatorIdentifier = "StabilizerState";
    const std::string decoderName = "MWPM";
    const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
    constexpr std::size_t faultCount = 2;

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
    const auto experimentPath = Experiment::GetExperimentPath(
        circuitConfig,
        encodingScheme,
        noiseScheme,
        DEFAULT_PHYSICAL_METRIC,
        simulatorIdentifier,
        decoderName);
    const auto dataFile =
        DATA_PATH / experimentPath / "1.000e-03" / "2_data.bin.zst";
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

    ScopedStreamSilencer silence;
    ASSERT_NO_THROW(CollateData(
        experiment,
        circuitConfig,
        encodingScheme,
        noiseScheme,
        noiseRange,
        decoderName,
        95.0,
        "None",
        {"IS"},
        "png",
        1));

    const auto isData = ReadData(
        RESULTS_PATH / "CollatedData" / experimentPath /
        "1.000e-03" / "IS_Data_Real.txt");
    ASSERT_GE(isData.size(), 2U);
    ASSERT_EQ(isData[0].size(), 1U);
    EXPECT_DOUBLE_EQ(isData[0][0], static_cast<double>(faultCount));
    const double weightMagnitude =
        experiment.GetTrialWeightDenormalizationFactor(faultCount);
    ASSERT_GT(weightMagnitude, 1.0);
    const double expectedFidelity =
        1.0 - weightMagnitude * (1.0 - 0.95);
    EXPECT_NEAR(isData[1][0], expectedFidelity, 1e-12)
        << "The complementary IS estimator must denormalize the stored trial weight.";

    const auto collatedRoot =
        RESULTS_PATH / "CollatedData" / experimentPath;
    EXPECT_TRUE(std::filesystem::exists(collatedRoot / "IS_Collated_Data.txt"));
    EXPECT_TRUE(std::filesystem::exists(collatedRoot / "IS_Fit_Data.txt"));
    EXPECT_TRUE(std::filesystem::exists(collatedRoot / "Collated_Data.txt"));
    EXPECT_TRUE(std::filesystem::exists(collatedRoot / "Fit_Data.txt"));
    EXPECT_EQ(ReadData(collatedRoot / "IS_Collated_Data.txt").size(), 5u);
    EXPECT_EQ(ReadData(collatedRoot / "IS_Fit_Data.txt").size(), 5u);

    ASSERT_NO_THROW(CollateData(
        experiment,
        circuitConfig,
        encodingScheme,
        noiseScheme,
        noiseRange,
        decoderName,
        95.0,
        "None",
        {"IS", "NIS", "RIS"},
        "png",
        1));
    for (const std::string estimator : {"IS", "NIS", "RIS"}) {
        EXPECT_TRUE(std::filesystem::exists(
            collatedRoot / (estimator + "_Collated_Data.txt")));
        EXPECT_TRUE(std::filesystem::exists(
            collatedRoot / (estimator + "_Fit_Data.txt")));
        EXPECT_TRUE(std::filesystem::exists(
            collatedRoot / "1.000e-03" / (estimator + "_Data_Real.txt")));
        EXPECT_TRUE(std::filesystem::exists(
            collatedRoot / "1.000e-03" / (estimator + "_Data_Fit.txt")));
        EXPECT_EQ(
            ReadData(collatedRoot / (estimator + "_Collated_Data.txt")).size(),
            5u);
        EXPECT_EQ(
            ReadData(collatedRoot / (estimator + "_Fit_Data.txt")).size(),
            5u);
    }
    EXPECT_FALSE(std::filesystem::exists(collatedRoot / "Collated_Data.txt"));
    EXPECT_FALSE(std::filesystem::exists(collatedRoot / "Fit_Data.txt"));
}

///////////////////////////////////////////
/// @brief Verify the integer-grid predictor uses supplied half-widths directly and squares them for variance.
///////////////////////////////////////////
TEST_F(CollationTest, ApplyPredictorFaultCountMonteCarloHalfWidth) {
    std::function<std::tuple<double, double>(std::size_t)> Predictor =
        [](const std::size_t faultCount) -> std::tuple<double, double> {
        return {1.0 - 0.1 * faultCount, 0.05 + 0.01 * faultCount};
    };

    const auto [means, variances, lowerCI, upperCI] =
        ApplyPredictor(Predictor, std::vector<std::size_t>{0, 1, 2}, 99.0);

    ASSERT_EQ(means.size(), 3u);
    EXPECT_NEAR(means[1], 0.9, 1e-12);
    EXPECT_NEAR(lowerCI[1], 0.84, 1e-12);
    EXPECT_NEAR(upperCI[1], 0.96, 1e-12);
    EXPECT_NEAR(variances[1], (0.05 + 0.01) * (0.05 + 0.01), 1e-12);
}

////////////////////////////////////////////////////////////
/// @brief Verify the floating-point predictor retains variance and constructs clipped normal bounds.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, ApplyPredictor) {
    std::function<std::tuple<double, double>(double)> Predictor = [](double x) -> std::tuple<double, double> {
        // Use a predictor that produces values in [0, 1] range for logical error rates
        // y = 0.1 + 0.2*x, variance = 0.01 + 0.005*x
        return {0.1 + 0.2 * x, 0.01 + 0.005 * x};
    };
    
    std::vector<double> inputValues = {0.0, 1.0, 2.0};
    double confidenceLevel = 95.0;  // Confidence levels are given as 99.0, not 0.99
    
    auto result = ApplyPredictor(Predictor, inputValues, confidenceLevel);
    
    auto means = std::get<0>(result);
    auto variances = std::get<1>(result);
    auto lowerCI = std::get<2>(result);
    auto upperCI = std::get<3>(result);
    
    EXPECT_EQ(means.size(), 3);
    EXPECT_EQ(variances.size(), 3);
    EXPECT_EQ(lowerCI.size(), 3);
    EXPECT_EQ(upperCI.size(), 3);
    
    // Check predicted values (should be in [0, 1] range)
    EXPECT_DOUBLE_EQ(means[0], 0.1);   // 0.1 + 0.2 * 0.0
    EXPECT_DOUBLE_EQ(means[1], 0.3);   // 0.1 + 0.2 * 1.0
    EXPECT_DOUBLE_EQ(means[2], 0.5);   // 0.1 + 0.2 * 2.0
    
    // Check variances
    EXPECT_DOUBLE_EQ(variances[0], 0.01);   // 0.01 + 0.005 * 0.0
    EXPECT_DOUBLE_EQ(variances[1], 0.015);  // 0.01 + 0.005 * 1.0
    EXPECT_DOUBLE_EQ(variances[2], 0.02);   // 0.01 + 0.005 * 2.0
    
    // Check confidence intervals (should be symmetric around mean when not clamped)
    for (std::size_t i = 0; i < 3; ++i) {
        EXPECT_GT(upperCI[i], means[i]);
        EXPECT_LT(lowerCI[i], means[i]);
        // For values well within [0, 1] range, confidence intervals should be symmetric
        if (means[i] > 0.1 && means[i] < 0.9) {
            EXPECT_NEAR(upperCI[i] - means[i], means[i] - lowerCI[i], 1e-10);
        }
    }
}

///////////////////////////////////////////
/// @brief Check probability-weighted means/endpoints and squared-probability variance propagation.
///////////////////////////////////////////
TEST_F(CollationTest, ComputeStratifiedEstimator) {
    std::function<std::tuple<double, double>(std::size_t)> StrataPredictor =
        [](const std::size_t faultCount) -> std::tuple<double, double> {
        return {faultCount * 0.1, faultCount * 0.01};  // mean = 0.1*faultCount, variance = 0.01*faultCount
    };
    
    std::vector<std::pair<std::size_t, double>> faultDistribution = {
        {1, 0.5},   // 50% probability of 1 fault
        {2, 0.3},   // 30% probability of 2 faults
        {3, 0.2}    // 20% probability of 3 faults
    };
    
    double confidenceLevel = 95.0;  // Confidence levels are given as 99.0, not 0.99
    
    auto result = ComputeStratifiedEstimator(StrataPredictor, faultDistribution, confidenceLevel);
    
    double mean = std::get<0>(result);
    double variance = std::get<1>(result);
    double lowerCI = std::get<2>(result);
    double upperCI = std::get<3>(result);
    
    const double zScore = NormalDistributionQuantile(confidenceLevel);
    const double expectedMean = 0.5 * 0.1 + 0.3 * 0.2 + 0.2 * 0.3;
    const double expectedVariance =
        0.5 * 0.5 * 0.01 +
        0.3 * 0.3 * 0.02 +
        0.2 * 0.2 * 0.03;
    const double expectedLowerCI =
        0.5 * (0.1 - zScore * std::sqrt(0.01)) +
        0.3 * (0.2 - zScore * std::sqrt(0.02)) +
        0.2 * (0.3 - zScore * std::sqrt(0.03));
    const double expectedUpperCI =
        0.5 * (0.1 + zScore * std::sqrt(0.01)) +
        0.3 * (0.2 + zScore * std::sqrt(0.02)) +
        0.2 * (0.3 + zScore * std::sqrt(0.03));

    EXPECT_NEAR(mean, expectedMean, 1e-12);
    EXPECT_NEAR(variance, expectedVariance, 1e-12);
    EXPECT_NEAR(lowerCI, expectedLowerCI, 1e-12);
    EXPECT_NEAR(upperCI, expectedUpperCI, 1e-12);
}

///////////////////////////////////////////
/// @brief Verifies that stratified estimation includes the complete probability support.
///////////////////////////////////////////
TEST_F(CollationTest, ComputeStratifiedEstimatorUsesFullFaultDistribution) {
    const std::function<std::tuple<double, double>(std::size_t)> strataPredictor =
        [](const std::size_t faultCount) -> std::tuple<double, double> {
        (void)(faultCount);
        return {1.0, 0.0};
    };
    const std::vector<std::pair<std::size_t, double>> faultDistribution = {
        {0, 0.99998},
        {1, 0.00001},
        {2, 0.00001}};

    const auto [mean, variance, lowerCI, upperCI] =
        ComputeStratifiedEstimator(strataPredictor, faultDistribution, 99.0);

    EXPECT_DOUBLE_EQ(mean, 1.0);
    EXPECT_DOUBLE_EQ(variance, 0.0);
    EXPECT_DOUBLE_EQ(lowerCI, 1.0);
    EXPECT_DOUBLE_EQ(upperCI, 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Verify stratified estimator retains signed IS stratum values.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, StratifiedEstimatorRetainsSignedISStratumValues) {
    const std::function<std::tuple<double, double>(std::size_t)> predictor =
        [](const std::size_t faultCount) {
        if (faultCount == 5) {
            return std::make_tuple(-2.0, 0.25);
        }
        return std::make_tuple(1.0, 0.0);
        };
    const std::vector<std::pair<std::size_t, double>> faultDistribution = {
        {0, 0.9},
        {5, 0.1}};

    const auto [mean, variance, lowerCI, upperCI] =
        ComputeStratifiedEstimator(predictor, faultDistribution, 95.0);

    EXPECT_NEAR(mean, 0.7, 1e-12);
    EXPECT_NEAR(variance, 0.0025, 1e-12);
    EXPECT_LT(lowerCI, mean);
    EXPECT_GT(upperCI, mean);
}

///////////////////////////////////////////
/// @brief Check insertion and lookup of example moment records without calling an IS estimator.
///////////////////////////////////////////
TEST_F(CollationTest, ComputeISEstimatorsVersion1) {
    // This function requires an Experiment object, which is complex to mock
    // We'll test the basic structure and error handling
    
    std::map<std::size_t, ExperimentStats> faultData;
    faultData[1] = {0.1, 0.01, 0.08, 0.12, 0.09, 0.11, 0.07, 0.0};
    faultData[2] = {0.2, 0.04, 0.16, 0.24, 0.18, 0.22, 0.14, 0.0};
    
    // Note: This function requires an Experiment object and channel infidelity
    // We'll test the basic structure without calling the complex function
    EXPECT_EQ(faultData.size(), 2);
    EXPECT_TRUE(faultData.find(1) != faultData.end());
    EXPECT_TRUE(faultData.find(2) != faultData.end());
}

///////////////////////////////////////////
/// @brief Check insertion and lookup of example moment records without calling a NIS estimator.
///////////////////////////////////////////
TEST_F(CollationTest, ComputeNISEstimatorsVersion1) {
    std::map<std::size_t, ExperimentStats> faultData;
    faultData[1] = {0.1, 0.01, 0.08, 0.12, 0.09, 0.11, 0.07, 0.0};
    faultData[2] = {0.2, 0.04, 0.16, 0.24, 0.18, 0.22, 0.14, 0.0};
    
    // Note: This function requires a confidence level parameter
    // We'll test the basic structure without calling the complex function
    EXPECT_EQ(faultData.size(), 2);
    EXPECT_TRUE(faultData.find(1) != faultData.end());
    EXPECT_TRUE(faultData.find(2) != faultData.end());
}

///////////////////////////////////////////
/// @brief NIS reference moments retain the endpoint mean and variance through collation.
///////////////////////////////////////////
TEST_F(CollationTest, NISEndpointRecoveryRetainsMeasuredStatistics) {
    ApplyTestPathRedirects();
    const std::string circuitConfig = "Random(Brickwork|2|5|173)";
    const std::string noiseScheme = "Depolarizing[GateLevel]";
    const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
    Experiment experiment(circuitConfig, noiseScheme, noiseRange, DEFAULT_PHYSICAL_METRIC,
        "None", {"Native"}, "StabilizerState", false, false);
    const auto path = experiment.GetExperimentPaths().at("NATIVE");
    const auto dataDirectory = DATA_PATH / path;
    const auto collatedDirectory = RESULTS_PATH / "CollatedData" / path;
    std::filesystem::remove_all(dataDirectory);
    std::filesystem::remove_all(collatedDirectory);
    const auto endpoint = experiment.GetFaultLocationCount();
    ASSERT_GT(endpoint, 2u);
    for (std::size_t k : {1u, 2u}) {
        experiment.UpdateNoiseParameter(1e-3, k);
        experiment.Run(32, false);
        experiment.Export();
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
    WriteExperimentStatsToFile(
        referenceDirectory / (std::to_string(endpoint) + "_cumulative_stats.bin"), referenceStats);
    EXPECT_FALSE(std::filesystem::exists(referenceDirectory / (std::to_string(endpoint) + "_data.bin.zst")));
    std::filesystem::create_directories(collatedDirectory);
    const auto imported = experiment.Import(1e-3, {1e-3}, {1, 2}, "Native", 32, 95.0, false);
    auto [faultData, realSeries] = ComputeNISEstimators(imported.at(QuantizeDouble(1e-3)), 95.0);
    const auto [endpointMean, endpointVariance, lowerCI, upperCI] = ComputeNISEstimators(
        referenceStats.totalWeightSum, referenceStats.totalWeightExpectSum,
        referenceStats.totalSqrWeightExpectSum, referenceStats.totalSqrWeightSqrExpectSum,
        referenceStats.totalSqrWeightSum, 95.0);
    EXPECT_NEAR(endpointMean, 0.72, 1e-12);
    EXPECT_NEAR(endpointVariance, 1e-8, 1e-12);
    faultData[endpoint] = {endpointMean, endpointVariance};
    const auto [expectedStats, parameters, expectedFit] = experiment.ModelData(
        faultData, 95.0, circuitConfig, NATIVE_DECODER_IDENTIFIER, {endpoint}, {}, {endpoint, true},
        {}, {}, 0.01);
    CollateData(experiment, circuitConfig, "None", noiseScheme, noiseRange,
        "Native", 95.0, "None", {"NIS"}, "png", 32, 0.01);
    const auto fit = ReadData(collatedDirectory / ToScientificString(1e-3) / "NIS_Data_Fit.txt");
    ASSERT_EQ(fit.size(), 5u);
    EXPECT_NEAR(fit[1].back(), expectedFit[1].back(), 1e-10);
    EXPECT_GT(fit[2].back(), 0.0);

    CollateData(experiment, circuitConfig, "None", noiseScheme, noiseRange,
        "Native", 95.0, "None", {"NIS"}, "png", 32, 0.0);
    const auto fallbackFit = ReadData(collatedDirectory / ToScientificString(1e-3) / "NIS_Data_Fit.txt");
    EXPECT_LT(fallbackFit[1].back(), fit[1].back());
}

///////////////////////////////////////////
/// @brief Diagnostic probe: zero-trial NIS endpoints must not seed fitted model data.
///////////////////////////////////////////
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
    EXPECT_EQ(valueVectors.front().size(), 2U)
        << "Diagnostic rows may still be written for inspection, but should not be fit anchors.";
}

///////////////////////////////////////////
/// @brief Direct estimator uses exact expectation moments, not Bernoulli moments.
///////////////////////////////////////////
TEST_F(CollationTest, ComputeDirectEstimatorUsesExactExpectationMoments) {
    constexpr double confidenceLevel = 95.0;

    // Five exact direct trials, each with expectation 0.8. The old direct collation
    // formula treated E as Bernoulli and produced 0.8 - 0.8^2 = 0.16 variance.
    ExperimentStats repeatedExactStats = {
        5.0,
        5.0,
        4.0,
        4.0,
        3.2,
        5.0,
        4.0,
        0.0};
    auto [meanRepeated, varianceRepeated, lowerRepeated, upperRepeated] =
        ComputeDirectEstimator(repeatedExactStats, confidenceLevel);
    EXPECT_NEAR(meanRepeated, 0.8, 1e-12);
    EXPECT_NEAR(varianceRepeated, 0.0, 1e-12);
    EXPECT_NEAR(lowerRepeated, 0.8, 1e-12);
    EXPECT_NEAR(upperRepeated, 0.8, 1e-12);

    // Two exact direct trials: 0.9 and 1.0. The estimator variance is the sample
    // variance divided by N: (((0.9-0.95)^2 + (1.0-0.95)^2)/(2-1))/2 = 0.0025.
    ExperimentStats variedExactStats = {
        2.0,
        2.0,
        1.9,
        1.9,
        1.81,
        2.0,
        1.9,
        0.0};
    auto [meanVaried, varianceVaried, lowerVaried, upperVaried] =
        ComputeDirectEstimator(variedExactStats, confidenceLevel);
    EXPECT_NEAR(meanVaried, 0.95, 1e-12);
    EXPECT_NEAR(varianceVaried, 0.0025, 1e-12);
    EXPECT_LT(lowerVaried, meanVaried);
    EXPECT_GT(upperVaried, meanVaried);
}

///////////////////////////////////////////
/// @brief Check a second example moment map without calling an IS estimator.
///////////////////////////////////////////
TEST_F(CollationTest, ComputeISEstimatorsVersion2) {
    // This version requires an Experiment object, which is complex to mock
    // We'll test the basic structure and error handling
    
    std::map<std::size_t, ExperimentStats> faultData;
    faultData[1] = {0.1, 0.01, 0.08, 0.12, 0.09, 0.11, 0.07, 0.0};
    faultData[2] = {0.2, 0.04, 0.16, 0.24, 0.18, 0.22, 0.14, 0.0};
    
    // Note: This function requires an Experiment object
    // We'll test the basic structure without calling the complex function
    EXPECT_EQ(faultData.size(), 2);
    EXPECT_TRUE(faultData.find(1) != faultData.end());
    EXPECT_TRUE(faultData.find(2) != faultData.end());
}

///////////////////////////////////////////
/// @brief Check a second example moment map without calling a NIS estimator.
///////////////////////////////////////////
TEST_F(CollationTest, ComputeNISEstimatorsVersion2) {
    std::map<std::size_t, ExperimentStats> faultData;
    faultData[1] = {0.1, 0.01, 0.08, 0.12, 0.09, 0.11, 0.07, 0.0};
    faultData[2] = {0.2, 0.04, 0.16, 0.24, 0.18, 0.22, 0.14, 0.0};
    
    // Note: This function requires an Experiment object
    // We'll test the basic structure without calling the complex function
    EXPECT_EQ(faultData.size(), 2);
    EXPECT_TRUE(faultData.find(1) != faultData.end());
    EXPECT_TRUE(faultData.find(2) != faultData.end());
}

///////////////////////////////////////////
/// @brief Test for fault distribution analysis
///
/// This test checks the fault distribution analysis functionality used
/// for analyzing different fault count distributions. It tests:
/// - Single fault count distributions
/// - Multiple fault count distributions
/// - Weighted fault count distributions
/// - Statistical analysis accuracy
///
/// The test checks that the fault distribution analysis can correctly
/// handle various distribution patterns and provide accurate statistical
/// estimates for different fault scenarios.
///////////////////////////////////////////
TEST_F(CollationTest, FaultDistributionAnalysis) {
    // Test with various fault count distributions
    std::vector<std::pair<std::size_t, double>> distribution1 = {{1, 1.0}};  // Single fault count
    std::vector<std::pair<std::size_t, double>> distribution2 = {{1, 0.5}, {2, 0.5}};  // Two fault counts
    std::vector<std::pair<std::size_t, double>> distribution3 = {{1, 0.25}, {2, 0.5}, {3, 0.25}};  // Three fault counts
    
    std::function<std::tuple<double, double>(std::size_t)> StrataPredictor =
        [](const std::size_t faultCount) -> std::tuple<double, double> {
        return {faultCount * 0.1, faultCount * 0.01};
    };
    
    double confidenceLevel = 95.0;  // Confidence levels are given as 99.0, not 0.99
    
    // Test single fault count
    auto result1 = ComputeStratifiedEstimator(StrataPredictor, distribution1, confidenceLevel);
    EXPECT_NEAR(std::get<0>(result1), 0.1, 0.01);  // mean = 1 * 0.1
    
    // Test two fault counts
    auto result2 = ComputeStratifiedEstimator(StrataPredictor, distribution2, confidenceLevel);
    EXPECT_NEAR(std::get<0>(result2), 0.15, 0.01);  // mean = 0.5*0.1 + 0.5*0.2 = 0.15
    
    // Test three fault counts
    auto result3 = ComputeStratifiedEstimator(StrataPredictor, distribution3, confidenceLevel);
    EXPECT_NEAR(std::get<0>(result3), 0.2, 0.01);  // mean = 0.25*0.1 + 0.5*0.2 + 0.25*0.3 = 0.2
}

///////////////////////////////////////////
/// @brief Check positive interval widths at three confidence levels; widths are not compared between levels.
///////////////////////////////////////////
TEST_F(CollationTest, ConfidenceIntervalCalculations) {
    // Test with different confidence levels (given as 99.0, not 0.99)
    std::vector<double> confidenceLevels = {90.0, 95.0, 99.0};
    
    std::function<std::tuple<double, double>(double)> Predictor = [](double x) -> std::tuple<double, double> {
        return {x, 0.1};  // mean = x, variance = 0.1
    };
    
    std::vector<double> inputValues = {1.0};
    
    for (double cl : confidenceLevels) {
        auto result = ApplyPredictor(Predictor, inputValues, cl);
        
        auto means = std::get<0>(result);
        auto lowerCI = std::get<2>(result);
        auto upperCI = std::get<3>(result);
        
        EXPECT_EQ(means.size(), 1);
        EXPECT_EQ(lowerCI.size(), 1);
        EXPECT_EQ(upperCI.size(), 1);
        
        // Higher confidence levels should give wider intervals
        double intervalWidth = upperCI[0] - lowerCI[0];
        if (cl == 90.0) {
            // Store interval width for comparison
            double width90 = intervalWidth;
            EXPECT_GT(width90, 0.0);
        } else if (cl == 95.0) {
            double width95 = intervalWidth;
            EXPECT_GT(width95, 0.0);
        } else if (cl == 99.0) {
            double width99 = intervalWidth;
            EXPECT_GT(width99, 0.0);
        }
    }
}

///////////////////////////////////////////
/// @brief Test for edge cases and error handling
///
/// This test checks the collation system's behavior with edge cases
/// and error conditions. It tests:
/// - Empty data sets
/// - Single data point scenarios
/// - Mismatched data sizes
/// - Invalid input parameters
///
/// The test checks that the collation system reports
/// edge cases and provides appropriate error messages without
/// producing undocumented behavior.
///////////////////////////////////////////
TEST_F(CollationTest, EdgeCases) {
    // Test with empty data
    std::vector<double> emptyX, emptyY, emptyVar;
    EXPECT_THROW(FitHill(emptyX, emptyY, emptyVar), std::exception);
    
    // Test with single data point
    std::vector<double> singleX = {1.0}, singleY = {2.0}, singleVar = {0.1};
    EXPECT_THROW(FitHill(singleX, singleY, singleVar), std::exception);
    
    // Test with mismatched sizes
    std::vector<double> x = {1.0, 2.0}, y = {1.0}, var = {0.1, 0.2};
    EXPECT_THROW(FitHill(x, y, var), std::exception);
}

///////////////////////////////////////////
/// @brief Check retained positive variances and ordered bounds for three predictor inputs.
///////////////////////////////////////////
TEST_F(CollationTest, StatisticalProperties) {
    // Test that variance is always positive
    std::function<std::tuple<double, double>(double)> Predictor = [](double x) -> std::tuple<double, double> {
        return {x, std::abs(x) + 0.1};  // Ensure positive variance
    };
    
    // Use test data that stays within [0, 1] range to avoid clamping issues
    std::vector<double> inputValues = {0.1, 0.5, 0.9};
    double confidenceLevel = 95.0;  // Confidence levels are given as 99.0, not 0.99
    
    auto result = ApplyPredictor(Predictor, inputValues, confidenceLevel);
    auto variances = std::get<1>(result);
    
    for (double var : variances) {
        EXPECT_GT(var, 0.0);
    }
    
    // Test that confidence intervals are ordered
    auto means = std::get<0>(result);
    auto lowerCI = std::get<2>(result);
    auto upperCI = std::get<3>(result);
    
    for (std::size_t i = 0; i < means.size(); ++i) {
        EXPECT_LT(lowerCI[i], means[i]);
        EXPECT_GT(upperCI[i], means[i]);
        EXPECT_LT(lowerCI[i], upperCI[i]);
    }
}

///////////////////////////////////////////
/// @brief Evaluate HillFunction at very small and large coefficients without requiring a finite result.
///////////////////////////////////////////
TEST_F(CollationTest, HillFunctionParameterBounds) {
    // Test with extreme parameter values
    alglib::real_1d_array coeffs;
    coeffs.setlength(4);
    
    // Test with very small values
    coeffs[0] = 1e-10;  // A
    coeffs[1] = 1e-10;  // B
    coeffs[2] = 1e-10;  // C
    coeffs[3] = 1e-10;  // D
    
    alglib::real_1d_array x;
    x.setlength(1);
    x[0] = 1.0;
    
    double y;
    EXPECT_NO_THROW(HillFunction(coeffs, x, y, nullptr));
    
    // Test with very large values
    coeffs[0] = 1e10;
    coeffs[1] = 1e10;
    coeffs[2] = 1e10;
    coeffs[3] = 1e10;
    
    EXPECT_NO_THROW(HillFunction(coeffs, x, y, nullptr));
}

///////////////////////////////////////////
/// @brief Validate parameter values used by the main Collation entry point.
///
/// This unit test does not invoke `Collation`, because a meaningful call needs
/// simulation data files. It checks the representative parameters that would be
/// supplied to the orchestration function so the fixture documents valid ranges
/// without claiming to exercise file I/O or collation output.
///////////////////////////////////////////
TEST_F(CollationTest, MainCollationFunction) {
    // Test basic collation with valid parameters
    std::string circuitConfig = "Memory(+X)";
    std::string encodingScheme = "CliNR(2)";
    std::string noiseScheme = "Depolarizing";
    std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
    std::string decoderName = "MWPM";
    double confidenceLevel = 95.0;
    bool quickSimulation = false;
    std::string plotExtension = "png";
    
    // The actual Collation function requires data files; this unit test validates
    // representative inputs without running the full collation pipeline.
    EXPECT_FALSE(circuitConfig.empty()) << "Circuit config should not be empty";
    EXPECT_FALSE(encodingScheme.empty()) << "Encoding scheme should not be empty";
    EXPECT_FALSE(noiseScheme.empty()) << "Noise scheme should not be empty";
    EXPECT_FALSE(decoderName.empty()) << "Decoder name should not be empty";
    EXPECT_GT(confidenceLevel, 0.0) << "Confidence level should be positive";
    EXPECT_LT(confidenceLevel, 100.0) << "Confidence level should be < 100";
    EXPECT_FALSE(plotExtension.empty()) << "Plot extension should not be empty";
    
    // Validate noise range parameters
    auto [minNoise, maxNoise, numSteps] = noiseRange;
    EXPECT_GT(minNoise, 0.0) << "Minimum noise should be positive";
    EXPECT_GT(maxNoise, minNoise) << "Maximum noise should be greater than minimum";
    EXPECT_GT(numSteps, 0) << "Number of steps should be positive";
    
    // Suppress unused variable warnings
    (void)quickSimulation;
    
}

///////////////////////////////////////////
/// @brief Validate parameter values used by GetCollatedData.
///
/// This unit test does not retrieve or generate data files. It checks the
/// representative inputs passed to GetCollatedData so the fixture remains useful
/// without overclaiming coverage of the file-backed data lifecycle.
///////////////////////////////////////////
TEST_F(CollationTest, GetCollatedDataFunction) {
    // Test data retrieval with valid parameters
    std::string circuitConfig = "Memory(+X)";
    std::string encodingScheme = "CliNR(2)";
    std::string noiseScheme = "Depolarizing";
    std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
    std::string decoderName = "MWPM";
    double confidenceLevel = 95.0;
    bool quickSimulation = false;
    std::string plotExtension = "png";
    
    // The actual GetCollatedData path requires data files; this unit test validates
    // representative inputs without running the file-backed workflow.
    EXPECT_FALSE(circuitConfig.empty()) << "Circuit config should not be empty";
    EXPECT_FALSE(encodingScheme.empty()) << "Encoding scheme should not be empty";
    EXPECT_FALSE(noiseScheme.empty()) << "Noise scheme should not be empty";
    EXPECT_FALSE(decoderName.empty()) << "Decoder name should not be empty";
    EXPECT_GT(confidenceLevel, 0.0) << "Confidence level should be positive";
    EXPECT_LT(confidenceLevel, 100.0) << "Confidence level should be < 100";
    EXPECT_FALSE(plotExtension.empty()) << "Plot extension should not be empty";
    
    // Validate noise range parameters
    auto [minNoise, maxNoise, numSteps] = noiseRange;
    EXPECT_GT(minNoise, 0.0) << "Minimum noise should be positive";
    EXPECT_GT(maxNoise, minNoise) << "Maximum noise should be greater than minimum";
    EXPECT_GT(numSteps, 0) << "Number of steps should be positive";
    
    // Suppress unused variable warnings
    (void)quickSimulation;
    
}

////////////////////////////////////////////////////////////
/// @brief Verify the test-local force-or-stale predicate, not the production filesystem freshness check.
////////////////////////////////////////////////////////////
TEST_F(CollationTest, ForceCollationBypassesFreshnessSkipLogic) {
    EXPECT_FALSE(ShouldRunCollationForFreshnessTest(false, true))
        << "Current timestamps should skip collation when force collation is disabled.";
    EXPECT_TRUE(ShouldRunCollationForFreshnessTest(false, false))
        << "Stale timestamps should run collation.";
    EXPECT_TRUE(ShouldRunCollationForFreshnessTest(true, true))
        << "Force collation should run even when timestamps are current.";
    EXPECT_TRUE(ShouldRunCollationForFreshnessTest(true, false))
        << "Force collation should run when timestamps are stale.";
}

///////////////////////////////////////////
/// @brief Validate parameter values used by CollateData.
///
/// This unit test does not perform statistical collation or file output. It
/// checks representative literals for CollateData without validating component
/// compatibility or exercising the file-backed workflow.
///////////////////////////////////////////
TEST_F(CollationTest, CollateDataFunction) {
    // Test representative parameters without constructing a full Experiment artifact.
    std::string circuitConfig = "Memory(+X)";
    std::string encodingScheme = "CliNR(2)";
    std::string noiseScheme = "Depolarizing";
    std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
    std::string decoderName = "MWPM";
    double confidenceLevel = 95.0;
    std::string plotExtension = "png";
    
    // The actual CollateData path requires data files; this unit test validates
    // representative inputs without running the full collation workflow.
    EXPECT_FALSE(circuitConfig.empty()) << "Circuit config should not be empty";
    EXPECT_FALSE(encodingScheme.empty()) << "Encoding scheme should not be empty";
    EXPECT_FALSE(noiseScheme.empty()) << "Noise scheme should not be empty";
    EXPECT_FALSE(decoderName.empty()) << "Decoder name should not be empty";
    EXPECT_GT(confidenceLevel, 0.0) << "Confidence level should be positive";
    EXPECT_LT(confidenceLevel, 100.0) << "Confidence level should be < 100";
    EXPECT_FALSE(plotExtension.empty()) << "Plot extension should not be empty";
    
    // Validate noise range parameters
    auto [minNoise, maxNoise, numSteps] = noiseRange;
    EXPECT_GT(minNoise, 0.0) << "Minimum noise should be positive";
    EXPECT_GT(maxNoise, minNoise) << "Maximum noise should be greater than minimum";
    EXPECT_GT(numSteps, 0) << "Number of steps should be positive";
    
}

///////////////////////////////////////////
/// @brief Check example parameter predicates and reject confidence levels 0 and 100 through Collation.
///////////////////////////////////////////
TEST_F(CollationTest, CollationParameterValidation) {
    // Validate parameter predicates without invoking the file-backed collation path.
    
    // Test with empty circuit configuration
    std::string emptyCircuitConfig = "";
    EXPECT_TRUE(emptyCircuitConfig.empty()) << "Empty circuit config should be detected";
    
    // Test with invalid confidence level (Collation uses percentage scale)
    double negativeConfidence = -1.0;
    double highConfidence = 100.0;
    EXPECT_LT(negativeConfidence, 0.0) << "Negative confidence level should be detected";
    EXPECT_GE(highConfidence, 100.0) << "Confidence level >= 100 should be detected";
    
    // Test with invalid noise range
    std::tuple<double, double, std::size_t> invalidNoiseRange = {0.1, 0.001, 10}; // min > max
    auto [minNoise, maxNoise, numSteps] = invalidNoiseRange;
    EXPECT_GT(minNoise, maxNoise) << "Invalid noise range (min > max) should be detected";
    
    // Test with invalid noise range resolution
    std::tuple<double, double, std::size_t> zeroResolutionRange = {0.001, 0.1, 0};
    auto [minNoise2, maxNoise2, numSteps2] = zeroResolutionRange;
    EXPECT_EQ(numSteps2, 0) << "Zero noise range resolution should be detected";
    
    // Test valid parameters
    std::string validCircuitConfig = "Memory(+X)";
    std::string validEncodingScheme = "CliNR(2)";
    std::string validNoiseScheme = "Depolarizing";
    std::tuple<double, double, std::size_t> validNoiseRange = {0.001, 0.1, 10};
    std::string validDecoderName = "MWPM";
    double validConfidenceLevel = 95.0;
    bool validQuickSimulation = false;
    std::string validPlotExtension = "png";
    
    EXPECT_FALSE(validCircuitConfig.empty()) << "Valid circuit config should not be empty";
    EXPECT_FALSE(validEncodingScheme.empty()) << "Valid encoding scheme should not be empty";
    EXPECT_FALSE(validNoiseScheme.empty()) << "Valid noise scheme should not be empty";
    EXPECT_FALSE(validDecoderName.empty()) << "Valid decoder name should not be empty";
    EXPECT_GT(validConfidenceLevel, 0.0) << "Valid confidence level should be positive";
    EXPECT_LT(validConfidenceLevel, 100.0) << "Valid confidence level should be < 100";
    EXPECT_FALSE(validPlotExtension.empty()) << "Valid plot extension should not be empty";
    
    auto [validMinNoise, validMaxNoise, validNumSteps] = validNoiseRange;
    EXPECT_GT(validMinNoise, 0.0) << "Valid minimum noise should be positive";
    EXPECT_GT(validMaxNoise, validMinNoise) << "Valid maximum noise should be greater than minimum";
    EXPECT_GT(validNumSteps, 0) << "Valid number of steps should be positive";
    
    // Suppress unused variable warnings
    (void)validQuickSimulation;

    // Verify public entry-point validation behavior.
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
            {"IS", "NIS"},
            "png"),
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
            {"IS", "NIS"},
            "png"),
        std::invalid_argument);
}

///////////////////////////////////////////
/// @brief Inspect example configuration strings and parameter literals without invoking Collation.
///////////////////////////////////////////
TEST_F(CollationTest, CollationIntegration) {
    // Test integration with different circuit types
    std::vector<std::string> circuitConfigs = {
        "Memory(+X)",
        "Memory(-Y)",
        "Memory(+Z)",
        "Random(Uniform|3|5|1|42)"
    };
    
    std::string encodingScheme = "CliNR(2)";
    std::string noiseScheme = "Depolarizing";
    std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
    std::string decoderName = "MWPM";
    double confidenceLevel = 95.0;
    bool quickSimulation = false;
    std::string plotExtension = "png";
    
    // Test that different circuit configurations are valid
    for (const auto& circuitConfig : circuitConfigs) {
        EXPECT_FALSE(circuitConfig.empty()) << "Circuit config should not be empty: " << circuitConfig;
        EXPECT_TRUE(circuitConfig.find("Memory") != std::string::npos || 
                   circuitConfig.find("Random") != std::string::npos)
            << "Circuit config should be valid type: " << circuitConfig;
    }
    
    // Test integration with different encoding schemes
    std::vector<std::string> encodingSchemes = {
        "CliNR(1)",
        "CliNR(5)",
        "None"
    };
    
    for (const auto& encoding : encodingSchemes) {
        EXPECT_FALSE(encoding.empty()) << "Encoding scheme should not be empty: " << encoding;
        EXPECT_TRUE(encoding.find("CliNR") != std::string::npos || 
                   encoding == "None")
            << "Encoding scheme should be valid type: " << encoding;
    }
    
    // Validate common parameters
    EXPECT_FALSE(encodingScheme.empty()) << "Encoding scheme should not be empty";
    EXPECT_FALSE(noiseScheme.empty()) << "Noise scheme should not be empty";
    EXPECT_FALSE(decoderName.empty()) << "Decoder name should not be empty";
    EXPECT_GT(confidenceLevel, 0.0) << "Confidence level should be positive";
    EXPECT_LT(confidenceLevel, 100.0) << "Confidence level should be < 100";
    EXPECT_FALSE(plotExtension.empty()) << "Plot extension should not be empty";
    
    // Validate noise range parameters
    auto [minNoise, maxNoise, numSteps] = noiseRange;
    EXPECT_GT(minNoise, 0.0) << "Minimum noise should be positive";
    EXPECT_GT(maxNoise, minNoise) << "Maximum noise should be greater than minimum";
    EXPECT_GT(numSteps, 0) << "Number of steps should be positive";
    
    // Suppress unused variable warnings
    (void)quickSimulation;
    
    // Full collation integration requires experiment data files; this unit test
    // validates the representative parameter matrix without running that workflow.
}
