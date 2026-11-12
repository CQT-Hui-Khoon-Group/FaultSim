////////////////////////////////////////////////////////////
/// @file test_experiment.cpp
/// @brief Unit and integration tests for the Experiment orchestration layer in FaultSim
///
/// Covers stratum bookkeeping helpers, compressed trial and rejection storage, import caching, estimator
/// convergence, adaptive fault-count sampling and stopping, rejection-reference coverage, fitted curves and
/// their uncertainty, and data export.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Collation/Collation.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/Paths.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <alglib/interpolation.h>
#include <alglib/optimization.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iostream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <sys/file.h>
#include <sys/stat.h>
#include <test_paths.hpp>
#include <unistd.h>
#include <zstd.h>

////////////////////////////////////////////////////////////
/// @brief Evaluates a bounded stretched memory curve with F0 = 1, tail 1/2 and the decay starting after k = 1.
///
/// @param k Fault count.
/// @param scale Decay scale lambda.
/// @param shape Stretch exponent beta.
/// @return F(k).
////////////////////////////////////////////////////////////
static double TestExperimentBoundedMemoryFidelity(std::size_t k, double scale, double shape) {
  return BoundedCurve{1.0, 0.5, 1, 1, Eigen::Vector2d(std::log(scale), std::log(shape))}(k);
}

////////////////////////////////////////////////////////////
/// @brief Structural onset follows correction order and coherent fault scaling independently of fitted shape.
////////////////////////////////////////////////////////////
TEST(FitInformationTest, MinimumShiftUsesCorrectionAndScaling) {
  EXPECT_EQ(GetMinimumFitShift(std::nullopt, 0.5), 0.0);
  for (std::size_t t : {1U, 2U, 3U}) {
    EXPECT_EQ(GetMinimumFitShift(t, 1.0), 0.0);
    EXPECT_EQ(GetMinimumFitShift(t, 0.5), t + 1.0);
  }
  EXPECT_EQ(GetMinimumFitShift(1, 0.0), 0.0);
  EXPECT_THROW(GetMinimumFitShift(1, -0.5), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Worst-case channel-infidelity metric used by this fixture.
////////////////////////////////////////////////////////////
constexpr const char* DEFAULT_PHYSICAL_METRIC = "ChannelInfidelity(WRST)";

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for results that equal their expected value up to floating-point rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for a fitted curve value that reproduces a precise observation or the 1/2 tail.
////////////////////////////////////////////////////////////
constexpr double FIT_VALUE_TOLERANCE = 1e-5;

////////////////////////////////////////////////////////////
/// @brief Absolute slack for orderings and bounds between fitted curve values, which carry optimizer rounding.
////////////////////////////////////////////////////////////
constexpr double FIT_ORDER_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Smallest distance from the 1/2 tail at which a fitted mean counts as resolved away from it.
////////////////////////////////////////////////////////////
constexpr double TAIL_SEPARATION = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Absolute slack below the minimum acceptance allowed for acceptances stored in a rejection-range cache.
////////////////////////////////////////////////////////////
constexpr double ACCEPTANCE_BOUND_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @class TestExperimentScopedTestResourcesPath
/// @brief Redirects @c RESOURCES_PATH to @c Testing/Resources for one test, then restores it.
////////////////////////////////////////////////////////////
class TestExperimentScopedTestResourcesPath {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Saves resource/cache settings and selects the test root, clearing only a nonempty subdirectory selection.
    ///
    /// @param subdirectory Optional subdirectory below Testing/Resources; a nonempty selection is cleared on entry.
    ////////////////////////////////////////////////////////////
    explicit TestExperimentScopedTestResourcesPath(const std::string& subdirectory = "")
        : priorResourcesPath(RESOURCES_PATH), priorResetCache(RESET_CACHE) {
      RESOURCES_PATH = GetTestResourcesPath() / subdirectory;
      if (!subdirectory.empty()) {
        std::filesystem::remove_all(RESOURCES_PATH);
        RESET_CACHE = false;
      }
      std::filesystem::create_directories(RESOURCES_PATH);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restores the saved resource/cache settings.
    ////////////////////////////////////////////////////////////
    ~TestExperimentScopedTestResourcesPath() {
      RESOURCES_PATH = priorResourcesPath;
      RESET_CACHE = priorResetCache;
    }

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Resource root saved for restoration.
    ////////////////////////////////////////////////////////////
    std::filesystem::path priorResourcesPath;

    ////////////////////////////////////////////////////////////
    /// @brief Cache-reset flag saved for restoration.
    ////////////////////////////////////////////////////////////
    bool priorResetCache;
};

////////////////////////////////////////////////////////////
/// @class TestExperimentScopedStreamCapture
/// @brief Resource-acquisition-is-initialization (RAII) capture of stdout and stderr with restoration on destruction.
////////////////////////////////////////////////////////////
class TestExperimentScopedStreamCapture {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Redirects stdout and stderr into this scope's capture buffers.
    ////////////////////////////////////////////////////////////
    TestExperimentScopedStreamCapture()
        : oldCout(std::cout.rdbuf(coutSink.rdbuf())), oldCerr(std::cerr.rdbuf(cerrSink.rdbuf())) {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restores the original stdout and stderr stream buffers.
    ////////////////////////////////////////////////////////////
    ~TestExperimentScopedStreamCapture() {
      std::cout.rdbuf(oldCout);
      std::cerr.rdbuf(oldCerr);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Concatenates the captured stdout and stderr buffers.
    ///
    /// @return Stdout text followed by stderr text; chronological order across streams is lost.
    ////////////////////////////////////////////////////////////
    std::string Output() const {
      return coutSink.str() + cerrSink.str();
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
/// @brief Overwrites a compressed trial fixture with unit-weight, fully accepted observations.
///
/// @param dataFile Trial fixture file path.
/// @param expectations Trial expectations to store.
////////////////////////////////////////////////////////////
static void TestExperimentWriteTrialDataFile(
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
/// @brief Wraps arbitrary test bytes in one level-15 Zstandard frame.
///
/// @param payload Uncompressed payload bytes.
/// @return Host-order uint64_t compressed size followed by the compressed frame.
/// @throws std::runtime_error If Zstandard compression fails.
////////////////////////////////////////////////////////////
static std::string TestExperimentCompressTestPayload(const std::vector<std::uint8_t>& payload) {
  std::vector<std::uint8_t> compressed(ZSTD_compressBound(payload.size()));
  const std::size_t compressedSize =
      ZSTD_compress(compressed.data(), compressed.size(), payload.data(), payload.size(), 15);
  if (ZSTD_isError(compressedSize)) {
    throw std::runtime_error(ZSTD_getErrorName(compressedSize));
  }
  const std::uint64_t storedCompressedSize = compressedSize;
  std::string framedData(sizeof(storedCompressedSize) + compressedSize, '\0');
  std::memcpy(framedData.data(), &storedCompressedSize, sizeof(storedCompressedSize));
  std::memcpy(framedData.data() + sizeof(storedCompressedSize), compressed.data(), compressedSize);
  return framedData;
}

////////////////////////////////////////////////////////////
/// @struct TestExperimentRejectionRangeCacheEntry
/// @brief Reference parameter and stored diagnostics in a rejection-range cache fixture.
////////////////////////////////////////////////////////////
struct TestExperimentRejectionRangeCacheEntry {
    ////////////////////////////////////////////////////////////
    /// @brief Reference physical-metric value used for sampling.
    ////////////////////////////////////////////////////////////
    double referenceParameter = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Lower physical-metric bound covered by this reference.
    ////////////////////////////////////////////////////////////
    double lowerBound = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Upper physical-metric bound covered by this reference.
    ////////////////////////////////////////////////////////////
    double upperBound = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Minimum acceptance recorded at the interval boundaries and validation probes.
    ////////////////////////////////////////////////////////////
    double worstAcceptance = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Significant target fault count at the lower physical-metric boundary.
    ////////////////////////////////////////////////////////////
    std::size_t lowerFaultCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Significant target fault count at the upper physical-metric boundary.
    ////////////////////////////////////////////////////////////
    std::size_t upperFaultCount = 0;
};

////////////////////////////////////////////////////////////
/// @brief Writes supplied reference intervals in the cache's native binary layout without validating them.
///
/// @param cacheFile Reference-coverage cache file path.
/// @param entries Reference-coverage records to write.
////////////////////////////////////////////////////////////
static void TestExperimentWriteRejectionRangeCache(
    const std::filesystem::path& cacheFile,
    const std::vector<TestExperimentRejectionRangeCacheEntry>& entries) {
  std::filesystem::create_directories(cacheFile.parent_path());
  std::ofstream output(cacheFile, std::ios::binary);
  const std::size_t count = entries.size();
  output.write(reinterpret_cast<const char*>(&count), sizeof(count));
  for (const auto& entry : entries) {
    output.write(reinterpret_cast<const char*>(&entry.referenceParameter), sizeof(double));
  }
  output.write(reinterpret_cast<const char*>(&count), sizeof(count));
  for (const auto& entry : entries) {
    output.write(reinterpret_cast<const char*>(&entry.referenceParameter), sizeof(double));
    output.write(reinterpret_cast<const char*>(&entry.lowerBound), sizeof(double));
    output.write(reinterpret_cast<const char*>(&entry.upperBound), sizeof(double));
    output.write(reinterpret_cast<const char*>(&entry.worstAcceptance), sizeof(double));
    output.write(reinterpret_cast<const char*>(&entry.lowerFaultCount), sizeof(std::size_t));
    output.write(reinterpret_cast<const char*>(&entry.upperFaultCount), sizeof(std::size_t));
  }
  ASSERT_TRUE(output.good());
}

////////////////////////////////////////////////////////////
/// @brief Reads reference intervals from the native cache layout and sorts by their lower bounds.
///
/// @param cacheFile Reference-coverage cache file path.
/// @return Interval records sorted by lower bound.
/// @throws std::runtime_error If @p cacheFile cannot be opened or read.
////////////////////////////////////////////////////////////
static std::vector<TestExperimentRejectionRangeCacheEntry> TestExperimentReadRejectionRangeCache(
    const std::filesystem::path& cacheFile) {
  std::ifstream input(cacheFile, std::ios::binary);
  if (!input.is_open()) {
    throw std::runtime_error("Failed to open rejection-range cache: " + cacheFile.string());
  }

  std::size_t referenceCount = 0;
  input.read(reinterpret_cast<char*>(&referenceCount), sizeof(referenceCount));
  input.seekg(static_cast<std::streamoff>(referenceCount * sizeof(double)), std::ios::cur);

  std::size_t rangeCount = 0;
  input.read(reinterpret_cast<char*>(&rangeCount), sizeof(rangeCount));
  std::vector<TestExperimentRejectionRangeCacheEntry> entries(rangeCount);
  for (auto& entry : entries) {
    input.read(reinterpret_cast<char*>(&entry.referenceParameter), sizeof(entry.referenceParameter));
    input.read(reinterpret_cast<char*>(&entry.lowerBound), sizeof(entry.lowerBound));
    input.read(reinterpret_cast<char*>(&entry.upperBound), sizeof(entry.upperBound));
    input.read(reinterpret_cast<char*>(&entry.worstAcceptance), sizeof(entry.worstAcceptance));
    input.read(reinterpret_cast<char*>(&entry.lowerFaultCount), sizeof(entry.lowerFaultCount));
    input.read(reinterpret_cast<char*>(&entry.upperFaultCount), sizeof(entry.upperFaultCount));
  }
  if (!input) {
    throw std::runtime_error("Failed to read rejection-range cache: " + cacheFile.string());
  }

  std::sort(entries.begin(), entries.end(), [](const auto& left, const auto& right) {
    return left.lowerBound < right.lowerBound;
  });
  return entries;
}

////////////////////////////////////////////////////////////
/// @brief Default fault-stratum classification of non-endpoint means and variances.
////////////////////////////////////////////////////////////
TEST(ExperimentHelpersTest, ClassifyFaultStratumDefaultNonEndpointCases) {
  EXPECT_EQ(ClassifyFaultStratum(0.0, 1e-6, 1.0), FaultStratumClassification::PINNED);
  EXPECT_EQ(ClassifyFaultStratum(0.0, 1e-2, 1.0), FaultStratumClassification::HIGH_VARIANCE);
  EXPECT_EQ(ClassifyFaultStratum(0.9995, 1e-6, 1.0), FaultStratumClassification::PLATEAU);
  EXPECT_EQ(ClassifyFaultStratum(0.72, 1e-6, 1.0), FaultStratumClassification::PLATEAU);
  EXPECT_EQ(ClassifyFaultStratum(0.5, 0.1, 1.0), FaultStratumClassification::HIGH_VARIANCE);
  EXPECT_EQ(ClassifyFaultStratum(0.5, 0.01, 1.0), FaultStratumClassification::INFORMATIVE);
}

////////////////////////////////////////////////////////////
/// @brief Endpoint precision accepts either absolute or relative accuracy while rejecting invalid statistics.
////////////////////////////////////////////////////////////
TEST(ExperimentHelpersTest, ResolvedFidelityEndpointUsesConfiguredPrecision) {
  const double z95 = NormalDistributionQuantile(95.0);
  const double variance = std::pow(0.06 / z95, 2);
  EXPECT_TRUE(IsResolvedFidelityEndpoint(0.72, variance, 95.0, 0.25));
  EXPECT_FALSE(IsResolvedFidelityEndpoint(0.72, variance, 99.9, 0.07));
  EXPECT_TRUE(IsResolvedFidelityEndpoint(0.72, variance, 95.0, 0.07));
  EXPECT_FALSE(IsResolvedFidelityEndpoint(0.72, variance, 95.0, 0.0));
  EXPECT_TRUE(IsResolvedFidelityEndpoint(0.72, 0.0, 95.0, 0.0));
  EXPECT_FALSE(IsResolvedFidelityEndpoint(0.0, 1e-26, 95.0, 0.0));
  for (double mean : {0.0, 0.03, 0.5, 0.97, 1.0}) {
    for (double threshold : {0.01, 0.05, 0.1}) {
      EXPECT_TRUE(IsResolvedFidelityEndpoint(mean, std::pow(0.99 * threshold / z95, 2), 95.0, threshold));
      EXPECT_FALSE(IsResolvedFidelityEndpoint(mean, std::pow(1.01 * threshold / z95, 2), 95.0, threshold));
    }
  }
  for (const double mean : {0.0004, 0.5004, 0.9996}) {
    EXPECT_TRUE(IsResolvedFidelityEndpoint(mean, 1e-14, 95.0, 0.01));
  }
  EXPECT_FALSE(IsResolvedFidelityEndpoint(0.72, 0.01, 95.0, 0.01));
  EXPECT_FALSE(IsResolvedFidelityEndpoint(-0.1, 0.0, 95.0, 0.01));
  EXPECT_FALSE(IsResolvedFidelityEndpoint(1.1, 0.0, 95.0, 0.01));
  EXPECT_FALSE(IsResolvedFidelityEndpoint(0.72, -1e-8, 95.0, 0.01));
  EXPECT_FALSE(IsResolvedFidelityEndpoint(std::numeric_limits<double>::quiet_NaN(), 0.0, 95.0, 0.01));
  EXPECT_FALSE(IsResolvedFidelityEndpoint(0.72, std::numeric_limits<double>::infinity(), 95.0, 0.01));
}

////////////////////////////////////////////////////////////
/// @brief Constant retained expectations remain defined when signed weights cancel.
////////////////////////////////////////////////////////////
TEST(ExperimentHelpersTest, ConstantRetainedTrialsSurviveSignedCancellation) {
  ExperimentStats stats;
  EXPECT_FALSE(GetConstantTrialExpectation(stats));
  AccumulateExperimentStats(stats, 1.0, 0.8);
  AccumulateExperimentStats(stats, -1.0, 0.8);
  ASSERT_EQ(GetConstantTrialExpectation(stats), std::optional<double>{0.8});
  const auto [mean, variance, lower, upper] = ComputeNISEstimators(stats, 99.0);
  EXPECT_DOUBLE_EQ(mean, 0.8);
  EXPECT_DOUBLE_EQ(variance, 0.0);
  EXPECT_DOUBLE_EQ(lower, 0.8);
  EXPECT_DOUBLE_EQ(upper, 0.8);
  AccumulateExperimentStats(stats, 0.0, 0.0, 0.0, 1.0);
  EXPECT_EQ(GetConstantTrialExpectation(stats), std::optional<double>{0.8});
  ExperimentStats other;
  AccumulateExperimentStats(other, 1.0, 0.2);
  EXPECT_FALSE(GetConstantTrialExpectation(SumExperimentStats({stats, other})));
  AccumulateExperimentStats(stats, 1.0, 0.0);
  AccumulateExperimentStats(stats, -1.0, 0.0);
  EXPECT_FALSE(GetConstantTrialExpectation(stats));
  EXPECT_THROW(ComputeNISEstimators(stats, 99.0), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Unweighted fidelity ignores signed weights and rejected attempts while validating its own totals.
////////////////////////////////////////////////////////////
TEST(ExperimentHelpersTest, UnweightedFidelityUsesAcceptedExpectationTotals) {
  ExperimentStats stats;
  AccumulateExperimentStats(stats, 1.0, 0.2, 1.0, 1.0);
  AccumulateExperimentStats(stats, -1.0, 0.8, 1.0, 1.0);
  stats.totalConfigurationAttempts += 100.0;
  ASSERT_TRUE(ComputeUnweightedFidelity(stats).has_value());
  EXPECT_DOUBLE_EQ(*ComputeUnweightedFidelity(stats), 0.5);
  EXPECT_DOUBLE_EQ(stats.totalWeightSum, 0.0);
  EXPECT_NE(stats.totalWeightExpectSum, stats.totalExpectationSum);
  stats.totalExpectationSum = 0.0;
  EXPECT_EQ(ComputeUnweightedFidelity(stats), std::optional<double>{0.0});
  for (double sum : {-1.0, 3.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    stats.totalExpectationSum = sum;
    EXPECT_FALSE(ComputeUnweightedFidelity(stats).has_value());
  }
  stats.totalExpectationSum = 1.0;
  for (double count : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    stats.totalNumTrials = count;
    EXPECT_FALSE(ComputeUnweightedFidelity(stats).has_value());
  }
}

////////////////////////////////////////////////////////////
/// @brief Unweighted fidelity clamps rounding just outside [0, 1] and still rejects larger excursions.
////////////////////////////////////////////////////////////
TEST(ExperimentHelpersTest, UnweightedFidelityClampsRoundingOutsideUnitInterval) {
  ExperimentStats stats;
  stats.totalNumTrials = 3000.0;
  stats.totalExpectationSum = 3000.0000000000005;
  EXPECT_GT(stats.totalExpectationSum / stats.totalNumTrials, 1.0);
  EXPECT_EQ(ComputeUnweightedFidelity(stats), std::optional<double>{1.0});
  stats.totalExpectationSum = -1e-13;
  EXPECT_EQ(ComputeUnweightedFidelity(stats), std::optional<double>{0.0});
  for (double sum : {3000.0 * (1.0 + 1e-9), -3000.0 * 1e-9}) {
    stats.totalExpectationSum = sum;
    EXPECT_FALSE(ComputeUnweightedFidelity(stats).has_value());
  }
}

////////////////////////////////////////////////////////////
/// @brief The import-cache checksum covers the bytes from the current read position to the end and throws on a failed
///        stream.
////////////////////////////////////////////////////////////
TEST(ImportCacheTest, ChecksumConsumesRemainingBytesAndRejectsReadFailures) {
  std::istringstream empty("");
  EXPECT_EQ(CalculateImportCacheChecksum(empty), 14695981039346656037ULL);
  std::istringstream known("hello");
  EXPECT_EQ(CalculateImportCacheChecksum(known), 0xa430d84680aabd0bULL);
  std::istringstream suffix("xhello");
  suffix.get();
  EXPECT_EQ(CalculateImportCacheChecksum(suffix), 0xa430d84680aabd0bULL);
  std::istringstream failed("hello");
  failed.setstate(std::ios::badbit);
  EXPECT_THROW(CalculateImportCacheChecksum(failed), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Cache membership and payload integrity are checked independently of timestamps, and an entry recorded for
///        another identity or with a damaged payload is replaced without keeping a copy.
////////////////////////////////////////////////////////////
TEST(ImportCacheTest, ValidatesExactMembershipAndReplacesUnusableEntries) {
  const auto directory = GetTestResultsPath() /
      ("ImportCache-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  const auto lane = QuantizeDouble(1e-3);
  std::map<std::int64_t, std::map<std::size_t, ExperimentStats>> results;
  results[lane][0].totalNumTrials = 7.;
  results[lane][2].totalWeightSum = -3.;
  EXPECT_FALSE(ReadMatchingImportCache(directory, "request", {lane}, {0, 2}));
  WriteImportCache(directory, "request", results);
  {
    std::ifstream input(directory / "identity.json");
    const auto metadata = nlohmann::json::parse(input);
    EXPECT_EQ(metadata.size(), 2u);
    EXPECT_EQ(metadata.at("identity"), "request");
    EXPECT_TRUE(metadata.at("checksum").is_number_unsigned());
  }
  const auto timestamp = std::filesystem::last_write_time(directory / "results.bin");
  auto cached = ReadMatchingImportCache(directory, "request", {lane}, {0, 2});
  ASSERT_TRUE(cached);
  EXPECT_DOUBLE_EQ(cached->at(lane).at(0).totalNumTrials, 7.);
  EXPECT_DOUBLE_EQ(cached->at(lane).at(2).totalWeightSum, -3.);
  EXPECT_FALSE(ReadMatchingImportCache(directory, "different", {lane}, {0, 2}));
  EXPECT_FALSE(ReadMatchingImportCache(directory, "request", {lane, lane + 1}, {0, 2}));
  EXPECT_FALSE(ReadMatchingImportCache(directory, "request", {lane}, {0}));
  EXPECT_FALSE(ReadMatchingImportCache(directory, "request", {lane}, {0, 1, 2}));
  WriteImportCache(directory, "request", results);
  EXPECT_EQ(std::filesystem::last_write_time(directory / "results.bin"), timestamp);
  EXPECT_NO_THROW(WriteImportCache(directory, "conflict", results));
  EXPECT_TRUE(ReadMatchingImportCache(directory, "conflict", {lane}, {0, 2}));
  EXPECT_FALSE(ReadMatchingImportCache(directory, "request", {lane}, {0, 2}));
  WriteImportCache(directory, "request", results);
  EXPECT_TRUE(ReadMatchingImportCache(directory, "request", {lane}, {0, 2}));
  {
    std::fstream payload(directory / "results.bin", std::ios::in | std::ios::out | std::ios::binary);
    payload.seekp(-1, std::ios::end);
    payload.put('x');
  }
  std::filesystem::last_write_time(directory / "results.bin", timestamp);
  EXPECT_FALSE(ReadMatchingImportCache(directory, "request", {lane}, {0, 2}));
  WriteImportCache(directory, "request", results);
  EXPECT_TRUE(ReadMatchingImportCache(directory, "request", {lane}, {0, 2}));
  bool leftOver = false;
  for (const auto& entry : std::filesystem::directory_iterator(directory.parent_path())) {
    if (entry.path().string().starts_with(directory.string() + ".staging-")) {
      leftOver = true;
    }
  }
  EXPECT_FALSE(leftOver);
}

////////////////////////////////////////////////////////////
/// @brief A write that fails after its staging folder exists throws, publishes no entry, and removes its staging
///        folder.
////////////////////////////////////////////////////////////
TEST(ImportCacheTest, FailedWriteRemovesStagingFolder) {
  const auto directory = GetTestScratchPath() /
      ("ImportCache-failed-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  std::map<std::int64_t, std::map<std::size_t, ExperimentStats>> results;
  results[1][0] = {};
  // Metadata serialization, which runs after the payload is staged, rejects an identity that is not valid 8-bit
  // Unicode Transformation Format (UTF-8).
  EXPECT_THROW(WriteImportCache(directory, std::string(1, '\xff'), results), nlohmann::json::exception);
  EXPECT_FALSE(std::filesystem::exists(directory));
  for (const auto& entry : std::filesystem::directory_iterator(directory.parent_path())) {
    EXPECT_FALSE(entry.path().string().starts_with(directory.string() + ".staging-")) << entry.path();
  }
}

////////////////////////////////////////////////////////////
/// @brief Incomplete/malformed receipts and bounded but invalid payload keys cannot become hits.
////////////////////////////////////////////////////////////
TEST(ImportCacheTest, RejectsIncompleteAndStructurallyInvalidEntries) {
  const auto directory = GetTestResultsPath() /
      ("ImportCache-invalid-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(directory);
  {
    std::ofstream metadata(directory / "identity.json");
    metadata << "{";
  }
  EXPECT_FALSE(ReadMatchingImportCache(directory, "request", {1}, {0}));
  std::map<std::int64_t, std::map<std::size_t, ExperimentStats>> results;
  results[1][0] = {};
  WriteImportCache(directory, "request", results);
  std::ifstream originalPayload(directory / "results.bin", std::ios::binary);
  const auto originalChecksum = CalculateImportCacheChecksum(originalPayload);
  for (const auto& invalid : std::vector<nlohmann::json>{
           {{"checksum", originalChecksum}},
           {{"identity", 1}, {"checksum", originalChecksum}},
           {{"identity", "request"}},
           {{"identity", "request"}, {"checksum", -1}},
           {{"identity", "request"}, {"checksum", 1.5}},
           {{"identity", "request"}, {"checksum", "invalid"}}}) {
    {
      std::ofstream metadata(directory / "identity.json");
      metadata << invalid;
    }
    EXPECT_FALSE(ReadMatchingImportCache(directory, "request", {1}, {0}));
  }
  {
    std::fstream payload(directory / "results.bin", std::ios::in | std::ios::out | std::ios::binary);
    const std::size_t invalidCount = std::numeric_limits<std::size_t>::max();
    payload.write(reinterpret_cast<const char*>(&invalidCount), sizeof(invalidCount));
  }
  std::ifstream payload(directory / "results.bin", std::ios::binary);
  const auto checksum = CalculateImportCacheChecksum(payload);
  {
    std::ofstream metadata(directory / "identity.json");
    metadata << nlohmann::json{{"identity", "request"}, {"checksum", checksum}};
  }
  EXPECT_FALSE(ReadMatchingImportCache(directory, "request", {1}, {0}));
}

////////////////////////////////////////////////////////////
/// @brief Rejection import keeps the unweighted mean of each target's accepted trials, and anchor matching accepts
///        an equal mean and rejects a distant one.
////////////////////////////////////////////////////////////
TEST(ExperimentHelpersTest, RejectionImportRetainsTargetSpecificUnweightedMeans) {
  const double impossible = -std::numeric_limits<double>::infinity();
  const auto stats = AccumulateImportRejectionStats(
      3,
      2,
      {0.0, 0.0},
      {0.0, 0.0, 0.0},
      {0.0, 0.0, 0.0, impossible, 0.0, 0.0},
      {1.0, 1.0, -1.0, -1.0, 0.0, 0.0},
      {0.2, 0.8, 0.0},
      {1, 1, 0},
      true);
  ASSERT_EQ(stats.size(), 2u);
  EXPECT_DOUBLE_EQ(stats[0].totalNumTrials, 2.0);
  EXPECT_DOUBLE_EQ(stats[0].totalConfigurationAttempts, 3.0);
  EXPECT_EQ(ComputeUnweightedFidelity(stats[0]), std::optional<double>{0.5});
  EXPECT_DOUBLE_EQ(stats[1].totalNumTrials, 1.0);
  EXPECT_DOUBLE_EQ(stats[1].totalConfigurationAttempts, 2.0);
  EXPECT_EQ(ComputeUnweightedFidelity(stats[1]), std::optional<double>{0.2});
  EXPECT_TRUE(MeanMatchesAnchor(0.23, 1e-6, 0.23, 0.0, 95.0, 0.0, true));
  EXPECT_FALSE(MeanMatchesAnchor(0.5, 1e-6, 0.23, 0.0, 95.0, 0.0, true));
}

////////////////////////////////////////////////////////////
/// @brief Canonical classification remains available independently of endpoint precision.
////////////////////////////////////////////////////////////
TEST(ExperimentHelpersTest, ClassifyFaultStratumCanonicalEndpointMode) {
  EXPECT_EQ(ClassifyFaultStratum(0.0004, 1e-6, 1.0, true), FaultStratumClassification::PINNED);
  EXPECT_EQ(ClassifyFaultStratum(0.9996, 1e-6, 1.0, true), FaultStratumClassification::PINNED);
  EXPECT_EQ(ClassifyFaultStratum(0.5004, 1e-6, 1.0, true), FaultStratumClassification::PLATEAU);
  EXPECT_EQ(ClassifyFaultStratum(0.72, 1e-6, 1.0, true), FaultStratumClassification::HIGH_VARIANCE);
  EXPECT_EQ(ClassifyFaultStratum(0.0004, 1e-2, 1.0, true), FaultStratumClassification::HIGH_VARIANCE);
  EXPECT_EQ(ClassifyFaultStratum(0.9996, 1e-2, 1.0, true), FaultStratumClassification::HIGH_VARIANCE);
}

////////////////////////////////////////////////////////////
/// @brief Import operates on log probabilities below the ordinary floating-point range.
////////////////////////////////////////////////////////////
TEST(ExperimentHelpersTest, ImportEnvelopeConsumesLogProbabilitiesBelowOrdinaryRange) {
  const auto stats = AccumulateImportRejectionStats(
      2, 1, {2.0}, {-1000.0, -1100.0}, {-998.0, -1098.0}, {1.0, 1.0}, {0.25, 0.75}, {1, 1}, false);
  EXPECT_DOUBLE_EQ(stats.front().totalNumTrials, 2.0);
  EXPECT_DOUBLE_EQ(stats.front().totalWeightExpectSum, 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Invalid envelopes fail explicitly without silently dropping high-ratio configurations.
////////////////////////////////////////////////////////////
TEST(ExperimentHelpersTest, ImportRejectsUnderestimatedEnvelope) {
  EXPECT_THROW(AccumulateImportRejectionStats(1, 1, {0.0}, {0.0}, {0.1}, {1.0}, {1.0}, {1}, false), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Target weights vary by both row and target while recorded expectations remain fixed.
////////////////////////////////////////////////////////////
TEST(ExperimentHelpersTest, ImportAccumulatesTargetSpecificSignedWeights) {
  const auto stats = AccumulateImportRejectionStats(
      3,
      2,
      {0.0, 0.0},
      {0.0, 0.0, 0.0},
      {0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
      {1.0, 0.5, -0.25, -1.0, 0.0, 0.0},
      {0.2, 0.8, 0.0},
      {1, 1, 0},
      true);
  ASSERT_EQ(stats.size(), 2U);
  EXPECT_DOUBLE_EQ(stats[0].totalWeightSum, 0.75);
  EXPECT_DOUBLE_EQ(stats[1].totalWeightSum, -0.5);
  constexpr double weightedSumTolerance = 1e-15;
  EXPECT_NEAR(stats[0].totalWeightExpectSum, 0.0, weightedSumTolerance);
  EXPECT_NEAR(stats[1].totalWeightExpectSum, -0.7, weightedSumTolerance);
  for (const auto& target : stats) {
    EXPECT_DOUBLE_EQ(target.totalNumTrials, 2.0);
    EXPECT_DOUBLE_EQ(target.totalConfigurationAttempts, 3.0);
    EXPECT_DOUBLE_EQ(target.totalExpectationSum, 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief The low-level configuration serializer round-trips consecutive uncompressed records in a stream.
////////////////////////////////////////////////////////////
TEST(ExperimentHelpersTest, RejectedConfigurationsRoundTripThroughCompactStream) {
  const auto& labelIndices = GetSerializedFaultOperationLabelIndexMap();
  SampledFaultConfiguration first;
  first[2].first.first = {3};
  first[2].first.second = {labelIndices.at("X")};
  SampledFaultConfiguration second;
  second[7].second.first = {5};
  second[7].second.second = {labelIndices.at("RZ")};

  const std::vector<SampledFaultConfiguration> expected = {first, second, SampledFaultConfiguration{}};

  std::stringstream stream;
  for (const auto& configuration : expected) {
    WriteSampledFaultConfiguration(stream, configuration);
  }
  stream.seekg(0);

  std::vector<SampledFaultConfiguration> observed;
  while (stream.peek() != std::char_traits<char>::eof()) {
    SampledFaultConfiguration configuration;
    ASSERT_TRUE(ReadSampledFaultConfiguration(stream, configuration));
    observed.push_back(std::move(configuration));
  }

  EXPECT_EQ(observed, expected);
}

////////////////////////////////////////////////////////////
/// @brief Accepted trial batches preserve estimator fields and canonical fault data exactly.
////////////////////////////////////////////////////////////
TEST(ExperimentHelpersTest, CompressedTrialBatchRoundTripsExactly) {
  const auto& labelIndices = GetSerializedFaultOperationLabelIndexMap();
  SampledFaultConfiguration configuration;
  configuration[9].first.first = {12, 3};
  configuration[9].first.second = {labelIndices.at("Z"), labelIndices.at("X")};
  configuration[2].second.first = {8};
  configuration[2].second.second = {labelIndices.at("RZ")};

  TrialData first;
  first.trialWeight = 0.125;
  first.trialExpectation = -0.75;
  first.configurationAcceptanceProbability = 0.375;
  first.trialFaultConfiguration = {configuration, SampledFaultConfiguration{}};
  first.randomSeed = 0xfedcba9876543210ULL;
  TrialData second;
  second.trialWeight = 2.5;
  second.trialExpectation = 0.25;
  second.configurationAcceptanceProbability = 1.0;

  std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
  WriteCompressedTrialDataBatch(stream, {first, second});
  stream.seekg(0);

  std::vector<TrialData> observed;
  ASSERT_TRUE(ReadCompressedTrialDataBatch(stream, observed));
  ASSERT_EQ(observed.size(), 2u);
  EXPECT_EQ(observed[0].randomSeed, first.randomSeed);
  EXPECT_EQ(observed[1].randomSeed, second.randomSeed);
  EXPECT_DOUBLE_EQ(observed[0].trialWeight, first.trialWeight);
  EXPECT_DOUBLE_EQ(observed[0].trialExpectation, first.trialExpectation);
  EXPECT_DOUBLE_EQ(observed[0].configurationAcceptanceProbability, first.configurationAcceptanceProbability);
  ASSERT_EQ(observed[0].trialFaultConfiguration.size(), 2u);
  const auto& observedConfiguration = observed[0].trialFaultConfiguration[0];
  EXPECT_EQ(observedConfiguration.at(2), configuration.at(2));
  EXPECT_EQ(observedConfiguration.at(9).first.first, (std::vector<std::size_t>{3, 12}));
  EXPECT_EQ(
      observedConfiguration.at(9).first.second,
      (std::vector<std::uint16_t>{labelIndices.at("X"), labelIndices.at("Z")}));
  EXPECT_TRUE(observed[0].trialFaultConfiguration[1].empty());
  EXPECT_DOUBLE_EQ(observed[1].trialWeight, second.trialWeight);
  EXPECT_DOUBLE_EQ(observed[1].trialExpectation, second.trialExpectation);
  EXPECT_DOUBLE_EQ(observed[1].configurationAcceptanceProbability, second.configurationAcceptanceProbability);
  EXPECT_TRUE(observed[1].trialFaultConfiguration.empty());
  EXPECT_FALSE(ReadCompressedTrialDataBatch(stream, observed));
  EXPECT_TRUE(observed.empty());
}

////////////////////////////////////////////////////////////
/// @brief Appended compressed frames remain independently readable in write order.
////////////////////////////////////////////////////////////
TEST(ExperimentHelpersTest, CompressedTrialBatchesAppendAsIndependentFrames) {
  TrialData first;
  first.randomSeed = 0;
  first.trialWeight = 1.0;
  first.trialExpectation = 0.9;
  first.configurationAcceptanceProbability = 1.0;
  TrialData second;
  second.randomSeed = 0xffffffffffffffffULL;
  second.trialWeight = 2.0;
  second.trialExpectation = 0.4;
  second.configurationAcceptanceProbability = 0.5;

  std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
  WriteCompressedTrialDataBatch(stream, {first});
  WriteCompressedTrialDataBatch(stream, {second});
  stream.seekg(0);

  std::vector<TrialData> observed;
  ASSERT_TRUE(ReadCompressedTrialDataBatch(stream, observed));
  ASSERT_EQ(observed.size(), 1u);
  EXPECT_DOUBLE_EQ(observed.front().trialExpectation, 0.9);
  EXPECT_EQ(observed.front().randomSeed, first.randomSeed);
  ASSERT_TRUE(ReadCompressedTrialDataBatch(stream, observed));
  ASSERT_EQ(observed.size(), 1u);
  EXPECT_DOUBLE_EQ(observed.front().trialExpectation, 0.4);
  EXPECT_EQ(observed.front().randomSeed, second.randomSeed);
  EXPECT_FALSE(ReadCompressedTrialDataBatch(stream, observed));
}

////////////////////////////////////////////////////////////
/// @brief A rejection batch of 1,201 records round-trips as one frame.
////////////////////////////////////////////////////////////
TEST(ExperimentHelpersTest, CompressedRejectedBatchRoundTripsAsOneFrame) {
  const auto labelIndex = GetSerializedFaultOperationLabelIndexMap().at("X");
  std::vector<RejectedTrialData> expected(1201);
  for (std::size_t index = 0; index < expected.size(); ++index) {
    expected[index].randomSeed = 0xfedcba9876543210ULL + index;
    expected[index].faultConfiguration[index].first.first = {index + 1};
    expected[index].faultConfiguration[index].first.second = {labelIndex};
  }

  std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
  WriteCompressedRejectedConfigurationBatch(stream, expected);
  stream.seekg(0);

  std::vector<RejectedTrialData> observed;
  ASSERT_TRUE(ReadCompressedRejectedConfigurationBatch(stream, observed));
  EXPECT_EQ(observed, expected);
  EXPECT_FALSE(ReadCompressedRejectedConfigurationBatch(stream, observed));
}

////////////////////////////////////////////////////////////
/// @brief Truncated compressed prefixes and frames fail before returning any partial record.
////////////////////////////////////////////////////////////
TEST(ExperimentHelpersTest, CompressedBatchRejectsTruncatedData) {
  std::stringstream truncatedPrefix(std::ios::in | std::ios::out | std::ios::binary);
  const std::uint32_t partialPrefix = 4;
  truncatedPrefix.write(reinterpret_cast<const char*>(&partialPrefix), sizeof(partialPrefix));
  truncatedPrefix.seekg(0);
  std::vector<TrialData> trials;
  EXPECT_THROW(ReadCompressedTrialDataBatch(truncatedPrefix, trials), std::runtime_error);

  TrialData trial;
  trial.trialWeight = 1.0;
  trial.trialExpectation = 0.5;
  trial.configurationAcceptanceProbability = 1.0;
  std::stringstream complete(std::ios::in | std::ios::out | std::ios::binary);
  WriteCompressedTrialDataBatch(complete, {trial});
  std::string truncatedFrame = complete.str();
  truncatedFrame.pop_back();
  std::stringstream truncated(truncatedFrame, std::ios::in | std::ios::binary);
  EXPECT_THROW(ReadCompressedTrialDataBatch(truncated, trials), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Invalid Zstandard frames and trailing compact bytes are rejected.
////////////////////////////////////////////////////////////
TEST(ExperimentHelpersTest, CompressedBatchRejectsMalformedData) {
  const std::uint64_t invalidFrameSize = 4;
  std::string invalidFrame(sizeof(invalidFrameSize) + invalidFrameSize, '\0');
  std::memcpy(invalidFrame.data(), &invalidFrameSize, sizeof(invalidFrameSize));
  invalidFrame.replace(sizeof(invalidFrameSize), invalidFrameSize, "junk");
  std::stringstream invalidStream(invalidFrame, std::ios::in | std::ios::binary);
  std::vector<TrialData> trials;
  EXPECT_THROW(ReadCompressedTrialDataBatch(invalidStream, trials), std::runtime_error);

  const std::string trailingPayload = TestExperimentCompressTestPayload({0, 1});
  std::stringstream trailingStream(trailingPayload, std::ios::in | std::ios::binary);
  std::vector<RejectedTrialData> configurations;
  EXPECT_THROW(ReadCompressedRejectedConfigurationBatch(trailingStream, configurations), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Imported accepted and rejected rows contribute separately to trials and attempts.
////////////////////////////////////////////////////////////
TEST(ExperimentHelpersTest, ImportRejectionStatsCountAcceptedTrialsAndAllAttempts) {
  const std::vector<double> referenceLogProbabilities = {0.0, 0.0, 0.0};
  const std::vector<double> targetLogProbabilities = {0.0, 0.0, 0.0};
  const std::vector<double> trialWeights = {2.0, 0.0, 3.0};
  const std::vector<double> trialExpectations = {1.0, 0.0, 0.5};
  const std::vector<std::uint8_t> accepted = {1, 0, 1};

  const auto stats = AccumulateImportRejectionStats(
      3, 1, {0.0}, referenceLogProbabilities, targetLogProbabilities, trialWeights, trialExpectations, accepted, true);

  ASSERT_EQ(stats.size(), 1U);
  EXPECT_DOUBLE_EQ(stats.front().totalWeightSum, 5.0);
  EXPECT_DOUBLE_EQ(stats.front().totalWeightExpectSum, 3.5);
  EXPECT_DOUBLE_EQ(stats.front().totalNumTrials, 2.0);
  EXPECT_DOUBLE_EQ(stats.front().totalConfigurationAttempts, 3.0);
}

////////////////////////////////////////////////////////////
/// @brief Scaling metadata recovers shared power laws independently of response data.
////////////////////////////////////////////////////////////
TEST(ExperimentHelpersTest, FaultScalingRecoversPowerLaws) {
  for (double exponent : {0.5, 1.0, 1.5}) {
    std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>> distributions;
    for (double r : {1e-6, 1e-5, 1e-4, 1e-3}) {
      const double probability = std::pow(r, exponent);
      distributions.push_back({r, {{0, 1.0 - probability}, {1, probability}, {9, 0.0}}});
    }
    EXPECT_NEAR(GetFaultProbabilityScalingExponent(distributions), exponent, ROUNDING_TOLERANCE);
    std::reverse(distributions.begin(), distributions.end());
    EXPECT_NEAR(GetFaultProbabilityScalingExponent(distributions), exponent, ROUNDING_TOLERANCE);
  }
  EXPECT_DOUBLE_EQ(GetFaultProbabilityScalingExponent({}), 0.0);
  EXPECT_DOUBLE_EQ(GetFaultProbabilityScalingExponent({{0.01, {{0, 0.9}, {1, 0.1}}}}), 0.0);
  EXPECT_DOUBLE_EQ(GetFaultProbabilityScalingExponent({{0.01, {{0, 1.0}}}, {0.02, {{0, 1.0}}}}), 0.0);
  EXPECT_THROW(GetFaultProbabilityScalingExponent({{0.01, {{0, 0.2}}}}), std::runtime_error);
  EXPECT_THROW(GetFaultProbabilityScalingExponent({{0.01, {{0, 1.1}, {1, -0.1}}}}), std::runtime_error);
  EXPECT_THROW(GetFaultProbabilityScalingExponent({{NAN, {{0, 1.0}}}}), std::runtime_error);
  EXPECT_THROW(GetFaultProbabilityScalingExponent({{0.01, {{0, NAN}}}}), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @class ExperimentTest
/// @brief Test fixture for Experiment tests
///
/// Provides noise fixtures and accessors for seeding or inspecting experiment state. Tests explicitly
/// choose which execution paths to run.
////////////////////////////////////////////////////////////
class ExperimentTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Removes the registered noise files.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      for (const auto& noisePath : createdNoiseFiles) {
        std::filesystem::remove(noisePath);
      }
    }

    ////////////////////////////////////////////////////////////
    /// @brief Replaces one decoder/circuit entry in the experiment's pending batch statistics.
    ///
    /// @param experiment Experiment whose internal state is inspected or seeded.
    /// @param decoder Decoder key in the nested results.
    /// @param circuitConfig Circuit configuration identifier.
    /// @param batches Pending sufficient-statistics records.
    ////////////////////////////////////////////////////////////
    void AssignBatchStatistics(
        Experiment& experiment,
        const std::string& decoder,
        const std::string& circuitConfig,
        std::vector<ExperimentStats> batches) {
      experiment.batchStatistics[decoder][circuitConfig] = std::move(batches);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Replaces one decoder/circuit entry in the experiment's pending accepted trials.
    ///
    /// @param experiment Experiment whose internal state is inspected or seeded.
    /// @param decoder Decoder key in the nested results.
    /// @param circuitConfig Circuit configuration identifier.
    /// @param trials Pending accepted trial records.
    ////////////////////////////////////////////////////////////
    void AssignBatchTrialData(
        Experiment& experiment,
        const std::string& decoder,
        const std::string& circuitConfig,
        std::vector<TrialData> trials) {
      experiment.batchData[decoder][circuitConfig] = std::move(trials);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Replaces one decoder/circuit entry in the experiment's pending rejected configurations.
    ///
    /// @param experiment Experiment whose internal state is inspected or seeded.
    /// @param decoder Decoder key in the nested results.
    /// @param circuitConfig Circuit configuration identifier.
    /// @param configurations Rejected fault configurations for the selected decoder/circuit.
    ////////////////////////////////////////////////////////////
    void AssignBatchRejectedConfigurations(
        Experiment& experiment,
        const std::string& decoder,
        const std::string& circuitConfig,
        std::vector<SampledFaultConfiguration> configurations) {
      auto& records = experiment.batchRejectedConfigurations[decoder][circuitConfig];
      records.clear();
      for (auto& faults : configurations) {
        records.push_back({std::move(faults), 42});
      }
    }

    ////////////////////////////////////////////////////////////
    /// @brief Gets the interpolate-mode upper search fault count.
    ///
    /// @param experiment Experiment under test.
    /// @return Its upper search fault count.
    ////////////////////////////////////////////////////////////
    std::size_t AdaptiveHighFaultCount(const Experiment& experiment) const {
      return experiment.adaptiveHighK;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Gets the converged strata with attempts but no accepted trial for one decoder/circuit.
    ///
    /// @param experiment Experiment under test.
    /// @param decoder Decoder identifier.
    /// @param circuitConfig Circuit configuration.
    /// @return Those fault counts; empty when none were recorded.
    ////////////////////////////////////////////////////////////
    std::set<std::size_t> AcceptanceOnlyFaultCounts(
        const Experiment& experiment,
        const std::string& decoder,
        const std::string& circuitConfig) const {
      const auto decoderIt = experiment.acceptanceOnlyFaultCounts.find(decoder);
      if (decoderIt == experiment.acceptanceOnlyFaultCounts.end() || !decoderIt->second.contains(circuitConfig)) {
        return {};
      }
      return decoderIt->second.at(circuitConfig);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Gets the proposal groups of the most recent Run() batch, one entry per encoding run.
    ///
    /// @param experiment Experiment under test.
    /// @return Proposal seed groups in run order.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<std::map<std::string, std::uint64_t>>> BatchProposalSeeds(
        const Experiment& experiment) const {
      return experiment.batchProposalSeeds;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Copies the gathered batch for independent export-content comparisons.
    ///
    /// @param experiment Experiment with a completed worker batch.
    /// @return Accepted trials and rejected configurations, each grouped by decoder and circuit.
    ////////////////////////////////////////////////////////////
    auto SnapshotBatch(const Experiment& experiment) {
      return std::make_pair(experiment.batchData, experiment.batchRejectedConfigurations);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Number of worker circuits the last Run prepared.
    ///
    /// @param experiment Experiment after a Run call.
    /// @return Size of its worker list.
    ////////////////////////////////////////////////////////////
    static std::size_t WorkerCount(const Experiment& experiment) {
      return experiment.workers.size();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Copies proposal membership for round-trip checks.
    ///
    /// @param experiment Completed worker batch.
    /// @return Ordered run groups of proposal/context seeds.
    ////////////////////////////////////////////////////////////
    auto SnapshotProposals(const Experiment& experiment) {
      return experiment.batchProposalSeeds;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Records a synthetic endpoint through either production recording path.
    ///
    /// @param experiment Experiment whose internal state is inspected or seeded.
    /// @param mean Desired mean.
    /// @param variance Variance of the estimated mean.
    /// @param confidenceLevel Confidence percentage (for example, 99).
    /// @param convergenceThreshold Absolute and relative endpoint confidence-width threshold.
    /// @param probe Whether to use RecordMaxFaultEndpointStratum (true) or RecordAdaptiveCurveEndpoint (false).
    /// @param acceptedTrialMean Optional raw average, used to verify it cannot override an uncertain endpoint.
    /// @return Recorded anchor mean, variance, and assumed-endpoint flag.
    ////////////////////////////////////////////////////////////
    std::tuple<double, double, bool> RecordEndpointForTest(
        Experiment& experiment,
        double mean,
        double variance,
        double confidenceLevel,
        double convergenceThreshold,
        bool probe,
        std::optional<double> acceptedTrialMean = std::nullopt) {
      const std::size_t endpoint = 100;
      experiment.adaptiveHighK = endpoint;
      const std::map<std::size_t, std::tuple<double, double>> faultData = {{endpoint, {mean, variance}}};
      if (probe) {
        experiment.circuit().noise.localization().UpdateNoiseParameter(1e-3, endpoint);
        ExperimentStats stats;
        if (acceptedTrialMean.has_value()) {
          stats.totalNumTrials = 100.0;
          stats.totalExpectationSum = 100.0 * *acceptedTrialMean;
        }
        experiment.batchStatistics[NATIVE_DECODER_IDENTIFIER]["test"] = {stats};
        experiment.convergedFaultCountResults["NIS"][NATIVE_DECODER_IDENTIFIER]["test"] = faultData;
        experiment.RecordMaxFaultEndpointStratum(endpoint, {"NIS"}, confidenceLevel, convergenceThreshold);
        const auto& state = experiment.adaptiveCurveStates.at("NIS").at(NATIVE_DECODER_IDENTIFIER).at("test");
        return {state.anchorMean, state.anchorVariance, state.assumedEndpoint};
      }
      Experiment::AdaptiveCurveState state;
      EXPECT_TRUE(experiment.RecordAdaptiveCurveEndpoint(faultData, state, confidenceLevel, convergenceThreshold));
      return {state.anchorMean, state.anchorVariance, state.assumedEndpoint};
    }

    ////////////////////////////////////////////////////////////
    /// @brief Seeds normalized importance-sampling (NIS) endpoint estimates and marks the maximum-endpoint probe
    ///        complete.
    ///
    /// @param experiment Experiment whose internal state is inspected or seeded.
    /// @param decoder Decoder key in the nested results.
    /// @param circuitConfig Circuit configuration identifier.
    /// @param kHigh Upper adaptive fault-count endpoint.
    ////////////////////////////////////////////////////////////
    void SeedConvergedEndpointsForHalvingTest(
        Experiment& experiment,
        const std::string& decoder,
        const std::string& circuitConfig,
        const std::size_t kHigh) {
      experiment.convergedFaultCountResults["NIS"][decoder][circuitConfig] = {
          {1, {0.5, 0.01}},
          {kHigh, {0.0, 9e-5}},
      };
      experiment.adaptiveLowK = 1;
      experiment.adaptiveHighK = kHigh;
      experiment.maxEndpointProbeCompleted = true;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Seeds NIS stratum results and adaptive interval/endpoint flags for interpolation tests.
    ///
    /// @param experiment Experiment whose internal state is inspected or seeded.
    /// @param decoder Decoder key in the nested results.
    /// @param circuitConfig Circuit configuration identifier.
    /// @param faultData Fault counts mapped to mean/variance tuples.
    /// @param kHigh Upper adaptive fault-count endpoint.
    /// @param anchorMean Measured or assumed maximum-endpoint fidelity.
    /// @param maxEndpointPlateau Whether the maximum endpoint is treated as a plateau.
    /// @param kLow Lower adaptive fault-count endpoint.
    /// @param maxEndpointAssumed Whether the maximum endpoint uses the assumed 0.5 asymptote.
    /// @param stopped Whether adaptive sampling is marked stopped.
    ////////////////////////////////////////////////////////////
    void SeedInterpolateAdaptiveSearchState(
        Experiment& experiment,
        const std::string& decoder,
        const std::string& circuitConfig,
        const std::map<std::size_t, std::tuple<double, double>>& faultData,
        const std::size_t kHigh,
        const double anchorMean,
        const bool maxEndpointPlateau = true,
        const std::size_t kLow = 1,
        const bool maxEndpointAssumed = false,
        const bool stopped = false) {
      experiment.convergedFaultCountResults["NIS"][decoder][circuitConfig] = faultData;
      experiment.adaptiveLowK = kLow;
      experiment.adaptiveHighK = kHigh;
      experiment.maxEndpointProbeCompleted = true;
      auto& adaptiveState = experiment.adaptiveCurveStates["NIS"][decoder][circuitConfig];
      adaptiveState.anchorMean = anchorMean;
      adaptiveState.anchorVariance = 0.0;
      const auto highIt = faultData.find(kHigh);
      if (highIt != faultData.end()) {
        adaptiveState.anchorVariance = std::get<1>(highIt->second);
      }
      adaptiveState.assumedEndpoint = maxEndpointAssumed;
      adaptiveState.constantPlateauEndpoint = maxEndpointPlateau;
      adaptiveState.stopped = stopped;
      adaptiveState.endpointRecorded = true;
      adaptiveState.hasBisectBracket = false;
      adaptiveState.bisectLow = 0;
      adaptiveState.bisectHigh = 0;
      adaptiveState.hasPendingK = false;
      adaptiveState.pendingK = 0;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Marks the requested NIS strata converged with fixed test means and variances.
    ///
    /// @param experiment Experiment whose internal state is inspected or seeded.
    /// @param decoder Decoder key in the nested results.
    /// @param circuitConfig Circuit configuration identifier.
    /// @param faultCounts Selected fault-count strata.
    ////////////////////////////////////////////////////////////
    void SeedMassModeConvergedFaultCounts(
        Experiment& experiment,
        const std::string& decoder,
        const std::string& circuitConfig,
        const std::set<std::size_t>& faultCounts) {
      auto& faultData = experiment.convergedFaultCountResults["NIS"][decoder][circuitConfig];
      for (const std::size_t faultCount : faultCounts) {
        faultData[faultCount] = {0.75, 1e-6};
      }
    }

    ////////////////////////////////////////////////////////////
    /// @brief Replaces converged strata for one estimator, decoder, and circuit.
    ///
    /// @param experiment Experiment whose internal state is inspected or seeded.
    /// @param estimator Importance-sampling estimator key.
    /// @param decoder Decoder key in the nested results.
    /// @param circuitConfig Circuit configuration identifier.
    /// @param faultData Fault counts mapped to mean/variance tuples.
    ////////////////////////////////////////////////////////////
    void AssignConvergedFaultData(
        Experiment& experiment,
        const std::string& estimator,
        const std::string& decoder,
        const std::string& circuitConfig,
        const std::map<std::size_t, std::tuple<double, double>>& faultData) {
      experiment.convergedFaultCountResults[estimator][decoder][circuitConfig] = faultData;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Reads ideal circuit expectations through the experiment fixture.
    ///
    /// @param experiment Experiment whose internal state is inspected or seeded.
    /// @return Circuit-identifier-to-expectation map.
    ////////////////////////////////////////////////////////////
    static std::unordered_map<std::string, double> CircuitIdealObservableExpectation(const Experiment& experiment) {
      return experiment.circuit().GetIdealCircuitObservableExpectation();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Reads the loaded noise cache identity that names the experiment's data folders.
    ///
    /// @param experiment Experiment whose internal state is inspected.
    /// @return Noise cache identifier used in experiment paths.
    ////////////////////////////////////////////////////////////
    static std::string NoiseCacheIdentifier(const Experiment& experiment) {
      return experiment.circuit().noise.GetNoiseCacheIdentifier();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Whether Import() reuses a reference stratum's statistics for a target without rejection sampling.
    ///
    /// @param experiment Experiment under test.
    /// @param reference Reference noise parameter.
    /// @param target Target noise parameter.
    /// @return Whether the localized sampling distributions and normalized weights of both strengths agree.
    ////////////////////////////////////////////////////////////
    static bool TargetSharesReferenceSampling(const Experiment& experiment, double reference, double target) {
      const auto& noise = experiment.circuit().noise;
      constexpr double equalityTolerance = 1e-12;
      return noise.localization().CheckLocalizedSamplingDistributionEquality(
                 noise, reference, target, equalityTolerance) &&
          noise.localization().CheckLocalizedNormalizedWeightEquality(noise, reference, target, equalityTolerance);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Exposes the experiment's current localization object.
    ///
    /// @param experiment Experiment whose internal state is inspected or seeded.
    /// @return Read-only reference to the active localization.
    ////////////////////////////////////////////////////////////
    static const LocalizationBase& ExperimentLocalization(const Experiment& experiment) {
      return experiment.circuit().noise.localization();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Selects stored reference intervals for a diagnostic sweep without preparing coverage.
    ///
    /// @param experiment Experiment supplying reference selection rules.
    /// @param available Saved reference strengths.
    /// @param minimum Lower requested strength bound.
    /// @param maximum Upper requested strength bound.
    /// @return Selected diagnostic reference strengths.
    ////////////////////////////////////////////////////////////
    static std::vector<double> DiagnosticReferences(
        const Experiment& experiment,
        const std::vector<double>& available,
        double minimum,
        double maximum) {
      return experiment.circuit().noise.localization().GetStoredNoiseReferencesCoveringRange(
          experiment.circuit().GetCircuitIdentifier(true),
          experiment.circuit().noise,
          experiment.circuit().encoding,
          available,
          minimum,
          maximum,
          0.85);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Resolves the experiment's acceptance-threshold reference-coverage cache path.
    ///
    /// @param experiment Experiment whose internal state is inspected or seeded.
    /// @param minimumRejectionAcceptance Minimum permitted rejection-sampling acceptance probability.
    /// @return The first shared partition path (0.bin) for this experiment and acceptance threshold.
    ////////////////////////////////////////////////////////////
    static std::filesystem::path RejectionRangeCacheFile(
        const Experiment& experiment,
        const double minimumRejectionAcceptance) {
      return GetLocalizationDir() / experiment.circuit().noise.localization().GetLocalizationIdentifier(true) /
          experiment.circuit().noise.GetNoiseCacheIdentifier(true) /
          experiment.circuit().noise.GetPhysicalMetric(true) /
          experiment.circuit().encoding().GetEncodingIdentifier(true) /
          SanitizeFilenameToken(experiment.circuit().GetCircuitIdentifier(true)) /
          ("Acceptance_" + std::to_string(QuantizeDouble(minimumRejectionAcceptance))) / "0.bin";
    }

    ////////////////////////////////////////////////////////////
    /// @brief Builds a small uniform depolarizing circuit whose conditional fault distribution is constant.
    ///
    /// @param range Range tuple used by the fixture.
    /// @return A two-qubit, two-layer experiment with rejection sampling enabled.
    ////////////////////////////////////////////////////////////
    static Experiment MakeCoverageExperiment(const std::tuple<double, double, std::size_t>& range) {
      return Experiment(
          "Random(Brickwork|2|2|2)",
          "Depolarizing[GateLevel]",
          range,
          DEFAULT_PHYSICAL_METRIC,
          "None",
          {"Native"},
          "StabilizerState",
          false,
          true,
          0.85);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Writes one numbered rejection-coverage partition for an experiment.
    ///
    /// @param experiment Experiment whose coverage directory receives the partition.
    /// @param partition Partition number within the coverage directory.
    /// @param entries Reference-coverage records to write.
    ////////////////////////////////////////////////////////////
    static void WriteCoveragePartition(
        const Experiment& experiment,
        std::size_t partition,
        const std::vector<TestExperimentRejectionRangeCacheEntry>& entries) {
      TestExperimentWriteRejectionRangeCache(
          RejectionRangeCacheFile(experiment, 0.85).parent_path() / (std::to_string(partition) + ".bin"), entries);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Reads a stored NIS stratum variance.
    ///
    /// @param experiment Experiment whose internal state is inspected or seeded.
    /// @param decoder Decoder key in the nested results.
    /// @param circuitConfig Circuit configuration identifier.
    /// @param faultCount Fault-count stratum.
    /// @return Variance stored for the requested fault count.
    ////////////////////////////////////////////////////////////
    double StoredConvergedFaultVariance(
        const Experiment& experiment,
        const std::string& decoder,
        const std::string& circuitConfig,
        const std::size_t faultCount) {
      const auto& faultData = experiment.convergedFaultCountResults.at("NIS").at(decoder).at(circuitConfig);
      return std::get<1>(faultData.at(faultCount));
    }

    ////////////////////////////////////////////////////////////
    /// @brief Checks all nested keys needed for a converged stratum.
    ///
    /// @param experiment Experiment whose internal state is inspected or seeded.
    /// @param estimator Importance-sampling estimator key.
    /// @param decoder Decoder key in the nested results.
    /// @param circuitConfig Circuit configuration identifier.
    /// @param faultCount Fault-count stratum.
    /// @return True when the estimator/decoder/circuit/fault-count entry exists.
    ////////////////////////////////////////////////////////////
    bool HasStoredConvergedFault(
        const Experiment& experiment,
        const std::string& estimator,
        const std::string& decoder,
        const std::string& circuitConfig,
        const std::size_t faultCount) {
      return experiment.convergedFaultCountResults.contains(estimator) &&
          experiment.convergedFaultCountResults.at(estimator).contains(decoder) &&
          experiment.convergedFaultCountResults.at(estimator).at(decoder).contains(circuitConfig) &&
          experiment.convergedFaultCountResults.at(estimator).at(decoder).at(circuitConfig).contains(faultCount);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Copies adaptive state from another estimator and assigns a pending stratum.
    ///
    /// @param experiment Experiment whose internal state is inspected or seeded.
    /// @param estimator Importance-sampling estimator key.
    /// @param sourceEstimator Estimator whose adaptive state is copied.
    /// @param decoder Decoder key in the nested results.
    /// @param circuitConfig Circuit configuration identifier.
    /// @param faultData Fault counts mapped to mean/variance tuples.
    /// @param pendingFaultCount Estimator-specific pending stratum.
    ////////////////////////////////////////////////////////////
    void SeedEstimatorPendingFaultCount(
        Experiment& experiment,
        const std::string& estimator,
        const std::string& sourceEstimator,
        const std::string& decoder,
        const std::string& circuitConfig,
        const std::map<std::size_t, std::tuple<double, double>>& faultData,
        const std::size_t pendingFaultCount) {
      experiment.convergedFaultCountResults[estimator][decoder][circuitConfig] = faultData;
      auto& state = experiment.adaptiveCurveStates[estimator][decoder][circuitConfig];
      state = experiment.adaptiveCurveStates[sourceEstimator][decoder][circuitConfig];
      state.hasPendingK = true;
      state.pendingK = pendingFaultCount;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Selects one decoder/circuit progress-statistics entry.
    ///
    /// @param progressStats Decoder-to-circuit-to-statistic map.
    /// @param decoder Decoder key in the nested results.
    /// @param circuitConfig Circuit configuration identifier.
    /// @return Reference to the named-statistic map; missing keys throw.
    ////////////////////////////////////////////////////////////
    const std::unordered_map<std::string, double>& ProgressStatsFor(
        const ProgressStats& progressStats,
        const std::string& decoder,
        const std::string& circuitConfig) {
      return progressStats.at(decoder).at(circuitConfig);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Exposes the experiment's decoder-specific suppression order.
    ///
    /// @param experiment Experiment whose internal state is inspected or seeded.
    /// @param decoderIdentifier Decoder identifier.
    /// @return Suppression order returned by the experiment.
    ////////////////////////////////////////////////////////////
    std::size_t GetLogicalSuppressionOrder(const Experiment& experiment, const std::string& decoderIdentifier) {
      const auto count = experiment.GetCorrectableFaultCount(
          decoderIdentifier, experiment.circuit().GetIdealCircuitObservableExpectation().begin()->first);
      return (count ? *count + 1U : 0U);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Exposes the experiment's ideal-stratum boundary.
    ///
    /// @param experiment Experiment whose internal state is inspected or seeded.
    /// @return Largest fault count treated as ideal by the experiment.
    ////////////////////////////////////////////////////////////
    std::size_t GetExecutionIdealFaultCount(const Experiment& experiment) {
      return experiment.GetMinimumSampledFaultCount() - 1U;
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
    /// @brief Writes the standard one-qubit adaptive-sampling noise fixture.
    ///
    /// @param filename Fixture filename.
    /// @return Path to the generated JavaScript Object Notation (JSON) configuration.
    ////////////////////////////////////////////////////////////
    std::string CreateStandardAdaptiveNoiseFile(const std::string& filename) {
      return CreateNoiseFile(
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
    /// @brief Noise fixture paths retained for teardown cleanup.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> createdNoiseFiles;
};

////////////////////////////////////////////////////////////
/// @brief The experiment path names the noise, physical metric and simulator in that order and the noise placement,
///        and a different noise placement or decomposition tolerance gives a distinct path.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ExperimentPathIncludesPhysicalMetricSegment) {
  const std::filesystem::path afterPath = Experiment::GetExperimentPath(
      "Memory(+X)",
      "None",
      "Depolarizing",
      DEFAULT_PHYSICAL_METRIC,
      "StabilizerState",
      "Native",
      NoisePlacement::AFTER);
  const std::filesystem::path beforePath = Experiment::GetExperimentPath(
      "Memory(+X)",
      "None",
      "Depolarizing",
      DEFAULT_PHYSICAL_METRIC,
      "StabilizerState",
      "Native",
      NoisePlacement::BEFORE);
  const std::filesystem::path approximatePath = Experiment::GetExperimentPath(
      "Memory(+X)",
      "None",
      "Depolarizing",
      DEFAULT_PHYSICAL_METRIC,
      "StabilizerState",
      "Native",
      NoisePlacement::AFTER,
      0.05);
  const std::string pathString = afterPath.string();

  EXPECT_NE(pathString.find("Depolarizing"), std::string::npos);
  EXPECT_NE(pathString.find(SanitizeFilenameToken(DEFAULT_PHYSICAL_METRIC)), std::string::npos);
  EXPECT_NE(pathString.find("NoisePlacement/After"), std::string::npos);
  EXPECT_NE(pathString.find("StabilizerState"), std::string::npos);
  EXPECT_LT(pathString.find("Depolarizing"), pathString.find(SanitizeFilenameToken(DEFAULT_PHYSICAL_METRIC)));
  EXPECT_LT(pathString.find(SanitizeFilenameToken(DEFAULT_PHYSICAL_METRIC)), pathString.find("StabilizerState"));
  EXPECT_NE(beforePath, afterPath);
  EXPECT_NE(approximatePath, afterPath);
  EXPECT_NE(approximatePath.string().find("DecompositionApproximationTolerance"), std::string::npos);
  std::string beforeString = beforePath.string();
  std::string afterString = afterPath.string();
  const std::size_t beforePosition = beforeString.find("Before");
  const std::size_t afterPosition = afterString.find("After");
  ASSERT_NE(beforePosition, std::string::npos);
  ASSERT_NE(afterPosition, std::string::npos);
  beforeString.replace(beforePosition, std::string("Before").size(), "After");
  EXPECT_EQ(beforeString, afterString);
}

////////////////////////////////////////////////////////////
/// @brief Constructs file-configured multi-channel noise and inspects its fault distribution and stratum scaling.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, FileConfiguredMultiChannelNoiseNormalizesFaultDistribution) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_multi_channel.json",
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

  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)", noiseFile, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", {"Native"}, "StabilizerState", false);

  const auto noiseParameters = experiment.GetNoiseParameters();
  ASSERT_FALSE(noiseParameters.empty());

  const auto faultDistribution = experiment.GetFaultDistribution(noiseParameters.front());
  ASSERT_FALSE(faultDistribution.empty());

  double totalProbability = 0.0;
  for (const auto& [faultCount, probability] : faultDistribution) {
    (void)(faultCount);
    totalProbability += probability;
  }
  constexpr double probabilitySumTolerance = 1e-9;
  EXPECT_NEAR(totalProbability, 1.0, probabilitySumTolerance);

  experiment.UpdateNoiseParameter(noiseParameters.front(), 1);
  const double denormFactor = experiment.GetTrialWeightDenormalizationFactor(1);
  EXPECT_TRUE(std::isfinite(denormFactor));
  EXPECT_GE(denormFactor, 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Consecutive parallel batches export exactly their requested trials without duplication.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ConsecutiveParallelRunsPreserveSampleAccounting) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_parallel_run_workers.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)", noiseFile, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", {"Native"}, "StabilizerState", false);

  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_EQ(circuitIdeals.size(), 1u);
  const auto stratumPath =
      DATA_PATH /
      Experiment::GetExperimentPath(
          circuitIdeals.begin()->first, "None", noiseFile, DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native") /
      ToScientificString(noiseParameter);
  std::filesystem::remove_all(stratumPath);
  experiment.UpdateNoiseParameter(noiseParameter, 0);
  for (const std::size_t count : {8u, 5u}) {
    experiment.Run(count, true);
    experiment.Export();
  }
  const auto stats = ReadExperimentStatsFromFile(stratumPath / "0_cumulative_stats.bin");
  EXPECT_DOUBLE_EQ(stats.totalNumTrials, 13.0);
  EXPECT_DOUBLE_EQ(stats.totalWeightSum, 13.0);
  EXPECT_DOUBLE_EQ(stats.totalExpectationSum, 13.0);
  std::ifstream input(stratumPath / "0_data.bin.zst", std::ios::binary);
  ASSERT_TRUE(input.is_open());
  std::vector<TrialData> trials;
  for (const std::size_t count : {8u, 5u}) {
    ASSERT_TRUE(ReadCompressedTrialDataBatch(input, trials));
    ASSERT_EQ(trials.size(), count);
    for (const auto& trial : trials) {
      EXPECT_DOUBLE_EQ(trial.trialWeight, 1.0);
      EXPECT_DOUBLE_EQ(trial.trialExpectation, 1.0);
    }
  }
  EXPECT_FALSE(ReadCompressedTrialDataBatch(input, trials));
}

////////////////////////////////////////////////////////////
/// @brief Disk scan collects numeric non-empty @c {k}_data.bin.zst trial files only.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, GetFaultCountsWithDataOnDiskCollectsTrialFiles) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  ApplyTestPathRedirects();
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_fault_counts_on_disk.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)", noiseFile, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", {"Native"}, "StabilizerState", false);

  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto experimentPaths = experiment.GetExperimentPaths();
  ASSERT_FALSE(experimentPaths.empty());
  const std::string& decoderPathKey = experimentPaths.begin()->first;
  const std::filesystem::path dataDir =
      DATA_PATH / experimentPaths.at(decoderPathKey) / ToScientificString(noiseParameter);
  std::filesystem::remove_all(dataDir);
  std::filesystem::create_directories(dataDir);

  const auto WriteNonEmptyTrialFile = [&](const std::string& filename) {
    std::ofstream out(dataDir / filename);
    out << "trial";
  };
  WriteNonEmptyTrialFile("1_data.bin.zst");
  WriteNonEmptyTrialFile("3_data.bin.zst");
  WriteNonEmptyTrialFile("foo_data.bin.zst");
  WriteNonEmptyTrialFile("2_cumulative_stats.bin");
  {
    std::ofstream emptyFile(dataDir / "0_data.bin.zst");
  }

  const auto faultCountsOnDisk = experiment.GetFaultCountsWithDataOnDisk(noiseParameter, "Native");
  EXPECT_EQ(faultCountsOnDisk, (std::set<std::size_t>{1, 3}));

  Experiment rangeExperiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      false,
      0.85,
      false,
      true,
      2,
      2,
      95.0);
  WriteNonEmptyTrialFile("2_data.bin.zst");
  const auto rangeFaultCounts = rangeExperiment.GetFaultCountsWithDataOnDisk(noiseParameter, "Native");
  EXPECT_EQ(rangeFaultCounts, (std::set<std::size_t>{2}));
}

////////////////////////////////////////////////////////////
/// @brief The import-context identity ignores target order and duplicates but changes with the localization or any
///        target value, including changes below the quantization step.
////////////////////////////////////////////////////////////
TEST(ImportCacheTest, LocalizationIdentityNormalizesRequestsAndTracksEffectiveContext) {
  Circuit first(
      "Memory(+Z|+Z)", "Depolarizing[GateLevel(0)]", {1e-4, 1e-2, 3}, DEFAULT_PHYSICAL_METRIC, "None", {"Native"});
  Circuit second(
      "Memory(+Z|+Z)", "Depolarizing[GateLevel(1)]", {1e-4, 1e-2, 3}, DEFAULT_PHYSICAL_METRIC, "None", {"Native"});
  const auto a = first().noise.localization().GetImportContextIdentity(first().noise, {1e-4, 1e-3});
  EXPECT_FALSE(nlohmann::json::parse(a).contains("version"));
  const auto reordered = first().noise.localization().GetImportContextIdentity(first().noise, {1e-3, 1e-4, 1e-4});
  EXPECT_EQ(a, reordered);
  EXPECT_NE(a, first().noise.localization().GetImportContextIdentity(first().noise, {1e-4, 1.01e-3}));
  EXPECT_NE(a, second().noise.localization().GetImportContextIdentity(second().noise, {1e-4, 1e-3}));
  const auto tinyChange = std::nextafter(1e-3, 1.);
  ASSERT_EQ(QuantizeDouble(tinyChange), QuantizeDouble(1e-3));
  EXPECT_NE(a, first().noise.localization().GetImportContextIdentity(first().noise, {1e-4, tinyChange}));
}

////////////////////////////////////////////////////////////
/// @brief Changed requests and content invalidate cached import results without relying on timestamps.
////////////////////////////////////////////////////////////
TEST(ImportCacheTest, ChangedRequestsAndAllSourceStrataInvalidateReuse) {
  const auto suffix = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  const auto noiseFile = WriteTestNoiseConfigFile("import-cache-" + suffix + ".json", R"json({
    "useTwoQubitChannels": false, "relativePhysicalMetricValues": true,
    "logicalNoise": {"gates":"ALL", "initialization":true, "measurement":true},
    "physicalNoise": [
      {"gateType":"RZ", "channel":"Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity":0.5},
      {"gateType":"I", "channel":"Depolarizing", "channelInfidelity":1.0},
      {"gateType":"MZ", "channel":"AmplitudeDamping", "channelInfidelity":0.25}]
  })json");
  DATA_PATH /= "import-cache-" + suffix;
  RESULTS_PATH /= "import-cache-" + suffix;
  for (const auto& encoding : {std::string("None"), std::string("FourTwoTwoCode")}) {
    SCOPED_TRACE(encoding);
    Experiment experiment("Memory(+Z|+Z)", noiseFile, {1e-4, 1e-2, 3}, DEFAULT_PHYSICAL_METRIC, encoding, {"Native"});
    const auto parameters = experiment.GetNoiseParameters();
    const double reference = parameters.front();
    const double target = parameters.back();
    const double added = target * 1.02;
    const auto path = experiment.GetExperimentPaths().at("NATIVE");
    const auto dataDirectory = DATA_PATH / path / ToScientificString(reference);
    const auto cacheRoot = RESULTS_PATH / "CollatedData" / path / "ImportCache";
    std::filesystem::create_directories(dataDirectory);
    // k=0 is deterministic; k=1 starts empty so no fabricated fault-labelled observations are needed.
    TestExperimentWriteTrialDataFile(dataDirectory / "0_data.bin.zst", {0.25, 0.25});
    {
      std::ofstream raw(dataDirectory / "1_data.bin.zst", std::ios::binary);
    }
    for (const auto k : {0, 1}) {
      std::ofstream rejected(
          dataDirectory / (std::to_string(k) + "_rejected_configurations.bin.zst"), std::ios::binary);
    }
    const auto initial = experiment.Import(reference, {reference, target}, {0}, "Native", 1, false);
    ASSERT_EQ(initial.size(), 2u);
    ASSERT_TRUE(std::filesystem::is_directory(cacheRoot));
    for (const auto& entry : std::filesystem::directory_iterator(cacheRoot)) {
      std::ifstream input(entry.path() / "identity.json");
      const auto metadata = nlohmann::json::parse(input);
      EXPECT_FALSE(metadata.contains("version"));
      const auto identity = nlohmann::json::parse(metadata.at("identity").get<std::string>());
      EXPECT_FALSE(identity.contains("version"));
      EXPECT_FALSE(nlohmann::json::parse(identity.at("localization").get<std::string>()).contains("version"));
    }
    std::size_t initialEntries = 0;
    for (const auto& entry : std::filesystem::directory_iterator(cacheRoot)) {
      (void)entry;
      ++initialEntries;
    }
    const auto warm = experiment.Import(reference, {target, reference, target}, {0}, "Native", 8, false);
    EXPECT_DOUBLE_EQ(
        warm.at(QuantizeDouble(target)).at(0).totalWeightExpectSum,
        initial.at(QuantizeDouble(target)).at(0).totalWeightExpectSum);
    std::size_t warmEntries = 0;
    for (const auto& entry : std::filesystem::directory_iterator(cacheRoot)) {
      (void)entry;
      ++warmEntries;
    }
    EXPECT_EQ(warmEntries, initialEntries);
    const auto expanded = experiment.Import(reference, {reference, target, added}, {0, 1}, "Native", 2, false);
    ASSERT_EQ(expanded.size(), 3u);
    for (const auto& [lane, values] : expanded) {
      (void)lane;
      EXPECT_EQ(values.size(), 2u);
    }
    const auto subset = experiment.Import(reference, {added}, {1}, "Native", 2, false);
    ASSERT_EQ(subset.size(), 1u);
    ASSERT_EQ(subset.at(QuantizeDouble(added)).size(), 1u);
    EXPECT_TRUE(subset.at(QuantizeDouble(added)).contains(1));

    // Every source file of stratum k=1 is part of the cache identity, even when it holds no observations.
    for (const auto* sourceSuffix : {"data.bin.zst", "rejected_configurations.bin.zst", "cumulative_stats.bin"}) {
      SCOPED_TRACE(sourceSuffix);
      std::size_t before = 0;
      for (const auto& entry : std::filesystem::directory_iterator(cacheRoot)) {
        (void)entry;
        ++before;
      }
      const auto source = dataDirectory / (std::string("1_") + sourceSuffix);
      if (std::string(sourceSuffix) == "cumulative_stats.bin") {
        WriteExperimentStatsToFile(source, {});
      } else {
        std::ofstream output(source, std::ios::binary | std::ios::app);
        if (std::string(sourceSuffix) == "data.bin.zst") {
          WriteCompressedTrialDataBatch(output, {});
        } else {
          WriteCompressedRejectedConfigurationBatch(output, {});
        }
      }
      ASSERT_NO_THROW(experiment.Import(reference, {reference, target, added}, {0, 1}, "Native", 2, false));
      std::size_t after = 0;
      for (const auto& entry : std::filesystem::directory_iterator(cacheRoot)) {
        (void)entry;
        ++after;
      }
      EXPECT_EQ(after, before + expanded.size());
    }
    // Content-only cumulative change: same byte length and restored timestamp, deterministic reference result.
    const auto cumulative = dataDirectory / "1_cumulative_stats.bin";
    const auto timestamp = std::filesystem::last_write_time(cumulative);
    const auto size = std::filesystem::file_size(cumulative);
    ExperimentStats changed;
    changed.totalNumTrials = 1.;
    changed.totalConfigurationAttempts = 1.;
    changed.totalWeightSum = 1.;
    changed.totalExpectationSum = .5;
    changed.totalWeightExpectSum = .5;
    WriteExperimentStatsToFile(cumulative, changed);
    ASSERT_EQ(std::filesystem::file_size(cumulative), size);
    std::filesystem::last_write_time(cumulative, timestamp);
    const auto refreshed = experiment.Import(reference, {reference, target, added}, {0, 1}, "Native", 2, false);
    EXPECT_DOUBLE_EQ(refreshed.at(QuantizeDouble(reference)).at(1).totalNumTrials, 1.);
    EXPECT_DOUBLE_EQ(refreshed.at(QuantizeDouble(reference)).at(1).totalWeightExpectSum, .5);

    // A separate source root with a different k=0 observation cannot reuse the old results root.
    const auto priorData = DATA_PATH;
    DATA_PATH = priorData.string() + "-other";
    const auto otherDirectory = DATA_PATH / path / ToScientificString(reference);
    TestExperimentWriteTrialDataFile(otherDirectory / "0_data.bin.zst", {.75, .75});
    {
      std::ofstream rejected(otherDirectory / "0_rejected_configurations.bin.zst", std::ios::binary);
    }
    const auto other = experiment.Import(reference, {reference, target}, {0}, "Native", 2, false);
    EXPECT_DOUBLE_EQ(other.at(QuantizeDouble(reference)).at(0).totalWeightExpectSum, 1.5);
    DATA_PATH = priorData;
    EXPECT_FALSE(experiment.CollationUpToDate("Memory(+Z|+Z)", encoding, noiseFile, "Native"));
  }
}

////////////////////////////////////////////////////////////
/// @brief Import with progress disabled prints no rejection-sampling progress and still imports the reference and
///        target.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ImportSuppressesInternalProgressWhenDisabled) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  ApplyTestPathRedirects();
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::create_directories(DATA_PATH);
  std::filesystem::create_directories(RESULTS_PATH);
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_import_suppressed_progress.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  const std::string circuitConfig = "Memory(+Z|+Z)";
  Experiment experiment(
      circuitConfig, noiseFile, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", {"Native"}, "StabilizerState", false);

  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto experimentPath = Experiment::GetExperimentPath(
      circuitConfig, "None", noiseFile, DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native");
  std::filesystem::remove_all(RESULTS_PATH / "CollatedData" / experimentPath);
  TestExperimentWriteTrialDataFile(
      DATA_PATH / experimentPath / ToScientificString(noiseParameter) / "0_data.bin.zst", {0.999, 0.998});
  std::filesystem::create_directories(RESULTS_PATH / "CollatedData" / experimentPath);
  const double targetNoiseParameter = experiment.GetNoiseParameters().back();

  std::map<std::int64_t, std::map<std::size_t, ExperimentStats>> importResults;
  {
    TestExperimentScopedStreamCapture capture;
    importResults = experiment.Import(noiseParameter, {noiseParameter, targetNoiseParameter}, {0}, "Native", 2, false);
    EXPECT_EQ(capture.Output().find("Rejection Sampling"), std::string::npos);
  }

  const auto lane = QuantizeDouble(noiseParameter);
  ASSERT_TRUE(importResults.contains(lane));
  ASSERT_TRUE(importResults.at(lane).contains(0));
  EXPECT_GT(importResults.at(lane).at(0).totalNumTrials, 0.0);
  const auto targetLane = QuantizeDouble(targetNoiseParameter);
  ASSERT_TRUE(importResults.contains(targetLane));
  ASSERT_TRUE(importResults.at(targetLane).contains(0));
  EXPECT_GT(importResults.at(targetLane).at(0).totalNumTrials, 0.0);
}

////////////////////////////////////////////////////////////
/// @brief Equal reference and target conditional fault distributions use cumulative statistics.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ImportEqualTargetUsesCumulativeStatistics) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  ApplyTestPathRedirects();
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::create_directories(DATA_PATH);
  std::filesystem::create_directories(RESULTS_PATH);
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_import_equal_target.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  const std::string circuitConfig = "Memory(+Z|+Z)";
  Experiment experiment(
      circuitConfig, noiseFile, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", {"Native"}, "StabilizerState", false);

  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto experimentPath = Experiment::GetExperimentPath(
      circuitConfig, "None", noiseFile, DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native");
  std::filesystem::remove_all(RESULTS_PATH / "CollatedData" / experimentPath);
  std::filesystem::create_directories(RESULTS_PATH / "CollatedData" / experimentPath);
  const std::filesystem::path stratumDirectory = DATA_PATH / experimentPath / ToScientificString(noiseParameter);
  TestExperimentWriteTrialDataFile(stratumDirectory / "0_data.bin.zst", {0.0, 0.0});
  WriteExperimentStatsToFile(stratumDirectory / "0_cumulative_stats.bin", {2.0, 2.0, 1.0, 1.0, 0.625, 2.0, 1.0, 0.0});

  const auto imported = experiment.Import(noiseParameter, {noiseParameter}, {0}, "Native", 2, false);
  const auto& stats = imported.at(QuantizeDouble(noiseParameter)).at(0);
  EXPECT_DOUBLE_EQ(stats.totalWeightSum, 2.0);
  EXPECT_DOUBLE_EQ(stats.totalSqrWeightSum, 2.0);
  EXPECT_DOUBLE_EQ(stats.totalWeightExpectSum, 1.0);
  EXPECT_DOUBLE_EQ(stats.totalSqrWeightSqrExpectSum, 0.625);
  EXPECT_DOUBLE_EQ(stats.totalNumTrials, 2.0);
  EXPECT_DOUBLE_EQ(stats.totalExpectationSum, 1.0);
  EXPECT_DOUBLE_EQ(stats.totalConfigurationAttempts, 0.0);

  WriteExperimentStatsToFile(stratumDirectory / "0_cumulative_stats.bin", {2.0, 2.0, 0.5, 0.5, 0.125, 2.0, 0.5, 0.0});
  const auto updatedImport = experiment.Import(noiseParameter, {noiseParameter}, {0}, "Native", 2, false);
  const auto& updatedStats = updatedImport.at(QuantizeDouble(noiseParameter)).at(0);
  EXPECT_DOUBLE_EQ(updatedStats.totalWeightExpectSum, 0.5);
  EXPECT_DOUBLE_EQ(updatedStats.totalSqrWeightSqrExpectSum, 0.125);
  EXPECT_DOUBLE_EQ(updatedStats.totalExpectationSum, 0.5);
}

////////////////////////////////////////////////////////////
/// @brief "None" decoder aliases to NATIVE path identifier in experiment outputs.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, NoneDecoderUsesNativeExperimentPathIdentifier) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_none_decoder_path_identifier.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)", noiseFile, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", {"None"}, "StabilizerState", false);

  const auto experimentPaths = experiment.GetExperimentPaths();
  EXPECT_TRUE(experimentPaths.contains(NATIVE_DECODER_IDENTIFIER));
  EXPECT_FALSE(experimentPaths.contains("None"));
}

////////////////////////////////////////////////////////////
/// @brief Updating the active stratum preloads complete cumulative stats.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, UpdateNoiseParameterLoadsCumulativeStats) {
  RESET_CACHE = false;
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::create_directories(DATA_PATH);
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_load_cumulative_stats.json",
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
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      {1e-4, 1e-2, 3},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false);
  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_EQ(circuitIdeals.size(), 1u);
  const std::string circuitConfig = circuitIdeals.begin()->first;
  const std::filesystem::path statsFilePath =
      DATA_PATH /
      Experiment::GetExperimentPath(
          circuitConfig, "None", noiseFile, DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native") /
      ToScientificString(noiseParameter) / "0_cumulative_stats.bin";
  std::filesystem::create_directories(statsFilePath.parent_path());
  WriteExperimentStatsToFile(statsFilePath, {123.0, 123.0, 120.0, 120.0, 118.0, 123.0, 120.0, 0.0});

  experiment.UpdateNoiseParameter(noiseParameter, 0);

  EXPECT_EQ(experiment.GetCumulativeTrialCount(), 123u);
}

////////////////////////////////////////////////////////////
/// @brief Cumulative stats require only the decoders configured for the experiment.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, UpdateNoiseParameterDoesNotRequireUnconfiguredNativeStats) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  ApplyTestPathRedirects();
  RESET_CACHE = false;
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::create_directories(DATA_PATH);
  Experiment experiment(
      "Memory(+Z)",
      "Depolarizing[CircuitLevel]",
      {1e-3, 1e-3, 1},
      DEFAULT_PHYSICAL_METRIC,
      "RotatedSurfaceCode(3)",
      {"MWPM"},
      "StabilizerState",
      false);
  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_EQ(circuitIdeals.size(), 1u);
  const std::string circuitConfig = circuitIdeals.begin()->first;
  const std::filesystem::path statsFilePath = DATA_PATH /
      Experiment::GetExperimentPath(circuitConfig,
                                    "RotatedSurfaceCode(3)",
                                    "Depolarizing[CircuitLevel]",
                                    DEFAULT_PHYSICAL_METRIC,
                                    "StabilizerState",
                                    "MWPM") /
      ToScientificString(noiseParameter) / "0_cumulative_stats.bin";
  std::filesystem::create_directories(statsFilePath.parent_path());
  WriteExperimentStatsToFile(statsFilePath, {123.0, 123.0, 120.0, 120.0, 118.0, 123.0, 120.0, 0.0});

  experiment.UpdateNoiseParameter(noiseParameter, 0);

  EXPECT_EQ(experiment.GetCumulativeTrialCount(), 123u);
}

////////////////////////////////////////////////////////////
/// @brief Clear-cache does not suppress cumulative stats because they are data.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ClearCacheStillLoadsCumulativeStats) {
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::create_directories(DATA_PATH);
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_clear_cache_loads_cumulative_stats.json",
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
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      {1e-4, 1e-2, 3},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false);
  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_EQ(circuitIdeals.size(), 1u);
  const std::string circuitConfig = circuitIdeals.begin()->first;
  const std::filesystem::path statsFilePath =
      DATA_PATH /
      Experiment::GetExperimentPath(
          circuitConfig, "None", noiseFile, DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native") /
      ToScientificString(noiseParameter) / "0_cumulative_stats.bin";
  std::filesystem::create_directories(statsFilePath.parent_path());
  WriteExperimentStatsToFile(statsFilePath, {321.0, 321.0, 320.0, 320.0, 318.0, 321.0, 320.0, 0.0});

  RESET_CACHE = true;
  experiment.UpdateNoiseParameter(noiseParameter, 0);

  EXPECT_EQ(experiment.GetCumulativeTrialCount(), 321u);
}

////////////////////////////////////////////////////////////
/// @brief Missing or unusable cumulative stats leave the active load empty.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, MissingOrEmptyCumulativeStatsClearLoadedState) {
  RESET_CACHE = false;
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::create_directories(DATA_PATH);
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_missing_cumulative_stats.json",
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
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      {1e-4, 1e-2, 3},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false);
  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_EQ(circuitIdeals.size(), 1u);
  const std::string circuitConfig = circuitIdeals.begin()->first;

  experiment.UpdateNoiseParameter(noiseParameter, 0);
  EXPECT_EQ(experiment.GetCumulativeTrialCount(), 0u);

  const std::filesystem::path statsFilePath =
      DATA_PATH /
      Experiment::GetExperimentPath(
          circuitConfig, "None", noiseFile, DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native") /
      ToScientificString(noiseParameter) / "0_cumulative_stats.bin";
  std::filesystem::create_directories(statsFilePath.parent_path());
  WriteExperimentStatsToFile(statsFilePath, {1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0});

  experiment.UpdateNoiseParameter(noiseParameter, 0);
  EXPECT_EQ(experiment.GetCumulativeTrialCount(), 0u);
}

////////////////////////////////////////////////////////////
/// @brief A context with saved cumulative stats keeps them when another context has none.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, CumulativeStatsLoadPerContext) {
  RESET_CACHE = false;
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::create_directories(DATA_PATH);
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_partial_cumulative_stats.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "RZ", "channel": "Depolarizing(X:1|Y:0|Z:0)", "channelInfidelity": 0.5 },
    { "gateType": "I", "channel": "Depolarizing(X:1|Y:1|Z:1)", "channelInfidelity": 1.0 },
    { "gateType": "MZ", "channel": "AmplitudeDamping", "channelInfidelity": 0.25 }
  ]
})json");
  Experiment experiment(
      "Memory(AVG)", noiseFile, {1e-4, 1e-2, 3}, DEFAULT_PHYSICAL_METRIC, "None", {"Native"}, "StabilizerState", false);
  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_GT(circuitIdeals.size(), 1u);
  const std::string savedContext = circuitIdeals.begin()->first;

  const std::filesystem::path statsFilePath = DATA_PATH /
      Experiment::GetExperimentPath(savedContext,
                                    "None",
                                    noiseFile,
                                    DEFAULT_PHYSICAL_METRIC,
                                    "StabilizerState",
                                    "Native",
                                    NoisePlacement::AFTER,
                                    0.0,
                                    NoiseCacheIdentifier(experiment)) /
      ToScientificString(noiseParameter) / "0_cumulative_stats.bin";
  std::filesystem::create_directories(statsFilePath.parent_path());
  WriteExperimentStatsToFile(statsFilePath, {123.0, 123.0, 61.5, 61.5, 61.5, 123.0, 61.5, 123.0});

  experiment.UpdateNoiseParameter(noiseParameter, 0);
  EXPECT_EQ(experiment.GetCumulativeTrialCount(), 123u);
}

////////////////////////////////////////////////////////////
/// @brief Cumulative trial display count is the max active stats total.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, GetCumulativeTrialCountUsesMaxAcrossActiveStats) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_cumulative_trial_count_max.json",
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
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      {1e-4, 1e-2, 3},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false);

  AssignBatchStatistics(
      experiment, NATIVE_DECODER_IDENTIFIER, "Memory(+Z)", {{10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 0.0}});
  AssignBatchStatistics(
      experiment, NATIVE_DECODER_IDENTIFIER, "Memory(-Z)", {{21.0, 21.0, 21.0, 21.0, 21.0, 21.0, 21.0, 0.0}});

  EXPECT_EQ(experiment.GetCumulativeTrialCount(), 21u);
}

////////////////////////////////////////////////////////////
/// @brief Statistics committed after loading, as by another run before this run takes the write lock, replace the
///        loaded totals at the first export, and the exported batch is added to them.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ExportAdoptsStatisticsCommittedAfterLoading) {
  RESET_CACHE = false;
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::create_directories(DATA_PATH);
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_export_no_lazy_load.json",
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
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      {1e-4, 1e-2, 3},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false);
  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_EQ(circuitIdeals.size(), 1u);
  const std::string circuitConfig = circuitIdeals.begin()->first;

  experiment.UpdateNoiseParameter(noiseParameter, 0);
  const std::filesystem::path statsFilePath =
      DATA_PATH /
      Experiment::GetExperimentPath(
          circuitConfig, "None", noiseFile, DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native") /
      ToScientificString(noiseParameter) / "0_cumulative_stats.bin";
  std::filesystem::create_directories(statsFilePath.parent_path());
  WriteExperimentStatsToFile(statsFilePath, {99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 0.0});

  experiment.Run(1, false);
  experiment.Export();

  const auto stats = ReadExperimentStatsFromFile(statsFilePath);
  EXPECT_DOUBLE_EQ(stats.totalNumTrials, 100.0);
}

////////////////////////////////////////////////////////////
/// @brief Serial and parallel worker batches preserve complete records through merging and export.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, WorkerMergePreservesAcceptedAndRejectedRecords) {
  RESET_CACHE = false;
  Experiment experiment(
      "Memory(+Z)",
      "Depolarizing",
      {1e-3, 1e-3, 1},
      DEFAULT_PHYSICAL_METRIC,
      "CliNR(1|93022)",
      {"Native"},
      "StabilizerState",
      false);
  const double reference = experiment.GetNoiseParameters().front();
  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_EQ(circuitIdeals.size(), 1u);
  for (const auto& [circuit, ideal] : circuitIdeals) {
    (void)(ideal);
    const auto path =
        DATA_PATH /
        Experiment::GetExperimentPath(
            circuit, "CliNR(1|93022)", "Depolarizing", DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native") /
        ToScientificString(reference);
    std::filesystem::remove_all(path);
  }
  for (const bool parallel : {false, true}) {
    const std::size_t faultCount = (parallel ? 2 : 1);
    experiment.UpdateNoiseParameter(reference, faultCount);
    experiment.Run(32, parallel);
    const auto [accepted, rejected] = SnapshotBatch(experiment);
    ASSERT_EQ(accepted.size(), 1u);
    ASSERT_TRUE(accepted.contains(NATIVE_DECODER_IDENTIFIER));
    ASSERT_EQ(accepted.at(NATIVE_DECODER_IDENTIFIER).size(), circuitIdeals.size());
    experiment.Export();
    std::size_t rejectionCount = 0;
    for (const auto& [circuit, trials] : accepted.at(NATIVE_DECODER_IDENTIFIER)) {
      ASSERT_EQ(trials.size(), 32u);
      const auto path =
          DATA_PATH /
          Experiment::GetExperimentPath(
              circuit, "CliNR(1|93022)", "Depolarizing", DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native") /
          ToScientificString(reference);
      std::ifstream acceptedInput(path / (std::to_string(faultCount) + "_data.bin.zst"), std::ios::binary);
      std::vector<TrialData> loaded;
      ASSERT_TRUE(ReadCompressedTrialDataBatch(acceptedInput, loaded));
      ASSERT_EQ(loaded.size(), trials.size());
      for (std::size_t index = 0; index < trials.size(); ++index) {
        EXPECT_DOUBLE_EQ(loaded[index].trialWeight, trials[index].trialWeight);
        EXPECT_DOUBLE_EQ(loaded[index].trialExpectation, trials[index].trialExpectation);
        EXPECT_DOUBLE_EQ(
            loaded[index].configurationAcceptanceProbability, trials[index].configurationAcceptanceProbability);
        EXPECT_EQ(loaded[index].trialFaultConfiguration, trials[index].trialFaultConfiguration);
        ASSERT_FALSE(loaded[index].trialFaultConfiguration.empty());
        for (const auto& configuration : loaded[index].trialFaultConfiguration) {
          std::size_t recordedFaults = 0;
          for (const auto& [cycle, locations] : configuration) {
            (void)(cycle);
            EXPECT_EQ(locations.first.first.size(), locations.first.second.size());
            EXPECT_EQ(locations.second.first.size(), locations.second.second.size());
            recordedFaults += locations.first.first.size() + locations.second.first.size();
          }
          EXPECT_EQ(recordedFaults, faultCount);
        }
      }
      EXPECT_FALSE(ReadCompressedTrialDataBatch(acceptedInput, loaded));
      std::vector<RejectedTrialData> expectedRejections;
      if (rejected.contains(NATIVE_DECODER_IDENTIFIER) && rejected.at(NATIVE_DECODER_IDENTIFIER).contains(circuit)) {
        expectedRejections = rejected.at(NATIVE_DECODER_IDENTIFIER).at(circuit);
      }
      if (!expectedRejections.empty()) {
        std::ifstream rejectedInput(
            path / (std::to_string(faultCount) + "_rejected_configurations.bin.zst"), std::ios::binary);
        std::vector<RejectedTrialData> loadedRejections;
        ASSERT_TRUE(ReadCompressedRejectedConfigurationBatch(rejectedInput, loadedRejections));
        EXPECT_EQ(loadedRejections, expectedRejections);
        EXPECT_FALSE(ReadCompressedRejectedConfigurationBatch(rejectedInput, loadedRejections));
        for (const auto& configuration : expectedRejections) {
          std::size_t recordedFaults = 0;
          for (const auto& [cycle, locations] : configuration.faultConfiguration) {
            (void)(cycle);
            EXPECT_EQ(locations.first.first.size(), locations.first.second.size());
            EXPECT_EQ(locations.second.first.size(), locations.second.second.size());
            recordedFaults += locations.first.first.size() + locations.second.first.size();
          }
          EXPECT_EQ(recordedFaults, faultCount);
        }
      }
      const auto stats = ReadExperimentStatsFromFile(path / (std::to_string(faultCount) + "_cumulative_stats.bin"));
      EXPECT_DOUBLE_EQ(stats.totalNumTrials, 32.0);
      EXPECT_DOUBLE_EQ(stats.totalConfigurationAttempts, 32.0 + expectedRejections.size());
      rejectionCount += expectedRejections.size();
    }
    EXPECT_GT(rejectionCount, 0u);
  }
}

////////////////////////////////////////////////////////////
/// @brief A worker bound caps the parallel workers, each of which holds its own circuit and decoder copy.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, RunHonorsWorkerBound) {
  RESET_CACHE = false;
  Experiment experiment(
      "Memory(+Z)",
      "Depolarizing",
      {1e-3, 1e-3, 1},
      DEFAULT_PHYSICAL_METRIC,
      "CliNR(1|93022)",
      {"Native"},
      "StabilizerState",
      false);
  experiment.UpdateNoiseParameter(experiment.GetNoiseParameters().front(), 1);
  experiment.Run(32, true, 2);
  EXPECT_EQ(WorkerCount(experiment), 2u);
  experiment.Run(32, false, 2);
  EXPECT_EQ(WorkerCount(experiment), 1u);
}

////////////////////////////////////////////////////////////
/// @brief Rejection-supporting exports keep accepted trials and all attempted configurations.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ExportStoresRejectedConfigurationsAndAttemptCount) {
  RESET_CACHE = false;
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::create_directories(DATA_PATH);
  Experiment experiment(
      "Memory(+Z)",
      "Depolarizing",
      {1e-3, 1e-3, 1},
      DEFAULT_PHYSICAL_METRIC,
      "CliNR(2.0|1)",
      {"Native"},
      "StabilizerState",
      false);
  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_EQ(circuitIdeals.size(), 1U);
  const std::string circuitConfig = circuitIdeals.begin()->first;
  experiment.UpdateNoiseParameter(noiseParameter, 1);

  TrialData accepted;
  accepted.trialWeight = 1.0;
  accepted.trialExpectation = 0.75;
  accepted.configurationAcceptanceProbability = 0.4;
  SampledFaultConfiguration acceptedConfiguration;
  acceptedConfiguration[1].first.first = {2};
  acceptedConfiguration[1].first.second = {GetSerializedFaultOperationLabelIndexMap().at("X")};
  accepted.SetFaultConfiguration(acceptedConfiguration);
  AssignBatchTrialData(experiment, NATIVE_DECODER_IDENTIFIER, circuitConfig, {accepted});

  SampledFaultConfiguration rejectedA;
  rejectedA[3].first.first = {4};
  rejectedA[3].first.second = {GetSerializedFaultOperationLabelIndexMap().at("Y")};
  SampledFaultConfiguration rejectedB;
  rejectedB[5].second.first = {6};
  rejectedB[5].second.second = {GetSerializedFaultOperationLabelIndexMap().at("RZ")};
  AssignBatchRejectedConfigurations(experiment, NATIVE_DECODER_IDENTIFIER, circuitConfig, {rejectedA, rejectedB});

  experiment.Export();

  const std::filesystem::path outputDirectory =
      DATA_PATH /
      Experiment::GetExperimentPath(
          circuitConfig, "CliNR(2.0|1)", "Depolarizing", DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native") /
      ToScientificString(noiseParameter);
  std::ifstream acceptedIn(outputDirectory / "1_data.bin.zst", std::ios::binary);
  std::vector<TrialData> loadedAccepted;
  ASSERT_TRUE(ReadCompressedTrialDataBatch(acceptedIn, loadedAccepted));
  ASSERT_EQ(loadedAccepted.size(), 1u);
  EXPECT_DOUBLE_EQ(loadedAccepted.front().configurationAcceptanceProbability, 0.4);

  std::ifstream rejectedIn(outputDirectory / "1_rejected_configurations.bin.zst", std::ios::binary);
  ASSERT_TRUE(rejectedIn.is_open());
  std::vector<RejectedTrialData> loadedRejected;
  ASSERT_TRUE(ReadCompressedRejectedConfigurationBatch(rejectedIn, loadedRejected));
  EXPECT_EQ(loadedRejected, (std::vector<RejectedTrialData>{{rejectedA, 42}, {rejectedB, 42}}));

  const ExperimentStats stats = ReadExperimentStatsFromFile(outputDirectory / "1_cumulative_stats.bin");
  EXPECT_DOUBLE_EQ(stats.totalNumTrials, 1.0);
  EXPECT_DOUBLE_EQ(stats.totalConfigurationAttempts, 3.0);

  std::filesystem::create_directories(
      RESULTS_PATH / "CollatedData" /
      Experiment::GetExperimentPath(
          circuitConfig, "CliNR(2.0|1)", "Depolarizing", DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native"));
  const auto imported = experiment.Import(noiseParameter, {noiseParameter}, {1}, "Native", 1, false);
  const ExperimentStats& importedStats = imported.at(QuantizeDouble(noiseParameter)).at(1);
  EXPECT_DOUBLE_EQ(importedStats.totalNumTrials, 1.0);
  EXPECT_DOUBLE_EQ(importedStats.totalConfigurationAttempts, 3.0);
}

////////////////////////////////////////////////////////////
/// @brief Shared run groups survive worker merge and export with variable accepted counts.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, SharedProposalGroupsRoundTrip) {
  Experiment experiment(
      "Memory(AVG)",
      "Depolarizing[CodeCapacity]",
      {0.02, 0.02, 1},
      DEFAULT_PHYSICAL_METRIC,
      "FourTwoTwoCode(1)",
      {"Native"},
      "StabilizerState",
      false);
  experiment.UpdateNoiseParameter(0.02, 2);
  for (const bool parallel : {false, true}) {
    experiment.Run(12, parallel);
    const auto [accepted, rejected] = SnapshotBatch(experiment);
    const auto proposals = SnapshotProposals(experiment);
    ASSERT_EQ(proposals.size(), 12U);
    for (const auto& [context, trials] : accepted.at("NATIVE")) {
      EXPECT_GE(trials.size(), 12U);
      const auto path = DATA_PATH /
          Experiment::GetExperimentPath(
                            context,
                            "FourTwoTwoCode(1)",
                            "Depolarizing[CodeCapacity]",
                            DEFAULT_PHYSICAL_METRIC,
                            "StabilizerState",
                            "Native") /
          ToScientificString(0.02);
      std::filesystem::remove_all(path);
    }
    experiment.Export();
    for (const auto& [context, trials] : accepted.at("NATIVE")) {
      const auto path = DATA_PATH /
          Experiment::GetExperimentPath(
                            context,
                            "FourTwoTwoCode(1)",
                            "Depolarizing[CodeCapacity]",
                            DEFAULT_PHYSICAL_METRIC,
                            "StabilizerState",
                            "Native") /
          ToScientificString(0.02);
      std::ifstream groups(path / "2_proposal_groups.jsonl");
      ASSERT_TRUE(groups.is_open());
      for (const auto& expected : proposals) {
        std::string line;
        ASSERT_TRUE(static_cast<bool>(std::getline(groups, line)));
        EXPECT_EQ(nlohmann::json::parse(line), nlohmann::json(expected));
      }
      std::string extra;
      EXPECT_FALSE(static_cast<bool>(std::getline(groups, extra)));
      std::ifstream input(path / "2_data.bin.zst", std::ios::binary);
      std::vector<TrialData> loaded;
      ASSERT_TRUE(ReadCompressedTrialDataBatch(input, loaded));
      ASSERT_EQ(loaded.size(), trials.size());
      for (std::size_t i = 0; i < trials.size(); ++i) {
        EXPECT_EQ(loaded[i].randomSeed, trials[i].randomSeed);
        EXPECT_EQ(loaded[i].trialFaultConfiguration, trials[i].trialFaultConfiguration);
        EXPECT_DOUBLE_EQ(loaded[i].trialWeight, trials[i].trialWeight);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A rejected-only stream remains available for import and acceptance accounting.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ExportsRejectionOnlyContext) {
  Experiment experiment(
      "Memory(+Z)",
      "Depolarizing",
      {0.003, 0.003, 1},
      DEFAULT_PHYSICAL_METRIC,
      "FourTwoTwoCode(2)",
      {"Native"},
      "StabilizerState",
      false);
  experiment.UpdateNoiseParameter(0.003, 1);
  const std::string context = "Memory(+Z)";
  const auto path =
      DATA_PATH /
      Experiment::GetExperimentPath(
          context, "FourTwoTwoCode(2)", "Depolarizing", DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native") /
      ToScientificString(0.003);
  std::filesystem::remove_all(path);
  AssignBatchRejectedConfigurations(experiment, "NATIVE", context, {{}, {}});
  experiment.Export();
  std::ifstream input(path / "1_rejected_configurations.bin.zst", std::ios::binary);
  std::vector<RejectedTrialData> records;
  ASSERT_TRUE(ReadCompressedRejectedConfigurationBatch(input, records));
  EXPECT_EQ(records.size(), 2U);
  const auto stats = ReadExperimentStatsFromFile(path / "1_cumulative_stats.bin");
  EXPECT_DOUBLE_EQ(stats.totalNumTrials, 0.0);
  EXPECT_DOUBLE_EQ(stats.totalConfigurationAttempts, 2.0);
  std::filesystem::create_directories(
      RESULTS_PATH / "CollatedData" /
      Experiment::GetExperimentPath(
          context, "FourTwoTwoCode(2)", "Depolarizing", DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native"));
  const auto imported = experiment.Import(0.003, {0.003}, {1}, "Native", 1, false);
  EXPECT_DOUBLE_EQ(imported.at(QuantizeDouble(0.003)).at(1).totalNumTrials, 0.0);
  EXPECT_DOUBLE_EQ(imported.at(QuantizeDouble(0.003)).at(1).totalConfigurationAttempts, 2.0);
}

////////////////////////////////////////////////////////////
/// @brief Loaded cumulative stats plus a new batch are written once.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ExportAddsNewBatchToPreloadedCumulativeStatsOnce) {
  RESET_CACHE = false;
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::create_directories(DATA_PATH);
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_export_no_double_count.json",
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
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      {1e-4, 1e-2, 3},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false);
  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_EQ(circuitIdeals.size(), 1u);
  const std::string circuitConfig = circuitIdeals.begin()->first;
  const std::filesystem::path statsFilePath =
      DATA_PATH /
      Experiment::GetExperimentPath(
          circuitConfig, "None", noiseFile, DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native") /
      ToScientificString(noiseParameter) / "0_cumulative_stats.bin";
  std::filesystem::create_directories(statsFilePath.parent_path());
  WriteExperimentStatsToFile(statsFilePath, {7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 0.0});

  experiment.UpdateNoiseParameter(noiseParameter, 0);
  ASSERT_EQ(experiment.GetCumulativeTrialCount(), 7u);
  experiment.Run(1, false);
  experiment.Export();

  const auto stats = ReadExperimentStatsFromFile(statsFilePath);
  EXPECT_DOUBLE_EQ(stats.totalNumTrials, 8.0);
}

////////////////////////////////////////////////////////////
/// @brief FourTwoTwo export counts accepted and rejected configurations as separate attempts.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, FourTwoTwoExportRecordsConfigurationAttempts) {
  RESET_CACHE = false;
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::create_directories(DATA_PATH);
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
  Experiment experiment(
      "Memory(+Z)",
      "Depolarizing[GateLevel]",
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "FourTwoTwoCode",
      {"Native"},
      "StabilizerState",
      false);
  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_EQ(circuitIdeals.size(), 1u);
  const std::string circuitConfig = circuitIdeals.begin()->first;

  TrialData trial;
  trial.trialWeight = 1.0;
  trial.trialExpectation = 0.75;
  trial.configurationAcceptanceProbability = 1.0 / 3.0;
  trial.SetFaultConfiguration({});
  experiment.UpdateNoiseParameter(noiseParameter, 1);
  AssignBatchTrialData(experiment, NATIVE_DECODER_IDENTIFIER, circuitConfig, {trial});
  AssignBatchRejectedConfigurations(
      experiment, NATIVE_DECODER_IDENTIFIER, circuitConfig, std::vector<SampledFaultConfiguration>(2));

  experiment.Export();

  const std::filesystem::path statsFilePath = DATA_PATH /
      Experiment::GetExperimentPath(circuitConfig,
                                    "FourTwoTwoCode",
                                    "Depolarizing[GateLevel]",
                                    DEFAULT_PHYSICAL_METRIC,
                                    "StabilizerState",
                                    NATIVE_DECODER_IDENTIFIER) /
      ToScientificString(noiseParameter) / "1_cumulative_stats.bin";
  const auto stats = ReadExperimentStatsFromFile(statsFilePath);
  EXPECT_DOUBLE_EQ(stats.totalNumTrials, 1.0);
  EXPECT_DOUBLE_EQ(stats.totalConfigurationAttempts, 3.0);
}

////////////////////////////////////////////////////////////
/// @brief Import rebuilds missing configuration attempts from compressed accepted and rejected data.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ImportRebuildsMissingConfigurationAttemptsFromAcceptedAndRejectedData) {
  RESET_CACHE = false;
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::create_directories(DATA_PATH);
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-3, 1};
  Experiment experiment(
      "Memory(+Z)",
      "Depolarizing[GateLevel]",
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "FourTwoTwoCode",
      {"Native"},
      "StabilizerState",
      false);
  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_EQ(circuitIdeals.size(), 1u);
  const std::string circuitConfig = circuitIdeals.begin()->first;
  const std::filesystem::path stratumDirectory = DATA_PATH /
      Experiment::GetExperimentPath(circuitConfig,
                                    "FourTwoTwoCode",
                                    "Depolarizing[GateLevel]",
                                    DEFAULT_PHYSICAL_METRIC,
                                    "StabilizerState",
                                    NATIVE_DECODER_IDENTIFIER) /
      ToScientificString(noiseParameter);
  std::filesystem::create_directories(stratumDirectory);

  {
    std::ofstream rawTrials(stratumDirectory / "1_data.bin.zst", std::ios::binary);
    ASSERT_TRUE(rawTrials.is_open());
    std::vector<TrialData> trials;
    for (const double acceptanceProbability : {0.5, 0.25}) {
      TrialData trial;
      trial.trialWeight = 1.0;
      trial.trialExpectation = 0.75;
      trial.configurationAcceptanceProbability = acceptanceProbability;
      trial.SetFaultConfiguration({});
      trials.push_back(std::move(trial));
    }
    WriteCompressedTrialDataBatch(rawTrials, trials);
    std::ofstream rejectedOut(stratumDirectory / "1_rejected_configurations.bin.zst", std::ios::binary);
    ASSERT_TRUE(rejectedOut.is_open());
    WriteCompressedRejectedConfigurationBatch(rejectedOut, std::vector<RejectedTrialData>(4));
  }
  WriteExperimentStatsToFile(
      stratumDirectory / "1_cumulative_stats.bin", {2.0, 2.0, 1.5, 1.5, 1.125, 2.0, 1.5, 0.0, 0.75, 0.75});
  std::filesystem::create_directories(
      RESULTS_PATH / "CollatedData" /
      Experiment::GetExperimentPath(
          circuitConfig,
          "FourTwoTwoCode",
          "Depolarizing[GateLevel]",
          DEFAULT_PHYSICAL_METRIC,
          "StabilizerState",
          NATIVE_DECODER_IDENTIFIER));

  const auto imported = experiment.Import(noiseParameter, {noiseParameter}, {1}, NATIVE_DECODER_IDENTIFIER, 100, false);
  const auto& stats = imported.at(QuantizeDouble(noiseParameter)).at(1);
  EXPECT_DOUBLE_EQ(stats.totalNumTrials, 2.0);
  EXPECT_DOUBLE_EQ(stats.totalConfigurationAttempts, 6.0);
}

////////////////////////////////////////////////////////////
/// @brief Clear-cache does not delete existing trial data during export: the stored frame stays at the file start.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ClearCacheExportPreservesExistingTrialData) {
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::create_directories(DATA_PATH);
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_clear_cache_preserves_data.json",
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
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      {1e-4, 1e-2, 3},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false);
  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_EQ(circuitIdeals.size(), 1u);
  const std::string circuitConfig = circuitIdeals.begin()->first;

  const std::filesystem::path dataFilePath =
      DATA_PATH /
      Experiment::GetExperimentPath(
          circuitConfig, "None", noiseFile, DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native") /
      ToScientificString(noiseParameter) / "0_data.bin.zst";
  TestExperimentWriteTrialDataFile(dataFilePath, {0.25, 0.75});
  std::string sentinel;
  {
    std::ifstream storedFrame(dataFilePath, std::ios::binary);
    sentinel.assign(std::istreambuf_iterator<char>(storedFrame), std::istreambuf_iterator<char>());
  }
  ASSERT_FALSE(sentinel.empty());
  experiment.UpdateNoiseParameter(noiseParameter, 0);

  RESET_CACHE = true;
  experiment.Run(1, false);
  experiment.Export();

  std::ifstream dataFile(dataFilePath, std::ios::binary);
  std::string prefix(sentinel.size(), '\0');
  dataFile.read(prefix.data(), static_cast<std::streamsize>(prefix.size()));
  EXPECT_EQ(prefix, sentinel);
}

////////////////////////////////////////////////////////////
/// @brief Clear-data Data removes a loaded, committed trial frame before export appends, so the trial and statistics
///        files hold only the new batch.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ClearDataExportRemovesExistingTrialData) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_clear_data_removes_data.json",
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
  // ClearCachePath clears a path once per process, so a repeated run needs its own data folder.
  static std::size_t invocation = 0;
  DATA_PATH = GetTestScratchPath() / ("ClearDataExportRemovesExistingTrialData" + std::to_string(++invocation));
  std::filesystem::remove_all(DATA_PATH);
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      {1e-4, 1e-2, 3},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false);
  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_EQ(circuitIdeals.size(), 1u);
  const std::string circuitConfig = circuitIdeals.begin()->first;

  const std::filesystem::path strengthDirectory =
      DATA_PATH /
      Experiment::GetExperimentPath(
          circuitConfig, "None", noiseFile, DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native") /
      ToScientificString(noiseParameter);
  const std::filesystem::path dataFilePath = strengthDirectory / "0_data.bin.zst";
  TestExperimentWriteTrialDataFile(dataFilePath, {0.25, 0.75});
  experiment.UpdateNoiseParameter(noiseParameter, 0);
  ASSERT_EQ(experiment.GetCumulativeTrialCount(), 2u);

  CLEAR_DATA_TARGETS.insert("Data");
  experiment.Run(1, false);
  const auto snapshot = SnapshotBatch(experiment);
  std::vector<TrialData> batch;
  for (const auto& [decoder, contexts] : snapshot.first) {
    for (const auto& [context, trials] : contexts) {
      batch.insert(batch.end(), trials.begin(), trials.end());
    }
  }
  ASSERT_FALSE(batch.empty());
  experiment.Export();

  std::vector<TrialData> stored;
  std::size_t frames = 0;
  ReadCommittedFrames<TrialData>(
      dataFilePath, std::filesystem::file_size(dataFilePath), [&](std::vector<TrialData>& trials) {
        ++frames;
        stored.insert(stored.end(), trials.begin(), trials.end());
      });
  EXPECT_EQ(frames, 1u);
  ASSERT_EQ(stored.size(), batch.size());
  for (std::size_t index = 0; index < batch.size(); ++index) {
    EXPECT_EQ(stored[index].randomSeed, batch[index].randomSeed);
    EXPECT_DOUBLE_EQ(stored[index].trialExpectation, batch[index].trialExpectation);
  }
  double batchTrials = 0.0;
  for (const auto& trial : batch) {
    batchTrials += trial.GetNumConfigs();
  }
  EXPECT_DOUBLE_EQ(
      ReadExperimentStatsFromFile(strengthDirectory / "0_cumulative_stats.bin").totalNumTrials, batchTrials);
  std::filesystem::remove_all(DATA_PATH);
}

////////////////////////////////////////////////////////////
/// @brief Builds synthetic sufficient statistics with a prescribed NIS mean and variance.
///
/// @param totalWeightSum Sum of trial weights.
/// @param mean Desired mean.
/// @param variance Variance of the estimated mean.
/// @param totalNumTrials Number of observations represented by the statistics.
/// @return ExperimentStats fixture for the requested weights and trial count.
////////////////////////////////////////////////////////////
static ExperimentStats MakeNisBatchTotals(
    double totalWeightSum,
    double mean,
    double variance,
    double totalNumTrials = 100.0) {
  const double totalWeightExpectSum = mean * totalWeightSum;
  const double totalSqrWeightSum = totalWeightSum;
  const double totalSqrWeightExpectSum = totalWeightExpectSum;
  const double totalSqrWeightSqrExpectSum = variance * totalWeightSum * totalWeightSum +
      2.0 * mean * totalSqrWeightExpectSum - mean * mean * totalSqrWeightSum;
  const double totalExpectationSum = mean * totalNumTrials;
  return {
      totalWeightSum,
      totalSqrWeightSum,
      totalWeightExpectSum,
      totalSqrWeightExpectSum,
      totalSqrWeightSqrExpectSum,
      totalNumTrials,
      totalExpectationSum,
      0.0};
}

////////////////////////////////////////////////////////////
/// @brief Converts a normal confidence half-width to variance.
///
/// @param halfCI Confidence-interval half-width.
/// @param confidenceLevel Confidence percentage (for example, 99).
/// @return Squared half-width divided by the squared normal quantile.
////////////////////////////////////////////////////////////
static double VarianceForNisHalfCI(double halfCI, double confidenceLevel) {
  const double zScore = NormalDistributionQuantile(confidenceLevel);
  const double standardError = halfCI / zScore;
  return standardError * standardError;
}

////////////////////////////////////////////////////////////
/// @brief Convergence accepts near-zero variance despite a negative NIS mean.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ConvergedNegativeMeanTinyVariance) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_converged_negative_mean.json",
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

  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)", noiseFile, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", {"Native"}, "StabilizerState", false);

  const auto noiseParameters = experiment.GetNoiseParameters();
  ASSERT_FALSE(noiseParameters.empty());
  experiment.UpdateNoiseParameter(noiseParameters.front(), 3);

  const auto batchTotals = MakeNisBatchTotals(1000.0, -0.024, 5.4e-7);
  const auto
      [totalWeightSum,
       totalSqrWeightSum,
       totalWeightExpectSum,
       totalSqrWeightExpectSum,
       totalSqrWeightSqrExpectSum,
       totalNumTrials,
       totalExpectationSum,
       totalConfigurationAttempts,
       minimumTrialExpectation,
       maximumTrialExpectation] = batchTotals;
  (void)minimumTrialExpectation;
  (void)maximumTrialExpectation;
  (void)(totalNumTrials);
  (void)(totalExpectationSum);
  (void)(totalConfigurationAttempts);
  const auto [meanNIS, varianceNIS, lowerCINIS, upperCINIS] = ComputeNISEstimators(
      totalWeightSum,
      totalWeightExpectSum,
      totalSqrWeightExpectSum,
      totalSqrWeightSqrExpectSum,
      totalSqrWeightSum,
      99.0);
  // The expected mean and variance are written to two significant digits.
  constexpr double meanTolerance = 1e-5;
  constexpr double varianceTolerance = 1e-8;
  EXPECT_NEAR(meanNIS, -0.024, meanTolerance);
  EXPECT_NEAR(varianceNIS, 5.4e-7, varianceTolerance);
  EXPECT_LT(RelativeConfidenceIntervalWidth(meanNIS, lowerCINIS, upperCINIS), 0.5);

  const auto experimentPaths = experiment.GetExperimentPaths();
  ASSERT_FALSE(experimentPaths.empty());
  const std::string& decoder = experimentPaths.begin()->first;
  AssignBatchStatistics(experiment, decoder, "Memory(+Z|+Z)", {batchTotals});
  const auto [converged, convergeStats] = experiment.Converged(0.1, 99.0, {"NIS"});
  EXPECT_TRUE(converged);
  const auto& progressStats = ProgressStatsFor(convergeStats, decoder, "Memory(+Z|+Z)");
  EXPECT_EQ(progressStats.at("Status"), 1.0);
  ASSERT_TRUE(progressStats.contains("Unweighted Expectation"));
  EXPECT_NEAR(progressStats.at("Unweighted Expectation"), -0.024, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief The convergence check evaluates every requested estimator and stores its statistics.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ConvergedChecksAndStoresAllRequestedEstimators) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_converged_ris.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": true,
    "measurement": true
  },
  "physicalNoise": [
    { "gateType": "I", "channel": "Depolarizing(X:1|Y:1|Z:1)", "channelInfidelity": 1.0 }
  ]
})json");
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      {1e-4, 1e-2, 3},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false);
  const double noiseParameter = experiment.GetNoiseParameters().front();
  experiment.UpdateNoiseParameter(noiseParameter, 0);

  const auto experimentPaths = experiment.GetExperimentPaths();
  ASSERT_FALSE(experimentPaths.empty());
  const std::string& decoder = experimentPaths.begin()->first;
  const std::string circuitConfig = CircuitIdealObservableExpectation(experiment).begin()->first;
  const ExperimentStats constantBatch = {100.0, 100.0, 90.0, 90.0, 81.0, 100.0, 90.0, 0.0};
  AssignBatchStatistics(experiment, decoder, circuitConfig, {constantBatch});

  const auto [converged, convergenceStats] = experiment.Converged(0.1, 95.0, {"IS", "NIS", "RIS"});
  EXPECT_TRUE(converged);
  const auto& stats = ProgressStatsFor(convergenceStats, decoder, circuitConfig);
  for (const std::string estimator : {"IS", "NIS", "RIS"}) {
    EXPECT_TRUE(stats.contains("Mean " + estimator));
    EXPECT_TRUE(stats.contains("1 - Mean " + estimator));
    EXPECT_TRUE(stats.contains("CI " + estimator));
    EXPECT_TRUE(stats.contains("Relative CI " + estimator));
    EXPECT_TRUE(HasStoredConvergedFault(experiment, estimator, decoder, circuitConfig, 0));
  }

  AssignBatchStatistics(experiment, decoder, circuitConfig, {constantBatch});
  const auto [risConverged, risConvergenceStats] = experiment.Converged(0.1, 95.0, {"RIS"});
  EXPECT_TRUE(risConverged);
  const auto& risStats = ProgressStatsFor(risConvergenceStats, decoder, circuitConfig);
  EXPECT_TRUE(risStats.contains("Mean RIS"));
  EXPECT_FALSE(risStats.contains("Mean IS"));
  EXPECT_FALSE(risStats.contains("Mean NIS"));
}

////////////////////////////////////////////////////////////
/// @brief While the NIS estimate is pending, the convergence check reports not converged and still evaluates the other
///        estimators.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ConvergedEvaluatesValidEstimatorsWhenNISIsPending) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_independent_estimator_convergence.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": true,
    "measurement": true
  },
  "physicalNoise": [
    { "gateType": "I", "channel": "Depolarizing(X:1|Y:1|Z:1)", "channelInfidelity": 1.0 }
  ]
})json");
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      {1e-4, 1e-2, 3},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false);
  experiment.UpdateNoiseParameter(experiment.GetNoiseParameters().front(), 0);

  const auto experimentPaths = experiment.GetExperimentPaths();
  ASSERT_FALSE(experimentPaths.empty());
  const std::string& decoder = experimentPaths.begin()->first;
  const std::string circuitConfig = CircuitIdealObservableExpectation(experiment).begin()->first;
  const ExperimentStats cancelingWeights = {0.0, 2.0, 1.0, 1.0, 1.0, 2.0, 1.0, 0.0};
  AssignBatchStatistics(experiment, decoder, circuitConfig, {cancelingWeights});

  const auto [converged, convergenceStats] = experiment.Converged(0.1, 95.0, {"NIS", "IS", "RIS"});
  EXPECT_FALSE(converged);
  const auto& stats = ProgressStatsFor(convergenceStats, decoder, circuitConfig);
  EXPECT_FALSE(stats.contains("Mean NIS"));
  EXPECT_TRUE(stats.contains("Mean IS"));
  EXPECT_TRUE(stats.contains("Mean RIS"));
  EXPECT_EQ(stats.at("Status"), 0.0);
}

////////////////////////////////////////////////////////////
/// @brief Complement-relative convergence requires relative precision on infidelity.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ConvergedDirectBackendRetainsComplementPrecision) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_converged_strict_infidelity_precision.json",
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

  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)", noiseFile, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", {"Native"}, "StateVector", false);

  const auto noiseParameters = experiment.GetNoiseParameters();
  ASSERT_FALSE(noiseParameters.empty());
  experiment.UpdateNoiseParameter(noiseParameters.front(), 0);

  const double meanFidelity = 0.99998;
  const double halfCI = 2e-6;
  const double variance = VarianceForNisHalfCI(halfCI, 99.0);
  ASSERT_GT(halfCI, ABSOLUTE_CI_NEAR_ZERO_CEILING);

  const auto experimentPaths = experiment.GetExperimentPaths();
  ASSERT_FALSE(experimentPaths.empty());
  const std::string& decoder = experimentPaths.begin()->first;
  AssignBatchStatistics(experiment, decoder, "Memory(+Z|+Z)", {MakeNisBatchTotals(1000.0, meanFidelity, variance)});

  const auto [converged, convergeStats] = experiment.Converged(0.05, 99.0, {"NIS"});
  EXPECT_FALSE(converged);
  const auto& progressStats = ProgressStatsFor(convergeStats, decoder, "Memory(+Z|+Z)");
  EXPECT_EQ(progressStats.at("Status"), 0.0);
  EXPECT_GT(progressStats.at("Relative CI NIS"), 0.05);
}

////////////////////////////////////////////////////////////
/// @brief Useful conditional estimates at either physical limit meet the requested precision.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ConvergedConditionalPrecisionUsesLargerComplement) {
  Experiment experiment(
      "Memory(+Z)",
      "Depolarizing[GateLevel]",
      {1e-3, 1e-3, 1},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false);
  const auto component = CircuitIdealObservableExpectation(experiment).begin()->first;
  const auto decoder = experiment.GetExperimentPaths().begin()->first;
  experiment.UpdateNoiseParameter(experiment.GetNoiseParameters().front(), 1);
  for (const double mean : {0.0, 1.0}) {
    AssignBatchStatistics(experiment, decoder, component, {MakeNisBatchTotals(1000.0, mean, 0.000960)});
    const auto [converged, stats] = experiment.Converged(0.1, 99.0, {"NIS"});
    EXPECT_TRUE(converged);
    EXPECT_EQ(ProgressStatsFor(stats, decoder, component).at("Status"), 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Conditional fidelity precision remains meaningful near an endpoint.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ConvergedConditionalPrecisionAcceptsNearEndpoint) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_converged_absolute_ci_endpoint.json",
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

  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      {1e-4, 1e-2, 3},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false);

  const auto noiseParameters = experiment.GetNoiseParameters();
  ASSERT_FALSE(noiseParameters.empty());
  experiment.UpdateNoiseParameter(noiseParameters.front(), 0);

  const double meanFidelity = 1.0 - 1e-14;
  const double halfCI = 5e-13;
  const double variance = VarianceForNisHalfCI(halfCI, 99.0);
  const ExperimentStats nearEndpointStats = {1.0, 0.0, meanFidelity, 0.0, variance, 100.0, 100.0 * meanFidelity, 0.0};

  const auto experimentPaths = experiment.GetExperimentPaths();
  ASSERT_FALSE(experimentPaths.empty());
  const std::string& decoder = experimentPaths.begin()->first;
  AssignBatchStatistics(experiment, decoder, "Memory(+Z|+Z)", {nearEndpointStats});

  const auto [converged, convergeStats] = experiment.Converged(0.05, 99.0, {"NIS"});
  EXPECT_TRUE(converged);
  const auto& progressStats = ProgressStatsFor(convergeStats, decoder, "Memory(+Z|+Z)");
  EXPECT_EQ(progressStats.at("Status"), 1.0);
  EXPECT_LT(progressStats.at("Relative CI NIS"), 0.05);
}

////////////////////////////////////////////////////////////
/// @brief Complement-relative convergence accepts when both fidelity and infidelity are resolved.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ConvergedComplementRelativeCiAcceptsResolvedInfidelity) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_converged_strict_infidelity_resolved.json",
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

  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)", noiseFile, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", {"Native"}, "StabilizerState", false);

  const auto noiseParameters = experiment.GetNoiseParameters();
  ASSERT_FALSE(noiseParameters.empty());
  experiment.UpdateNoiseParameter(noiseParameters.front(), 0);

  const double meanFidelity = 0.99998;
  const double halfCI = 5e-7;
  const double variance = VarianceForNisHalfCI(halfCI, 99.0);

  const auto experimentPaths = experiment.GetExperimentPaths();
  ASSERT_FALSE(experimentPaths.empty());
  const std::string& decoder = experimentPaths.begin()->first;
  AssignBatchStatistics(experiment, decoder, "Memory(+Z|+Z)", {MakeNisBatchTotals(1000.0, meanFidelity, variance)});

  const auto [converged, convergeStats] = experiment.Converged(0.05, 99.0, {"NIS"});
  EXPECT_TRUE(converged);
  const auto& progressStats = ProgressStatsFor(convergeStats, decoder, "Memory(+Z|+Z)");
  EXPECT_EQ(progressStats.at("Status"), 1.0);
  EXPECT_LT(progressStats.at("Relative CI NIS"), 0.05);
}

////////////////////////////////////////////////////////////
/// @brief Complement-relative convergence still accepts deterministic endpoints.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ConvergedComplementRelativeCiAcceptsExactEndpoint) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_converged_strict_exact_endpoint.json",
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

  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)", noiseFile, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", {"Native"}, "StabilizerState", false);

  const auto noiseParameters = experiment.GetNoiseParameters();
  ASSERT_FALSE(noiseParameters.empty());
  experiment.UpdateNoiseParameter(noiseParameters.front(), 0);

  const auto experimentPaths = experiment.GetExperimentPaths();
  ASSERT_FALSE(experimentPaths.empty());
  const std::string& decoder = experimentPaths.begin()->first;
  AssignBatchStatistics(experiment, decoder, "Memory(+Z|+Z)", {MakeNisBatchTotals(1000.0, 1.0, 0.0)});

  const auto [converged, convergeStats] = experiment.Converged(0.05, 99.0, {"NIS"});
  EXPECT_TRUE(converged);
  const auto& progressStats = ProgressStatsFor(convergeStats, decoder, "Memory(+Z|+Z)");
  EXPECT_EQ(progressStats.at("Status"), 1.0);
  EXPECT_EQ(progressStats.at("Relative CI NIS"), 0.0);
}

////////////////////////////////////////////////////////////
/// @brief High-variance unphysical NIS estimates stop when variance keeps increasing.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ConvergedCutsOffIncreasingHighVarianceNegativeMean) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_converged_variance_cutoff.json",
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

  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)", noiseFile, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", {"Native"}, "StabilizerState", false);

  const auto noiseParameters = experiment.GetNoiseParameters();
  ASSERT_FALSE(noiseParameters.empty());
  const std::size_t faultCount = 3;
  experiment.UpdateNoiseParameter(noiseParameters.front(), faultCount);

  const auto experimentPaths = experiment.GetExperimentPaths();
  ASSERT_FALSE(experimentPaths.empty());
  const std::string& decoder = experimentPaths.begin()->first;
  const std::string circuitConfig = "Memory(+Z|+Z)";
  AssignBatchStatistics(
      experiment,
      decoder,
      circuitConfig,
      {
          MakeNisBatchTotals(1000.0, -0.5, 1.0),
          MakeNisBatchTotals(1000.0, -0.5, 7.0),
      });

  const auto [converged, convergeStats] = experiment.Converged(0.1, 99.0, {"NIS"});
  EXPECT_TRUE(converged);
  const auto& progressStats = ProgressStatsFor(convergeStats, decoder, circuitConfig);
  EXPECT_EQ(progressStats.at("Status"), 3.0);
  EXPECT_GT(StoredConvergedFaultVariance(experiment, decoder, circuitConfig, faultCount), VARIANCE_GIVE_UP_CEILING);
}

////////////////////////////////////////////////////////////
/// @brief The noise-limited stall rule requires worsening variance; a noisy physical mean alone is insufficient.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ConvergedPhysicalNoiseLimitedVarianceMustWorsenToStall) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  const auto noiseFile = CreateStandardAdaptiveNoiseFile("test_physical_noisy_batches.json");
  for (const double nextVariance : {1.0, 7.0}) {
    Experiment experiment(
        "Memory(+Z|+Z)",
        noiseFile,
        {1e-4, 1e-2, 3},
        DEFAULT_PHYSICAL_METRIC,
        "None",
        {"Native"},
        "StabilizerState",
        false);
    experiment.UpdateNoiseParameter(experiment.GetNoiseParameters().front(), 3);
    const auto paths = experiment.GetExperimentPaths();
    ASSERT_FALSE(paths.empty());
    const auto decoder = paths.begin()->first;
    AssignBatchStatistics(
        experiment,
        decoder,
        "Memory(+Z|+Z)",
        {MakeNisBatchTotals(1000.0, 0.5, 1.0), MakeNisBatchTotals(1000.0, 0.5, nextVariance)});
    const auto [finished, stats] = experiment.Converged(0.1, 99.0, {"NIS"});
    EXPECT_EQ(finished, nextVariance > 1.0);
    EXPECT_EQ(ProgressStatsFor(stats, decoder, "Memory(+Z|+Z)").at("Status"), (nextVariance > 1.0) ? 3.0 : 0.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Batch-stability fallback marks a stratum stable when mean and variance stop moving.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ConvergedStableWhenBatchMeanAndVarianceStopChanging) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_converged_stable_batch.json",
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

  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      {1e-4, 1e-2, 3},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false);

  const auto noiseParameters = experiment.GetNoiseParameters();
  ASSERT_FALSE(noiseParameters.empty());
  experiment.UpdateNoiseParameter(noiseParameters.front(), 1);

  const auto experimentPaths = experiment.GetExperimentPaths();
  ASSERT_FALSE(experimentPaths.empty());
  const std::string& decoder = experimentPaths.begin()->first;
  const std::string circuitConfig = "Memory(+Z|+Z)";
  AssignBatchStatistics(
      experiment,
      decoder,
      circuitConfig,
      {
          MakeNisBatchTotals(1000.0, 0.5, 1.0),
          MakeNisBatchTotals(1000.0, 0.5, 1.0),
      });

  const auto [converged, convergeStats] = experiment.Converged(0.6, 99.0, {"NIS"});
  EXPECT_TRUE(converged);
  const auto& progressStats = ProgressStatsFor(convergeStats, decoder, circuitConfig);
  EXPECT_EQ(progressStats.at("Status"), 2.0);
}

////////////////////////////////////////////////////////////
/// @brief Convergence keeps sampling when the NIS weight sum is zero.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ConvergedZeroWeightSumNotConverged) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_converged_zero_weight.json",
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

  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)", noiseFile, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", {"Native"}, "StabilizerState", false);

  const auto noiseParameters = experiment.GetNoiseParameters();
  ASSERT_FALSE(noiseParameters.empty());
  experiment.UpdateNoiseParameter(noiseParameters.front(), 1);

  const auto experimentPaths = experiment.GetExperimentPaths();
  ASSERT_FALSE(experimentPaths.empty());
  const std::string& decoder = experimentPaths.begin()->first;
  AssignBatchStatistics(experiment, decoder, "Memory(+Z|+Z)", {MakeNisBatchTotals(0.0, 0.0, 0.0)});
  const auto [converged, convergeStats] = experiment.Converged(0.1, 99.0, {"NIS"});
  EXPECT_FALSE(converged);
  (void)(convergeStats);
}

////////////////////////////////////////////////////////////
/// @brief Selects nonideal strata in descending probability order until the requested conditional mass is reached.
///
/// @param faultDistribution Fault-count/probability pairs.
/// @param minimumNonIdealFaultCount First stratum outside the known-ideal range.
/// @param confidenceLevel Confidence percentage (for example, 99).
/// @return Selected fault counts; empty if the nonideal mass is zero.
////////////////////////////////////////////////////////////
static std::set<std::size_t> TestExperimentExpectedMassThresholdFaultCounts(
    const std::vector<std::pair<std::size_t, double>>& faultDistribution,
    const std::size_t minimumNonIdealFaultCount,
    const double confidenceLevel) {
  std::set<std::size_t> faultCounts;
  auto sortedByMass = faultDistribution;
  std::sort(sortedByMass.begin(), sortedByMass.end(), [](const auto& left, const auto& right) {
    if (left.second == right.second) {
      return left.first < right.first;
    }
    return left.second > right.second;
  });
  double nonIdealMass = 0.0;
  for (const auto& [faultCount, probability] : sortedByMass) {
    if (faultCount >= minimumNonIdealFaultCount) {
      nonIdealMass += probability;
    }
  }
  if (!(nonIdealMass > 0.0)) {
    return faultCounts;
  }

  double massCoverage = 0.0;
  const double massThreshold = std::clamp(confidenceLevel / 100.0, 0.0, 1.0);
  for (const auto& [faultCount, probability] : sortedByMass) {
    if (faultCount < minimumNonIdealFaultCount) {
      continue;
    }
    faultCounts.insert(faultCount);
    massCoverage += probability / nonIdealMass;
    if (massCoverage >= massThreshold) {
      break;
    }
  }
  return faultCounts;
}

////////////////////////////////////////////////////////////
/// @brief Measures the selected probability mass conditional on nonideal strata.
///
/// @param faultDistribution Fault-count/probability pairs.
/// @param faultCounts Selected fault-count strata.
/// @param minimumNonIdealFaultCount First stratum outside the known-ideal range.
/// @return Selected mass divided by nonideal mass, or zero when the denominator is zero.
////////////////////////////////////////////////////////////
static double TestExperimentConditionalMassCoverage(
    const std::vector<std::pair<std::size_t, double>>& faultDistribution,
    const std::set<std::size_t>& faultCounts,
    const std::size_t minimumNonIdealFaultCount) {
  double nonIdealMass = 0.0;
  double selectedMass = 0.0;
  for (const auto& [faultCount, probability] : faultDistribution) {
    if (faultCount < minimumNonIdealFaultCount) {
      continue;
    }
    nonIdealMass += probability;
    if (faultCounts.contains(faultCount)) {
      selectedMass += probability;
    }
  }
  return (nonIdealMass > 0.0) ? selectedMass / nonIdealMass : 0.0;
}

////////////////////////////////////////////////////////////
/// @brief Finds the highest-mass unsampled nonideal stratum, breaking ties by smaller k.
///
/// @param faultDistribution Fault-count/probability pairs.
/// @param sampledFaultCounts Strata already sampled.
/// @param minimumNonIdealFaultCount First stratum outside the known-ideal range.
/// @return Found flag and fault count; {false, 0} when none remains.
////////////////////////////////////////////////////////////
static std::pair<bool, std::size_t> TestExperimentFirstMissingNonIdealFaultCountByMass(
    const std::vector<std::pair<std::size_t, double>>& faultDistribution,
    const std::set<std::size_t>& sampledFaultCounts,
    const std::size_t minimumNonIdealFaultCount) {
  auto sortedByMass = faultDistribution;
  std::sort(sortedByMass.begin(), sortedByMass.end(), [](const auto& left, const auto& right) {
    if (left.second == right.second) {
      return left.first < right.first;
    }
    return left.second > right.second;
  });
  for (const auto& [faultCount, probability] : sortedByMass) {
    (void)(probability);
    if (faultCount >= minimumNonIdealFaultCount && !sampledFaultCounts.contains(faultCount)) {
      return {true, faultCount};
    }
  }
  return {false, 0};
}

////////////////////////////////////////////////////////////
/// @brief Interpolate mode does not halve max k when the endpoint is pinned flat.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesSkipsHalvingWhenMaxEndpointPinned) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_skip_max_halving.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      true,
      false);

  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;

  std::size_t kHigh = experiment.GetFaultLocationCount();
  if (kHigh < 5) {
    kHigh = 5;
  }
  ASSERT_GT(kHigh, 2);
  const std::size_t midHigh = (1 + kHigh) / 2;

  SeedConvergedEndpointsForHalvingTest(experiment, NATIVE_DECODER_IDENTIFIER, circuitConfig, kHigh);

  const auto nextCounts = experiment.AdaptiveSamples(95.0, 0.1);
  EXPECT_FALSE(nextCounts.contains(midHigh));
}

////////////////////////////////////////////////////////////
/// @brief Max-k plateau disables halving but still allows low-side doubling.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesDoublesLowKWhenMaxEndpointPlateau) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_double_with_max_plateau.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      true,
      false);

  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;
  const double circuitIdeal = circuitIdeals.at(circuitConfig);

  std::size_t kHigh = experiment.GetFaultLocationCount();
  if (kHigh < 5) {
    kHigh = 5;
  }
  ASSERT_GT(kHigh, 2);
  const std::size_t midHigh = (1 + kHigh) / 2;

  SeedInterpolateAdaptiveSearchState(
      experiment,
      NATIVE_DECODER_IDENTIFIER,
      circuitConfig,
      {{1, {circuitIdeal, 1e-8}}, {kHigh, {0.5, 1e-8}}},
      kHigh,
      0.5);

  const auto nextCounts = experiment.AdaptiveSamples(95.0, 0.1);
  EXPECT_TRUE(nextCounts.contains(2));
  EXPECT_FALSE(nextCounts.contains(midHigh));
}

////////////////////////////////////////////////////////////
/// @brief Adaptive sampling requests the union of the fault counts each estimator asks for.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesUnionsEstimatorSpecificRequests) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_adaptive_estimator_union.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": true,
    "measurement": true
  },
  "physicalNoise": [
    { "gateType": "I", "channel": "Depolarizing(X:1|Y:1|Z:1)", "channelInfidelity": 1.0 }
  ]
})json");
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      {1e-4, 1e-2, 3},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      true,
      false);
  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;
  const double circuitIdeal = circuitIdeals.begin()->second;
  const std::size_t kHigh = std::max<std::size_t>(7, experiment.GetFaultLocationCount());
  const auto faultData =
      std::map<std::size_t, std::tuple<double, double>>{{1, {circuitIdeal, 1e-8}}, {kHigh, {0.5, 1e-8}}};
  SeedInterpolateAdaptiveSearchState(experiment, NATIVE_DECODER_IDENTIFIER, circuitConfig, faultData, kHigh, 0.5);

  SeedEstimatorPendingFaultCount(experiment, "RIS", "NIS", NATIVE_DECODER_IDENTIFIER, circuitConfig, faultData, 3);

  const auto nextCounts = experiment.AdaptiveSamples(95.0, 0.1);
  EXPECT_TRUE(nextCounts.contains(2));
  EXPECT_TRUE(nextCounts.contains(3));
}

////////////////////////////////////////////////////////////
/// @brief Adaptive search doubles low k when its confidence interval (CI) excludes the explicitly seeded
///        assumed anchor.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesDoublesLowKWhenHighVarianceEndpointDoesNotMatch) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_double_with_high_variance_endpoint.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      true,
      false);

  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;

  constexpr std::size_t kLow = 2;
  constexpr std::size_t kHigh = 16;
  SeedInterpolateAdaptiveSearchState(
      experiment,
      NATIVE_DECODER_IDENTIFIER,
      circuitConfig,
      {{kLow, {0.95, 1e-6}}, {kHigh, {2.0, 1000.0}}},
      kHigh,
      2.0,
      false,
      kLow,
      true);

  const auto nextCounts = experiment.AdaptiveSamples(95.0, 0.1);
  EXPECT_TRUE(nextCounts.contains(4));
}

////////////////////////////////////////////////////////////
/// @brief Low-k informative stratum still doubles when mean differs from k_max anchor.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesDoublesWhenInformativeLowKDiffersFromAnchor) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_double_informative_low_k.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      true,
      false);

  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;

  const std::size_t kHigh = experiment.GetFaultLocationCount();
  ASSERT_GT(kHigh, 2);

  SeedInterpolateAdaptiveSearchState(
      experiment, NATIVE_DECODER_IDENTIFIER, circuitConfig, {{1, {0.7, 1e-6}}, {kHigh, {0.5, 1e-8}}}, kHigh, 0.5);

  const auto nextCounts = experiment.AdaptiveSamples(95.0, 0.1);
  EXPECT_TRUE(nextCounts.contains(2));
}

////////////////////////////////////////////////////////////
/// @brief A low-k stratum that matches the k_max anchor within its estimator uncertainty requires the observed-stratum
///        minimum before stopping; the endpoints are not resampled.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesRequiresObservedMinimumDespiteAnchorUncertainty) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_anchor_vs_batch_threshold.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      true,
      false);

  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;

  const std::size_t kHigh = experiment.GetFaultLocationCount();
  ASSERT_GT(kHigh, 2);

  SeedInterpolateAdaptiveSearchState(
      experiment, NATIVE_DECODER_IDENTIFIER, circuitConfig, {{1, {0.62, 0.01}}, {kHigh, {0.5, 1e-8}}}, kHigh, 0.5);

  const auto nextCounts = experiment.AdaptiveSamples(95.0, 0.1);
  EXPECT_FALSE(nextCounts.empty());
  for (const auto k : nextCounts) {
    EXPECT_NE(k, 1U);
    EXPECT_NE(k, kHigh);
  }
  EXPECT_EQ(experiment.AdaptiveSamples(95.0, 0.1), nextCounts);
}

////////////////////////////////////////////////////////////
/// @brief Matching endpoints require a small observed minimum, including zero-variance plateaus.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesRequiresObservedMinimumDespiteEndpointPlateau) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_flat_endpoint_plateau.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      true,
      false);

  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;

  std::size_t kHigh = experiment.GetFaultLocationCount();
  if (kHigh < 5) {
    kHigh = 5;
  }
  ASSERT_GT(kHigh, 2);

  SeedInterpolateAdaptiveSearchState(
      experiment, NATIVE_DECODER_IDENTIFIER, circuitConfig, {{1, {0.0, 1e-8}}, {kHigh, {0.0, 1e-8}}}, kHigh, 0.0);

  const auto nextCounts = experiment.AdaptiveSamples(95.0, 0.1);
  EXPECT_FALSE(nextCounts.empty());
  for (const auto k : nextCounts) {
    EXPECT_NE(k, 1U);
    EXPECT_NE(k, kHigh);
  }
  EXPECT_EQ(experiment.AdaptiveSamples(95.0, 0.1), nextCounts);
}

////////////////////////////////////////////////////////////
/// @brief The measured sharp Clifford Noise Reduction (CliNR)-like curve stops after its transition, leaving later k
///        bins unsampled.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesSharpObservedCurveDoesNotFillFlatTail) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  const auto noiseFile = CreateStandardAdaptiveNoiseFile("test_sharp_observed_curve.json");
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      {1e-4, 1e-2, 3},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      true,
      true,
      1,
      20);
  const auto config = CircuitIdealObservableExpectation(experiment).begin()->first;
  const std::map<std::size_t, std::tuple<double, double>> observations = {
      {1, {0.1633333333, 0.0004555185}},
      {2, {0.0325, 0.000078609375}},
      {3, {0.0, 0.0}},
      {4, {0.0050125313, 0.000012499764}},
      {20, {0.0, 0.0}}};
  std::map<std::size_t, std::tuple<double, double>> data = {{1, observations.at(1)}, {20, observations.at(20)}};
  SeedInterpolateAdaptiveSearchState(experiment, NATIVE_DECODER_IDENTIFIER, config, data, 20, 0.0);
  for (const auto expected : {2U, 4U, 3U}) {
    const auto next = experiment.AdaptiveSamples(99.0, 0.5);
    ASSERT_EQ(next, std::set<std::size_t>({expected}));
    data[expected] = observations.at(expected);
    AssignConvergedFaultData(experiment, "NIS", NATIVE_DECODER_IDENTIFIER, config, data);
  }
  EXPECT_TRUE(experiment.AdaptiveSamples(99.0, 0.5).empty());
  EXPECT_EQ(data.size(), 5U);
}

////////////////////////////////////////////////////////////
/// @brief Normal stopping counts four measured strata even when the tail has exactly zero variance.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesZeroVarianceFloorAndExhaustion) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  const auto noiseFile = CreateStandardAdaptiveNoiseFile("test_observed_floor.json");
  for (const auto high : {3U, 20U}) {
    Experiment experiment(
        "Memory(+Z|+Z)",
        noiseFile,
        {1e-4, 1e-2, 3},
        DEFAULT_PHYSICAL_METRIC,
        "None",
        {"Native"},
        "StabilizerState",
        false,
        true,
        0.85,
        true,
        true,
        1,
        high);
    const auto config = CircuitIdealObservableExpectation(experiment).begin()->first;
    std::map<std::size_t, std::tuple<double, double>> data = {{1, {0.0, 0.0}}, {high, {0.0, 0.0}}};
    SeedInterpolateAdaptiveSearchState(experiment, NATIVE_DECODER_IDENTIFIER, config, data, high, 0.0);
    for (std::size_t k = 2; data.size() < std::min<std::size_t>(4, high); ++k) {
      EXPECT_EQ(experiment.AdaptiveSamples(99.0, 0.1), std::set<std::size_t>({k}));
      data[k] = {0.0, 0.0};
      AssignConvergedFaultData(experiment, "NIS", NATIVE_DECODER_IDENTIFIER, config, data);
    }
    EXPECT_TRUE(experiment.AdaptiveSamples(99.0, 0.1).empty());
  }
}

////////////////////////////////////////////////////////////
/// @brief Strata that are all exactly ideal still need the observed-stratum minimum.
///
/// An ideal maximum endpoint can come from faults that cancel at every location, so it does not show that the
/// interior strata are ideal.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesIdealEndpointsStillRequireObservedMinimum) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  const auto noiseFile = CreateStandardAdaptiveNoiseFile("test_ideal_endpoints.json");
  const std::size_t high = 20;
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      {1e-4, 1e-2, 3},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      true,
      true,
      1,
      high);
  const auto [config, ideal] = *CircuitIdealObservableExpectation(experiment).begin();
  std::map<std::size_t, std::tuple<double, double>> data = {{1, {ideal, 0.0}}, {high, {ideal, 0.0}}};
  SeedInterpolateAdaptiveSearchState(experiment, NATIVE_DECODER_IDENTIFIER, config, data, high, ideal);
  for (std::size_t k = 2; data.size() < 4; ++k) {
    EXPECT_EQ(experiment.AdaptiveSamples(99.0, 0.1), std::set<std::size_t>({k}));
    data[k] = {ideal, 0.0};
    AssignConvergedFaultData(experiment, "NIS", NATIVE_DECODER_IDENTIFIER, config, data);
  }
  EXPECT_TRUE(experiment.AdaptiveSamples(99.0, 0.1).empty());
}

////////////////////////////////////////////////////////////
/// @brief A changed set of noisy locations computes its own fault-count distribution.
///
/// File localizations are identified by file name, so rewriting the file with another strength multiplier keeps
/// every cache identifier the same while the noisy locations change.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, FaultDistributionCacheFollowsNoisyLocations) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  const auto Distribution = [this](double idleInfidelity) {
    const auto noiseFile = CreateNoiseFile(
        "test_fault_distribution_cache.json",
        std::string(R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {"gates": "ALL", "initialization": true, "measurement": true},
  "physicalNoise": [
    { "gateType": "I", "channel": "Depolarizing(X:1|Y:1|Z:1)", "channelInfidelity": )json") +
            std::to_string(idleInfidelity) + R"json( }
  ]
})json");
    Experiment experiment(
        "Memory(+Z|+Z)",
        noiseFile,
        {1e-2, 1e-2, 1},
        DEFAULT_PHYSICAL_METRIC,
        "None",
        {"Native"},
        "StabilizerState",
        false,
        true,
        0.85,
        true,
        false,
        1,
        100);
    return experiment.GetFaultDistribution(experiment.GetNoiseParameters().front());
  };
  const auto first = Distribution(1.0);
  const auto second = Distribution(4.0);
  ASSERT_EQ(first.size(), second.size());
  ASSERT_GE(first.size(), 2u);
  constexpr double distinctProbabilityGap = 1e-6;
  EXPECT_GT(std::abs(first[1].second - second[1].second), distinctProbabilityGap);
  EXPECT_EQ(Distribution(1.0), first);
}

////////////////////////////////////////////////////////////
/// @brief Noisy interiors respect the observed-stratum floor before stopping.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesNoiseLimitedInteriorRespectsMinimumPerConstituent) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  const auto noiseFile = CreateStandardAdaptiveNoiseFile("test_noise_limited_interior.json");
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      {1e-4, 1e-2, 3},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      true,
      true,
      1,
      20);
  SeedInterpolateAdaptiveSearchState(
      experiment, NATIVE_DECODER_IDENTIFIER, "noisy", {{1, {0.5, 1.0}}, {20, {0.5, 0.0}}}, 20, 0.5, false, 1, true);
  EXPECT_EQ(experiment.AdaptiveSamples(99.0, 0.1), std::set<std::size_t>({2}));
  SeedInterpolateAdaptiveSearchState(
      experiment, NATIVE_DECODER_IDENTIFIER, "healthy", {{1, {0.9, 1e-6}}, {20, {0.5, 0.0}}}, 20, 0.5);
  EXPECT_EQ(experiment.AdaptiveSamples(99.0, 0.1), std::set<std::size_t>({2}));
}

////////////////////////////////////////////////////////////
/// @brief A confidence-bounded shallow tail stops before exact endpoint matching and bisection.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesStopsWhenCanonicalTailAmplitudeIsResolved) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  const std::string noiseFile = CreateStandardAdaptiveNoiseFile("test_experiment_resolved_canonical_tail.json");
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      {1e-4, 1e-2, 3},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      true,
      true,
      1,
      100,
      99.0);

  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;
  constexpr std::size_t kHigh = 100;
  const double zScore = NormalDistributionQuantile(99.0);
  const double k2Variance = std::pow(0.0086962 / zScore, 2);
  const double k4Variance = std::pow(0.0021169 / zScore, 2);
  auto faultData = std::map<std::size_t, std::tuple<double, double>>{{1, {0.289, 1e-6}}, {kHigh, {0.0008889, 1e-8}}};
  SeedInterpolateAdaptiveSearchState(experiment, NATIVE_DECODER_IDENTIFIER, circuitConfig, faultData, kHigh, 0.0);

  auto nextCounts = experiment.AdaptiveSamples(99.0, 0.1);
  EXPECT_EQ(nextCounts, std::set<std::size_t>({2}));

  faultData[2] = {0.0874286, k2Variance};
  AssignConvergedFaultData(experiment, "NIS", NATIVE_DECODER_IDENTIFIER, circuitConfig, faultData);
  nextCounts = experiment.AdaptiveSamples(99.0, 0.1);
  EXPECT_EQ(nextCounts, std::set<std::size_t>({4}));

  faultData[4] = {0.0068, k4Variance};
  AssignConvergedFaultData(experiment, "NIS", NATIVE_DECODER_IDENTIFIER, circuitConfig, faultData);
  EXPECT_TRUE(experiment.AdaptiveSamples(99.0, 0.1).empty());
  EXPECT_TRUE(experiment.AdaptiveSamples(99.0, 0.1).empty());
}

////////////////////////////////////////////////////////////
/// @brief Tail sampling continues when uncertainty crosses the plateau-amplitude budget.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesContinuesWhenCanonicalTailUncertaintyIsUnresolved) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  const std::string noiseFile = CreateStandardAdaptiveNoiseFile("test_experiment_unresolved_canonical_tail.json");
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      {1e-4, 1e-2, 3},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      true,
      true,
      1,
      100,
      99.0);

  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;
  constexpr std::size_t kHigh = 100;
  const double zScore = NormalDistributionQuantile(99.0);
  const double k2Variance = std::pow(0.002 / zScore, 2);
  SeedInterpolateAdaptiveSearchState(
      experiment,
      NATIVE_DECODER_IDENTIFIER,
      circuitConfig,
      {{1, {0.289, 1e-6}}, {2, {0.009, k2Variance}}, {kHigh, {0.0, 1e-8}}},
      kHigh,
      0.0);

  const auto nextCounts = experiment.AdaptiveSamples(99.0, 0.1);
  EXPECT_EQ(nextCounts, std::set<std::size_t>({4}));
}

////////////////////////////////////////////////////////////
/// @brief Bisection schedules midpoint after doubling finds a match bracket.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesBisectsBetweenMatchAndNonMatch) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_bisect_bracket.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      true,
      false);

  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;

  const int kHigh = 8;
  SeedInterpolateAdaptiveSearchState(
      experiment,
      NATIVE_DECODER_IDENTIFIER,
      circuitConfig,
      {{1, {0.3, 1e-6}}, {2, {0.4, 1e-6}}, {4, {0.46, 1e-6}}, {kHigh, {0.5, 1e-8}}},
      kHigh,
      0.5);

  const auto nextCounts = experiment.AdaptiveSamples(95.0, 0.1);
  EXPECT_TRUE(nextCounts.contains(3));
}

////////////////////////////////////////////////////////////
/// @brief A stopped curve does not suppress another curve's high-variance endpoint request.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesUnionsHighVarianceRequestWithStoppedCurve) {
  const std::string noiseFile =
      CreateStandardAdaptiveNoiseFile("test_experiment_adaptive_union_high_variance_stopped.json");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      true,
      false);

  constexpr int kLow = 2;
  constexpr int kHigh = 16;
  SeedInterpolateAdaptiveSearchState(
      experiment,
      NATIVE_DECODER_IDENTIFIER,
      "curve_a",
      {{kLow, {0.95, 1e-6}}, {kHigh, {2.0, 1000.0}}},
      kHigh,
      2.0,
      false,
      kLow,
      true);
  SeedInterpolateAdaptiveSearchState(
      experiment,
      NATIVE_DECODER_IDENTIFIER,
      "curve_b",
      {{kLow, {0.5, 1e-8}}, {kHigh, {0.5, 1e-8}}},
      kHigh,
      0.5,
      true,
      kLow,
      false,
      true);

  const auto nextCounts = experiment.AdaptiveSamples(95.0, 0.1);
  EXPECT_EQ(nextCounts, std::set<std::size_t>({4}));
}

////////////////////////////////////////////////////////////
/// @brief One curve reaching its anchor does not stop another curve that still differs.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesContinuesForNonMatchingCurveWhenAnotherMatches) {
  const std::string noiseFile =
      CreateStandardAdaptiveNoiseFile("test_experiment_adaptive_union_matching_and_nonmatching.json");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      true,
      false);

  constexpr std::size_t kLow = 2;
  constexpr std::size_t kHigh = 16;
  SeedInterpolateAdaptiveSearchState(
      experiment,
      NATIVE_DECODER_IDENTIFIER,
      "curve_a",
      {{kLow, {0.5, 1e-8}}, {kHigh, {0.5, 1e-8}}},
      kHigh,
      0.5,
      true,
      kLow);
  SeedInterpolateAdaptiveSearchState(
      experiment,
      NATIVE_DECODER_IDENTIFIER,
      "curve_b",
      {{kLow, {0.7, 1e-6}}, {kHigh, {0.5, 1e-8}}},
      kHigh,
      0.5,
      true,
      kLow);

  const auto nextCounts = experiment.AdaptiveSamples(95.0, 0.1);
  EXPECT_EQ(nextCounts, std::set<std::size_t>({3, 4}));
}

////////////////////////////////////////////////////////////
/// @brief Different per-curve doubling requests are returned as a shared union.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesUnionsDifferentCurveRequests) {
  const std::string noiseFile =
      CreateStandardAdaptiveNoiseFile("test_experiment_adaptive_union_different_requests.json");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      true,
      false);

  constexpr std::size_t kLow = 2;
  constexpr std::size_t kHigh = 16;
  SeedInterpolateAdaptiveSearchState(
      experiment,
      NATIVE_DECODER_IDENTIFIER,
      "curve_a",
      {{kLow, {0.8, 1e-6}}, {kHigh, {0.5, 1e-8}}},
      kHigh,
      0.5,
      true,
      kLow);
  SeedInterpolateAdaptiveSearchState(
      experiment,
      NATIVE_DECODER_IDENTIFIER,
      "curve_b",
      {{kLow, {0.8, 1e-6}}, {4, {0.7, 1e-6}}, {kHigh, {0.5, 1e-8}}},
      kHigh,
      0.5,
      true,
      kLow);

  const auto nextCounts = experiment.AdaptiveSamples(95.0, 0.1);
  EXPECT_EQ(nextCounts, std::set<std::size_t>({4, 8}));
}

////////////////////////////////////////////////////////////
/// @brief Fixed fault-count range returns inclusive bounds.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, FaultCountRangeModeReturnsInclusiveRange) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_fault_count_range.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      false,
      true,
      2,
      100,
      95.0);

  const std::size_t locationCount = experiment.GetFaultLocationCount();
  ASSERT_GE(locationCount, 3);
  const std::size_t rangeMax = std::min(std::size_t{4}, locationCount);

  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto relevantFaultCounts = experiment.GetRelevantFaultCounts(noiseParameter);
  for (std::size_t faultCount = 2; faultCount <= rangeMax; ++faultCount) {
    EXPECT_TRUE(relevantFaultCounts.contains(faultCount)) << "missing k=" << faultCount;
  }
  EXPECT_FALSE(relevantFaultCounts.contains(1));
  EXPECT_TRUE(experiment.AdaptiveSamples(95.0, 0.1).empty());
}

////////////////////////////////////////////////////////////
/// @brief Range + interpolate seeds only the endpoints.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, InterpolateFaultCountRangeUsesEndpointsOnly) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_interpolate_fault_count_range.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      true,
      true,
      2,
      100,
      95.0);

  const std::size_t locationCount = experiment.GetFaultLocationCount();
  ASSERT_GE(locationCount, 3);
  const std::size_t kLow = 2;
  const std::size_t kHigh = std::min(std::size_t{100}, locationCount);

  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto relevantFaultCounts = experiment.GetRelevantFaultCounts(noiseParameter);
  ASSERT_EQ(relevantFaultCounts.size(), 2u);
  EXPECT_TRUE(relevantFaultCounts.contains(kLow));
  EXPECT_TRUE(relevantFaultCounts.contains(kHigh));
  if (kHigh > kLow + 1) {
    EXPECT_FALSE(relevantFaultCounts.contains(kLow + 1));
  }
}

////////////////////////////////////////////////////////////
/// @brief An interpolating fault-count window with nothing to sample (MaxFaultCount = 0, or MinFaultCount above the
///        circuit's fault locations) is rejected by GetRelevantFaultCounts and UpdateNoiseParameter with a message
///        naming both settings and the fault-location count.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, InterpolateFaultCountRangeRejectsEmptyWindow) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_interpolate_empty_fault_count_range.json",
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
  const std::size_t aboveLocations = 1000000;
  for (const auto& [minimum, maximum] :
       std::vector<std::pair<std::size_t, std::size_t>>{{2, 0}, {aboveLocations, aboveLocations + 1}}) {
    SCOPED_TRACE(std::to_string(minimum) + " to " + std::to_string(maximum));
    Experiment experiment(
        "Memory(+Z|+Z)",
        noiseFile,
        {1e-4, 1e-2, 3},
        DEFAULT_PHYSICAL_METRIC,
        "None",
        {"Native"},
        "StabilizerState",
        false,
        false,
        0.85,
        true,
        true,
        minimum,
        maximum,
        95.0);
    const std::size_t locationCount = experiment.GetFaultLocationCount();
    ASSERT_GT(locationCount, 0U);
    ASSERT_LT(locationCount, aboveLocations);
    const double noiseParameter = 1e-3;
    try {
      (void)experiment.GetRelevantFaultCounts(noiseParameter);
      ADD_FAILURE() << "An empty fault-count window was accepted.";
    } catch (const std::invalid_argument& error) {
      const std::string message = error.what();
      EXPECT_NE(message.find("MinFaultCount = " + std::to_string(minimum)), std::string::npos) << message;
      EXPECT_NE(message.find("MaxFaultCount = " + std::to_string(maximum)), std::string::npos) << message;
      EXPECT_NE(message.find(std::to_string(locationCount) + " fault locations"), std::string::npos) << message;
    }
    EXPECT_THROW(experiment.UpdateNoiseParameter(noiseParameter, minimum), std::invalid_argument);
  }
}

////////////////////////////////////////////////////////////
/// @brief Interpolation starts at k = 1 in quick simulation too: strata within the code-distance guarantee are sampled.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, QuickSimulationSamplesGuaranteedStrata) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_quick_distance_low_k.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment normalExperiment(
      "Memory(+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|1)",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      true,
      false);
  Experiment quickExperiment(
      "Memory(+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|1)",
      {"Native"},
      "StabilizerState",
      true,
      true,
      0.85,
      true,
      false);
  Experiment quickNoneExperiment(
      "Memory(+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      true,
      true,
      0.85,
      true,
      false);

  ASSERT_GT(quickExperiment.GetFaultLocationCount(), 2);

  const auto normalCounts = normalExperiment.GetRelevantFaultCounts(normalExperiment.GetNoiseParameters().front());
  const auto quickCounts = quickExperiment.GetRelevantFaultCounts(quickExperiment.GetNoiseParameters().front());
  const auto quickNoneCounts =
      quickNoneExperiment.GetRelevantFaultCounts(quickNoneExperiment.GetNoiseParameters().front());

  EXPECT_TRUE(normalCounts.contains(1));
  EXPECT_TRUE(quickCounts.contains(1)) << "the t = 1 guarantee is verified, not assumed";
  EXPECT_TRUE(quickNoneCounts.contains(1));
}

////////////////////////////////////////////////////////////
/// @brief Decoder capability gates code-order fitting and ideal low-fault handling independently.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, DecoderCapabilityControlsLogicalOrderAndQuickIdealRegion) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  const std::string noiseFile = CreateStandardAdaptiveNoiseFile("test_experiment_decoder_distance_capability.json");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment normalExperiment(
      "Memory(+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|1)",
      {"Native"},
      "StabilizerState",
      false);
  Experiment quickExperiment(
      "Memory(+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|1)",
      {"Native"},
      "StabilizerState",
      true);
  Experiment quickNoneExperiment(
      "Memory(+Z)", noiseFile, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", {"Native"}, "StabilizerState", true);

  EXPECT_EQ(GetLogicalSuppressionOrder(normalExperiment, "Native"), 2u);
  EXPECT_EQ(GetLogicalSuppressionOrder(quickExperiment, NATIVE_DECODER_IDENTIFIER), 2u);
  EXPECT_EQ(GetLogicalSuppressionOrder(quickNoneExperiment, NATIVE_DECODER_IDENTIFIER), 0u);
  EXPECT_EQ(GetExecutionIdealFaultCount(normalExperiment), 0u);
  EXPECT_EQ(GetExecutionIdealFaultCount(quickExperiment), 0u) << "quick simulation samples the guaranteed strata";
  EXPECT_EQ(GetExecutionIdealFaultCount(quickNoneExperiment), 0u);

  std::map<std::size_t, std::tuple<double, double>> data;
  for (std::size_t k : {2, 3, 5, 8, 12, 20, 40}) {
    data[k] = {TestExperimentBoundedMemoryFidelity(k, 6.0, 2.0), 1e-5};
  }
  data[1000] = {0.5, 0.0};
  const auto context = CircuitIdealObservableExpectation(normalExperiment).begin()->first;
  const auto normalFit = normalExperiment.ModelData(data, 99, context, "Native", {}, {}, {1000, true});
  const auto quickFit = quickExperiment.ModelData(data, 99, context, "Native", {}, {}, {1000, true});
  EXPECT_EQ(std::get<1>(normalFit), std::get<1>(quickFit));
}

////////////////////////////////////////////////////////////
/// @brief The weak-noise scaling exponent is structural: about 1/2 for unitary rotations, 1 for depolarizing.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, WeakNoiseScalingExponentIsStructural) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  for (const auto& [noise, expected] :
       std::vector<std::pair<std::string, double>>{{"Unitary(Z)[GateLevel]", 0.5}, {"Depolarizing[GateLevel]", 1.0}}) {
    SCOPED_TRACE(noise);
    Experiment experiment(
        "Memory(+Z)",
        noise,
        {1e-3, 1e-1, 3},
        DEFAULT_PHYSICAL_METRIC,
        "SteaneCode(1|3)",
        {"Native"},
        "StabilizerState",
        true);
    constexpr double exponentTolerance = 0.02;
    EXPECT_NEAR(experiment.GetWeakNoiseFaultProbabilityScalingExponent(), expected, exponentTolerance);
  }
}

////////////////////////////////////////////////////////////
/// @brief Mass-threshold seeding matches conditional non-ideal P(k) coverage.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, MassThresholdFaultCountsMatchDistribution) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_mass_threshold.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      false,
      false,
      1,
      100,
      95.0);

  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto relevantFaultCounts = experiment.GetRelevantFaultCounts(noiseParameter);
  std::set<std::size_t> expectedFaultCounts;
  for (const double target : experiment.GetChannelInfidelityList(noiseParameter)) {
    const auto distribution = experiment.GetFaultDistribution(target);
    const auto counts = TestExperimentExpectedMassThresholdFaultCounts(distribution, 1, 95.0);
    expectedFaultCounts.insert(counts.begin(), counts.end());
    EXPECT_GE(TestExperimentConditionalMassCoverage(distribution, relevantFaultCounts, 1), 0.95);
  }
  EXPECT_EQ(relevantFaultCounts, expectedFaultCounts);
  EXPECT_FALSE(relevantFaultCounts.contains(0));
}

////////////////////////////////////////////////////////////
/// @brief Quick error correction code (ECC) mass mode normalizes over every positive fault count: guaranteed strata
///        are sampled to verify them.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, MassThresholdQuickErrorCorrectionSamplesGuaranteedFaultCounts) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_quick_mass_threshold.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|1)",
      {"Native"},
      "StabilizerState",
      true,
      true,
      0.85,
      false,
      false,
      1,
      100,
      95.0);

  const double noiseParameter = experiment.GetNoiseParameters().front();
  const int minimumNonIdealFaultCount = 1;
  const auto relevantFaultCounts = experiment.GetRelevantFaultCounts(noiseParameter);
  std::set<std::size_t> expectedFaultCounts;
  for (const double target : experiment.GetChannelInfidelityList(noiseParameter)) {
    const auto distribution = experiment.GetFaultDistribution(target);
    const auto counts = TestExperimentExpectedMassThresholdFaultCounts(distribution, minimumNonIdealFaultCount, 95.0);
    expectedFaultCounts.insert(counts.begin(), counts.end());
    EXPECT_GE(
        TestExperimentConditionalMassCoverage(distribution, relevantFaultCounts, minimumNonIdealFaultCount), 0.95);
  }
  EXPECT_EQ(relevantFaultCounts, expectedFaultCounts);
  EXPECT_FALSE(relevantFaultCounts.contains(0));
}

////////////////////////////////////////////////////////////
/// @brief Adaptive mass mode schedules another stratum when only one k is available.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesContinuesAfterSingleMassSeed) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_adaptive_mass_single_seed.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      false,
      false,
      1,
      100,
      95.0);

  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;
  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto faultDistribution = experiment.GetFaultDistribution(noiseParameter);
  const auto initialFaultCounts = experiment.GetRelevantFaultCounts(noiseParameter);
  ASSERT_FALSE(initialFaultCounts.empty());
  ASSERT_EQ(initialFaultCounts.size(), 1u);
  const std::size_t currentFaultCount = *initialFaultCounts.rbegin();
  const auto [hasExpectedNextFaultCount, expectedNextFaultCount] =
      TestExperimentFirstMissingNonIdealFaultCountByMass(faultDistribution, initialFaultCounts, 1);
  ASSERT_TRUE(hasExpectedNextFaultCount);

  experiment.UpdateNoiseParameter(noiseParameter, currentFaultCount);
  SeedMassModeConvergedFaultCounts(experiment, NATIVE_DECODER_IDENTIFIER, circuitConfig, initialFaultCounts);

  const auto nextFaultCounts = experiment.AdaptiveSamples(95.0, 0.1);
  ASSERT_EQ(nextFaultCounts.size(), 1u);
  EXPECT_TRUE(nextFaultCounts.contains(expectedNextFaultCount));
}

////////////////////////////////////////////////////////////
/// @brief Adaptive mass mode stops when the newest k does not meaningfully change the fit.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesStopsWhenNewestFaultCountBarelyChangesMean) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_adaptive_mass_stable.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      false,
      false,
      1,
      100,
      95.0);

  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;
  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto faultDistribution = experiment.GetFaultDistribution(noiseParameter);
  const auto [hasFirstFaultCount, firstFaultCount] =
      TestExperimentFirstMissingNonIdealFaultCountByMass(faultDistribution, {}, 1);
  ASSERT_TRUE(hasFirstFaultCount);
  const auto [hasSecondFaultCount, secondFaultCount] =
      TestExperimentFirstMissingNonIdealFaultCountByMass(faultDistribution, {firstFaultCount}, 1);
  ASSERT_TRUE(hasSecondFaultCount);

  experiment.UpdateNoiseParameter(noiseParameter, secondFaultCount);
  SeedMassModeConvergedFaultCounts(
      experiment, NATIVE_DECODER_IDENTIFIER, circuitConfig, {firstFaultCount, secondFaultCount});

  EXPECT_TRUE(experiment.AdaptiveSamples(95.0, 10.0).empty());
}

////////////////////////////////////////////////////////////
/// @brief Adaptive mass mode schedules the next k when the fit change is meaningful.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesReturnsNextFaultCountAfterMeaningfulChange) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_adaptive_mass_meaningful.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      false,
      false,
      1,
      100,
      95.0);

  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;
  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto faultDistribution = experiment.GetFaultDistribution(noiseParameter);
  const auto [hasFirstFaultCount, firstFaultCount] =
      TestExperimentFirstMissingNonIdealFaultCountByMass(faultDistribution, {}, 1);
  ASSERT_TRUE(hasFirstFaultCount);
  const auto [hasSecondFaultCount, secondFaultCount] =
      TestExperimentFirstMissingNonIdealFaultCountByMass(faultDistribution, {firstFaultCount}, 1);
  ASSERT_TRUE(hasSecondFaultCount);
  const auto [hasExpectedNextFaultCount, expectedNextFaultCount] =
      TestExperimentFirstMissingNonIdealFaultCountByMass(faultDistribution, {firstFaultCount, secondFaultCount}, 1);
  ASSERT_TRUE(hasExpectedNextFaultCount);

  experiment.UpdateNoiseParameter(noiseParameter, secondFaultCount);
  SeedMassModeConvergedFaultCounts(
      experiment, NATIVE_DECODER_IDENTIFIER, circuitConfig, {firstFaultCount, secondFaultCount});

  const auto stratumDirectory =
      DATA_PATH /
      Experiment::GetExperimentPath(
          circuitConfig, "None", noiseFile, DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native") /
      ToScientificString(noiseParameter);
  std::filesystem::create_directories(stratumDirectory);
  for (const auto faultCount : {firstFaultCount, secondFaultCount}) {
    WriteExperimentStatsToFile(
        stratumDirectory / (std::to_string(faultCount) + "_cumulative_stats.bin"),
        {187500.0, 187500.0, 140625.0, 140625.0, 140625.0, 187500.0, 140625.0, 187500.0});
  }
  const auto nextFaultCounts = experiment.AdaptiveSamples(95.0, 0.0);
  ASSERT_EQ(nextFaultCounts.size(), 1u);
  EXPECT_TRUE(nextFaultCounts.contains(expectedNextFaultCount));
}

////////////////////////////////////////////////////////////
/// @brief Quick ECC adaptive mass mode schedules fault counts within the correction guarantee.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveSamplesQuickErrorCorrectionSamplesCorrectableFaultCounts) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_adaptive_quick_samples_correctable.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|3)",
      {"Native"},
      "StabilizerState",
      true,
      false,
      0.85,
      false,
      false,
      1,
      100,
      95.0);

  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;
  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto faultDistribution = experiment.GetFaultDistribution(noiseParameter);
  const auto [hasFirstFaultCount, firstFaultCount] =
      TestExperimentFirstMissingNonIdealFaultCountByMass(faultDistribution, {}, 2);
  ASSERT_TRUE(hasFirstFaultCount);
  ASSERT_GE(firstFaultCount, 2);
  const auto [hasExpectedNextFaultCount, expectedNextFaultCount] =
      TestExperimentFirstMissingNonIdealFaultCountByMass(faultDistribution, {firstFaultCount}, 1);
  ASSERT_TRUE(hasExpectedNextFaultCount);
  ASSERT_EQ(expectedNextFaultCount, 1u) << "k = 1 is within the t = 1 guarantee and carries the most remaining mass";

  experiment.UpdateNoiseParameter(noiseParameter, firstFaultCount);
  SeedMassModeConvergedFaultCounts(experiment, NATIVE_DECODER_IDENTIFIER, circuitConfig, {firstFaultCount});

  const auto nextFaultCounts = experiment.AdaptiveSamples(95.0, 0.1);
  ASSERT_EQ(nextFaultCounts.size(), 1u);
  EXPECT_TRUE(nextFaultCounts.contains(expectedNextFaultCount));
  EXPECT_FALSE(nextFaultCounts.contains(0));
}

////////////////////////////////////////////////////////////
/// @brief Quick range mode starts at k = 1: the guaranteed strata are sampled to verify the guarantee.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, FaultCountRangeQuickErrorCorrectionStartsAtOne) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_quick_fault_count_range.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|1)",
      {"Native"},
      "StabilizerState",
      true,
      true,
      0.85,
      false,
      true,
      0,
      4,
      95.0);

  const std::size_t locationCount = experiment.GetFaultLocationCount();
  ASSERT_GE(locationCount, 2);
  const std::size_t rangeMax = std::min(std::size_t{4}, locationCount);

  const double noiseParameter = experiment.GetNoiseParameters().front();
  const auto relevantFaultCounts = experiment.GetRelevantFaultCounts(noiseParameter);

  EXPECT_FALSE(relevantFaultCounts.contains(0));
  for (std::size_t faultCount = 1; faultCount <= rangeMax; ++faultCount) {
    EXPECT_TRUE(relevantFaultCounts.contains(faultCount)) << "missing k=" << faultCount;
  }
}

////////////////////////////////////////////////////////////
/// @brief Quick ModelData uses the ideal anchor for all correctable fault counts.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ModelDataUsesQuickCorrectableFaultCountIdealAnchor) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_model_data_quick_fault_count_ideal.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|1)",
      {"Native"},
      "StabilizerState",
      true,
      true,
      0.85,
      false,
      false,
      1,
      100,
      95.0);

  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;
  const double circuitIdeal = circuitIdeals.at(circuitConfig);

  const std::map<std::size_t, std::tuple<double, double>> faultData = {
      {2, {0.8, 1e-6}},
      {3, {0.6, 1e-6}},
      {4, {0.55, 1e-6}},
      {5, {0.525, 1e-6}},
      {10, {0.5, 1e-6}},
  };
  auto [logicalEstimatorStats, parameterCIs, fitSeries] =
      experiment.ModelData(faultData, 95.0, circuitConfig, NATIVE_DECODER_IDENTIFIER, {0, 1, 2});
  (void)(logicalEstimatorStats);
  (void)(parameterCIs);
  ASSERT_EQ(fitSeries.size(), 5u);

  EXPECT_DOUBLE_EQ(fitSeries[1][0], circuitIdeal);
  EXPECT_DOUBLE_EQ(fitSeries[1][1], circuitIdeal);
}

////////////////////////////////////////////////////////////
/// @brief Disabling rejection sampling uses the full channel-infidelity grid.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, RejectionSamplingOffUsesFullGrid) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_no_rejection_sampling.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 5};
  Experiment sparseExperiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true);
  Experiment gridExperiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      false);

  const auto sparseParameters = sparseExperiment.GetNoiseParameters();
  const auto gridParameters = gridExperiment.GetNoiseParameters();
  EXPECT_EQ(gridParameters.size(), 5u);
  EXPECT_LT(sparseParameters.size(), gridParameters.size());
}

////////////////////////////////////////////////////////////
/// @brief Absolute localized physical metrics produce one fixed reference model.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AbsoluteLocalizationUsesOneBookkeepingReference) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_absolute_rejection_reference.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": false,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    { "gateType": "H", "channel": "Depolarizing", "channelInfidelity": 0.02 }
  ]
})json");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 5};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85);

  const auto references = experiment.GetNoiseParameters();
  ASSERT_EQ(references.size(), 1u);
  EXPECT_DOUBLE_EQ(references.front(), 1e-4);
  const auto assignedValues = experiment.GetChannelInfidelityList(references.front());
  EXPECT_EQ(assignedValues.size(), 5u);
}

////////////////////////////////////////////////////////////
/// @brief Sparse targets select only their owning cached references, including a later interior singleton.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, RejectionCoverageSelectsOnlyReferencesOwningSparseTargets) {
  const TestExperimentScopedTestResourcesPath resources("CoverageSparseTargets");
  auto experiment = MakeCoverageExperiment({1e-4, 1e-2, 2});
  WriteCoveragePartition(
      experiment, 0, {{1e-4, 1e-4, 5e-4, 1.0, 1, 1}, {1e-3, 5e-4, 5e-3, 1.0, 1, 1}, {1e-2, 5e-3, 1e-2, 1.0, 1, 1}});
  const auto references = experiment.GetNoiseParameters();
  ASSERT_EQ(references.size(), 2u);
  EXPECT_DOUBLE_EQ(references[0], 1e-4);
  EXPECT_DOUBLE_EQ(references[1], 1e-2);
  EXPECT_EQ(experiment.GetChannelInfidelityList(references[0]).size(), 1u);
  EXPECT_EQ(experiment.GetChannelInfidelityList(references[1]).size(), 1u);

  auto interior = MakeCoverageExperiment({2e-3, 2e-3, 1});
  const auto interiorReferences = interior.GetNoiseParameters();
  ASSERT_EQ(interiorReferences.size(), 1u);
  EXPECT_DOUBLE_EQ(interiorReferences.front(), 1e-3);
  EXPECT_EQ(QuantizeDouble(interior.GetChannelInfidelityList(1e-3).front()), QuantizeDouble(2e-3));
}

////////////////////////////////////////////////////////////
/// @brief Diagnostic interval selection includes interior references without changing saved coverage.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, DiagnosticCoverageIncludesInteriorIntervalsWithoutWriting) {
  const TestExperimentScopedTestResourcesPath resources("DiagnosticCoverageIntervals");
  auto experiment = MakeCoverageExperiment({1e-4, 1e-2, 2});
  WriteCoveragePartition(
      experiment, 0, {{1e-4, 1e-4, 5e-4, 1.0, 1, 1}, {1e-3, 5e-4, 5e-3, 1.0, 1, 1}, {1e-2, 5e-3, 1e-2, 1.0, 1, 1}});
  ASSERT_EQ(experiment.GetNoiseParameters().size(), 2U);
  const auto file = RejectionRangeCacheFile(experiment, 0.85);
  const auto modified = std::filesystem::last_write_time(file);
  const auto size = std::filesystem::file_size(file);
  const std::vector<double> allReferences{1e-4, 1e-3, 1e-2};
  const std::vector<double> outerReferences{1e-4, 1e-2};
  EXPECT_EQ(DiagnosticReferences(experiment, allReferences, 1e-4, 1e-2), allReferences);
  EXPECT_EQ(DiagnosticReferences(experiment, {1e-4, 1e-3, 1e-2}, 2e-3, 2e-3), std::vector<double>{1e-3});
  EXPECT_EQ(DiagnosticReferences(experiment, outerReferences, 1e-4, 1e-2), outerReferences);
  EXPECT_EQ(DiagnosticReferences(experiment, allReferences, 5e-4, 5e-4), std::vector<double>{1e-4});
  EXPECT_TRUE(DiagnosticReferences(experiment, {1e-3}, 5e-4, 5e-4).empty());
  EXPECT_EQ(std::filesystem::last_write_time(file), modified);
  EXPECT_EQ(std::filesystem::file_size(file), size);
}

////////////////////////////////////////////////////////////
/// @brief Diagnostic selection uses the same quantized endpoint as simulation and excludes uncovered lanes.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, DiagnosticCoverageMatchesRoundedSingletonTarget) {
  const TestExperimentScopedTestResourcesPath resources("DiagnosticRoundedEndpoint");
  auto experiment = MakeCoverageExperiment({1e-3, 1e-3, 1});
  WriteCoveragePartition(experiment, 0, {{1e-4, 1e-4, 0.0009999999999999994, 1.0, 1, 20}});
  const auto references = experiment.GetNoiseParameters();
  ASSERT_EQ(references.size(), 1U);
  EXPECT_EQ(DiagnosticReferences(experiment, references, 1e-3, 1e-3), references);
  EXPECT_TRUE(DiagnosticReferences(experiment, references, 1e-3 + 2e-15, 1e-3 + 2e-15).empty());
}

////////////////////////////////////////////////////////////
/// @brief Shared boundaries retain their original owner when the requested minimum changes.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, RejectionCoverageBoundaryAssignmentSurvivesNarrowing) {
  const TestExperimentScopedTestResourcesPath resources("CoverageBoundary");
  auto broad = MakeCoverageExperiment({1e-4, 1e-2, 3});
  WriteCoveragePartition(broad, 0, {{1e-4, 1e-4, 1e-3, 1.0, 1, 1}, {1e-2, 1e-3, 1e-2, 1.0, 1, 1}});
  ASSERT_EQ(broad.GetNoiseParameters().size(), 2u);
  EXPECT_EQ(ExperimentLocalization(broad).GetReferenceNoiseParameter(1e-3), 1e-4);
  auto narrow = MakeCoverageExperiment({1e-3, 1e-2, 2});
  ASSERT_EQ(narrow.GetNoiseParameters().size(), 2u);
  EXPECT_EQ(narrow.GetChannelInfidelityList(1e-4).size(), 1u);
  EXPECT_EQ(narrow.GetChannelInfidelityList(1e-2).size(), 1u);
  auto singleton = MakeCoverageExperiment({1e-3, 1e-3, 1});
  EXPECT_EQ(singleton.GetNoiseParameters(), std::vector<double>{1e-4});
}

////////////////////////////////////////////////////////////
/// @brief Separate partitions suffice for sparse targets without covering the intervening gap.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, RejectionCoverageLoadsMultiplePartitionsAndExtendsOnlyMissingTargets) {
  const TestExperimentScopedTestResourcesPath resources("CoverageMultiplePartitions");
  auto sparse = MakeCoverageExperiment({1e-4, 1e-2, 2});
  WriteCoveragePartition(sparse, 0, {{1e-2, 5e-3, 1e-2, 1.0, 1, 1}});
  WriteCoveragePartition(sparse, 1, {{1e-4, 1e-4, 2e-4, 1.0, 1, 1}});
  EXPECT_EQ(sparse.GetNoiseParameters(), (std::vector<double>{1e-4, 1e-2}));
  const auto directory = RejectionRangeCacheFile(sparse, 0.85).parent_path();
  EXPECT_FALSE(std::filesystem::exists(directory / "2.bin"));

  auto expanded = MakeCoverageExperiment({1e-4, 1e-2, 3});
  const auto expandedReferences = expanded.GetNoiseParameters();
  ASSERT_EQ(expandedReferences.size(), 3u);
  EXPECT_NE(std::find(expandedReferences.begin(), expandedReferences.end(), 1e-4), expandedReferences.end());
  EXPECT_NE(std::find(expandedReferences.begin(), expandedReferences.end(), 1e-2), expandedReferences.end());
  EXPECT_EQ(
      expanded.GetChannelInfidelityList(ExperimentLocalization(expanded).GetReferenceNoiseParameter(1e-3)),
      std::vector<double>{1e-3});
  EXPECT_TRUE(std::filesystem::exists(directory / "2.bin"));
  auto restored = MakeCoverageExperiment({1e-4, 1e-2, 2});
  EXPECT_EQ(restored.GetNoiseParameters(), (std::vector<double>{1e-4, 1e-2}));
}

////////////////////////////////////////////////////////////
/// @brief A metadata-only reference cannot displace a covering reference with decoder-specific data.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, RejectionCoveragePrefersAvailableDecoderReferenceData) {
  const TestExperimentScopedTestResourcesPath resources("CoverageAvailableData");
  auto experiment = MakeCoverageExperiment({1e-3, 1e-3, 1});
  const auto directory = RejectionRangeCacheFile(experiment, 0.85).parent_path();
  TestExperimentWriteRejectionRangeCache(directory / "0.bin", {{1e-3, 1e-3, 1e-3, 1.0, 1, 1}});
  TestExperimentWriteRejectionRangeCache(directory / "1.bin", {{1e-4, 1e-4, 1e-3, 1.0, 1, 1}});
  EXPECT_EQ(experiment.GetNoiseParameters(), std::vector<double>{1e-3});
  const auto dataDirectory = DATA_PATH / experiment.GetExperimentPaths().at("NATIVE");
  std::filesystem::remove_all(dataDirectory);
  TestExperimentWriteTrialDataFile(dataDirectory / ToScientificString(1e-4) / "1_data.bin.zst", {1.0, 0.0});
  EXPECT_EQ(experiment.GetNoiseParameters("Native"), std::vector<double>{1e-4});
  EXPECT_EQ(experiment.GetChannelInfidelityList(1e-4).size(), 1u);
  EXPECT_THROW(experiment.GetNoiseParameters("MWPM"), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Collation selection reports uncovered targets without generating misleading reference caches, and an invalid
///        or truncated coverage partition is deleted and rebuilt (under the next partition number) instead of failing.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, RejectionCoverageRejectsMissingDataAndRebuildsInvalidPartitions) {
  const TestExperimentScopedTestResourcesPath resources("CoverageMissingData");
  auto experiment = MakeCoverageExperiment({1e-3, 1e-3, 1});
  std::filesystem::remove_all(DATA_PATH / experiment.GetExperimentPaths().at("NATIVE"));
  EXPECT_THROW(experiment.GetNoiseParameters("Native"), std::runtime_error);
  const auto cache = RejectionRangeCacheFile(experiment, 0.85);
  EXPECT_FALSE(std::filesystem::exists(cache));
  TestExperimentWriteRejectionRangeCache(cache, {{1e-4, 1e-4, 1e-3, 0.5, 1, 1}});
  EXPECT_NO_THROW(experiment.GetNoiseParameters());
  EXPECT_FALSE(std::filesystem::exists(cache));
  std::filesystem::remove_all(cache.parent_path());
  TestExperimentWriteRejectionRangeCache(cache, {{1e-4, 2e-4, 1e-3, 1.0, 1, 1}});
  EXPECT_NO_THROW(experiment.GetNoiseParameters());
  EXPECT_FALSE(std::filesystem::exists(cache));
  std::filesystem::remove_all(cache.parent_path());
  TestExperimentWriteRejectionRangeCache(cache, {{1e-4, 1e-4, 1e-3, 1.0, 1, 1}});
  std::filesystem::resize_file(cache, 8);
  EXPECT_NO_THROW(experiment.GetNoiseParameters());
  EXPECT_FALSE(std::filesystem::exists(cache));
  std::filesystem::remove_all(cache.parent_path());
}

////////////////////////////////////////////////////////////
/// @brief Explicit reset clears the selected model's partitions before coverage is rebuilt.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, RejectionCoverageInvalidationRebuildsPartitions) {
  const TestExperimentScopedTestResourcesPath resources("CoverageInvalidation");
  auto experiment = MakeCoverageExperiment({1e-3, 1e-3, 1});
  WriteCoveragePartition(experiment, 0, {{1e-4, 1e-4, 1e-3, 1.0, 1, 1}});
  EXPECT_EQ(experiment.GetNoiseParameters(), std::vector<double>{1e-4});
  RESET_CACHE = true;
  const auto rebuilt = experiment.GetNoiseParameters();
  ASSERT_EQ(rebuilt.size(), 1u);
  EXPECT_NE(rebuilt.front(), 1e-4);
  RESET_CACHE = false;
  auto restored = MakeCoverageExperiment({1e-3, 1e-3, 1});
  EXPECT_EQ(restored.GetNoiseParameters(), rebuilt);
}

////////////////////////////////////////////////////////////
/// @brief Reference trials import at a later target and sparse fits retain finite regularized uncertainty.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, RejectionCoverageCollatesSingletonFromExistingReferenceTrials) {
  const TestExperimentScopedTestResourcesPath resources("CoverageSingletonCollation");
  auto simulation = MakeCoverageExperiment({1e-4, 1e-3, 2});
  const auto references = simulation.GetNoiseParameters();
  ASSERT_EQ(references.size(), 1u);
  const double reference = references.front();
  ASSERT_NE(QuantizeDouble(reference), QuantizeDouble(1e-3));
  const auto path = simulation.GetExperimentPaths().at("NATIVE");
  std::filesystem::remove_all(DATA_PATH / path);
  std::filesystem::remove_all(RESULTS_PATH / "CollatedData" / path);
  ASSERT_GE(simulation.GetFaultLocationCount(), 3u);
  for (std::size_t k = 1; k <= 3; ++k) {
    simulation.UpdateNoiseParameter(reference, k);
    simulation.Run(32, false);
    simulation.Export();
  }

  auto singleton = MakeCoverageExperiment({1e-3, 1e-3, 1});
  ASSERT_EQ(singleton.GetNoiseParameters("Native"), references);
  EXPECT_TRUE(singleton.GetFaultCountsWithDataOnDisk(1e-3, "Native").empty());
  std::filesystem::create_directories(RESULTS_PATH / "CollatedData" / path);
  const auto imported = singleton.Import(reference, {1e-3}, {1, 2, 3}, "Native", 32, false);
  ASSERT_TRUE(imported.contains(QuantizeDouble(1e-3)));
  for (const auto& [k, stats] : imported.at(QuantizeDouble(1e-3))) {
    (void)k;
    EXPECT_DOUBLE_EQ(stats.totalNumTrials, 32.0);
  }
  ASSERT_NO_THROW(
      CollateData(singleton, "Random(Brickwork|2|2|2)", "None", {1e-3, 1e-3, 1}, "Native", 95.0, "None", {"NIS"}, 32));
  const auto result = ReadData(RESULTS_PATH / "CollatedData" / path / ToScientificString(1e-3) / "NIS_Data_Real.txt");
  ASSERT_EQ(result.size(), 6u);
  const auto collated = ReadData(RESULTS_PATH / "CollatedData" / path / "NIS_Collated_Data.txt");
  ASSERT_EQ(collated.size(), 5U);
  for (const auto& row : collated) {
    ASSERT_EQ(row.size(), 1U);
    EXPECT_TRUE(std::isfinite(row.front()));
  }
  EXPECT_DOUBLE_EQ(collated[0][0], 1e-3);
  EXPECT_GE(collated[2][0], 0.0);
  EXPECT_LE(collated[3][0], collated[4][0]);
}

////////////////////////////////////////////////////////////
/// @brief Component coverage survives parent-cache removal and sparse component fits still collate.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, RejectionCoverageMemoryComponentsCollateWithoutParentCache) {
  const TestExperimentScopedTestResourcesPath resources("CoverageMemoryComponents");
  const std::tuple<double, double, std::size_t> range{1e-4, 1e-3, 2};
  Experiment simulation(
      "Memory(AVG)",
      "Depolarizing[CircuitLevel]",
      range,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85);
  const auto references = simulation.GetNoiseParameters();
  ASSERT_EQ(references.size(), 1u);
  for (const auto& component : Circuit::GetComponentCircuitConfigurations("Memory(AVG)")) {
    const auto path = Experiment::GetExperimentPath(
        component, "None", "Depolarizing[CircuitLevel]", DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native");
    std::filesystem::remove_all(DATA_PATH / path);
    std::filesystem::remove_all(RESULTS_PATH / "CollatedData" / path);
  }
  simulation.UpdateNoiseParameter(references.front(), 1);
  simulation.Run(64, false);
  simulation.Export();
  std::filesystem::remove_all(RejectionRangeCacheFile(simulation, 0.85).parent_path());

  for (const auto& component : Circuit::GetComponentCircuitConfigurations("Memory(AVG)")) {
    Experiment standalone(
        component,
        "Depolarizing[CircuitLevel]",
        range,
        DEFAULT_PHYSICAL_METRIC,
        "None",
        {"Native"},
        "StabilizerState",
        false,
        true,
        0.85);
    ASSERT_TRUE(std::filesystem::exists(RejectionRangeCacheFile(standalone, 0.85)));
    EXPECT_EQ(standalone.GetNoiseParameters("Native"), references);
    EXPECT_EQ(standalone.GetFaultCountsWithDataOnDisk(references.front(), "Native"), std::set<std::size_t>{1});
    std::filesystem::create_directories(RESULTS_PATH / "CollatedData" / standalone.GetExperimentPaths().at("NATIVE"));
    const auto imported = standalone.Import(references.front(), {1e-3}, {1}, "Native", 64, false);
    EXPECT_DOUBLE_EQ(imported.at(QuantizeDouble(1e-3)).at(1).totalNumTrials, 64.0);
  }
  for (const auto& request : {"Memory(+Z)", "Memory(AVG)"}) {
    ASSERT_NO_THROW(Collation(
        request,
        "None",
        "Depolarizing[CircuitLevel]",
        {1e-3, 1e-3, 1},
        DEFAULT_PHYSICAL_METRIC,
        "StabilizerState",
        "Native",
        95.0,
        false,
        "None",
        {"NIS"},
        64,
        true,
        0.85,
        true,
        false,
        1,
        100,
        true));
    const auto path = Experiment::GetExperimentPath(
        request, "None", "Depolarizing[CircuitLevel]", DEFAULT_PHYSICAL_METRIC, "StabilizerState", "Native");
    const auto collated = ReadData(RESULTS_PATH / "CollatedData" / path / "NIS_Collated_Data.txt");
    ASSERT_EQ(collated.size(), 5U);
    for (const auto& row : collated) {
      ASSERT_EQ(row.size(), 1U);
      EXPECT_TRUE(std::isfinite(row.front()));
    }
    EXPECT_DOUBLE_EQ(collated[0][0], 1e-3);
    EXPECT_GE(collated[2][0], 0.0);
    EXPECT_LE(collated[3][0], collated[4][0]);
    if (std::string(request) == "Memory(+Z)") {
      const auto observations =
          ReadData(RESULTS_PATH / "CollatedData" / path / ToScientificString(1e-3) / "NIS_Data_Real.txt");
      ASSERT_EQ(observations.size(), 6U);
      EXPECT_DOUBLE_EQ(observations[5][0], 64);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Cached preparation repairs component coverage without duplicate partitions or unsampled-reference acceptance.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, RejectionCoverageMemoryComponentsRepairCachedPreparation) {
  const TestExperimentScopedTestResourcesPath resources("CoverageMemoryRepair");
  const std::tuple<double, double, std::size_t> range{1e-4, 1e-3, 2};
  Experiment parent(
      "Memory(AVG)",
      "Depolarizing[CircuitLevel]",
      range,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85);
  const auto references = parent.GetNoiseParameters();
  Experiment component(
      "Memory(+Z)",
      "Depolarizing[CircuitLevel]",
      range,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85);
  const auto directory = RejectionRangeCacheFile(component, 0.85).parent_path();
  std::filesystem::remove_all(directory);
  EXPECT_EQ(parent.GetNoiseParameters(), references);
  ASSERT_TRUE(std::filesystem::exists(directory / "0.bin"));
  EXPECT_EQ(parent.GetNoiseParameters(), references);
  EXPECT_EQ(std::distance(std::filesystem::directory_iterator(directory), std::filesystem::directory_iterator()), 1);
  std::filesystem::remove_all(DATA_PATH / component.GetExperimentPaths().at("NATIVE"));
  EXPECT_THROW(component.GetNoiseParameters("Native"), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Component publication preserves complete partition boundaries and earlier component coverage.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, RejectionCoverageMemoryComponentsPreservePartitionPrecedence) {
  const TestExperimentScopedTestResourcesPath resources("CoverageMemoryPartitions");
  const std::tuple<double, double, std::size_t> range{1e-4, 1e-2, 3};
  Experiment parent(
      "Memory(AVG)",
      "Depolarizing[CircuitLevel]",
      range,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85);
  WriteCoveragePartition(parent, 0, {{1e-4, 1e-4, 1e-3, 1.0, 1, 1}, {1e-2, 1e-3, 1e-2, 1.0, 1, 1}});
  Experiment component(
      "Memory(+Z)",
      "Depolarizing[CircuitLevel]",
      range,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85);
  WriteCoveragePartition(component, 0, {{2e-4, 1e-4, 5e-4, 1.0, 1, 1}});
  EXPECT_EQ(parent.GetNoiseParameters(), (std::vector<double>{1e-4, 1e-2}));
  EXPECT_EQ(component.GetNoiseParameters(), (std::vector<double>{1e-4, 2e-4, 1e-2}));
  EXPECT_DOUBLE_EQ(ExperimentLocalization(component).GetReferenceNoiseParameter(1e-3), 1e-4);
  EXPECT_DOUBLE_EQ(ExperimentLocalization(component).GetReferenceNoiseParameter(1e-4), 2e-4);
  const auto directory = RejectionRangeCacheFile(component, 0.85).parent_path();
  ASSERT_TRUE(std::filesystem::exists(directory / "1.bin"));
  EXPECT_EQ(TestExperimentReadRejectionRangeCache(directory / "1.bin").size(), 2u);
  parent.GetNoiseParameters();
  EXPECT_EQ(std::distance(std::filesystem::directory_iterator(directory), std::filesystem::directory_iterator()), 2);
  Experiment singleton(
      "Memory(+Z)",
      "Depolarizing[CircuitLevel]",
      {1e-3, 1e-3, 1},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85);
  EXPECT_EQ(singleton.GetNoiseParameters(), (std::vector<double>{1e-4}));
  TestExperimentWriteRejectionRangeCache(
      RejectionRangeCacheFile(parent, 0.85).parent_path() / "1.bin", {{5e-2, 1e-2, 1e-1, 1.0, 1, 1}});
  parent.GetNoiseParameters();
  ASSERT_TRUE(std::filesystem::exists(directory / "2.bin"));
  Experiment extended(
      "Memory(+Z)",
      "Depolarizing[CircuitLevel]",
      {5e-2, 5e-2, 1},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85);
  EXPECT_EQ(extended.GetNoiseParameters(), (std::vector<double>{5e-2}));
}

////////////////////////////////////////////////////////////
/// @brief Independent circuit instances do not acquire coverage for unexecuted sibling instances.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, RejectionCoverageSeparateCircuitsDoNotPublishSiblingPartitions) {
  const TestExperimentScopedTestResourcesPath resources("CoverageSeparateCircuits");
  auto experiment = MakeCoverageExperiment({1e-4, 1e-3, 2});
  experiment.GetNoiseParameters();
  EXPECT_EQ(
      std::distance(
          std::filesystem::directory_iterator(
              RejectionRangeCacheFile(experiment, 0.85).parent_path().parent_path().parent_path()),
          std::filesystem::directory_iterator()),
      1);
  Noise noise("Depolarizing[GateLevel]", {1e-4, 1e-3, 2});
  const auto resolved = Circuit::ResolveCompositeCircuitConfigurations("Random(Brickwork|2|2|1:2)", noise);
  ASSERT_EQ(resolved.size(), 2u);
  for (const auto& circuit : resolved) {
    EXPECT_NE(circuit, "Random(Brickwork|2|2|1:2)");
  }
}

////////////////////////////////////////////////////////////
/// @brief Continuous rejection intervals partition every configured output point.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, RejectionRangesContinuouslyPartitionConfiguredGrid) {
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 5};
  RESET_CACHE = true;
  Experiment experiment(
      "Memory(+Z|+Z)",
      "Depolarizing[GateLevel]",
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85);

  const auto references = experiment.GetNoiseParameters();
  RESET_CACHE = false;
  ASSERT_FALSE(references.empty());
  std::vector<std::tuple<double, double>> calculatedDiagnostics;
  calculatedDiagnostics.reserve(references.size());
  for (const double reference : references) {
    const auto [lowerBound, upperBound] = ExperimentLocalization(experiment).GetCoveredRange(reference);
    EXPECT_LE(lowerBound, reference);
    EXPECT_GE(upperBound, reference);
    calculatedDiagnostics.emplace_back(lowerBound, upperBound);
  }

  Experiment cachedExperiment(
      "Memory(+Z|+Z)",
      "Depolarizing[GateLevel]",
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85);
  const auto cachedReferences = cachedExperiment.GetNoiseParameters();
  ASSERT_EQ(cachedReferences, references);
  for (std::size_t index = 0; index < references.size(); ++index) {
    const auto [lowerBound, upperBound] =
        ExperimentLocalization(cachedExperiment).GetCoveredRange(cachedReferences[index]);
    EXPECT_EQ(std::make_tuple(lowerBound, upperBound), calculatedDiagnostics[index]);
  }

  const auto configuredValues = GenerateRange(1e-4, 1e-2, 5);
  for (const double configuredValue : configuredValues) {
    std::size_t assignmentCount = 0;
    for (const double reference : references) {
      const auto assignedValues = experiment.GetChannelInfidelityList(reference);
      if (std::any_of(assignedValues.begin(), assignedValues.end(), [&](double assignedValue) {
            return QuantizeDouble(assignedValue) == QuantizeDouble(configuredValue);
          })) {
        ++assignmentCount;
      }
    }
    EXPECT_EQ(assignmentCount, 1u) << configuredValue;
  }
}

////////////////////////////////////////////////////////////
/// @brief Approximate amplitude-damping rejection ranges use tolerance-selected one-qubit (1Q) and two-qubit (2Q)
///        sampling maps.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ApproximateAmplitudeDampingRejectionRangesUseToleranceSelectedTwoQubitDistribution) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  ApplyTestPathRedirects();
  const std::tuple<double, double, std::size_t> noiseRange = {1e-3, 1e-2, 3};
  constexpr double approximationTolerance = 0.1;
  constexpr double minimumRejectionAcceptance = 0.85;

  RESET_CACHE = false;
  Experiment exactExperiment(
      "Memory(+Z)",
      "AmplitudeDamping[GateLevel(1)]",
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode",
      {"Native"},
      "StabilizerState",
      true,
      false,
      minimumRejectionAcceptance,
      false,
      false,
      1,
      100,
      95.0,
      NoisePlacement::AFTER,
      0.0);
  const auto exactFaultDistribution = exactExperiment.GetFaultDistribution(std::get<1>(noiseRange));

  RESET_CACHE = false;
  Experiment approximateExperiment(
      "Memory(+Z)",
      "AmplitudeDamping[GateLevel(1)]",
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode",
      {"Native"},
      "StabilizerState",
      true,
      true,
      minimumRejectionAcceptance,
      false,
      false,
      1,
      100,
      95.0,
      NoisePlacement::AFTER,
      approximationTolerance);
  const auto approximateReferences = approximateExperiment.GetNoiseParameters();
  const auto approximateFaultDistribution = approximateExperiment.GetFaultDistribution(std::get<1>(noiseRange));
  const auto approximateCacheFile = RejectionRangeCacheFile(approximateExperiment, minimumRejectionAcceptance);
  RESET_CACHE = false;

  ASSERT_FALSE(approximateReferences.empty());
  EXPECT_TRUE(std::filesystem::exists(approximateCacheFile));
  EXPECT_NE(approximateCacheFile.string().find("DecompositionApproximationTolerance"), std::string::npos);
  EXPECT_NE(exactFaultDistribution, approximateFaultDistribution);

  bool containsSingleQubitLocation = false;
  bool containsTwoQubitLocation = false;
  for (const auto& [circuitLocation, channelIndex] :
       ExperimentLocalization(approximateExperiment).GetEncodedLocalizedSchedule()) {
    (void)channelIndex;
    if (circuitLocation.qubits.size() == 2 && TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
      containsTwoQubitLocation = true;
    } else {
      containsSingleQubitLocation = true;
    }
  }
  EXPECT_TRUE(containsSingleQubitLocation);
  EXPECT_TRUE(containsTwoQubitLocation);

  for (const double configuredValue :
       GenerateRange(std::get<0>(noiseRange), std::get<1>(noiseRange), std::get<2>(noiseRange))) {
    std::size_t assignmentCount = 0;
    for (const double reference : approximateReferences) {
      const auto assignedValues = approximateExperiment.GetChannelInfidelityList(reference);
      assignmentCount += std::count_if(assignedValues.begin(), assignedValues.end(), [&](double assignedValue) {
        return QuantizeDouble(assignedValue) == QuantizeDouble(configuredValue);
      });
    }
    EXPECT_EQ(assignmentCount, 1u) << configuredValue;
  }

  Experiment cachedApproximateExperiment(
      "Memory(+Z)",
      "AmplitudeDamping[GateLevel(1)]",
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode",
      {"Native"},
      "StabilizerState",
      true,
      true,
      minimumRejectionAcceptance,
      false,
      false,
      1,
      100,
      95.0,
      NoisePlacement::AFTER,
      approximationTolerance);
  EXPECT_EQ(cachedApproximateExperiment.GetNoiseParameters(), approximateReferences);
}

////////////////////////////////////////////////////////////
/// @brief Collation may reuse strata only when the conditional fault distribution is parameter-independent.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ClassifiesSharedAndParameterDependentConditionalFaultDistributions) {
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  const std::vector<double> parameters = GenerateRange(1e-4, 1e-2, 3);

  Experiment depolarizingExperiment(
      "Memory(+Z|+Z)",
      "Depolarizing[GateLevel]",
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode",
      {"Native"},
      "StabilizerState",
      false,
      false);
  EXPECT_TRUE(depolarizingExperiment.HasSharedConditionalFaultDistribution(parameters));

  Experiment amplitudeDampingExperiment(
      "Memory(+Z|+Z)",
      "AmplitudeDamping[GateLevel]",
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode",
      {"Native"},
      "StabilizerState",
      false,
      false);
  EXPECT_FALSE(amplitudeDampingExperiment.HasSharedConditionalFaultDistribution(parameters));
}

////////////////////////////////////////////////////////////
/// @brief Fixed fault-type ratios hold for depolarizing noise with dedicated two-qubit channels, whose fault odds
///        do not change by a common factor, and fail for amplitude damping and unitary noise.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ClassifiesFixedFaultTypeRatios) {
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-1, 3};
  const auto Make = [&](const std::string& noise) {
    return Experiment(
        "Memory(+Z|+Z)",
        noise,
        noiseRange,
        DEFAULT_PHYSICAL_METRIC,
        "FourTwoTwoCode(2)",
        {"Native"},
        "StabilizerState",
        false,
        false);
  };
  const auto depolarizing = Make("Depolarizing[GateLevel(1)]");
  EXPECT_TRUE(depolarizing.HasFixedFaultTypeRatios());
  EXPECT_FALSE(depolarizing.HasSharedConditionalFaultDistribution(GenerateRange(1e-4, 1e-1, 3)))
      << "one- and two-qubit fault odds change by different factors";
  EXPECT_TRUE(Make("StochasticStabilizer(1|18003)[GateLevel(1)]").HasFixedFaultTypeRatios());
  EXPECT_FALSE(Make("AmplitudeDamping[GateLevel(0)]").HasFixedFaultTypeRatios());
  EXPECT_FALSE(Make("Unitary(Z)[GateLevel(0)]").HasFixedFaultTypeRatios());
}

////////////////////////////////////////////////////////////
/// @brief The per-point ModelData calls used for strength-dependent channels retain separate curves.
///
/// Repeats the first point after fitting the second to check that fitted means are not shared.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ModelDataKeepsStrengthDependentPointFitsSeparate) {
  const std::string circuitConfig = "Memory(+Z|+Z)";
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 2};
  Experiment experiment(
      circuitConfig,
      "AmplitudeDamping[GateLevel]",
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode",
      {"Native"},
      "StabilizerState",
      false,
      false);
  ASSERT_FALSE(experiment.HasSharedConditionalFaultDistribution({1e-4, 1e-2}));
  const std::vector<std::size_t> faultCounts = {0, 1, 2, 3, 5, 10, 20, 50, 200};
  std::vector<std::vector<double>> firstSeries;
  for (std::size_t index = 0; index < 3; ++index) {
    SCOPED_TRACE(index);
    const bool firstPoint = (index != 1);
    const double physicalMetricValue = (firstPoint ? 1e-4 : 1e-2);
    const double scale = (firstPoint ? 8.0 : 1.0);
    std::map<std::size_t, std::tuple<double, double>> faultData;
    for (const std::size_t faultCount : faultCounts) {
      faultData[faultCount] = {
          TestExperimentBoundedMemoryFidelity(faultCount, scale, 1.0), (faultCount == faultCounts.back()) ? 0.0 : 1e-6};
    }
    const std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>> targetFaultDistribution = {
        {physicalMetricValue, {{0, 0.9}, {5, 0.1}}}};
    const auto [logicalStats, parameterStats, series] = experiment.ModelData(
        faultData,
        99.0,
        circuitConfig,
        "Native",
        faultCounts,
        {},
        {faultCounts.back(), true},
        targetFaultDistribution,
        0.1);
    ASSERT_EQ(logicalStats.size(), 1u);
    EXPECT_TRUE(logicalStats.contains(QuantizeDouble(physicalMetricValue)));
    EXPECT_TRUE(parameterStats.size() == 2u || parameterStats.empty());
    ASSERT_EQ(series.size(), 5u);
    ASSERT_EQ(series[1].size(), faultCounts.size());
    if (index == 0) {
      firstSeries = series;
    } else if (index == 1) {
      EXPECT_GT(firstSeries[1][4], series[1][4] + 0.1);
    } else {
      EXPECT_EQ(firstSeries[1], series[1]);
    }
    for (std::size_t faultIndex = 0; faultIndex < faultCounts.size(); ++faultIndex) {
      EXPECT_TRUE(std::isfinite(series[1][faultIndex]));
      EXPECT_LE(series[3][faultIndex], series[1][faultIndex]);
      EXPECT_GE(series[4][faultIndex], series[1][faultIndex]);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Target-mode transitions are retained in rejection-range cache diagnostics.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, RejectionRangeDiagnosticsTrackTargetFaultCountTransitions) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  RESET_CACHE = true;
  constexpr double minimumRejectionAcceptance = 0.85;
  const std::tuple<double, double, std::size_t> noiseRange = {1e-5, 1e-1, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      "AmplitudeDamping[GateLevel]",
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode",
      {"Native"},
      "StabilizerState",
      false,
      true,
      minimumRejectionAcceptance);

  const auto references = experiment.GetNoiseParameters();
  RESET_CACHE = false;
  ASSERT_FALSE(references.empty());
  const auto cacheEntries =
      TestExperimentReadRejectionRangeCache(RejectionRangeCacheFile(experiment, minimumRejectionAcceptance));
  ASSERT_FALSE(cacheEntries.empty());
  EXPECT_LE(QuantizeDouble(cacheEntries.front().lowerBound), QuantizeDouble(std::get<0>(noiseRange)));
  EXPECT_GE(QuantizeDouble(cacheEntries.back().upperBound), QuantizeDouble(std::get<1>(noiseRange)));
  EXPECT_LE(QuantizeDouble(cacheEntries.front().lowerBound), QuantizeDouble(cacheEntries.front().referenceParameter));
  EXPECT_GE(QuantizeDouble(cacheEntries.back().upperBound), QuantizeDouble(cacheEntries.back().referenceParameter));
  EXPECT_NE(cacheEntries.front().lowerFaultCount, cacheEntries.back().upperFaultCount);
  for (const auto& entry : cacheEntries) {
    EXPECT_GE(entry.worstAcceptance, minimumRejectionAcceptance - ACCEPTANCE_BOUND_TOLERANCE);
  }

  Experiment cachedExperiment(
      "Memory(+Z|+Z)",
      "AmplitudeDamping[GateLevel]",
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode",
      {"Native"},
      "StabilizerState",
      false,
      true,
      minimumRejectionAcceptance);
  EXPECT_EQ(cachedExperiment.GetNoiseParameters(), references);
  const auto cachedEntries =
      TestExperimentReadRejectionRangeCache(RejectionRangeCacheFile(cachedExperiment, minimumRejectionAcceptance));
  ASSERT_EQ(cachedEntries.size(), cacheEntries.size());
  for (std::size_t index = 0; index < cacheEntries.size(); ++index) {
    EXPECT_EQ(
        QuantizeDouble(cachedEntries[index].referenceParameter),
        QuantizeDouble(cacheEntries[index].referenceParameter));
    EXPECT_EQ(QuantizeDouble(cachedEntries[index].lowerBound), QuantizeDouble(cacheEntries[index].lowerBound));
    EXPECT_EQ(QuantizeDouble(cachedEntries[index].upperBound), QuantizeDouble(cacheEntries[index].upperBound));
    EXPECT_EQ(
        QuantizeDouble(cachedEntries[index].worstAcceptance), QuantizeDouble(cacheEntries[index].worstAcceptance));
    EXPECT_EQ(cachedEntries[index].lowerFaultCount, cacheEntries[index].lowerFaultCount);
    EXPECT_EQ(cachedEntries[index].upperFaultCount, cacheEntries[index].upperFaultCount);
  }
}

////////////////////////////////////////////////////////////
/// @brief Mixed 1Q/2Q average (AVG) and worst-case (WRST) rejection ranges resolve and partition the output grid.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, MixedArityAverageAndWrstRejectionRangesResolve) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  ApplyTestPathRedirects();
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  const std::string circuitConfig = "Random(Brickwork|2|2|2)";
  const std::string noiseScheme = "Depolarizing[GateLevel(1|1|0.333)]";

  for (const std::string physicalMetric : {"ChannelInfidelity(AVG)", "ChannelInfidelity(WRST)"}) {
    RESET_CACHE = true;
    Experiment experiment(
        circuitConfig,
        noiseScheme,
        noiseRange,
        physicalMetric,
        "None",
        {"Native"},
        "StabilizerState",
        false,
        true,
        0.85);

    const auto references = experiment.GetNoiseParameters();
    RESET_CACHE = false;
    ASSERT_FALSE(references.empty()) << physicalMetric;
    EXPECT_EQ(references.size(), 1u) << physicalMetric;

    bool containsSingleQubitLocation = false;
    bool containsTwoQubitLocation = false;
    for (const auto& [circuitLocation, channelIndex] :
         ExperimentLocalization(experiment).GetEncodedLocalizedSchedule()) {
      (void)channelIndex;
      if (circuitLocation.qubits.size() == 2 && TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
        containsTwoQubitLocation = true;
      } else {
        containsSingleQubitLocation = true;
      }
    }
    EXPECT_TRUE(containsSingleQubitLocation) << physicalMetric;
    EXPECT_TRUE(containsTwoQubitLocation) << physicalMetric;

    const auto configuredValues = GenerateRange(1e-4, 1e-2, 3);
    for (const double configuredValue : configuredValues) {
      std::size_t assignmentCount = 0;
      for (const double reference : references) {
        const auto assignedValues = experiment.GetChannelInfidelityList(reference);
        if (std::any_of(assignedValues.begin(), assignedValues.end(), [&](double assignedValue) {
              return QuantizeDouble(assignedValue) == QuantizeDouble(configuredValue);
            })) {
          ++assignmentCount;
        }
      }
      EXPECT_EQ(assignmentCount, 1u) << physicalMetric << " at " << configuredValue;
    }

    Experiment cachedExperiment(
        "Random(Brickwork|2|2|2)",
        "Depolarizing[GateLevel(1|1|0.333)]",
        noiseRange,
        physicalMetric,
        "None",
        {"Native"},
        "StabilizerState",
        false,
        true,
        0.85);
    EXPECT_EQ(cachedExperiment.GetNoiseParameters(), references) << physicalMetric;

    const auto experimentPath =
        Experiment::GetExperimentPath(circuitConfig, "None", noiseScheme, physicalMetric, "StabilizerState", "Native");
    std::filesystem::remove_all(DATA_PATH / experimentPath);
    std::filesystem::create_directories(RESULTS_PATH / "CollatedData" / experimentPath);
    const auto assignedValues = experiment.GetChannelInfidelityList(references.front());
    TestExperimentWriteTrialDataFile(
        DATA_PATH / experimentPath / ToScientificString(references.front()) / "0_data.bin.zst", {1.0, 1.0});
    const auto imported = experiment.Import(references.front(), assignedValues, {0}, "Native", 2, false);
    for (const double assignedValue : assignedValues) {
      const std::int64_t assignedLane = QuantizeDouble(assignedValue);
      ASSERT_TRUE(imported.contains(assignedLane)) << physicalMetric << " at " << assignedValue;
      ASSERT_TRUE(imported.at(assignedLane).contains(0)) << physicalMetric << " at " << assignedValue;
      EXPECT_GT(imported.at(assignedLane).at(0).totalNumTrials, 0.0) << physicalMetric << " at " << assignedValue;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Fixed-ratio mixed-arity rejection ranges retain their continuous partition.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, FixedRatioMixedArityRejectionRangesRetainReferencePartition) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  ApplyTestPathRedirects();
  const std::tuple<double, double, std::size_t> noiseRange = {1e-5, 1e-1, 1000};
  constexpr double minimumRejectionAcceptance = 0.99808;
  const std::string circuitConfig = "Random(Brickwork|2|2|2)";
  const std::string noiseScheme = "NonunitaryWithFixedRatios(3|92004|2|1|5)[GateLevel(1|1|0.333)]";

  for (const std::string physicalMetric : {"ChannelInfidelity(AVG)", "ChannelInfidelity(WRST)"}) {
    RESET_CACHE = true;
    Experiment experiment(
        circuitConfig,
        noiseScheme,
        noiseRange,
        physicalMetric,
        "None",
        {"Native"},
        "StabilizerState",
        false,
        true,
        minimumRejectionAcceptance);

    const auto references = experiment.GetNoiseParameters();
    RESET_CACHE = false;
    ASSERT_FALSE(references.empty()) << physicalMetric;
    EXPECT_LT(references.size(), std::get<2>(noiseRange)) << physicalMetric;

    const auto cacheEntries =
        TestExperimentReadRejectionRangeCache(RejectionRangeCacheFile(experiment, minimumRejectionAcceptance));
    ASSERT_FALSE(cacheEntries.empty()) << physicalMetric;
    for (const auto& entry : cacheEntries) {
      EXPECT_GE(entry.worstAcceptance, minimumRejectionAcceptance - ACCEPTANCE_BOUND_TOLERANCE) << physicalMetric;
    }

    const auto configuredValues = GenerateRange(1e-5, 1e-1, 1000);
    for (const double configuredValue : configuredValues) {
      std::size_t assignmentCount = 0;
      for (const double reference : references) {
        const auto assignedValues = experiment.GetChannelInfidelityList(reference);
        if (std::any_of(assignedValues.begin(), assignedValues.end(), [&](double assignedValue) {
              return QuantizeDouble(assignedValue) == QuantizeDouble(configuredValue);
            })) {
          ++assignmentCount;
        }
      }
      EXPECT_EQ(assignmentCount, 1u) << physicalMetric << " at " << configuredValue;
    }

    Experiment cachedExperiment(
        circuitConfig,
        noiseScheme,
        noiseRange,
        physicalMetric,
        "None",
        {"Native"},
        "StabilizerState",
        false,
        true,
        minimumRejectionAcceptance);
    EXPECT_EQ(cachedExperiment.GetNoiseParameters(), references) << physicalMetric;
  }
}

////////////////////////////////////////////////////////////
/// @brief Strict mixed-arity coverage refines references between the initial candidates.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, StrictMixedArityRejectionSearchRefinesReferences) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  ApplyTestPathRedirects();
  RESET_CACHE = true;
  Experiment experiment(
      "Random(Brickwork|2|2|2)",
      "Depolarizing[GateLevel(1|1|0.333)]",
      {1e-5, 1e-1, 1000},
      "ChannelInfidelity(WRST)",
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.999);

  const auto references = experiment.GetNoiseParameters();
  RESET_CACHE = false;
  ASSERT_FALSE(references.empty());
  EXPECT_LT(references.size(), 1000u);

  const auto cacheEntries = TestExperimentReadRejectionRangeCache(RejectionRangeCacheFile(experiment, 0.999));
  ASSERT_FALSE(cacheEntries.empty());
  for (const auto& entry : cacheEntries) {
    EXPECT_GE(entry.worstAcceptance, 0.999 - ACCEPTANCE_BOUND_TOLERANCE);
  }

  const auto completeCandidateReferences = GenerateRange(1e-8, 1e-1, 1000, true);
  const std::size_t candidateStride = completeCandidateReferences.size() / 64;
  std::set<std::int64_t> initialCandidateLanes = {QuantizeDouble(1e-5), QuantizeDouble(1e-1)};
  for (std::size_t index = 0; index < completeCandidateReferences.size(); index += candidateStride) {
    initialCandidateLanes.insert(QuantizeDouble(completeCandidateReferences[index]));
  }
  initialCandidateLanes.insert(QuantizeDouble(completeCandidateReferences.back()));
  EXPECT_TRUE(std::any_of(references.begin(), references.end(), [&](double reference) {
    return !initialCandidateLanes.contains(QuantizeDouble(reference));
  }));

  const auto configuredValues = GenerateRange(1e-5, 1e-1, 1000);
  for (const double configuredValue : configuredValues) {
    std::size_t assignmentCount = 0;
    for (const double reference : references) {
      const auto assignedValues = experiment.GetChannelInfidelityList(reference);
      if (std::any_of(assignedValues.begin(), assignedValues.end(), [&](double assignedValue) {
            return QuantizeDouble(assignedValue) == QuantizeDouble(configuredValue);
          })) {
        ++assignmentCount;
      }
    }
    EXPECT_EQ(assignmentCount, 1u) << configuredValue;
  }
}

////////////////////////////////////////////////////////////
/// @brief ModelData returns the ideal zero-fault anchor with zero variance.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ModelDataUsesIdealLogicalSuccessAnchor) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_model_data_ideal.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)", noiseFile, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", {"Native"}, "StabilizerState", false);

  const auto noiseParameters = experiment.GetNoiseParameters();
  ASSERT_FALSE(noiseParameters.empty());
  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;
  const double circuitIdeal = circuitIdeals.at(circuitConfig);
  EXPECT_GE(circuitIdeal, 0.0);
  EXPECT_LE(circuitIdeal, 1.0);

  const std::map<std::size_t, std::tuple<double, double>> faultData = {
      {1, {0.96, 1e-5}},
      {2, {0.90, 1e-5}},
      {4, {0.72, 1e-5}},
      {8, {0.56, 1e-5}},
      {100, {0.5, 0.0}},
  };
  const auto [logicalEstimatorStats, parameterCIs, fitSeries] =
      experiment.ModelData(faultData, 95.0, circuitConfig, NATIVE_DECODER_IDENTIFIER, {0, 8}, {}, {}, {}, 0.01);
  (void)(logicalEstimatorStats);
  (void)(parameterCIs);
  ASSERT_EQ(fitSeries.size(), 5u);
  constexpr double idealAnchorTolerance = 1e-6;
  EXPECT_NEAR(fitSeries[1][0], circuitIdeal, idealAnchorTolerance);
  EXPECT_NEAR(fitSeries[2][0], 0.0, ROUNDING_TOLERANCE);
  EXPECT_GE(fitSeries[1][1], 0.0);
  EXPECT_LE(fitSeries[1][1], 1.0);
}

////////////////////////////////////////////////////////////
/// @brief A precisely measured plateau above the 1/2 tail is reproduced rather than pulled toward the tail.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ModelDataPreservesResolvedIntermediateEndpointForFitOnly) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_model_data_canonical_endpoint.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|3)",
      {"Native"},
      "StabilizerState",
      false);

  std::map<std::size_t, std::tuple<double, double>> faultData = {
      {1, {0.93, 1e-5}},
      {2, {0.82, 1e-5}},
      {3, {0.76, 1e-5}},
      {4, {0.74, 1e-5}},
      {8, {0.72, 1e-6}},
  };
  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;

  const std::vector<std::size_t> faultCounts = {0, 1, 2, 4, 5};
  const auto [logicalEstimatorStats, parameterCIs, fitSeries] =
      experiment.ModelData(faultData, 95.0, circuitConfig, NATIVE_DECODER_IDENTIFIER, faultCounts);
  (void)(logicalEstimatorStats);
  (void)(parameterCIs);

  EXPECT_DOUBLE_EQ(std::get<0>(faultData.at(8)), 0.72);
  const double meanAt4 = fitSeries[1][3];
  const double meanAt5 = fitSeries[1][4];
  EXPECT_TRUE(std::isfinite(meanAt4));
  EXPECT_TRUE(std::isfinite(meanAt5));
  EXPECT_GT(meanAt4, 0.5 + TAIL_SEPARATION);
  EXPECT_GT(meanAt5, 0.5 + TAIL_SEPARATION);
  constexpr double interpolationTolerance = 1e-4;
  EXPECT_NEAR(meanAt4, 0.74, interpolationTolerance);
  EXPECT_GE(meanAt5, 0.72);
  EXPECT_LE(meanAt5, 0.76);

  ASSERT_EQ(fitSeries.size(), 5u);
  const auto AssertSmoothEndpointFit = [&](const std::size_t expectedFaultCount) {
    const auto rowIt = std::find_if(fitSeries[0].begin(), fitSeries[0].end(), [expectedFaultCount](const double value) {
      return static_cast<std::size_t>(std::llround(value)) == expectedFaultCount;
    });
    ASSERT_NE(rowIt, fitSeries[0].end());
    const std::size_t rowIndex = static_cast<std::size_t>(std::distance(fitSeries[0].begin(), rowIt));
    EXPECT_TRUE(std::isfinite(fitSeries[1][rowIndex])) << "k=" << expectedFaultCount;
    EXPECT_GT(fitSeries[1][rowIndex], 0.5 + TAIL_SEPARATION) << "k=" << expectedFaultCount;
    EXPECT_GT(fitSeries[3][rowIndex], 0.5 + TAIL_SEPARATION) << "k=" << expectedFaultCount;
    EXPECT_GT(fitSeries[4][rowIndex], 0.5 + TAIL_SEPARATION) << "k=" << expectedFaultCount;
  };
  AssertSmoothEndpointFit(4);
  AssertSmoothEndpointFit(5);
}

////////////////////////////////////////////////////////////
/// @brief Plateau stopping accounts for uncertainty in both the candidate and endpoint.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptivePlateauStopIncludesEndpointUncertainty) {
  Experiment experiment(
      "Memory(+Z|+Z)",
      "Depolarizing[GateLevel]",
      {1e-3, 1e-3, 1},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false,
      true,
      0.85,
      true,
      true,
      1,
      100);
  const auto ideals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(ideals.empty());
  const auto circuitConfig = ideals.begin()->first;
  for (double endpointVariance : {1e-10, 2.5e-5}) {
    SeedInterpolateAdaptiveSearchState(
        experiment,
        NATIVE_DECODER_IDENTIFIER,
        circuitConfig,
        {{1, {0.95, 1e-10}}, {4, {0.724, 1e-10}}, {100, {0.72, endpointVariance}}},
        100,
        0.72);
    const auto next = experiment.AdaptiveSamples(95.0, 0.01);
    EXPECT_FALSE(next.empty());  // Both fixtures still lack four eligible observed strata.
  }
}

////////////////////////////////////////////////////////////
/// @brief Both endpoint recording paths preserve resolved observations without rounding.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, AdaptiveEndpointRetainsMeasuredStatistics) {
  Experiment experiment(
      "Memory(+Z|+Z)",
      "Depolarizing[GateLevel]",
      {1e-3, 1e-3, 1},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false);
  for (bool probe : {false, true}) {
    for (double endpoint : {0.0004, 0.5004, 0.72, 0.9996}) {
      const auto [mean, variance, assumed] = RecordEndpointForTest(experiment, endpoint, 1e-14, 95.0, 0.01, probe);
      EXPECT_DOUBLE_EQ(mean, endpoint);
      EXPECT_DOUBLE_EQ(variance, 1e-14);
      EXPECT_FALSE(assumed);
    }
    for (double threshold : {0.05, 0.1}) {
      for (double endpoint : {0.03, 0.72, 0.97}) {
        const auto [mean, variance, assumed] =
            RecordEndpointForTest(experiment, endpoint, 1.5e-4, 99.0, threshold, probe);
        EXPECT_DOUBLE_EQ(mean, endpoint);
        EXPECT_DOUBLE_EQ(variance, 1.5e-4);
        EXPECT_FALSE(assumed);
      }
      const auto [mean, variance, assumed] =
          RecordEndpointForTest(experiment, 0.72, 0.01, 95.0, threshold, probe, 0.23);
      EXPECT_DOUBLE_EQ(mean, 0.5);
      EXPECT_DOUBLE_EQ(variance, 0.0);
      EXPECT_TRUE(assumed);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief An unresolved observation leaves the 1/2 tail in place, a resolved one is reproduced, and invalid scaling
/// metadata fail explicitly.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ModelDataUsesHalfAndRejectsInvalidScalingMetadata) {
  Experiment experiment(
      "Memory(+Z|+Z)",
      "Depolarizing[GateLevel]",
      {1e-3, 1e-3, 1},
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|3)",
      {"Native"},
      "StabilizerState",
      false);
  const auto ideals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(ideals.empty());
  const auto circuitConfig = ideals.begin()->first;
  std::map<std::size_t, std::tuple<double, double>> data = {
      {1, {0.92, 1e-5}}, {2, {0.80, 1e-5}}, {4, {0.65, 1e-5}}, {8, {0.55, 1e-5}}, {50, {1.4, 0.5}}};
  const std::vector<std::size_t> grid = {0, 1, 2, 50, experiment.GetFaultLocationCount()};
  EXPECT_NO_THROW(experiment.ModelData(data, 99.0, circuitConfig, NATIVE_DECODER_IDENTIFIER, grid));
  for (double exponent : {-0.1, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    EXPECT_THROW(
        experiment.ModelData(data, 99.0, circuitConfig, NATIVE_DECODER_IDENTIFIER, grid, {}, {}, {}, 0.1, exponent),
        std::runtime_error);
  }
  const auto [stats, parameters, series] =
      experiment.ModelData(data, 99.0, circuitConfig, NATIVE_DECODER_IDENTIFIER, grid, {}, {}, {}, 0.1, 0.0);
  EXPECT_NEAR(series[1].back(), 0.5, FIT_VALUE_TOLERANCE);
  data[50] = {0.03, 1e-8};
  const auto [resolvedStats, resolvedParameters, resolvedSeries] =
      experiment.ModelData(data, 99.0, circuitConfig, NATIVE_DECODER_IDENTIFIER, grid, {}, {}, {}, 0.1);
  EXPECT_NEAR(resolvedSeries[1][3], 0.03, FIT_VALUE_TOLERANCE);
  EXPECT_NEAR(resolvedSeries[1].back(), 0.03, FIT_VALUE_TOLERANCE);
  EXPECT_TRUE(resolvedParameters.empty());
}

////////////////////////////////////////////////////////////
/// @brief Two sparse coherent observations, at k=2 and the endpoint k=223, give a unit fitted mean at k=3 and a
///        positive band that contains the mean at k=10.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ModelDataRegularizesSparseCoherentObservations) {
  Experiment experiment(
      "Memory(+Y)",
      "Unitary(Z)[GateLevel]",
      {1e-5, 1e-1, 33},
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|3)",
      {"Native"},
      "StabilizerState",
      true);
  const auto component = CircuitIdealObservableExpectation(experiment).begin()->first;
  const std::map<std::size_t, std::tuple<double, double>> observations = {
      {2, {1.0, 0.0007557644263601616}}, {223, {1.0, 316.2582908163233}}};
  const auto [stats, parameters, series] = experiment.ModelData(
      observations, 99.0, component, "Native", {0, 1, 2, 3, 10, 223}, {}, {223, true}, {}, 0.1, 0.5);
  ASSERT_EQ(series.size(), 5U);
  EXPECT_DOUBLE_EQ(series[1][3], 1.0);
  EXPECT_GT(series[4][4] - series[3][4], 0.0);
  EXPECT_LE(series[3][4], series[1][4]);
  EXPECT_GE(series[4][4], series[1][4]);
}

////////////////////////////////////////////////////////////
/// @brief Zero-variance strata from k = 4 on keep the fitted k = 1 value within its measured interval, give
/// near-zero fidelity at k = 4, and produce finite ordered bands.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ModelDataZeroVariancePlateauDoesNotCollapseTransition) {
  Experiment experiment(
      "Memory(+Z|+Z)",
      "Depolarizing[GateLevel]",
      {1e-3, 1e-3, 1},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false);
  const auto component = CircuitIdealObservableExpectation(experiment).begin()->first;
  for (const auto& observations : std::vector<std::map<std::size_t, std::tuple<double, double>>>{
           {{1, {0.22, 0.001716}}, {2, {0.10, 0.00045}}, {4, {0.0, 0.0}}, {20, {0.0, 0.0}}},
           {{1, {0.46, 0.002484}}, {2, {0.18, 0.000738}}, {4, {0.0, 0.0}}, {20, {0.0, 0.0}}}}) {
    const auto [stats, parameters, series] =
        experiment.ModelData(observations, 99.0, component, "Native", {0, 1, 2, 4, 20}, {}, {20, true});
    ASSERT_EQ(series.size(), 5U);
    EXPECT_NEAR(
        series[1][1],
        std::get<0>(observations.at(1)),
        NormalDistributionQuantile(99.0) * std::sqrt(std::get<1>(observations.at(1))));
    EXPECT_LT(series[1][3], 1e-4);
    for (std::size_t i = 1; i < series[0].size(); ++i) {
      EXPECT_LE(series[3][i], series[1][i]);
      EXPECT_GE(series[4][i], series[1][i]);
      EXPECT_TRUE(std::isfinite(series[2][i]));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A verified zero-weight endpoint leaves the 1/2 tail in place, like an unresolved endpoint, without
/// fabricating input observations.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ModelDataUsesExplicitAssumedEndpoint) {
  Experiment experiment(
      "Memory(+Z|+Z)",
      "Depolarizing[GateLevel]",
      {1e-3, 1e-3, 1},
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|3)",
      {"Native"},
      "StabilizerState",
      false);
  const auto ideals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(ideals.empty());
  const auto circuitConfig = ideals.begin()->first;
  const std::map<std::size_t, std::tuple<double, double>> data = {
      {1, {0.90, 1e-5}}, {2, {0.75, 1e-5}}, {4, {0.60, 1e-5}}, {8, {0.53, 1e-5}}};
  const std::vector<std::size_t> grid = {0, 1, 2, 50, experiment.GetFaultLocationCount()};
  EXPECT_NO_THROW(experiment.ModelData(
      {{1, {0.8, 1e-4}}, {2, {0.7, 1e-4}}, {50, {0.5, 0.0}}}, 99.0, circuitConfig, NATIVE_DECODER_IDENTIFIER, grid));
  EXPECT_NO_THROW(experiment.ModelData(data, 99.0, circuitConfig, NATIVE_DECODER_IDENTIFIER, grid, {}, {50, true}));
  EXPECT_THROW(
      experiment.ModelData(data, 99.0, circuitConfig, NATIVE_DECODER_IDENTIFIER, grid, {}, {}, {}, 0.1, 0.0, true),
      std::runtime_error);
  const auto [stats, parameters, series] = experiment.ModelData(
      data, 99.0, circuitConfig, NATIVE_DECODER_IDENTIFIER, grid, {}, {50, true}, {}, 0.1, 0.0, true);
  EXPECT_NEAR(series[1].back(), 0.5, FIT_VALUE_TOLERANCE);
  auto uncertainData = data;
  uncertainData[50] = {0.2, 1.0};
  const auto [uncertainStats, uncertainParameters, uncertainSeries] = experiment.ModelData(
      uncertainData, 99.0, circuitConfig, NATIVE_DECODER_IDENTIFIER, grid, {}, {50, true}, {}, 0.1, 0.0);
  ASSERT_EQ(series[1].size(), uncertainSeries[1].size());
  constexpr double assumedEndpointTolerance = 1e-8;
  for (std::size_t i = 0; i < series[1].size(); ++i) {
    EXPECT_NEAR(series[1][i], uncertainSeries[1][i], assumedEndpointTolerance);
  }
}

////////////////////////////////////////////////////////////
/// @brief Increasing input stratum variances widens parameter, fitted-curve, and logical-result uncertainty.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ModelDataParameterUncertaintySmoke) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_model_data_mc.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)", noiseFile, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", {"Native"}, "StabilizerState", false);

  const std::map<std::size_t, std::tuple<double, double>> tightFaultData = {
      {1, {0.91, 1e-8}},
      {2, {0.75, 1e-8}},
      {3, {0.6, 1e-8}},
      {6, {0.4, 1e-8}},
      {9, {0.2, 1e-8}},
  };
  const std::map<std::size_t, std::tuple<double, double>> looseFaultData = {
      {1, {0.91, 1e-6}},
      {2, {0.75, 1e-6}},
      {3, {0.6, 1e-6}},
      {6, {0.4, 1e-6}},
      {9, {0.2, 1e-6}},
  };

  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;

  const std::vector<std::size_t> fitFaultCounts = {0, 3, 6, 9};
  const std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>> projectedFaultDistribution = {
      {1e-3, {{0, 0.25}, {3, 0.25}, {6, 0.25}, {9, 0.25}}}};
  const auto [tightLogicalStats, tightParameterCIs, tightFitSeries] = experiment.ModelData(
      tightFaultData,
      95.0,
      circuitConfig,
      NATIVE_DECODER_IDENTIFIER,
      fitFaultCounts,
      {},
      {0, false},
      projectedFaultDistribution);
  const auto [looseLogicalStats, looseParameterCIs, looseFitSeries] = experiment.ModelData(
      looseFaultData,
      95.0,
      circuitConfig,
      NATIVE_DECODER_IDENTIFIER,
      fitFaultCounts,
      {},
      {0, false},
      projectedFaultDistribution);

  const auto ParameterUncertaintySum = [](const std::vector<std::tuple<double, double>>& parameterCIs) {
    double sum = 0.0;
    for (const auto& [value, halfCi] : parameterCIs) {
      (void)(value);
      sum += halfCi;
    }
    return sum;
  };
  const auto FitBandWidthSum = [](const std::vector<std::vector<double>>& fitSeries) {
    double sum = 0.0;
    for (std::size_t rowIndex = 0; rowIndex < fitSeries[0].size(); ++rowIndex) {
      sum += fitSeries[4][rowIndex] - fitSeries[3][rowIndex];
    }
    return sum;
  };

  EXPECT_GE(ParameterUncertaintySum(looseParameterCIs), ParameterUncertaintySum(tightParameterCIs));
  EXPECT_GE(FitBandWidthSum(looseFitSeries), FitBandWidthSum(tightFitSeries));
  const std::int64_t physicalMetricKey = QuantizeDouble(1e-3);
  ASSERT_TRUE(tightLogicalStats.contains(physicalMetricKey));
  ASSERT_TRUE(looseLogicalStats.contains(physicalMetricKey));
  const EstimatorStats& tightStats = tightLogicalStats.at(physicalMetricKey);
  const EstimatorStats& looseStats = looseLogicalStats.at(physicalMetricKey);
  EXPECT_GE(tightStats.variance, 0.0);
  EXPECT_GE(looseStats.variance, tightStats.variance);
  EXPECT_LE(tightStats.lowerCI, tightStats.mean);
  EXPECT_GE(tightStats.upperCI, tightStats.mean);
}

////////////////////////////////////////////////////////////
/// @brief Contiguous, sparse, offset, and reordered grids preserve point-mass physical CIs and sample pairing.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ModelDataSelectedPercentilesMatchSortedPhysicalSamples) {
  Experiment experiment(
      "Memory(+Z|+Z)",
      "Depolarizing[GateLevel]",
      {1e-3, 1e-3, 1},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false);
  const auto ideals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(ideals.empty());
  const std::map<std::size_t, std::tuple<double, double>> data = {
      {1, {0.95, 1e-6}}, {2, {0.86, 1e-6}}, {5, {0.75, 1e-6}}, {100, {0.72, 1e-6}}};
  std::vector<std::size_t> contiguousGrid(101);
  std::iota(contiguousGrid.begin(), contiguousGrid.end(), std::size_t{0});
  for (const auto& grid :
       std::vector<std::vector<std::size_t>>{contiguousGrid, {0, 1, 2, 5, 100}, {1, 2, 5, 100}, {100, 5, 2, 1, 0}}) {
    std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>> distributions;
    for (std::size_t index = 0; index < grid.size(); ++index) {
      distributions.push_back({(index + 1) * 1e-4, {{grid[index], 1.0}}});
    }
    const auto [stats, parameters, series] = experiment.ModelData(
        data, 95.0, ideals.begin()->first, NATIVE_DECODER_IDENTIFIER, grid, {}, {100, true}, distributions, 0.01);
    ASSERT_EQ(series.size(), 5u);
    for (std::size_t index = 0; index < grid.size(); ++index) {
      const auto& point = stats.at(QuantizeDouble(distributions[index].first));
      EXPECT_DOUBLE_EQ(point.mean, series[1][index]);
      EXPECT_DOUBLE_EQ(point.lowerCI, series[3][index]);
      EXPECT_DOUBLE_EQ(point.upperCI, series[4][index]);
    }
    const auto endpointIndex = std::distance(grid.begin(), std::find(grid.begin(), grid.end(), 100));
    EXPECT_GT(series[4][endpointIndex], series[3][endpointIndex]);
  }
  // Projection support need not be restricted to the visible fault-count grid.
  const auto [projected, projectedParameters, visible] = experiment.ModelData(
      data,
      95.0,
      ideals.begin()->first,
      NATIVE_DECODER_IDENTIFIER,
      {0, 1, 2, 5, 100},
      {},
      {100, true},
      {{1e-3, {{101, 1.0}}}},
      0.01);
  ASSERT_EQ(visible[0].size(), 5U);
  const auto& outside = projected.at(QuantizeDouble(1e-3));
  EXPECT_GE(outside.mean, 0.0);
  EXPECT_LE(outside.mean, 1.0);
  EXPECT_LE(outside.lowerCI, outside.mean);
  EXPECT_GE(outside.upperCI, outside.mean);
  EXPECT_GT(outside.upperCI, outside.lowerCI);
}

////////////////////////////////////////////////////////////
/// @brief Covariance-sampled rows preserve point-mass projected confidence bounds on reordered and duplicate grids.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ParallelCovarianceRowsPreserveSamplePairing) {
  Experiment experiment(
      "Memory(+Z|+Z)",
      "Depolarizing[GateLevel]",
      {1e-3, 1e-3, 1},
      DEFAULT_PHYSICAL_METRIC,
      "None",
      {"Native"},
      "StabilizerState",
      false);
  const auto ideals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(ideals.empty());
  const std::map<std::size_t, std::tuple<double, double>> data = {
      {1, {0.95, 1e-6}}, {2, {0.86, 1e-6}}, {3, {0.80, 1e-6}}, {5, {0.75, 1e-6}}, {100, {0.72, 0.0}}};
  const std::vector<std::size_t> grid = {100, 5, 2, 1, 0, 5};
  std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>> distributions;
  for (std::size_t index = 0; index < grid.size(); ++index) {
    distributions.push_back({(index + 1) * 1e-4, {{grid[index], 1.0}}});
  }
  const auto [stats, parameters, series] = experiment.ModelData(
      data, 95.0, ideals.begin()->first, NATIVE_DECODER_IDENTIFIER, grid, {}, {100, true}, distributions, 0.01);
  ASSERT_EQ(series.size(), 5u);
  EXPECT_GT(series[4][1], series[3][1]);
  for (std::size_t index = 0; index < grid.size(); ++index) {
    const auto& point = stats.at(QuantizeDouble(distributions[index].first));
    EXPECT_DOUBLE_EQ(point.mean, series[1][index]);
    EXPECT_DOUBLE_EQ(point.lowerCI, series[3][index]);
    EXPECT_DOUBLE_EQ(point.upperCI, series[4][index]);
  }
  for (std::size_t row = 1; row < series.size(); ++row) {
    EXPECT_DOUBLE_EQ(series[row][1], series[row][5]);
  }
}

////////////////////////////////////////////////////////////
/// @brief Fit bands at sampled k always contain the fitted mean and stay bounded.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ModelDataFitBandContainsMeanAtSampledK) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_model_data_fit_band.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)", noiseFile, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", {"Native"}, "StabilizerState", false);

  const std::map<std::size_t, std::tuple<double, double>> faultData = {
      {1, {0.47, 1e-4}},
      {2, {0.26, 1e-4}},
      {3, {0.14, 1e-4}},
      {5, {0.06, 1e-4}},
      {100, {0.01, 1e-8}},
  };
  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;

  const std::vector<std::size_t> faultCounts = {0, 1, 2, 3};
  const auto [logicalEstimatorStats, parameterCIs, fitSeries] =
      experiment.ModelData(faultData, 95.0, circuitConfig, NATIVE_DECODER_IDENTIFIER, faultCounts);
  (void)(logicalEstimatorStats);
  (void)(parameterCIs);
  ASSERT_EQ(fitSeries.size(), 5u);

  for (std::size_t rowIndex = 0; rowIndex < fitSeries[0].size(); ++rowIndex) {
    const int faultCount = std::llround(fitSeries[0][rowIndex]);
    const double fitMean = fitSeries[1][rowIndex];
    const double fitVariance = fitSeries[2][rowIndex];
    const double fitLower = fitSeries[3][rowIndex];
    const double fitUpper = fitSeries[4][rowIndex];
    EXPECT_TRUE(std::isfinite(fitMean)) << "k=" << faultCount;
    EXPECT_TRUE(std::isfinite(fitVariance)) << "k=" << faultCount;
    EXPECT_TRUE(std::isfinite(fitLower)) << "k=" << faultCount;
    EXPECT_TRUE(std::isfinite(fitUpper)) << "k=" << faultCount;
    EXPECT_GE(fitMean, 0.0) << "k=" << faultCount;
    EXPECT_LE(fitMean, 1.0) << "k=" << faultCount;
    EXPECT_GE(fitLower, 0.0) << "k=" << faultCount;
    EXPECT_LE(fitUpper, 1.0) << "k=" << faultCount;
    EXPECT_LE(fitLower, fitUpper) << "k=" << faultCount;
    EXPECT_GE(fitMean, fitLower - FIT_ORDER_TOLERANCE) << "k=" << faultCount;
    EXPECT_LE(fitMean, fitUpper + FIT_ORDER_TOLERANCE) << "k=" << faultCount;
    if (faultCount == 0) {
      EXPECT_NEAR(fitVariance, 0.0, ROUNDING_TOLERANCE) << "k=" << faultCount;
      EXPECT_NEAR(fitLower, fitMean, ROUNDING_TOLERANCE) << "k=" << faultCount;
      EXPECT_NEAR(fitUpper, fitMean, ROUNDING_TOLERANCE) << "k=" << faultCount;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Endpoint anchors shape the S curve without hard-flattening the tail.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ModelDataEndpointAnchorDoesNotHardFlattenTail) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_model_data_smooth_endpoint_tail.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": true,
    "measurement": true
  },
  "physicalNoise": [
    { "gateType": "I", "channel": "AmplitudeDamping", "channelInfidelity": 1.0 }
  ]
})json");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|3)",
      {"Native"},
      "StabilizerState",
      false);

  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;

  const std::map<std::size_t, std::tuple<double, double>> faultData = {
      {2, {0.989, 6e-5}},
      {4, {0.972, 3e-3}},
      {5, {0.745, 6e-3}},
      {6, {1.0, 2e-2}},
      {7, {0.804, 2e-2}},
      {8, {0.631, 3e-2}},
      {12, {0.648, 4e-2}},
  };
  const std::vector<std::size_t> faultCounts = {0, 2, 4, 8, 11, 12, 13, 20};
  const auto [logicalEstimatorStats, parameterCIs, fitSeries] =
      experiment.ModelData(faultData, 95.0, circuitConfig, NATIVE_DECODER_IDENTIFIER, faultCounts, {}, {}, {}, 0.01);
  (void)(logicalEstimatorStats);
  (void)(parameterCIs);
  ASSERT_EQ(fitSeries.size(), 5u);
  ASSERT_EQ(fitSeries[0].size(), faultCounts.size());

  const double meanAt12 = fitSeries[1][5];
  const double meanAt13 = fitSeries[1][6];
  const double meanAt20 = fitSeries[1][7];

  EXPECT_TRUE(std::isfinite(meanAt12));
  EXPECT_TRUE(std::isfinite(meanAt13));
  EXPECT_TRUE(std::isfinite(meanAt20));
  EXPECT_GT(std::abs(meanAt12 - 0.5), TAIL_SEPARATION);
  EXPECT_GT(std::abs(meanAt13 - 0.5), TAIL_SEPARATION);
  EXPECT_GT(std::abs(meanAt20 - 0.5), TAIL_SEPARATION);
  EXPECT_LE(meanAt13, meanAt12 + FIT_ORDER_TOLERANCE);
  EXPECT_LE(meanAt20, meanAt13 + FIT_ORDER_TOLERANCE);

  std::map<std::size_t, double> fitMeanByFaultCount;
  for (std::size_t rowIndex = 0; rowIndex < fitSeries[0].size(); ++rowIndex) {
    fitMeanByFaultCount[static_cast<std::size_t>(std::llround(fitSeries[0][rowIndex]))] = fitSeries[1][rowIndex];
  }
  ASSERT_TRUE(fitMeanByFaultCount.contains(12));
  ASSERT_TRUE(fitMeanByFaultCount.contains(13));
  ASSERT_TRUE(fitMeanByFaultCount.contains(20));
  EXPECT_GT(std::abs(fitMeanByFaultCount.at(12) - 0.5), TAIL_SEPARATION);
  EXPECT_GT(std::abs(fitMeanByFaultCount.at(13) - 0.5), TAIL_SEPARATION);
  EXPECT_GT(std::abs(fitMeanByFaultCount.at(20) - 0.5), TAIL_SEPARATION);
  EXPECT_LE(fitMeanByFaultCount.at(13), fitMeanByFaultCount.at(12) + FIT_ORDER_TOLERANCE);
  EXPECT_LE(fitMeanByFaultCount.at(20), fitMeanByFaultCount.at(13) + FIT_ORDER_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief A supplied observed endpoint anchors the asymptote without flattening the transition.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ModelDataUsesObservedExplicitEndpoint) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_model_data_explicit_endpoint.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": true,
    "measurement": true
  },
  "physicalNoise": [
    { "gateType": "I", "channel": "AmplitudeDamping", "channelInfidelity": 1.0 }
  ]
})json");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|3)",
      {"Native"},
      "StabilizerState",
      false);

  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;

  const std::map<std::size_t, std::tuple<double, double>> faultData = {
      {2, {0.989, 6e-5}},
      {4, {0.972, 3e-3}},
      {8, {0.631, 3e-2}},
      {12, {0.648, 4e-2}},
      {223, {0.5, 0.0}},
  };
  const std::vector<std::size_t> faultCounts = {0, 2, 4, 8, 12, 20, 223};
  const auto [logicalEstimatorStats, parameterCIs, fitSeries] = experiment.ModelData(
      faultData, 95.0, circuitConfig, NATIVE_DECODER_IDENTIFIER, faultCounts, {}, {223, true}, {}, 0.01);
  (void)(logicalEstimatorStats);
  (void)(parameterCIs);
  ASSERT_EQ(fitSeries.size(), 5u);

  const double meanAt12 = fitSeries[1][4];
  const double meanAt20 = fitSeries[1][5];
  const double meanAt223 = fitSeries[1][6];

  EXPECT_TRUE(std::isfinite(meanAt12));
  EXPECT_TRUE(std::isfinite(meanAt20));
  EXPECT_TRUE(std::isfinite(meanAt223));
  constexpr double resolvedTailGap = 1e-3;
  EXPECT_GT(meanAt12, 0.5 + resolvedTailGap);
  EXPECT_GT(meanAt20, 0.5);
  EXPECT_GE(meanAt223, 0.5);
  EXPECT_LE(meanAt20, meanAt12 + FIT_ORDER_TOLERANCE);
  EXPECT_LE(meanAt223, meanAt20 + FIT_ORDER_TOLERANCE);
  EXPECT_LT(meanAt223, 0.55);

  std::map<std::size_t, double> fitMeanByFaultCount;
  for (std::size_t rowIndex = 0; rowIndex < fitSeries[0].size(); ++rowIndex) {
    fitMeanByFaultCount[static_cast<std::size_t>(std::llround(fitSeries[0][rowIndex]))] = fitSeries[1][rowIndex];
  }
  ASSERT_TRUE(fitMeanByFaultCount.contains(12));
  ASSERT_TRUE(fitMeanByFaultCount.contains(223));
  EXPECT_GT(fitMeanByFaultCount.at(12), 0.5 + resolvedTailGap);
  EXPECT_GE(fitMeanByFaultCount.at(223), 0.5);
  EXPECT_LT(fitMeanByFaultCount.at(223), 0.55);
}

////////////////////////////////////////////////////////////
/// @brief An observed unphysical signed endpoint uses the fixed half-fidelity assumption.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ModelDataUnphysicalEndpointUsesHalf) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_model_data_high_variance_endpoint.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": true,
    "measurement": true
  },
  "physicalNoise": [
    { "gateType": "I", "channel": "AmplitudeDamping", "channelInfidelity": 1.0 }
  ]
})json");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|3)",
      {"Native"},
      "StabilizerState",
      false);

  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;

  const std::map<std::size_t, std::tuple<double, double>> faultData = {
      {2, {0.989, 6e-5}},
      {4, {0.82, 3e-3}},
      {8, {0.70, 1e-3}},
      {12, {0.648, 4e-2}},
      {24, {0.55, 1e-3}},
      {223, {1.4, 0.548}},
  };
  const std::vector<std::size_t> faultCounts = {0, 2, 4, 12, 20, 223};
  const auto [logicalEstimatorStats, parameterCIs, fitSeries] = experiment.ModelData(
      faultData, 95.0, circuitConfig, NATIVE_DECODER_IDENTIFIER, faultCounts, {}, {223, true}, {}, 0.01);
  (void)(logicalEstimatorStats);
  (void)(parameterCIs);
  ASSERT_EQ(fitSeries.size(), 5u);

  const double meanAt223 = fitSeries[1][5];
  EXPECT_TRUE(std::isfinite(meanAt223));
  EXPECT_GE(meanAt223, 0.5);
  EXPECT_LT(meanAt223, 0.55);
  EXPECT_LT(meanAt223, 1.0);

  const auto rowIt = std::find_if(fitSeries[0].begin(), fitSeries[0].end(), [](const double value) {
    return static_cast<std::size_t>(std::llround(value)) == 223;
  });
  ASSERT_NE(rowIt, fitSeries[0].end());
  const std::size_t rowIndex = static_cast<std::size_t>(std::distance(fitSeries[0].begin(), rowIt));
  EXPECT_GE(fitSeries[1][rowIndex], 0.5);
  EXPECT_LT(fitSeries[1][rowIndex], 0.55);
  EXPECT_LT(fitSeries[1][rowIndex], 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Observed canonical one endpoints keep the fitted right asymptote at one.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ModelDataObservedCanonicalOneEndpointStaysAtOne) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_model_data_canonical_one_endpoint.json",
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": true,
    "measurement": true
  },
  "physicalNoise": [
    { "gateType": "I", "channel": "Unitary(Z)", "channelInfidelity": 1.0 }
  ]
})json");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|3)",
      {"Native"},
      "StabilizerState",
      false);

  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;

  const std::map<std::size_t, std::tuple<double, double>> faultData = {
      {2, {1.0, 0.0}},
      {3, {1.0, 0.0}},
      {12, {1.0, 0.0}},
      {223, {1.0, 0.0}},
  };
  const std::vector<std::size_t> faultCounts = {0, 1, 2, 12, 80, 223};
  const auto [logicalEstimatorStats, parameterCIs, fitSeries] =
      experiment.ModelData(faultData, 95.0, circuitConfig, NATIVE_DECODER_IDENTIFIER, faultCounts, {}, {223, true});
  (void)(logicalEstimatorStats);
  (void)(parameterCIs);
  ASSERT_EQ(fitSeries.size(), 5u);

  const double meanAt80 = fitSeries[1][4];
  const double meanAt223 = fitSeries[1][5];
  EXPECT_NEAR(meanAt80, 1.0, ROUNDING_TOLERANCE);
  constexpr double endpointTolerance = 1e-6;
  EXPECT_NEAR(meanAt223, 1.0, endpointTolerance);

  std::map<std::size_t, double> fitMeanByFaultCount;
  for (std::size_t rowIndex = 0; rowIndex < fitSeries[0].size(); ++rowIndex) {
    fitMeanByFaultCount[static_cast<std::size_t>(std::llround(fitSeries[0][rowIndex]))] = fitSeries[1][rowIndex];
  }
  ASSERT_TRUE(fitMeanByFaultCount.contains(223));
  EXPECT_NEAR(fitMeanByFaultCount.at(223), 1.0, endpointTolerance);
}

////////////////////////////////////////////////////////////
/// @brief An explicit endpoint without an observation is allowed; the bounded model needs no endpoint row.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ModelDataAcceptsUnobservedExplicitEndpoint) {
  const TestExperimentScopedTestResourcesPath scopedResourcesPath;
  const std::string noiseFile = CreateStandardAdaptiveNoiseFile("test_experiment_canonical_sampled_tail.json");
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z)",
      noiseFile,
      noiseRange,
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|1)",
      {"Native"},
      "StabilizerState",
      true);

  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;
  const std::map<std::size_t, std::tuple<double, double>> faultData = {
      {2, {1.0, 1e-8}}, {3, {1.0, 1e-8}}, {12, {1.0, 1e-8}}};
  const std::vector<std::size_t> faultCounts = {0, 1, 2, 3, 12, 100, 223};

  EXPECT_NO_THROW(experiment.ModelData(
      faultData, 95.0, circuitConfig, NATIVE_DECODER_IDENTIFIER, faultCounts, {}, {223, true}, {}, 0.01));
}

////////////////////////////////////////////////////////////
/// @brief Constrained Monte Carlo (MC) bands remain valid monotone curves under loose parameter covariance.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ModelDataConstrainedMonteCarloBandsStayMonotoneNearBounds) {
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_model_data_constrained_mc_monotone.json",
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
  const std::tuple<double, double, std::size_t> noiseRange = {1e-4, 1e-2, 3};
  Experiment experiment(
      "Memory(+Z|+Z)", noiseFile, noiseRange, DEFAULT_PHYSICAL_METRIC, "None", {"Native"}, "StabilizerState", false);

  const std::map<std::size_t, std::tuple<double, double>> faultData = {
      {1, {0.92, 0.08}},
      {2, {0.72, 0.08}},
      {4, {0.45, 0.08}},
      {8, {0.22, 0.08}},
      {16, {0.08, 0.005}},
  };
  const auto circuitIdeals = CircuitIdealObservableExpectation(experiment);
  ASSERT_FALSE(circuitIdeals.empty());
  const std::string circuitConfig = circuitIdeals.begin()->first;

  const std::vector<std::size_t> faultCounts = {0, 1, 2, 3, 4, 6, 8, 12, 16};
  const auto [logicalEstimatorStats, parameterCIs, fitSeries] =
      experiment.ModelData(faultData, 95.0, circuitConfig, NATIVE_DECODER_IDENTIFIER, faultCounts, {}, {}, {}, 0.01);
  (void)(logicalEstimatorStats);
  (void)(parameterCIs);
  ASSERT_EQ(fitSeries.size(), 5u);
  ASSERT_EQ(fitSeries[0].size(), faultCounts.size());

  for (std::size_t rowIndex = 0; rowIndex < fitSeries[0].size(); ++rowIndex) {
    const int faultCount = std::llround(fitSeries[0][rowIndex]);
    const double fitMean = fitSeries[1][rowIndex];
    const double fitLower = fitSeries[3][rowIndex];
    const double fitUpper = fitSeries[4][rowIndex];
    EXPECT_TRUE(std::isfinite(fitMean)) << "k=" << faultCount;
    EXPECT_TRUE(std::isfinite(fitLower)) << "k=" << faultCount;
    EXPECT_TRUE(std::isfinite(fitUpper)) << "k=" << faultCount;
    EXPECT_GE(fitLower, 0.0) << "k=" << faultCount;
    EXPECT_LE(fitUpper, 1.0) << "k=" << faultCount;
    EXPECT_LE(fitLower, fitMean + FIT_ORDER_TOLERANCE) << "k=" << faultCount;
    EXPECT_LE(fitMean, fitUpper + FIT_ORDER_TOLERANCE) << "k=" << faultCount;
  }

  for (std::size_t rowIndex = 1; rowIndex < fitSeries[0].size(); ++rowIndex) {
    EXPECT_LE(fitSeries[1][rowIndex], fitSeries[1][rowIndex - 1] + FIT_ORDER_TOLERANCE) << "mean at row " << rowIndex;
    EXPECT_LE(fitSeries[3][rowIndex], fitSeries[3][rowIndex - 1] + FIT_ORDER_TOLERANCE) << "lower at row " << rowIndex;
    EXPECT_LE(fitSeries[4][rowIndex], fitSeries[4][rowIndex - 1] + FIT_ORDER_TOLERANCE) << "upper at row " << rowIndex;
  }
}

////////////////////////////////////////////////////////////
/// @brief Appended targets preserve prior imports and changes in later strata invalidate only those strata.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ImportAppendsTargetsAndTracksEveryStratum) {
  const TestExperimentScopedTestResourcesPath resources("ImportAppend");
  auto experiment = MakeCoverageExperiment({1e-4, 1e-3, 5});
  (void)experiment.GetNoiseParameters();
  const double reference = 1e-4;
  const auto path = experiment.GetExperimentPaths().at("NATIVE");
  const auto directory = DATA_PATH / path / ToScientificString(reference);
  std::filesystem::remove_all(directory);
  std::filesystem::remove_all(RESULTS_PATH / "CollatedData" / path);
  std::filesystem::create_directories(directory);
  for (const std::size_t count : {1u, 2u}) {
    WriteExperimentStatsToFile(
        directory / (std::to_string(count) + "_cumulative_stats.bin"), {10.0, 10.0, 8.0, 8.0, 8.0, 10.0, 8.0, 0.0});
  }
  const auto first = experiment.Import(reference, {1e-4}, {1, 2}, "Native", 4, false);
  const auto cacheRoot = RESULTS_PATH / "CollatedData" / path / "ImportCache";
  std::map<std::filesystem::path, std::filesystem::file_time_type> initialEntries;
  for (const auto& entry : std::filesystem::directory_iterator(cacheRoot)) {
    const auto payload = entry.path() / "results.bin";
    initialEntries[payload] = std::filesystem::last_write_time(payload);
  }
  ASSERT_EQ(initialEntries.size(), 2U);
  const auto appended = experiment.Import(reference, {2e-4, 1e-4}, {1, 2}, "Native", 4, false);
  ASSERT_EQ(appended.size(), 2u);
  for (const auto& [payload, timestamp] : initialEntries) {
    EXPECT_EQ(std::filesystem::last_write_time(payload), timestamp);
  }
  EXPECT_DOUBLE_EQ(
      appended.at(QuantizeDouble(1e-4)).at(1).totalWeightExpectSum,
      first.at(QuantizeDouble(1e-4)).at(1).totalWeightExpectSum);
  WriteExperimentStatsToFile(directory / "2_cumulative_stats.bin", {10.0, 10.0, 3.0, 3.0, 3.0, 10.0, 3.0, 0.0});
  const auto updated = experiment.Import(reference, {2e-4, 1e-4}, {1, 2}, "Native", 4, false);
  EXPECT_DOUBLE_EQ(updated.at(QuantizeDouble(1e-4)).at(1).totalWeightExpectSum, 8.0);
  EXPECT_DOUBLE_EQ(updated.at(QuantizeDouble(1e-4)).at(2).totalWeightExpectSum, 3.0);
  EXPECT_DOUBLE_EQ(updated.at(QuantizeDouble(2e-4)).at(2).totalWeightExpectSum, 3.0);
  std::size_t cacheCount = 0;
  for (const auto& entry : std::filesystem::directory_iterator(cacheRoot)) {
    (void)entry;
    ++cacheCount;
  }
  EXPECT_EQ(cacheCount, 6U);
}

////////////////////////////////////////////////////////////
/// @brief Point-cache source identities detect same-size, same-time edits to every trial file.
////////////////////////////////////////////////////////////
TEST(ImportCacheTest, PointSourceIdentityIncludesAllContent) {
  const auto directory = GetTestDataPath() /
      ("SourceIdentity-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(directory);
  for (const auto* suffix : {"data.bin.zst", "rejected_configurations.bin.zst", "cumulative_stats.bin"}) {
    SCOPED_TRACE(suffix);
    const auto file = directory / TrialStorageFile("StabilizerState", 2, suffix);
    {
      std::ofstream output(file, std::ios::binary);
      output << "AAAA";
    }
    const auto timestamp = std::filesystem::last_write_time(file);
    const auto before = GetTrialDataSourceState(directory, "StabilizerState", 2);
    {
      std::ofstream output(file, std::ios::binary);
      output << "BBBB";
    }
    std::filesystem::last_write_time(file, timestamp);
    EXPECT_NE(GetTrialDataSourceState(directory, "StabilizerState", 2), before);
  }
}

////////////////////////////////////////////////////////////
/// @brief A reference outside the output range retains coverage for subsequent grids.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, RejectionCoverageReusesOutsideRangeReference) {
  const TestExperimentScopedTestResourcesPath resources("OutsideReference");
  auto first = MakeCoverageExperiment({1e-4, 1e-3, 5});
  const auto references = first.GetNoiseParameters();
  ASSERT_EQ(references.size(), 1u);
  EXPECT_LT(references.front(), 1e-4);
  const auto [lower, upper] = ExperimentLocalization(first).GetCoveredRange(references.front());
  EXPECT_LE(lower, 1e-6);
  EXPECT_GE(upper, 1e-3);
  auto second = MakeCoverageExperiment({1e-6, 1e-4, 9});
  EXPECT_EQ(second.GetNoiseParameters(), references);
}

////////////////////////////////////////////////////////////
/// @brief An unchanged grid reuses every stored point; a grown grid refits the shared curve at every point.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, CollationRefitsSharedCurveWhenGridGrows) {
  const TestExperimentScopedTestResourcesPath resources("CollationAppend");
  auto first = MakeCoverageExperiment({1e-4, 1e-3, 5});
  const double reference = first.GetNoiseParameters().front();
  const auto path = first.GetExperimentPaths().at("NATIVE");
  const auto results = RESULTS_PATH / "CollatedData" / path;
  std::filesystem::remove_all(DATA_PATH / path);
  std::filesystem::remove_all(results);
  for (std::size_t count = 1; count <= 3; ++count) {
    first.UpdateNoiseParameter(reference, count);
    first.Run(32, false);
    first.Export();
  }
  CollateData(first, "Random(Brickwork|2|2|2)", "None", {1e-4, 1e-3, 5}, "Native", 95.0, "None", {"NIS"}, 32);
  const auto point = results / ToScientificString(1e-4) / "NIS_Point.txt";
  ASSERT_TRUE(std::filesystem::exists(point));
  const auto marker = std::filesystem::file_time_type::clock::now() - std::chrono::hours(24);
  std::filesystem::last_write_time(point, marker);
  const auto storedMarker = std::filesystem::last_write_time(point);
  CollateData(first, "Random(Brickwork|2|2|2)", "None", {1e-4, 1e-3, 5}, "Native", 95.0, "None", {"NIS"}, 32);
  EXPECT_EQ(std::filesystem::last_write_time(point), storedMarker);
  auto second = MakeCoverageExperiment({1e-5, 1e-3, 9});
  ASSERT_EQ(second.GetNoiseParameters("Native"), std::vector<double>{reference});
  CollateData(second, "Random(Brickwork|2|2|2)", "None", {1e-5, 1e-3, 9}, "Native", 95.0, "None", {"NIS"}, 32);
  EXPECT_NE(std::filesystem::last_write_time(point), storedMarker);
  EXPECT_TRUE(std::filesystem::exists(results / ToScientificString(1e-5) / "NIS_Point.txt"));
  EXPECT_EQ(ReadData(results / "NIS_Collated_Data.txt").at(0).size(), 9u);
}

////////////////////////////////////////////////////////////
/// @brief Writes a single-axis noise configuration for identity-isolation tests.
///
/// @param path Destination configuration file.
/// @param pauli Pauli operation used by the depolarizing channel.
////////////////////////////////////////////////////////////
static void WriteNoiseFile(const std::filesystem::path& path, const std::string& pauli) {
  std::ofstream file(path);
  file << "{\"useTwoQubitChannels\":false,\"relativePhysicalMetricValues\":true,"
       << "\"logicalNoise\":{\"gates\":\"ALL\",\"initialization\":false,\"measurement\":false},"
       << "\"physicalNoise\":[{\"gateType\":\"I\",\"channel\":\"Depolarizing(" << pauli
       << ":1)\",\"channelInfidelity\":1}]}";
  file.close();
  ASSERT_TRUE(file);
}

////////////////////////////////////////////////////////////
/// @brief A loaded noise model keeps its original configuration identity after its file is edited, and a model loaded
///        from the edited file gets a different identity.
////////////////////////////////////////////////////////////
TEST(ExperimentDataExport, NoiseIdentityRemainsBoundToLoadedConfiguration) {
  RESOURCES_PATH /= "NoiseIdentityRemainsBoundToLoadedConfiguration";
  NOISE_CONFIG_DIR /= "NoiseIdentityRemainsBoundToLoadedConfiguration";
  std::filesystem::create_directories(NOISE_CONFIG_DIR);
  const auto file = NOISE_CONFIG_DIR / "mutable-noise.json";
  WriteNoiseFile(file, "X");
  Noise original("mutable-noise.json", {0.01, 0.1, 2});
  const auto initialIdentity = original.GetNoiseCacheIdentifier();
  WriteNoiseFile(file, "Z");
  Noise replacement("mutable-noise.json", {0.01, 0.1, 2});
  std::cout << "loaded channel=" << original.GetChannel(0)().GetChannelIdentifier()
            << " replacement=" << replacement.GetChannel(0)().GetChannelIdentifier()
            << " initial identity=" << initialIdentity
            << " current original identity=" << original.GetNoiseCacheIdentifier()
            << " replacement identity=" << replacement.GetNoiseCacheIdentifier() << '\n';
  EXPECT_EQ(original.GetNoiseCacheIdentifier(), initialIdentity);
  EXPECT_NE(original.GetNoiseCacheIdentifier(), replacement.GetNoiseCacheIdentifier());
}

////////////////////////////////////////////////////////////
/// @brief Editing the noise configuration cannot relabel trials saved from a loaded model.
////////////////////////////////////////////////////////////
TEST(ExperimentDataExport, EditedNoiseCannotRelabelExistingExperimentData) {
  RESOURCES_PATH /= "EditedNoiseCannotRelabelExistingExperimentData";
  DATA_PATH /= "EditedNoiseCannotRelabelExistingExperimentData";
  RESULTS_PATH /= "EditedNoiseCannotRelabelExistingExperimentData";
  NOISE_CONFIG_DIR /= "EditedNoiseCannotRelabelExistingExperimentData";
  std::filesystem::create_directories(NOISE_CONFIG_DIR);
  const auto file = NOISE_CONFIG_DIR / "changing.json";
  WriteNoiseFile(file, "X");
  Experiment original(
      "Memory(+Z)", "changing.json", {0.01, 0.1, 2}, "ChannelInfidelity(WRST)", "None", {"Native"}, "DensityMatrix");
  const auto initialPath = original.GetExperimentPaths().at("NATIVE");
  original.UpdateNoiseParameter(0.1, 0);
  original.Run(1, false);
  WriteNoiseFile(file, "Z");
  Experiment replacement(
      "Memory(+Z)", "changing.json", {0.01, 0.1, 2}, "ChannelInfidelity(WRST)", "None", {"Native"}, "DensityMatrix");
  const auto newPath = replacement.GetExperimentPaths().at("NATIVE");
  original.Export();
  replacement.UpdateNoiseParameter(0.1, 0);
  const auto inheritedCount = replacement.GetCumulativeTrialCount();
  replacement.Run(1, false);
  EXPECT_EQ(original.GetExperimentPaths().at("NATIVE"), initialPath);
  EXPECT_NE(original.GetExperimentPaths().at("NATIVE"), newPath);
  EXPECT_EQ(inheritedCount, 0U);
}

////////////////////////////////////////////////////////////
/// @brief Export throws when the trial destination cannot be written.
////////////////////////////////////////////////////////////
TEST(ExperimentDataExport, ExportReportsUnwritableTrialFile) {
  RESOURCES_PATH /= "ExportReportsUnwritableTrialFile";
  DATA_PATH /= "ExportReportsUnwritableTrialFile";
  RESULTS_PATH /= "ExportReportsUnwritableTrialFile";
  Experiment experiment(
      "Memory(+Z)",
      "Depolarizing[CodeCapacity]",
      {0.01, 0.1, 2},
      "ChannelInfidelity(WRST)",
      "None",
      {"Native"},
      "DensityMatrix");
  experiment.UpdateNoiseParameter(0.1, 0);
  experiment.Run(1, false);
  const auto path = DATA_PATH / experiment.GetExperimentPaths().at("NATIVE") / ToScientificString(0.1) /
      TrialStorageFile("DensityMatrix", 0, "data.bin.zst");
  std::filesystem::create_directories(path.parent_path());
  std::ofstream(path).close();
  std::filesystem::permissions(path, std::filesystem::perms::owner_read, std::filesystem::perm_options::replace);
  EXPECT_THROW(experiment.Export(), std::exception);
  std::filesystem::permissions(path, std::filesystem::perms::owner_all, std::filesystem::perm_options::replace);
  std::cout << "unwritable export resulting bytes=" << std::filesystem::file_size(path) << '\n';
}

////////////////////////////////////////////////////////////
/// @brief Shared fixed-fault Pauli samples have an exactly constant six-state average.
////////////////////////////////////////////////////////////
TEST(ExperimentDataExport, ExportedProposalGroupsRecoverZeroAverageVariance) {
  RESOURCES_PATH /= "SharedAverage";
  const auto dataRoot = GetTestDataPath() / "SharedAverage";
  std::filesystem::create_directories(dataRoot);
  // Retain earlier exports and claim a fresh directory for each invocation, including GTest repeats.
  for (std::size_t run = 0;; ++run) {
    DATA_PATH = dataRoot / ("run-" + std::to_string(run));
    if (std::filesystem::create_directory(DATA_PATH)) {
      break;
    }
  }
  Experiment experiment(
      "Memory(AVG)",
      "Depolarizing[CodeCapacity]",
      {0.01, 0.01, 1},
      "ChannelInfidelity(WRST)",
      "None",
      {"NATIVE"},
      "StabilizerState");
  experiment.UpdateNoiseParameter(0.01, 1);
  ASSERT_EQ(experiment.GetCumulativeTrialCount(), 0U);
  experiment.Run(300, false);
  experiment.Export();
  std::map<std::string, std::filesystem::path> directories;
  std::map<std::string, double> means;
  std::unordered_map<std::string, std::vector<std::vector<double>>> series;
  for (const auto& context : Circuit::GetComponentCircuitConfigurations("Memory(AVG)")) {
    const auto directory =
        DATA_PATH /
        Experiment::GetExperimentPath(
            context, "None", "Depolarizing[CodeCapacity]", "ChannelInfidelity(WRST)", "StabilizerState", "NATIVE") /
        ToScientificString(0.01);
    directories[context] = directory;
    std::ifstream input(directory / TrialStorageFile("StabilizerState", 1, "data.bin.zst"), std::ios::binary);
    ASSERT_TRUE(input);
    double sum = 0;
    double square = 0;
    double count = 0;
    std::vector<TrialData> rows;
    while (ReadCompressedTrialDataBatch(input, rows)) {
      for (const auto& row : rows) {
        double value = 1 - row.trialExpectation;
        sum += value;
        square += value * value;
        ++count;
      }
    }
    ASSERT_EQ(count, 300);
    means[context] = sum / count;
    series[context] = {{0.01}, {sum / count}, {(square - sum * sum / count) / (count * (count - 1))}};
  }
  const auto paired = ReadSharedComponentCovariance(directories, means, "StabilizerState", 1);
  ASSERT_TRUE(paired);
  ComponentCovariances covariance{{0.01, *paired}};
  const auto aggregate = Memory::AggregateData("AVG", series, {2, -1, -1}, 95, &covariance);
  EXPECT_NEAR(aggregate[1][0], 2.0 / 3, ROUNDING_TOLERANCE);
  constexpr double pairedVarianceTolerance = 1e-18;
  EXPECT_NEAR(aggregate[2][0], 0.0, pairedVarianceTolerance);
  EXPECT_GT(Memory::AggregateData("AVG", series, {2, -1, -1}, 95)[2][0], 0.0);
}

////////////////////////////////////////////////////////////
/// @brief Run-cluster covariance preserves unequal acceptance counts and retained extra acceptances; a proposal-group
///        file that cannot be parsed, or is missing, gives no covariance instead of an error.
////////////////////////////////////////////////////////////
TEST(ExperimentDataExport, SharedCovarianceIncludesRejectedAndExtraAcceptedProposals) {
  const auto root = DATA_PATH / "UnequalAcceptance";
  std::map<std::string, std::filesystem::path> directories{{"A", root / "A"}, {"B", root / "B"}};
  using Proposal = std::map<std::string, std::uint64_t>;
  const std::vector<std::vector<Proposal>> groups{
      {{{"A", 1}, {"B", 11}}, {{"A", 2}, {"B", 12}}}, {{{"A", 3}, {"B", 13}}}, {{{"A", 4}, {"B", 14}}}};
  for (const auto& [context, directory] : directories) {
    std::filesystem::create_directories(
        (directory / TrialStorageFile("DensityMatrix", 0, "data.bin.zst")).parent_path());
    std::ofstream proposals(directory / TrialStorageFile("DensityMatrix", 0, "proposal_groups.jsonl"));
    for (const auto& group : groups) {
      proposals << nlohmann::json(group).dump() << '\n';
    }
    std::vector<TrialData> rows;
    for (const auto& [seed, fidelity] : (context == "A")
             ? std::vector<std::pair<std::uint64_t, double>>{{1, 1}, {3, 0}, {4, 1}}
             : std::vector<std::pair<std::uint64_t, double>>{{11, 0}, {12, 0}, {13, 1}, {14, 1}}) {
      TrialData row;
      row.randomSeed = seed;
      row.trialWeight = 1;
      row.trialExpectation = fidelity;
      rows.push_back(row);
    }
    std::ofstream output(directory / TrialStorageFile("DensityMatrix", 0, "data.bin.zst"), std::ios::binary);
    WriteCompressedTrialDataBatch(output, rows);
    if (context == "A") {
      RejectedTrialData rejected;
      rejected.randomSeed = 2;
      std::ofstream rejects(
          directory / TrialStorageFile("DensityMatrix", 0, "rejected_configurations.bin.zst"), std::ios::binary);
      WriteCompressedRejectedConfigurationBatch(rejects, {rejected});
    }
  }
  const std::map<std::string, double> means{{"A", 1.0 / 3}, {"B", 0.5}};
  const auto covariance = ReadSharedComponentCovariance(directories, means, "DensityMatrix");
  ASSERT_TRUE(covariance);
  constexpr double covarianceTolerance = 1e-14;
  EXPECT_NEAR(covariance->at({"A", "A"}), 1.0 / 9, covarianceTolerance);
  EXPECT_NEAR(covariance->at({"B", "B"}), 9.0 / 64, covarianceTolerance);
  EXPECT_NEAR(covariance->at({"A", "B"}), -1.0 / 16, covarianceTolerance);
  {
    std::ofstream damaged(directories.at("A") / TrialStorageFile("DensityMatrix", 0, "proposal_groups.jsonl"));
    damaged << "[{\"A\": 1, \"B\":\n";
  }
  EXPECT_FALSE(ReadSharedComponentCovariance(directories, means, "DensityMatrix"));
  std::filesystem::remove(directories.at("B") / TrialStorageFile("DensityMatrix", 0, "proposal_groups.jsonl"));
  EXPECT_FALSE(ReadSharedComponentCovariance(directories, means, "DensityMatrix"));
}

////////////////////////////////////////////////////////////
/// @brief Constituent exports retain the configuration fingerprint loaded by their parent.
////////////////////////////////////////////////////////////
TEST(ExperimentDataExport, CompositeExportKeepsLoadedNoiseIdentity) {
  DATA_PATH /= "CompositeIdentity";
  NOISE_CONFIG_DIR /= "CompositeIdentity";
  std::filesystem::create_directories(NOISE_CONFIG_DIR);
  const auto file = NOISE_CONFIG_DIR / "composite.json";
  WriteNoiseFile(file, "X");
  Noise loaded("composite.json", {0.1, 0.1, 1});
  Experiment experiment(
      "Memory(AVG)", "composite.json", {0.1, 0.1, 1}, "ChannelInfidelity(WRST)", "None", {"NATIVE"}, "DensityMatrix");
  experiment.UpdateNoiseParameter(0.1, 0);
  experiment.Run(2, false);
  WriteNoiseFile(file, "Z");
  experiment.Export();
  for (const auto& context : Circuit::GetComponentCircuitConfigurations("Memory(AVG)")) {
    const auto expected = DATA_PATH /
        Experiment::GetExperimentPath(
                              context,
                              "None",
                              "composite.json",
                              "ChannelInfidelity(WRST)",
                              "DensityMatrix",
                              "NATIVE",
                              NoisePlacement::AFTER,
                              0,
                              loaded.GetNoiseCacheIdentifier()) /
        ToScientificString(0.1) / TrialStorageFile("DensityMatrix", 0, "data.bin.zst");
    EXPECT_TRUE(std::filesystem::exists(expected));
  }
  Noise copy = loaded;
  std::filesystem::remove(file);
  EXPECT_EQ(copy.GetNoiseCacheIdentifier(), loaded.GetNoiseCacheIdentifier());
  EXPECT_EQ(copy.GetNoiseIdentifier(true), loaded.GetNoiseIdentifier(true));
}

////////////////////////////////////////////////////////////
/// @brief A rejecting encoding's search stops where the unsampled tail is bounded; others keep every location.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, RejectingSearchStopsWhereTailMassIsBounded) {
  const double parameter = 0.01;
  const double tolerance = 0.1;
  Experiment rejecting(
      "Memory(+Z)",
      "Depolarizing[GateLevel(0)]",
      {parameter, parameter, 1},
      DEFAULT_PHYSICAL_METRIC,
      "FourTwoTwoCode(2)",
      {"Native"},
      "StabilizerState",
      false,
      false,
      0.85,
      true);
  const std::size_t locations = rejecting.GetFaultLocationCount();
  EXPECT_TRUE(rejecting.GetRelevantFaultCounts(parameter).contains(locations)) << "zero tolerance keeps every location";
  const auto counts = rejecting.GetRelevantFaultCounts(parameter, tolerance);
  const std::size_t high = *counts.rbegin();
  ASSERT_LT(high, locations);
  double zeroFaultMass = 0.0;
  double above = 0.0;
  double atHigh = 0.0;
  for (const auto& [k, probability] : rejecting.GetFaultDistribution(parameter)) {
    const double mass = probability * rejecting.GetTrialWeightDenormalizationFactor(parameter, k);
    if (k == 0) {
      zeroFaultMass = probability;
    }
    if (k > high) {
      above += mass;
    }
    if (k == high) {
      atHigh = mass;
    }
  }
  EXPECT_LE(above, tolerance * zeroFaultMass);
  EXPECT_GT(above + atHigh, tolerance * zeroFaultMass) << "the smallest bounded K is chosen";
  rejecting.UpdateNoiseParameter(parameter, 1);
  EXPECT_EQ(AdaptiveHighFaultCount(rejecting), high) << "switching strength keeps the bounded endpoint";

  Experiment correcting(
      "Memory(+Z)",
      "Depolarizing[GateLevel(0)]",
      {parameter, parameter, 1},
      DEFAULT_PHYSICAL_METRIC,
      "SteaneCode(1|3)",
      {"Native"},
      "StabilizerState",
      false,
      false,
      0.85,
      true);
  EXPECT_TRUE(correcting.GetRelevantFaultCounts(parameter, tolerance).contains(correcting.GetFaultLocationCount()));
}

////////////////////////////////////////////////////////////
/// @brief A stratum with only rejections converges once its accepted mass is bounded below the tolerance.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, RejectedOnlyStratumConvergesWhenNegligible) {
  const double parameter = 0.05;
  const double tolerance = 0.1;
  const double confidence = 95.0;
  Experiment experiment(
      "Memory(+Z)",
      "Depolarizing[GateLevel(0)]",
      {parameter, parameter, 1},
      DEFAULT_PHYSICAL_METRIC,
      "FourTwoTwoCode(2)",
      {"Native"},
      "StabilizerState",
      false,
      false,
      0.85,
      true);
  const auto distribution = experiment.GetFaultDistribution(parameter);
  double zeroFaultMass = 0.0;
  std::size_t peak = 1;
  double peakMass = 0.0;
  for (const auto& [k, probability] : distribution) {
    if (k == 0) {
      zeroFaultMass = probability;
    }
    if (k > 0 && probability > peakMass) {
      peak = k;
      peakMass = probability;
    }
  }
  const auto Upper = [confidence](double attempts) {
    return 1.0 - std::pow((1.0 - confidence / 100.0) / 2.0, 1.0 / attempts);
  };
  ASSERT_GT(peakMass * Upper(1.0), tolerance * zeroFaultMass) << "one attempt cannot bound the peak";
  for (const double attempts : {1.0, 1e9}) {
    experiment.UpdateNoiseParameter(parameter, peak);
    ExperimentStats stats;
    stats.totalConfigurationAttempts = attempts;
    AssignBatchStatistics(experiment, "NATIVE", "Memory(+Z)", {stats});
    const bool expected = (peakMass * Upper(attempts) <= tolerance * zeroFaultMass);
    const auto [converged, progress] = experiment.Converged(tolerance, confidence, {"NIS"});
    (void)progress;
    EXPECT_EQ(converged, expected) << attempts << " attempts";
    EXPECT_EQ(AcceptanceOnlyFaultCounts(experiment, "NATIVE", "Memory(+Z)").contains(peak), expected);
  }
}

////////////////////////////////////////////////////////////
/// @brief A rejecting run stops after the configured number of attempts.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, RejectingRunsRespectAttemptLimit) {
  const double parameter = 0.05;
  Experiment experiment(
      "Memory(+Z)",
      "Depolarizing[GateLevel(0)]",
      {parameter, parameter, 1},
      DEFAULT_PHYSICAL_METRIC,
      "FourTwoTwoCode(2)",
      {"Native"},
      "StabilizerState",
      false);
  const std::size_t locations = experiment.GetFaultLocationCount();
  experiment.UpdateNoiseParameter(parameter, locations);
  const std::size_t previous = EncodingBase::GetMaximumAttemptsPerTrial();
  for (const std::size_t limit : {std::size_t{1}, std::size_t{3}}) {
    EncodingBase::SetMaximumAttemptsPerTrial(limit);
    experiment.Run(20, false);
    const auto groups = BatchProposalSeeds(experiment);
    ASSERT_EQ(groups.size(), 20U);
    for (const auto& group : groups) {
      EXPECT_LE(group.size(), limit);
    }
  }
  EncodingBase::SetMaximumAttemptsPerTrial(previous);
  EXPECT_THROW(EncodingBase::SetMaximumAttemptsPerTrial(0), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Strata with attempts but no accepted trial give no fidelity row to any estimator.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, RejectedOnlyStrataHaveNoFidelityRow) {
  Experiment experiment(
      "Memory(+Z)",
      "Depolarizing",
      {0.003, 0.003, 1},
      DEFAULT_PHYSICAL_METRIC,
      "FourTwoTwoCode(2)",
      {"Native"},
      "StabilizerState",
      false);
  ExperimentStats accepted;
  AccumulateExperimentStats(accepted, 1.0, 0.9, 1.0, 1.0);
  AccumulateExperimentStats(accepted, 1.0, 0.8, 1.0, 1.0);
  ExperimentStats rejectedOnly;
  rejectedOnly.totalConfigurationAttempts = 50.0;
  const std::map<std::size_t, ExperimentStats> faultData = {{1, accepted}, {2, rejectedOnly}};
  const auto [nisData, nisSeries] = ComputeNISEstimators(faultData, 95.0);
  const auto [isData, isSeries] = ComputeISEstimators(experiment, 0.003, faultData, 95.0);
  const auto [risData, risSeries] = ComputeRISEstimators(experiment, 0.003, faultData, 95.0);
  for (const auto* data : {&nisData, &isData, &risData}) {
    EXPECT_TRUE(data->contains(1));
    EXPECT_FALSE(data->contains(2));
  }
  for (const auto* series : {&nisSeries, &isSeries, &risSeries}) {
    EXPECT_EQ(series->front(), std::vector<double>{1.0});
  }
}

////////////////////////////////////////////////////////////
/// @brief Takes an experiment folder's write lock through a separate open file, as another process would.
///
/// @param folder Existing experiment folder.
/// @return Descriptor holding the lock, or -1 when the lock is already held.
////////////////////////////////////////////////////////////
static int TestExperimentTryLockFolder(const std::filesystem::path& folder) {
  const int descriptor =
      ::open((folder / EXPERIMENT_WRITE_LOCK_FILENAME).c_str(), O_RDWR | O_CREAT | O_CLOEXEC, S_IRUSR | S_IWUSR);
  if (descriptor < 0) {
    return -1;
  }
  if (::flock(descriptor, LOCK_EX | LOCK_NB) != 0) {
    ::close(descriptor);
    return -1;
  }
  return descriptor;
}

////////////////////////////////////////////////////////////
/// @brief Export refuses a folder another run has locked, naming the folder and writing nothing there; once it holds
///        the lock, destroying a copy of the experiment keeps the folder locked and destroying the experiment frees it.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ExportRefusesExperimentFolderLockedByAnotherRun) {
  DATA_PATH = GetTestScratchPath() / "ExportWriteLock";
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::path folder;
  {
    Experiment experiment(
        "Memory(+Z)",
        "Depolarizing[CodeCapacity]",
        {0.01, 0.1, 2},
        DEFAULT_PHYSICAL_METRIC,
        "None",
        {"Native"},
        "DensityMatrix");
    folder = DATA_PATH / experiment.GetExperimentPaths().at(NATIVE_DECODER_IDENTIFIER);
    const auto strengthFolder = folder / ToScientificString(0.1);
    std::filesystem::create_directories(folder);
    const int otherRun = TestExperimentTryLockFolder(folder);
    ASSERT_GE(otherRun, 0);
    experiment.UpdateNoiseParameter(0.1, 0);
    experiment.Run(2, false);
    try {
      experiment.Export();
      ADD_FAILURE() << "Export wrote into a folder another run had locked.";
    } catch (const std::runtime_error& error) {
      const std::string message = error.what();
      EXPECT_NE(message.find("Another FaultSim run is writing"), std::string::npos) << message;
      EXPECT_NE(message.find(std::filesystem::weakly_canonical(folder).string()), std::string::npos) << message;
    }
    EXPECT_FALSE(std::filesystem::exists(strengthFolder));
    EXPECT_FALSE(std::filesystem::exists(folder / "ReplaySetup"));
    ::close(otherRun);

    ASSERT_NO_THROW(experiment.Export());
    EXPECT_TRUE(std::filesystem::exists(strengthFolder / TrialStorageFile("DensityMatrix", 0, "data.bin.zst")));
    {
      const Experiment copy = experiment;
    }
    EXPECT_LT(TestExperimentTryLockFolder(folder), 0);
  }
  const int afterRun = TestExperimentTryLockFolder(folder);
  EXPECT_GE(afterRun, 0);
  if (afterRun >= 0) {
    ::close(afterRun);
  }
}

////////////////////////////////////////////////////////////
/// @brief Counts the frames and records of a stored trial file.
///
/// @param file Accepted-trial file in the layout of WriteCompressedTrialDataBatch().
/// @return Number of frames and number of trial records.
////////////////////////////////////////////////////////////
static std::pair<std::size_t, std::size_t> TestExperimentCountStoredTrials(const std::filesystem::path& file) {
  std::ifstream input(file, std::ios::binary);
  std::vector<TrialData> trials;
  std::size_t frames = 0;
  std::size_t records = 0;
  while (ReadCompressedTrialDataBatch(input, trials)) {
    ++frames;
    records += trials.size();
  }
  return {frames, records};
}

////////////////////////////////////////////////////////////
/// @brief Builds the FourTwoTwo memory experiment used by the stored-statistics tests (rejected configurations kept).
///
/// @return Experiment at one strength, 10^-3, with the native decoder on the stabilizer backend.
////////////////////////////////////////////////////////////
static Experiment TestExperimentMakeFourTwoTwoExperiment() {
  return Experiment(
      "Memory(+Z)",
      "Depolarizing[GateLevel]",
      {1e-3, 1e-3, 1},
      DEFAULT_PHYSICAL_METRIC,
      "FourTwoTwoCode",
      {"Native"},
      "StabilizerState",
      false);
}

////////////////////////////////////////////////////////////
/// @brief Builds accepted trials with given weights and expectations and no sampled faults.
///
/// @param weightedExpectations Weight and expectation of each trial.
/// @return Trials in the given order.
////////////////////////////////////////////////////////////
static std::vector<TrialData> TestExperimentMakeTrials(
    const std::vector<std::pair<double, double>>& weightedExpectations) {
  std::vector<TrialData> trials;
  for (const auto& [weight, expectation] : weightedExpectations) {
    TrialData trial;
    trial.trialWeight = weight;
    trial.trialExpectation = expectation;
    trial.configurationAcceptanceProbability = 1.0;
    trial.SetFaultConfiguration({});
    trials.push_back(trial);
  }
  return trials;
}

////////////////////////////////////////////////////////////
/// @brief Overwrites the first Zstandard frame of a stored trial file while keeping its size prefix, as a damaged disk
///        block would, so the frame chain still looks complete but the frame cannot be decoded.
///
/// @param file Stored accepted-trial or rejected-configuration file with at least one frame.
////////////////////////////////////////////////////////////
static void TestExperimentDamageStoredFrame(const std::filesystem::path& file) {
  std::uint64_t frameBytes = 0;
  std::fstream damaged(file, std::ios::in | std::ios::out | std::ios::binary);
  damaged.read(reinterpret_cast<char*>(&frameBytes), sizeof(frameBytes));
  const std::string garbage(frameBytes, 'x');
  damaged.seekp(sizeof(frameBytes));
  damaged.write(garbage.data(), static_cast<std::streamsize>(garbage.size()));
  ASSERT_TRUE(damaged.good());
}

////////////////////////////////////////////////////////////
/// @brief A resumed export silently cuts off a partial trial frame and a partial proposal-group line left by a killed
///        run, and the earlier and new frames, lines and totals then read back completely.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ExportTrimsInterruptedTrialAppend) {
  DATA_PATH = GetTestScratchPath() / "ExportTrimsInterruptedAppend";
  std::filesystem::remove_all(DATA_PATH);
  const auto MakeExperiment = [] {
    return Experiment(
        "Memory(+Z)",
        "Depolarizing[CodeCapacity]",
        {0.01, 0.01, 1},
        DEFAULT_PHYSICAL_METRIC,
        "None",
        {"Native"},
        "StabilizerState");
  };
  std::filesystem::path strengthFolder;
  {
    auto first = MakeExperiment();
    first.UpdateNoiseParameter(0.01, 1);
    first.Run(4, false);
    first.Export();
    strengthFolder = DATA_PATH / first.GetExperimentPaths().at(NATIVE_DECODER_IDENTIFIER) / ToScientificString(0.01);
  }
  const auto dataFile = strengthFolder / "1_data.bin.zst";
  const auto proposalFile = strengthFolder / "1_proposal_groups.jsonl";
  const auto completeBytes = std::filesystem::file_size(dataFile);
  {
    const std::uint64_t promisedFrameBytes = 1000;
    std::ofstream partialFrame(dataFile, std::ios::binary | std::ios::app);
    partialFrame.write(reinterpret_cast<const char*>(&promisedFrameBytes), sizeof(promisedFrameBytes));
    partialFrame << "cut";
    std::ofstream partialLine(proposalFile, std::ios::app);
    partialLine << "[{\"Memory(+Z)\":";
  }

  LOGGING = Logging::INFO;
  std::string output;
  {
    auto resumed = MakeExperiment();
    resumed.UpdateNoiseParameter(0.01, 1);
    resumed.Run(3, false);
    const TestExperimentScopedStreamCapture capture;
    resumed.Export();
    output = capture.Output();
  }
  EXPECT_EQ(output.find(dataFile.filename().string()), std::string::npos) << output;
  EXPECT_EQ(output.find(proposalFile.filename().string()), std::string::npos) << output;
  EXPECT_GT(std::filesystem::file_size(dataFile), completeBytes);

  EXPECT_EQ(TestExperimentCountStoredTrials(dataFile), (std::pair<std::size_t, std::size_t>{2, 7}));
  std::ifstream groups(proposalFile);
  std::string line;
  while (std::getline(groups, line)) {
    EXPECT_FALSE(nlohmann::json::parse(line, nullptr, false).is_discarded()) << line;
  }
  EXPECT_DOUBLE_EQ(ReadExperimentStatsFromFile(strengthFolder / "1_cumulative_stats.bin").totalNumTrials, 7.0);
}

////////////////////////////////////////////////////////////
/// @brief A short cumulative_stats.bin is silently rebuilt from the stored accepted and rejected records with exactly
///        the totals Export wrote, and the next export rewrites it; when the trial frames cannot be decoded either,
///        the stratum loads as empty and the next export deletes its files and starts it with only the new records.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, UnreadableCumulativeStatsAreRebuiltFromStoredTrials) {
  DATA_PATH = GetTestScratchPath() / "RebuildCumulativeStats";
  std::filesystem::remove_all(DATA_PATH);
  double noiseParameter = 0.0;
  std::string circuitConfig;
  std::filesystem::path statsFile;
  ExperimentStats written;
  {
    auto experiment = TestExperimentMakeFourTwoTwoExperiment();
    noiseParameter = experiment.GetNoiseParameters().front();
    circuitConfig = CircuitIdealObservableExpectation(experiment).begin()->first;
    experiment.UpdateNoiseParameter(noiseParameter, 1);
    AssignBatchTrialData(
        experiment, NATIVE_DECODER_IDENTIFIER, circuitConfig, TestExperimentMakeTrials({{1.0, 0.5}, {2.0, 0.25}}));
    AssignBatchRejectedConfigurations(
        experiment, NATIVE_DECODER_IDENTIFIER, circuitConfig, std::vector<SampledFaultConfiguration>(2));
    experiment.Export();
    AssignBatchTrialData(experiment, NATIVE_DECODER_IDENTIFIER, circuitConfig, TestExperimentMakeTrials({{0.5, 1.0}}));
    AssignBatchRejectedConfigurations(
        experiment, NATIVE_DECODER_IDENTIFIER, circuitConfig, std::vector<SampledFaultConfiguration>(1));
    experiment.Export();
    statsFile = DATA_PATH / experiment.GetExperimentPaths().at(NATIVE_DECODER_IDENTIFIER) /
        ToScientificString(noiseParameter) / "1_cumulative_stats.bin";
    written = ReadExperimentStatsFromFile(statsFile);
  }
  ASSERT_DOUBLE_EQ(written.totalNumTrials, 3.0);
  ASSERT_DOUBLE_EQ(written.totalConfigurationAttempts, 6.0);
  std::filesystem::resize_file(statsFile, 4 * sizeof(double));

  LOGGING = Logging::INFO;
  {
    auto resumed = TestExperimentMakeFourTwoTwoExperiment();
    std::string output;
    {
      const TestExperimentScopedStreamCapture capture;
      resumed.UpdateNoiseParameter(noiseParameter, 1);
      output = capture.Output();
    }
    EXPECT_EQ(output.find(statsFile.filename().string()), std::string::npos) << output;
    EXPECT_EQ(resumed.GetCumulativeTrialCount(), 3U);
    AssignBatchTrialData(resumed, NATIVE_DECODER_IDENTIFIER, circuitConfig, {});
    resumed.Export();
  }
  const auto rebuilt = ReadExperimentStatsFromFile(statsFile);
  EXPECT_DOUBLE_EQ(rebuilt.totalWeightSum, written.totalWeightSum);
  EXPECT_DOUBLE_EQ(rebuilt.totalSqrWeightSum, written.totalSqrWeightSum);
  EXPECT_DOUBLE_EQ(rebuilt.totalWeightExpectSum, written.totalWeightExpectSum);
  EXPECT_DOUBLE_EQ(rebuilt.totalSqrWeightExpectSum, written.totalSqrWeightExpectSum);
  EXPECT_DOUBLE_EQ(rebuilt.totalSqrWeightSqrExpectSum, written.totalSqrWeightSqrExpectSum);
  EXPECT_DOUBLE_EQ(rebuilt.totalNumTrials, written.totalNumTrials);
  EXPECT_DOUBLE_EQ(rebuilt.totalExpectationSum, written.totalExpectationSum);
  EXPECT_DOUBLE_EQ(rebuilt.totalConfigurationAttempts, written.totalConfigurationAttempts);
  EXPECT_DOUBLE_EQ(rebuilt.minimumTrialExpectation, written.minimumTrialExpectation);
  EXPECT_DOUBLE_EQ(rebuilt.maximumTrialExpectation, written.maximumTrialExpectation);

  const auto stratumFolder = statsFile.parent_path();
  std::filesystem::resize_file(statsFile, sizeof(double));
  TestExperimentDamageStoredFrame(stratumFolder / "1_data.bin.zst");
  auto restarted = TestExperimentMakeFourTwoTwoExperiment();
  ASSERT_NO_THROW(restarted.UpdateNoiseParameter(noiseParameter, 1));
  EXPECT_EQ(restarted.GetCumulativeTrialCount(), 0U);
  AssignBatchTrialData(restarted, NATIVE_DECODER_IDENTIFIER, circuitConfig, TestExperimentMakeTrials({{1.0, 0.75}}));
  ASSERT_NO_THROW(restarted.Export());
  const auto fresh = ReadExperimentStatsFromFile(statsFile);
  EXPECT_DOUBLE_EQ(fresh.totalNumTrials, 1.0);
  EXPECT_DOUBLE_EQ(fresh.totalConfigurationAttempts, 1.0);
  EXPECT_EQ(
      TestExperimentCountStoredTrials(stratumFolder / "1_data.bin.zst"), (std::pair<std::size_t, std::size_t>{1, 1}));
  EXPECT_EQ(std::filesystem::file_size(stratumFolder / "1_rejected_configurations.bin.zst"), 0U);
}

////////////////////////////////////////////////////////////
/// @brief Import reads a stratum whose committed trial frame cannot be decoded as having no data instead of failing:
///        the always-accept reference keeps the stored totals and the rejection target gets none, nothing about the
///        stratum is cached or recorded as a collation source, and its statistics file is discarded. The next import
///        then gives the reference none too, and the next load and export restart the stratum, whose totals then match
///        its files.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ImportTreatsUndecodableStratumAsEmpty) {
  DATA_PATH = GetTestScratchPath() / "ImportUndecodableStratum";
  RESULTS_PATH = GetTestScratchPath() / "ImportUndecodableStratumResults";
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::remove_all(RESULTS_PATH);
  const std::string noiseFile = CreateNoiseFile(
      "test_experiment_import_undecodable_stratum.json",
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
  Experiment experiment(
      "Memory(+Z)", noiseFile, {1e-4, 1e-2, 3}, DEFAULT_PHYSICAL_METRIC, "None", {"Native"}, "StabilizerState", false);
  const double reference = 1e-4;
  const double target = 1e-2;
  ASSERT_FALSE(TargetSharesReferenceSampling(experiment, reference, target));
  experiment.UpdateNoiseParameter(reference, 1);
  experiment.Run(3, false);
  experiment.Export();
  const auto path = experiment.GetExperimentPaths().at(NATIVE_DECODER_IDENTIFIER);
  const auto stratumFolder = DATA_PATH / path / ToScientificString(reference);
  const auto statsFile = stratumFolder / "1_cumulative_stats.bin";
  const double storedTrials = ReadExperimentStatsFromFile(statsFile).totalNumTrials;
  ASSERT_GT(storedTrials, 0.0);
  TestExperimentDamageStoredFrame(stratumFolder / "1_data.bin.zst");
  const auto collated = RESULTS_PATH / "CollatedData" / path;
  std::filesystem::create_directories(collated);
  const auto CacheEntries = [&] {
    const auto cacheRoot = collated / "ImportCache";
    return (
        std::filesystem::exists(cacheRoot)
            ? std::distance(std::filesystem::directory_iterator(cacheRoot), std::filesystem::directory_iterator())
            : 0);
  };
  const auto SourcesListStratum = [&] {
    std::ifstream sources(collated / (ToScientificString(reference) + "_data.bin.sources"));
    std::string line;
    while (std::getline(sources, line)) {
      if (line.starts_with("1 ")) {
        return true;
      }
    }
    return false;
  };

  std::map<std::int64_t, std::map<std::size_t, ExperimentStats>> imported;
  ASSERT_NO_THROW(imported = experiment.Import(reference, {reference, target}, {1}, "Native", 10, false));
  EXPECT_DOUBLE_EQ(imported.at(QuantizeDouble(reference)).at(1).totalNumTrials, storedTrials);
  EXPECT_DOUBLE_EQ(imported.at(QuantizeDouble(target)).at(1).totalNumTrials, 0.0);
  EXPECT_EQ(CacheEntries(), 0);
  EXPECT_FALSE(SourcesListStratum());

  EXPECT_FALSE(std::filesystem::exists(statsFile));

  ASSERT_NO_THROW(imported = experiment.Import(reference, {reference}, {1}, "Native", 10, false));
  EXPECT_DOUBLE_EQ(imported.at(QuantizeDouble(reference)).at(1).totalNumTrials, 0.0);
  EXPECT_EQ(CacheEntries(), 0);
  EXPECT_FALSE(SourcesListStratum());

  Experiment resumed(
      "Memory(+Z)", noiseFile, {1e-4, 1e-2, 3}, DEFAULT_PHYSICAL_METRIC, "None", {"Native"}, "StabilizerState", false);
  resumed.UpdateNoiseParameter(reference, 1);
  EXPECT_EQ(resumed.GetCumulativeTrialCount(), 0U);
  resumed.Run(2, false);
  resumed.Export();
  EXPECT_DOUBLE_EQ(ReadExperimentStatsFromFile(statsFile).totalNumTrials, 2.0);
  EXPECT_EQ(
      TestExperimentCountStoredTrials(stratumFolder / "1_data.bin.zst"), (std::pair<std::size_t, std::size_t>{1, 2}));
}

////////////////////////////////////////////////////////////
/// @brief Import ignores accepted and rejected records appended after a stratum's statistics were written: the totals
///        at the reference and the reweighted totals at a rejection target equal those of the committed records.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ImportIgnoresUncommittedRecords) {
  DATA_PATH = GetTestScratchPath() / "ImportUncommittedRecords";
  RESULTS_PATH = GetTestScratchPath() / "ImportUncommittedRecordsResults";
  std::filesystem::remove_all(DATA_PATH);
  std::filesystem::remove_all(RESULTS_PATH);
  Experiment experiment(
      "Memory(+Z)",
      "AmplitudeDamping[GateLevel]",
      {1e-4, 1e-2, 3},
      DEFAULT_PHYSICAL_METRIC,
      "FourTwoTwoCode",
      {"Native"},
      "StabilizerState",
      false);
  const double reference = 1e-4;
  const double target = 1e-2;
  ASSERT_FALSE(TargetSharesReferenceSampling(experiment, reference, target));
  experiment.UpdateNoiseParameter(reference, 1);
  experiment.Run(8, false);
  experiment.Export();
  const auto path = experiment.GetExperimentPaths().at(NATIVE_DECODER_IDENTIFIER);
  const auto stratumFolder = DATA_PATH / path / ToScientificString(reference);
  const auto dataFile = stratumFolder / "1_data.bin.zst";
  const auto rejectedFile = stratumFolder / "1_rejected_configurations.bin.zst";
  const auto ImportFresh = [&] {
    std::filesystem::remove_all(RESULTS_PATH);
    std::filesystem::create_directories(RESULTS_PATH / "CollatedData" / path);
    return experiment.Import(reference, {reference, target}, {1}, "Native", 10, false);
  };
  const auto committed = ImportFresh();
  const auto& committedTarget = committed.at(QuantizeDouble(target)).at(1);
  ASSERT_GT(committedTarget.totalConfigurationAttempts, 0.0);

  std::string committedTrialBytes;
  {
    std::ifstream input(dataFile, std::ios::binary);
    committedTrialBytes.assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
  }
  ASSERT_FALSE(committedTrialBytes.empty());
  {
    std::ofstream data(dataFile, std::ios::binary | std::ios::app);
    data << committedTrialBytes;
    std::ofstream rejected(rejectedFile, std::ios::binary | std::ios::app);
    WriteCompressedRejectedConfigurationBatch(rejected, std::vector<RejectedTrialData>(3));
  }
  const auto appended = ImportFresh();
  for (const double strength : {reference, target}) {
    SCOPED_TRACE(strength);
    const auto& expected = committed.at(QuantizeDouble(strength)).at(1);
    const auto& actual = appended.at(QuantizeDouble(strength)).at(1);
    EXPECT_DOUBLE_EQ(actual.totalNumTrials, expected.totalNumTrials);
    EXPECT_DOUBLE_EQ(actual.totalConfigurationAttempts, expected.totalConfigurationAttempts);
    EXPECT_DOUBLE_EQ(actual.totalWeightSum, expected.totalWeightSum);
    EXPECT_DOUBLE_EQ(actual.totalWeightExpectSum, expected.totalWeightExpectSum);
  }
}

////////////////////////////////////////////////////////////
/// @brief A run killed after appending accepted trials but before the rejected configurations, or after both but
///        before the statistics, leaves records past the committed lengths; the next export cuts them off, so the
///        stored totals count exactly the stored records and commit the files' full lengths.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ExportCommitsBatchesThroughStatisticsFile) {
  for (const bool rejectedWritten : {false, true}) {
    SCOPED_TRACE(rejectedWritten ? "killed before the statistics" : "killed before the rejected configurations");
    DATA_PATH = GetTestScratchPath() / "ExportCommitsBatches";
    std::filesystem::remove_all(DATA_PATH);
    double noiseParameter = 0.0;
    std::string circuitConfig;
    std::filesystem::path stratumFolder;
    {
      auto experiment = TestExperimentMakeFourTwoTwoExperiment();
      noiseParameter = experiment.GetNoiseParameters().front();
      circuitConfig = CircuitIdealObservableExpectation(experiment).begin()->first;
      experiment.UpdateNoiseParameter(noiseParameter, 1);
      AssignBatchTrialData(
          experiment, NATIVE_DECODER_IDENTIFIER, circuitConfig, TestExperimentMakeTrials({{1.0, 0.5}, {1.0, 0.25}}));
      AssignBatchRejectedConfigurations(
          experiment, NATIVE_DECODER_IDENTIFIER, circuitConfig, std::vector<SampledFaultConfiguration>(3));
      experiment.Export();
      stratumFolder = DATA_PATH / experiment.GetExperimentPaths().at(NATIVE_DECODER_IDENTIFIER) /
          ToScientificString(noiseParameter);
    }
    const auto dataFile = stratumFolder / "1_data.bin.zst";
    const auto rejectedFile = stratumFolder / "1_rejected_configurations.bin.zst";
    const auto statsFile = stratumFolder / "1_cumulative_stats.bin";
    {
      std::ofstream data(dataFile, std::ios::binary | std::ios::app);
      WriteCompressedTrialDataBatch(data, TestExperimentMakeTrials({{1.0, 1.0}, {1.0, 1.0}, {1.0, 1.0}}));
    }
    if (rejectedWritten) {
      std::ofstream rejected(rejectedFile, std::ios::binary | std::ios::app);
      WriteCompressedRejectedConfigurationBatch(rejected, std::vector<RejectedTrialData>(5));
    }

    {
      auto resumed = TestExperimentMakeFourTwoTwoExperiment();
      resumed.UpdateNoiseParameter(noiseParameter, 1);
      EXPECT_EQ(resumed.GetCumulativeTrialCount(), 2U);
      AssignBatchTrialData(resumed, NATIVE_DECODER_IDENTIFIER, circuitConfig, TestExperimentMakeTrials({{1.0, 0.75}}));
      AssignBatchRejectedConfigurations(
          resumed, NATIVE_DECODER_IDENTIFIER, circuitConfig, std::vector<SampledFaultConfiguration>(1));
      resumed.Export();
    }
    StoredTrialLengths committed;
    const auto stats = ReadExperimentStatsFromFile(statsFile, &committed);
    EXPECT_DOUBLE_EQ(stats.totalNumTrials, 3.0);
    EXPECT_DOUBLE_EQ(stats.totalConfigurationAttempts, 7.0);
    EXPECT_EQ(TestExperimentCountStoredTrials(dataFile), (std::pair<std::size_t, std::size_t>{2, 3}));
    EXPECT_EQ(committed.trialBytes, std::filesystem::file_size(dataFile));
    EXPECT_EQ(committed.rejectedBytes, std::filesystem::file_size(rejectedFile));
    const auto stored = RebuildExperimentStatsFromTrialFiles(
        dataFile, rejectedFile, GetCompleteStoredTrialLengths(stratumFolder, "StabilizerState", 1), true);
    EXPECT_DOUBLE_EQ(stored.totalNumTrials, stats.totalNumTrials);
    EXPECT_DOUBLE_EQ(stored.totalConfigurationAttempts, stats.totalConfigurationAttempts);
    EXPECT_DOUBLE_EQ(stored.totalWeightExpectSum, stats.totalWeightExpectSum);
  }
}

////////////////////////////////////////////////////////////
/// @brief A run that loaded a stratum before another run appended to it and exited keeps that other run's batch when it
///        exports: both batches stay in the files and the committed totals are their sum.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ExportKeepsBatchCommittedByAnotherRunAfterLoading) {
  DATA_PATH = GetTestScratchPath() / "ExportAfterAnotherRunCommitted";
  std::filesystem::remove_all(DATA_PATH);
  auto first = TestExperimentMakeFourTwoTwoExperiment();
  const double noiseParameter = first.GetNoiseParameters().front();
  const std::string circuitConfig = CircuitIdealObservableExpectation(first).begin()->first;
  first.UpdateNoiseParameter(noiseParameter, 1);
  {
    auto second = TestExperimentMakeFourTwoTwoExperiment();
    second.UpdateNoiseParameter(noiseParameter, 1);
    AssignBatchTrialData(
        second, NATIVE_DECODER_IDENTIFIER, circuitConfig, TestExperimentMakeTrials({{1.0, 0.5}, {1.0, 0.25}}));
    AssignBatchRejectedConfigurations(
        second, NATIVE_DECODER_IDENTIFIER, circuitConfig, std::vector<SampledFaultConfiguration>(2));
    second.Export();
  }
  AssignBatchTrialData(first, NATIVE_DECODER_IDENTIFIER, circuitConfig, TestExperimentMakeTrials({{1.0, 0.75}}));
  AssignBatchRejectedConfigurations(
      first, NATIVE_DECODER_IDENTIFIER, circuitConfig, std::vector<SampledFaultConfiguration>(1));
  first.Export();

  const auto stratumFolder =
      DATA_PATH / first.GetExperimentPaths().at(NATIVE_DECODER_IDENTIFIER) / ToScientificString(noiseParameter);
  const auto dataFile = stratumFolder / "1_data.bin.zst";
  const auto rejectedFile = stratumFolder / "1_rejected_configurations.bin.zst";
  const auto stats = ReadExperimentStatsFromFile(stratumFolder / "1_cumulative_stats.bin");
  EXPECT_DOUBLE_EQ(stats.totalNumTrials, 3.0);
  EXPECT_DOUBLE_EQ(stats.totalConfigurationAttempts, 6.0);
  EXPECT_DOUBLE_EQ(stats.totalWeightExpectSum, 1.5);
  EXPECT_EQ(TestExperimentCountStoredTrials(dataFile), (std::pair<std::size_t, std::size_t>{2, 3}));
  const auto stored = RebuildExperimentStatsFromTrialFiles(
      dataFile, rejectedFile, GetCompleteStoredTrialLengths(stratumFolder, "StabilizerState", 1), true);
  EXPECT_DOUBLE_EQ(stored.totalNumTrials, stats.totalNumTrials);
  EXPECT_DOUBLE_EQ(stored.totalConfigurationAttempts, stats.totalConfigurationAttempts);
}

////////////////////////////////////////////////////////////
/// @brief A committed proposal-group line that does not parse is damage: the covariance reader discards the stratum's
///        statistics file, the next load marks the stratum damaged, and the next export restarts it with totals and
///        proposal groups that match its files.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, UnparseableProposalGroupRestartsStratum) {
  DATA_PATH = GetTestScratchPath() / "UnparseableProposalGroup";
  std::filesystem::remove_all(DATA_PATH);
  const std::string noiseScheme = "Depolarizing[CodeCapacity]";
  const auto RunAndExport = [&](std::size_t runs) {
    Experiment experiment(
        "Memory(AVG)", noiseScheme, {0.01, 0.01, 1}, DEFAULT_PHYSICAL_METRIC, "None", {"NATIVE"}, "StabilizerState");
    experiment.UpdateNoiseParameter(0.01, 1);
    experiment.Run(runs, false);
    experiment.Export();
  };
  RunAndExport(4);
  const auto stratumFolder =
      DATA_PATH /
      Experiment::GetExperimentPath(
          "Memory(+Z)", "None", noiseScheme, DEFAULT_PHYSICAL_METRIC, "StabilizerState", NATIVE_DECODER_IDENTIFIER) /
      ToScientificString(0.01);
  const auto proposalFile = stratumFolder / "1_proposal_groups.jsonl";
  const auto statsFile = stratumFolder / "1_cumulative_stats.bin";
  ASSERT_TRUE(std::filesystem::exists(statsFile));
  ASSERT_GT(std::filesystem::file_size(proposalFile), 0U);
  {
    std::fstream damaged(proposalFile, std::ios::binary | std::ios::in | std::ios::out);
    damaged.put('#');
  }

  EXPECT_FALSE(
      ReadSharedComponentCovariance({{"Memory(+Z)", stratumFolder}}, {{"Memory(+Z)", 0.0}}, "StabilizerState", 1));
  EXPECT_FALSE(std::filesystem::exists(statsFile));
  RunAndExport(2);
  EXPECT_DOUBLE_EQ(ReadExperimentStatsFromFile(statsFile).totalNumTrials, 2.0);
  EXPECT_EQ(
      TestExperimentCountStoredTrials(stratumFolder / "1_data.bin.zst"), (std::pair<std::size_t, std::size_t>{1, 2}));
  EXPECT_EQ(ReadCommittedProposalGroups(proposalFile, std::filesystem::file_size(proposalFile)).size(), 2U);
}

////////////////////////////////////////////////////////////
/// @brief The shared-component covariance reader ignores an accepted trial or a rejected configuration appended, with
///        its proposal group, after the stratum's statistics were written, and returns the covariance of the
///        committed records.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, SharedComponentCovarianceIgnoresUncommittedRecords) {
  const auto directory = GetTestScratchPath() / "SharedComponentCovarianceUncommitted";
  constexpr std::uint64_t uncommittedSeed = 6;
  // Committed infidelities 0, 1/2, 1 and 1/2 have mean 1/2; with six one-proposal groups (four accepted, two
  // rejected) the covariance is (2 / 8^2) * 6 / 5.
  constexpr double expectedCovariance = 0.0375;
  for (const bool appendAccepted : {true, false}) {
    SCOPED_TRACE(appendAccepted ? "uncommitted accepted trial" : "uncommitted rejected configuration");
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto MakeTrial = [](std::uint64_t seed, double expectation) {
      TrialData trial;
      trial.randomSeed = seed;
      trial.trialWeight = 1.0;
      trial.trialExpectation = expectation;
      trial.configurationAcceptanceProbability = 1.0;
      return trial;
    };
    const auto MakeRejected = [](std::uint64_t seed) {
      RejectedTrialData row;
      row.randomSeed = seed;
      return row;
    };
    {
      std::ofstream data(directory / "1_data.bin.zst", std::ios::binary);
      WriteCompressedTrialDataBatch(data, {MakeTrial(0, 1.0), MakeTrial(1, 0.5), MakeTrial(2, 0.0), MakeTrial(3, 0.5)});
      std::ofstream rejected(directory / "1_rejected_configurations.bin.zst", std::ios::binary);
      WriteCompressedRejectedConfigurationBatch(rejected, {MakeRejected(4), MakeRejected(5)});
      std::ofstream proposals(directory / "1_proposal_groups.jsonl");
      for (std::uint64_t seed = 0; seed < uncommittedSeed; ++seed) {
        proposals << "[{\"A\":" << seed << "}]\n";
      }
    }
    WriteExperimentStatsToFile(directory / "1_cumulative_stats.bin", {});
    const auto Covariance = [&] {
      return ReadSharedComponentCovariance({{"A", directory}}, {{"A", 0.5}}, "StabilizerState", 1);
    };
    const auto committed = Covariance();
    ASSERT_TRUE(committed.has_value());
    EXPECT_NEAR(committed->at({"A", "A"}), expectedCovariance, ROUNDING_TOLERANCE);

    if (appendAccepted) {
      std::ofstream data(directory / "1_data.bin.zst", std::ios::binary | std::ios::app);
      WriteCompressedTrialDataBatch(data, {MakeTrial(uncommittedSeed, 0.0)});
    } else {
      std::ofstream rejected(directory / "1_rejected_configurations.bin.zst", std::ios::binary | std::ios::app);
      WriteCompressedRejectedConfigurationBatch(rejected, {MakeRejected(uncommittedSeed)});
    }
    {
      std::ofstream proposals(directory / "1_proposal_groups.jsonl", std::ios::app);
      proposals << "[{\"A\":" << uncommittedSeed << "}]\n";
    }
    const auto afterAppend = Covariance();
    ASSERT_TRUE(afterAppend.has_value());
    EXPECT_EQ(*afterAppend, *committed);
  }
  std::filesystem::remove_all(directory);
}

////////////////////////////////////////////////////////////
/// @brief Memory(AVG), Memory(WRST) and a standalone Memory(+Z) run add to the shared Memory(+Z) folder without
///        clearing each other's trials, because the replay-setup check compares only that folder's own context; a
///        changed circuit body in the saved setup still clears the folder.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, CompositeRunsKeepSharedComponentTrials) {
  DATA_PATH = GetTestScratchPath() / "CompositeSharedComponentFolder";
  std::filesystem::remove_all(DATA_PATH);
  const std::string noiseScheme = "Depolarizing[CodeCapacity]";
  const auto RunAndExport = [&](const std::string& circuitName) {
    Experiment experiment(
        circuitName, noiseScheme, {0.1, 0.1, 1}, DEFAULT_PHYSICAL_METRIC, "None", {"Native"}, "DensityMatrix");
    experiment.UpdateNoiseParameter(0.1, 0);
    experiment.Run(2, false);
    experiment.Export();
  };
  const auto folder =
      DATA_PATH /
      Experiment::GetExperimentPath(
          "Memory(+Z)", "None", noiseScheme, DEFAULT_PHYSICAL_METRIC, "DensityMatrix", NATIVE_DECODER_IDENTIFIER);
  const auto statsFile =
      folder / ToScientificString(0.1) / TrialStorageFile("DensityMatrix", 0, "cumulative_stats.bin");
  const auto StoredTrials = [&] { return ReadExperimentStatsFromFile(statsFile).totalNumTrials; };

  RunAndExport("Memory(AVG)");
  ASSERT_DOUBLE_EQ(StoredTrials(), 2.0);
  RunAndExport("Memory(WRST)");
  EXPECT_DOUBLE_EQ(StoredTrials(), 4.0);
  RunAndExport("Memory(+Z)");
  EXPECT_DOUBLE_EQ(StoredTrials(), 6.0);

  const auto setupFile = folder / "ReplaySetup" / "setup.json";
  nlohmann::json setup;
  {
    std::ifstream input(setupFile);
    setup = nlohmann::json::parse(input);
  }
  setup["circuit"].push_back(setup["circuit"].front());
  {
    std::ofstream output(setupFile, std::ios::trunc);
    output << setup.dump();
  }
  RunAndExport("Memory(+Z)");
  EXPECT_DOUBLE_EQ(StoredTrials(), 2.0);
}

////////////////////////////////////////////////////////////
/// @brief An unreadable saved replay setup is treated as a different setup: the stored trials are cleared, the current
///        setup is saved, and only the new run's trials remain; the clearing note is silent at INFO and printed at
///        VERBOSE.
////////////////////////////////////////////////////////////
TEST_F(ExperimentTest, ExportClearsTrialsFromDifferentReplaySetup) {
  const auto MakeExperiment = [] {
    return Experiment(
        "Memory(+Z)",
        "Depolarizing[CodeCapacity]",
        {0.01, 0.1, 2},
        DEFAULT_PHYSICAL_METRIC,
        "None",
        {"Native"},
        "DensityMatrix");
  };
  for (const Logging level : {Logging::INFO, Logging::VERBOSE}) {
    SCOPED_TRACE((level == Logging::VERBOSE) ? "verbose" : "info");
    DATA_PATH = GetTestScratchPath() / "ExportReplaySetupMismatch";
    std::filesystem::remove_all(DATA_PATH);
    std::filesystem::path folder;
    {
      auto experiment = MakeExperiment();
      folder = DATA_PATH / experiment.GetExperimentPaths().at(NATIVE_DECODER_IDENTIFIER);
      experiment.UpdateNoiseParameter(0.1, 0);
      experiment.Run(2, false);
      experiment.Export();
    }
    const auto setupFile = folder / "ReplaySetup" / "setup.json";
    ASSERT_TRUE(std::filesystem::exists(setupFile));
    {
      std::ofstream damaged(setupFile, std::ios::trunc);
      damaged << "{\"circuit\": not json";
    }
    const auto dataFile = folder / ToScientificString(0.1) / TrialStorageFile("DensityMatrix", 0, "data.bin.zst");

    auto resumed = MakeExperiment();
    resumed.UpdateNoiseParameter(0.1, 0);
    resumed.Run(1, false);
    LOGGING = level;
    std::string output;
    {
      const TestExperimentScopedStreamCapture capture;
      ASSERT_NO_THROW(resumed.Export());
      output = capture.Output();
    }
    LOGGING = Logging::INFO;
    const bool noted = (output.find("Note: cleared the stored trials of") != std::string::npos);
    EXPECT_EQ(noted, (level == Logging::VERBOSE)) << output;
    EXPECT_EQ(TestExperimentCountStoredTrials(dataFile), (std::pair<std::size_t, std::size_t>{1, 1}));
    std::ifstream saved(setupFile);
    EXPECT_FALSE(nlohmann::json::parse(saved, nullptr, false).is_discarded());
    EXPECT_TRUE(std::filesystem::exists(folder / EXPERIMENT_WRITE_LOCK_FILENAME));
  }
}
