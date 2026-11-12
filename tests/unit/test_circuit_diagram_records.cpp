////////////////////////////////////////////////////////////
/// @file test_circuit_diagram_records.cpp
/// @brief Uniform indexed replay selection, cache invalidation, and corruption handling.
///
/// Exercises compressed-frame indexes, record counts and deterministic sampling.
/// Quota tests cover independent accepted/rejected budgets, repeated stratum
/// selection and exhausted sources; record tests cover index corruption and an unwritable index.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Visualization/CircuitTrace.hpp>

#include <array>
#include <chrono>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include <set>
#include <sstream>
#include <test_paths.hpp>
#include <zstd.h>

////////////////////////////////////////////////////////////
/// @brief Permitted deviation, about five binomial standard deviations, of a stratum's count over 20,000 draws from
///        10,000.
////////////////////////////////////////////////////////////
constexpr double STRATUM_COUNT_TOLERANCE = 350.0;

////////////////////////////////////////////////////////////
/// @brief Each source receives its own context budget, with repeated selection of the same stratum.
////////////////////////////////////////////////////////////
TEST(DiagramQuotaTest, TotalBudgetAndExhaustion) {
  std::mt19937_64 rng(17);
  const auto quotas = SelectDiagramQuotas({{2, 1}, {0, 0}, {1, 3}}, 100, rng);
  EXPECT_EQ(quotas, (std::vector<std::array<std::size_t, 2>>{{2, 1}, {0, 0}, {1, 3}}));
  const auto bounded = SelectDiagramQuotas({{100, 50}, {1, 2}}, 10, rng);
  std::array<std::size_t, 2> total{};
  for (const auto& quota : bounded) {
    for (std::size_t source = 0; source < 2; ++source) {
      total[source] += quota[source];
    }
  }
  EXPECT_EQ(total, (std::array<std::size_t, 2>{10, 10}));
  EXPECT_LE(bounded[1][0], 1U);
  EXPECT_LE(bounded[1][1], 2U);
  EXPECT_TRUE(SelectDiagramQuotas({}, 10, rng).empty());
  EXPECT_EQ(SelectDiagramQuotas({{20, 20}}, 10, rng), (std::vector<std::array<std::size_t, 2>>{{10, 10}}));
  EXPECT_EQ(SelectDiagramQuotas({{3, 100}}, 10, rng), (std::vector<std::array<std::size_t, 2>>{{3, 10}}));
}

////////////////////////////////////////////////////////////
/// @brief Stratum selection gives every stratum equal probability regardless of population size.
////////////////////////////////////////////////////////////
TEST(DiagramQuotaTest, UniformStrataForIndependentSources) {
  std::mt19937_64 rng(19);
  std::array<std::size_t, 2> first{};
  for (std::size_t i = 0; i < 20000; ++i) {
    const auto quotas = SelectDiagramQuotas({{1, 3}, {1000, 3000}}, 1, rng);
    for (std::size_t source = 0; source < 2; ++source) {
      EXPECT_EQ(quotas[0][source] + quotas[1][source], 1U);
      first[source] += quotas[0][source];
    }
  }
  EXPECT_NEAR(first[0], 10000, STRATUM_COUNT_TOLERANCE);
  EXPECT_NEAR(first[1], 10000, STRATUM_COUNT_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @class DiagramRecordsTest
/// @brief Owns isolated saved-record fixtures and restores logging after each test.
////////////////////////////////////////////////////////////
class DiagramRecordsTest : public testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Raw fixture file; sidecars stay in the same test directory.
    ////////////////////////////////////////////////////////////
    std::filesystem::path file;

    ////////////////////////////////////////////////////////////
    /// @brief Caller logging preference restored after quiet sampling loops.
    ////////////////////////////////////////////////////////////
    Logging previous;

    ////////////////////////////////////////////////////////////
    /// @brief Creates an isolated record path and silences fixture logging.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      previous = LOGGING;
      LOGGING = Logging::NONE;
      const auto directory =
          GetTestResultsPath() / "DiagramRecords" / testing::UnitTest::GetInstance()->current_test_info()->name();
      std::filesystem::create_directories(directory);
      file = directory / "records.bin.zst";
      std::filesystem::remove(file);
      std::filesystem::remove(file.string() + ".diagram-index");
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restores the caller logging preference.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      LOGGING = previous;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Writes uneven batches, including optional empty frames, with known seeds and faults.
    ///
    /// @param sizes Record counts of successive compressed frames.
    /// @param rejected Whether the source contains rejected trial records.
    /// @param seed Initial trial-seed value.
    /// @param append True appends to the fixture; false replaces it.
    ////////////////////////////////////////////////////////////
    void Write(
        const std::vector<std::size_t>& sizes,
        bool rejected = false,
        std::uint64_t seed = 0,
        bool append = false) {
      std::ofstream output(file, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
      for (const auto size : sizes) {
        std::vector<TrialData> trials;
        std::vector<RejectedTrialData> attempts;
        for (std::size_t i = 0; i < size; ++i, ++seed) {
          SampledFaultConfiguration faults;
          faults[seed].second = {{static_cast<std::size_t>(seed)}, {7}};
          if (rejected) {
            attempts.push_back({faults, seed});
          } else {
            TrialData trial{};
            trial.randomSeed = seed;
            trial.trialWeight = 2;
            trial.trialExpectation = static_cast<double>(seed);
            trial.SetFaultConfiguration(faults);
            trials.push_back(trial);
          }
        }
        if (rejected) {
          WriteCompressedRejectedConfigurationBatch(output, attempts);
        } else {
          WriteCompressedTrialDataBatch(output, trials);
        }
      }
    }

    ////////////////////////////////////////////////////////////
    /// @brief Uses a repeatable selection seed independently of the saved replay seeds.
    ///
    /// @param count Maximum number of records to select.
    /// @param rejected Whether the source contains rejected trial records.
    /// @param seed Seed for deterministic record selection.
    /// @return Selected replay records.
    ////////////////////////////////////////////////////////////
    std::vector<TrialData> Select(std::size_t count, bool rejected = false, std::uint64_t seed = 83) {
      std::mt19937_64 rng(seed);
      return SampleDiagramRecords(file, rejected, count, rng);
    }
};

////////////////////////////////////////////////////////////
/// @brief Checks identical replay fields with cold and warm record indexes.
////////////////////////////////////////////////////////////
TEST_F(DiagramRecordsTest, ColdAndWarmSelectionPreserveSeedsWeightsAndFaults) {
  Write({0, 3, 17, 0});
  const auto cold = Select(7);
  ASSERT_EQ(cold.size(), 7U);
  ASSERT_TRUE(std::filesystem::exists(file.string() + ".diagram-index"));
  const auto warm = Select(7);
  ASSERT_EQ(warm.size(), cold.size());
  std::set<std::uint64_t> seeds;
  for (std::size_t i = 0; i < cold.size(); ++i) {
    EXPECT_EQ(warm[i].randomSeed, cold[i].randomSeed);
    EXPECT_EQ(warm[i].trialFaultConfiguration, cold[i].trialFaultConfiguration);
    EXPECT_DOUBLE_EQ(warm[i].trialWeight, 2);
    EXPECT_DOUBLE_EQ(warm[i].trialExpectation, warm[i].randomSeed);
    seeds.insert(warm[i].randomSeed);
  }
  EXPECT_EQ(seeds.size(), 7U);
  EXPECT_EQ(Select(100).size(), 20U);
}

////////////////////////////////////////////////////////////
/// @brief Checks writer indexes after appending accepted and rejected records.
////////////////////////////////////////////////////////////
TEST_F(DiagramRecordsTest, WriterIndexCoversAppendsForBothRecordKinds) {
  for (const bool rejected : {false, true}) {
    Write({3}, rejected);
    AppendDiagramRecordIndex(file, rejected, 0, {}, 3);
    ASSERT_TRUE(std::filesystem::exists(file.string() + ".diagram-index"));
    const auto previousSize = std::filesystem::file_size(file);
    const auto previousTime = std::filesystem::last_write_time(file);
    Write({17}, rejected, 3, true);
    AppendDiagramRecordIndex(file, rejected, previousSize, previousTime, 17);
    const auto index = std::filesystem::path(file.string() + ".diagram-index");
    const auto indexTime = std::filesystem::last_write_time(index);
    const auto records = Select(100, rejected);
    ASSERT_EQ(records.size(), 20U);
    EXPECT_EQ(std::filesystem::last_write_time(index), indexTime);
    for (std::size_t i = 0; i < records.size(); ++i) {
      EXPECT_EQ(records[i].randomSeed, i);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Compares selective decoding with full frame decoding for both record kinds.
////////////////////////////////////////////////////////////
TEST_F(DiagramRecordsTest, SelectedUnpackingMatchesFullAcceptedAndRejectedFrames) {
  const std::vector<std::size_t> selected{0, 7, 19};
  const std::vector<std::size_t> none;
  const std::vector<std::size_t> duplicate{1, 1};
  const std::vector<std::size_t> outside{20};
  for (const bool rejected : {false, true}) {
    Write({20}, rejected);
    std::ifstream input(file, std::ios::binary);
    std::size_t count = 0;
    if (rejected) {
      std::vector<RejectedTrialData> full;
      std::vector<RejectedTrialData> subset;
      ASSERT_TRUE(ReadCompressedRejectedConfigurationBatch(input, full));
      input.clear();
      input.seekg(0);
      ASSERT_TRUE(ReadCompressedRejectedConfigurationBatch(input, subset, &selected, &count));
      EXPECT_EQ(count, 20U);
      ASSERT_EQ(subset.size(), selected.size());
      for (std::size_t i = 0; i < selected.size(); ++i) {
        EXPECT_EQ(subset[i].randomSeed, full[selected[i]].randomSeed);
        EXPECT_EQ(subset[i].faultConfiguration, full[selected[i]].faultConfiguration);
      }
      input.clear();
      input.seekg(0);
      EXPECT_THROW(ReadCompressedRejectedConfigurationBatch(input, subset, &duplicate), std::invalid_argument);
    } else {
      std::vector<TrialData> full;
      std::vector<TrialData> subset;
      ASSERT_TRUE(ReadCompressedTrialDataBatch(input, full));
      input.clear();
      input.seekg(0);
      ASSERT_TRUE(ReadCompressedTrialDataBatch(input, subset, &selected, &count));
      EXPECT_EQ(count, 20U);
      ASSERT_EQ(subset.size(), selected.size());
      for (std::size_t i = 0; i < selected.size(); ++i) {
        EXPECT_EQ(subset[i].randomSeed, full[selected[i]].randomSeed);
        EXPECT_EQ(subset[i].trialFaultConfiguration, full[selected[i]].trialFaultConfiguration);
        EXPECT_EQ(subset[i].trialExpectation, full[selected[i]].trialExpectation);
      }
      input.clear();
      input.seekg(0);
      ASSERT_TRUE(ReadCompressedTrialDataBatch(input, subset, &none, &count));
      EXPECT_TRUE(subset.empty());
      EXPECT_EQ(count, 20U);
      input.clear();
      input.seekg(0);
      EXPECT_THROW(ReadCompressedTrialDataBatch(input, subset, &outside), std::invalid_argument);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Rejects malformed payloads even when their records are not selected.
////////////////////////////////////////////////////////////
TEST_F(DiagramRecordsTest, SkippedRecordsStillRejectMalformedFaultsAndTrailingBytes) {
  const std::vector<std::size_t> none;
  for (const bool rejected : {false, true}) {
    Write({1}, rejected);
    std::ifstream input(file, std::ios::binary);
    std::uint64_t size;
    input.read(reinterpret_cast<char*>(&size), sizeof(size));
    std::vector<char> compressed(size);
    input.read(compressed.data(), compressed.size());
    std::vector<char> payload(ZSTD_getFrameContentSize(compressed.data(), compressed.size()));
    ASSERT_EQ(ZSTD_decompress(payload.data(), payload.size(), compressed.data(), compressed.size()), payload.size());
    for (const bool trailing : {false, true}) {
      auto bad = payload;
      if (trailing) {
        bad.push_back(0);
      } else {
        bad.back() = static_cast<char>(0x80);  // Unterminated label varint in the skipped record.
      }
      std::vector<char> encoded(ZSTD_compressBound(bad.size()));
      const auto length = ZSTD_compress(encoded.data(), encoded.size(), bad.data(), bad.size(), 1);
      ASSERT_FALSE(ZSTD_isError(length));
      std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
      const std::uint64_t stored = length;
      stream.write(reinterpret_cast<const char*>(&stored), sizeof(stored));
      stream.write(encoded.data(), length);
      stream.seekg(0);
      if (rejected) {
        std::vector<RejectedTrialData> records;
        EXPECT_THROW(ReadCompressedRejectedConfigurationBatch(stream, records, &none), std::runtime_error);
      } else {
        std::vector<TrialData> records;
        EXPECT_THROW(ReadCompressedTrialDataBatch(stream, records, &none), std::runtime_error);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Checks that selection remains uniform across unequal frame sizes.
////////////////////////////////////////////////////////////
TEST_F(DiagramRecordsTest, UnequalFrameSizesDoNotBiasRecordSelection) {
  Write({1, 19});
  std::array<int, 20> counts{};
  std::mt19937_64 rng(932);
  for (int i = 0; i < 2000; ++i) {
    const auto selected = SampleDiagramRecords(file, false, 1, rng);
    ASSERT_EQ(selected.size(), 1U);
    ++counts.at(selected.front().randomSeed);
  }
  for (const auto count : counts) {
    EXPECT_GT(count, 55);
    EXPECT_LT(count, 150);
  }
}

////////////////////////////////////////////////////////////
/// @brief Preserves rejected replay records under concurrent selection.
////////////////////////////////////////////////////////////
TEST_F(DiagramRecordsTest, RejectedRecordsAndConcurrentReadersRetainReplayData) {
  Write({2, 7}, true);
  std::vector<std::future<std::vector<TrialData>>> jobs;
  for (int i = 0; i < 8; ++i) {
    jobs.push_back(std::async(std::launch::async, [&] { return Select(9, true); }));
  }
  for (auto& job : jobs) {
    const auto records = job.get();
    ASSERT_EQ(records.size(), 9U);
    for (std::size_t i = 0; i < records.size(); ++i) {
      EXPECT_EQ(records[i].randomSeed, i);
      EXPECT_DOUBLE_EQ(records[i].trialWeight, 0);
      ASSERT_EQ(records[i].trialFaultConfiguration.size(), 1U);
      EXPECT_EQ(records[i].trialFaultConfiguration.front().at(i).second.first.front(), i);
    }
  }
  EXPECT_EQ(Select(9, true).size(), 9U);
}

////////////////////////////////////////////////////////////
/// @brief Invalidates cached offsets after appends and rewrites.
////////////////////////////////////////////////////////////
TEST_F(DiagramRecordsTest, AppendAndRewriteInvalidateTheIndex) {
  Write({3});
  ASSERT_EQ(Select(20).size(), 3U);
  Write({4}, false, 3, true);
  ASSERT_EQ(Select(20).size(), 7U);
  Write({7}, false, 30);
  const auto changed = Select(20);
  ASSERT_EQ(changed.size(), 7U);
  EXPECT_EQ(changed.front().randomSeed, 30U);
  EXPECT_EQ(changed.back().randomSeed, 36U);
}

////////////////////////////////////////////////////////////
/// @brief Rebuilds sidecars with invalid offsets.
////////////////////////////////////////////////////////////
TEST_F(DiagramRecordsTest, MalformedAndChecksumDamagedIndexesAreRebuilt) {
  Write({3, 7});
  ASSERT_EQ(Select(20).size(), 10U);
  const auto index = file.string() + ".diagram-index";
  {
    std::ofstream output(index);
    output << "invalid\n";
  }
  EXPECT_EQ(Select(20).size(), 10U);
  std::ifstream input(index);
  std::string header;
  std::getline(input, header);
  input.close();
  {
    std::ofstream output(index);
    output << header << "\n0 900\n20 10\n";
  }
  EXPECT_EQ(Select(20).size(), 10U);
}

////////////////////////////////////////////////////////////
/// @brief A cut-short final frame is ignored: selection uses only the complete first frame, not the old index.
////////////////////////////////////////////////////////////
TEST_F(DiagramRecordsTest, TruncatedFinalFrameIsIgnoredInsteadOfUsingOldCache) {
  Write({4, 8});
  ASSERT_EQ(Select(2).size(), 2U);
  std::filesystem::resize_file(file, std::filesystem::file_size(file) - 1);
  EXPECT_EQ(Select(2).size(), 2U);
  EXPECT_EQ(CountDiagramRecords(file, false), 4U);
}

////////////////////////////////////////////////////////////
/// @brief Invalidates offsets when source modification time changes.
////////////////////////////////////////////////////////////
TEST_F(DiagramRecordsTest, ModificationTimeInvalidatesAnOtherwiseMatchingIndex) {
  Write({4});
  ASSERT_EQ(Select(1).size(), 1U);
  const auto index = file.string() + ".diagram-index";
  const auto oldStamp = std::filesystem::last_write_time(file);
  std::filesystem::last_write_time(file, oldStamp + std::chrono::seconds(1));
  ASSERT_EQ(Select(1).size(), 1U);
  std::uint64_t size;
  std::int64_t stamp;
  std::ifstream input(index);
  ASSERT_TRUE(static_cast<bool>(input >> size >> stamp));
  EXPECT_EQ(size, std::filesystem::file_size(file));
  EXPECT_EQ(stamp, std::filesystem::last_write_time(file).time_since_epoch().count());
}

////////////////////////////////////////////////////////////
/// @brief Keeps selection usable when the sidecar cannot be written.
////////////////////////////////////////////////////////////
TEST_F(DiagramRecordsTest, UnwritableSidecarDoesNotPreventSelection) {
  Write({2, 4});
  const auto index = std::filesystem::path(file.string() + ".diagram-index");
  std::filesystem::create_directory(index);
  EXPECT_EQ(CountDiagramRecords(file, false), 6U);
  const auto records = Select(6);
  ASSERT_EQ(records.size(), 6U);
  EXPECT_EQ(records.back().randomSeed, 5U);
  std::filesystem::remove(index);
}

////////////////////////////////////////////////////////////
/// @brief Checks missing, empty, and zero-quota selection behavior.
////////////////////////////////////////////////////////////
TEST_F(DiagramRecordsTest, MissingEmptyAndZeroQuotaSourcesAreHandled) {
  EXPECT_EQ(CountDiagramRecords(file, false), 0U);
  EXPECT_TRUE(Select(1).empty());
  {
    std::ofstream output(file, std::ios::binary);
  }
  EXPECT_TRUE(Select(1).empty());
  Write({0, 0});
  EXPECT_TRUE(Select(1).empty());
  Write({5});
  EXPECT_EQ(CountDiagramRecords(file, false), 5U);
  EXPECT_TRUE(Select(0).empty());
}

////////////////////////////////////////////////////////////
/// @brief Preserves direct-backend trial seeds without sampled faults.
////////////////////////////////////////////////////////////
TEST_F(DiagramRecordsTest, DirectBackendZeroFaultTrialsRemainReplayable) {
  TrialData trial{};
  trial.randomSeed = 92;
  {
    std::ofstream output(file, std::ios::binary);
    WriteCompressedTrialDataBatch(output, {trial});
  }
  for (int i = 0; i < 2; ++i) {
    const auto records = Select(1);
    ASSERT_EQ(records.size(), 1U);
    EXPECT_EQ(records.front().randomSeed, 92U);
    ASSERT_EQ(records.front().trialFaultConfiguration.size(), 1U);
    EXPECT_TRUE(records.front().trialFaultConfiguration.front().empty());
  }
}
