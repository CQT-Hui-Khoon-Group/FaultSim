////////////////////////////////////////////////////////////
/// @file test_fault_count_data.cpp
/// @brief Binary collation round trips, partial reads and corrupt-input rejection.
///
/// Checks persistence of exact, fitted and probability tables produced by
/// collation. Range reads, shared fits and malformed products exercise the plotting
/// input contract without rerunning an experiment.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Collation/FaultCountData.hpp>

#include <bit>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include <limits>
#include <test_paths.hpp>

////////////////////////////////////////////////////////////
/// @brief Deterministic dense curve with independently identifiable columns.
///
/// @return Small deterministic fault-count product fixture.
////////////////////////////////////////////////////////////
static FaultCountData TestFaultCountDataSample() {
  FaultCountData data;
  data.exact = {{0, 2}, {1, .8}, {0, .01}, {1, .7}, {1, .9}, {100, 50}};
  data.probability = {{0, 1, 2, 3, 4}, {.5, .3, .1, .07, .03}};
  data.fit.resize(5);
  for (int k = 0; k < 100; ++k) {
    data.fit[0].push_back(k);
    for (int c = 1; c < 5; ++c) {
      data.fit[c].push_back(k + .1 * c);
    }
  }
  data.conditional = true;
  return data;
}

////////////////////////////////////////////////////////////
/// @brief Checks single-read caching with independent range views.
////////////////////////////////////////////////////////////
TEST(FaultCountDataTest, SharedCacheReadsOnceAndPreservesIndependentViews) {
  const auto root = GetTestResultsPath() / "cached-fault-fit";
  const auto original = TestFaultCountDataSample();
  WriteFaultCountData(root / "fit.bin", original);
  auto product = original;
  product.fit.assign(5, {});
  product.fitSource = "fit.bin";
  product.exact[1][0] = .25;
  WriteFaultCountData(root / "view.bin", product);
  FaultCountFitCache cache;
  std::vector<std::future<FaultCountData>> jobs;
  for (int i = 0; i < 8; ++i) {
    jobs.push_back(std::async(std::launch::async, [&] {
      return ReadFaultCountData(root / "view.bin", 99, {{20, 22}}, true, &cache);
    }));
  }
  for (auto& job : jobs) {
    const auto data = job.get();
    EXPECT_EQ(data.exact, product.exact);
    EXPECT_EQ(data.probability, product.probability);
    EXPECT_EQ(data.fit, SliceFaultCountFit(original.fit, {20, 22}));
  }
  EXPECT_EQ(cache.second.size(), 1U);
  // Changing the source demonstrates reuse within this immutable-input context.
  auto altered = original;
  altered.fit[1][21] = 999;
  WriteFaultCountData(root / "fit.bin", altered);
  EXPECT_EQ(ReadFaultCountData(root / "view.bin", 99, {}, true, &cache).fit, original.fit);
  FaultCountFitCache fresh;
  EXPECT_EQ(ReadFaultCountData(root / "view.bin", 99, {}, true, &fresh).fit, altered.fit);
  EXPECT_THROW(ReadFaultCountData(root / "view.bin", 95, {}, true, &cache), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Compares cached and disk range reads across gaps and boundaries.
////////////////////////////////////////////////////////////
TEST(FaultCountDataTest, InMemorySlicesMatchDiskIncludingGapsAndOutsideRanges) {
  const auto path = GetTestResultsPath() / "sliced-fault-fit.bin";
  auto data = TestFaultCountDataSample();
  data.fit[2][21] = std::numeric_limits<double>::quiet_NaN();
  WriteFaultCountData(path, data);
  for (const auto& range : {std::pair{-10., -5.}, {20., 22.}, {20.5, 24.5}, {110., 120.}, {0., 99.}}) {
    const auto disk = ReadFaultCountFit(path, 99, range);
    const auto memory = SliceFaultCountFit(data.fit, range);
    ASSERT_EQ(memory.size(), disk.size());
    for (std::size_t c = 0; c < disk.size(); ++c) {
      ASSERT_EQ(memory[c].size(), disk[c].size());
      for (std::size_t i = 0; i < disk[c].size(); ++i) {
        EXPECT_EQ(std::bit_cast<std::uint64_t>(memory[c][i]), std::bit_cast<std::uint64_t>(disk[c][i]));
      }
    }
  }
  EXPECT_THROW(SliceFaultCountFit(data.fit, {10, 5}), std::invalid_argument);
  data.fit[1].pop_back();
  EXPECT_THROW(SliceFaultCountFit(data.fit, {1, 5}), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Propagates missing and recursive fit-source errors.
////////////////////////////////////////////////////////////
TEST(FaultCountDataTest, SharedCachePropagatesMissingAndRecursiveSourceErrors) {
  const auto root = GetTestResultsPath() / "cached-fault-errors";
  auto data = TestFaultCountDataSample();
  data.fit.assign(5, {});
  data.fitSource = "missing.bin";
  WriteFaultCountData(root / "view.bin", data);
  FaultCountFitCache cache;
  for (int i = 0; i < 2; ++i) {
    EXPECT_THROW(ReadFaultCountData(root / "view.bin", 99, {}, true, &cache), std::runtime_error);
  }
  data.fitSource = "view.bin";
  WriteFaultCountData(root / "loop.bin", data);
  EXPECT_THROW(ReadFaultCountData(root / "loop.bin", 99, {}, true, &cache), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Preserves every table column through full and ranged reads.
////////////////////////////////////////////////////////////
TEST(FaultCountDataTest, RoundTripAndRangePreserveAllColumns) {
  const auto path = GetTestResultsPath() / "fault-count-product.bin";
  const auto input = TestFaultCountDataSample();
  WriteFaultCountData(path, input);
  EXPECT_TRUE(FaultCountDataMatches(path, 99));
  EXPECT_FALSE(FaultCountDataMatches(path, 95));
  const auto output = ReadFaultCountData(path, 99);
  EXPECT_EQ(output.exact, input.exact);
  EXPECT_EQ(output.fit, input.fit);
  EXPECT_EQ(output.probability, input.probability);
  EXPECT_TRUE(output.conditional);
  const auto small = ReadFaultCountData(path, 99, {{20.5, 24.5}});
  ASSERT_EQ(small.fit[0], (std::vector<double>{20, 21, 22, 23, 24, 25}));
  for (std::size_t c = 0; c < 5; ++c) {
    for (std::size_t i = 0; i < small.fit[c].size(); ++i) {
      EXPECT_EQ(small.fit[c][i], input.fit[c][20 + i]);
    }
  }
  EXPECT_TRUE(ReadFaultCountData(path, 99, {}, false).fit.empty());
  EXPECT_EQ(ReadFaultCountData(path, 99, {{-10, -5}}).fit[0], (std::vector<double>{0}));
  EXPECT_EQ(ReadFaultCountData(path, 99, {{110, 120}}).fit[0], (std::vector<double>{99}));
}

////////////////////////////////////////////////////////////
/// @brief Retains stored gaps, counts, and metadata without reconstruction.
////////////////////////////////////////////////////////////
TEST(FaultCountDataTest, GapsCountsAndMetadataAreNotReconstructed) {
  const auto path = GetTestResultsPath() / "fault-count-gaps.bin";
  auto data = TestFaultCountDataSample();
  data.fit[1][22] = std::numeric_limits<double>::quiet_NaN();
  WriteFaultCountData(path, data);
  const auto output = ReadFaultCountData(path, 99, {{21, 23}});
  EXPECT_EQ(std::bit_cast<std::uint64_t>(output.fit[1][2]), std::bit_cast<std::uint64_t>(data.fit[1][22]));
  EXPECT_EQ(output.exact[5], (std::vector<double>{100, 50}));
  EXPECT_THROW(ReadFaultCountData(path, 95), std::runtime_error);
  EXPECT_THROW(ReadFaultCountData(path, 99, {{5, 2}}), std::invalid_argument);
  data.exact.pop_back();
  EXPECT_THROW(WriteFaultCountData(path, data), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Preserves probability-ranked fault-count selection.
////////////////////////////////////////////////////////////
TEST(FaultCountDataTest, ProbabilityRankedFaultCountsRemainUnchanged) {
  const auto path = GetTestResultsPath() / "fault-count-ranked-probability.bin";
  auto data = TestFaultCountDataSample();
  data.probability = {{2, 1, 3, 0, 4}, {.4, .3, .15, .1, .05}};
  WriteFaultCountData(path, data);
  const auto output = ReadFaultCountData(path, 99, {{20, 22}});
  EXPECT_EQ(output.probability, data.probability);
  EXPECT_EQ(output.fit[0], (std::vector<double>{19, 20, 21, 22, 23}));
}

////////////////////////////////////////////////////////////
/// @brief Rejects missing, truncated, and malformed collation products.
////////////////////////////////////////////////////////////
TEST(FaultCountDataTest, MissingTruncatedAndMalformedProductsFailClearly) {
  const auto path = GetTestResultsPath() / "fault-count-corrupt.bin";
  WriteFaultCountData(path, TestFaultCountDataSample());
  std::filesystem::resize_file(path, 80);
  EXPECT_THROW(ReadFaultCountData(path, 99), std::runtime_error);
  EXPECT_THROW(ReadFaultCountData(path / "absent", 99), std::runtime_error);
  auto data = TestFaultCountDataSample();
  data.fit[0][3] = data.fit[0][2];
  EXPECT_THROW(WriteFaultCountData(path, data), std::runtime_error);
  EXPECT_FALSE(std::filesystem::exists(path.string() + ".part"));
}

////////////////////////////////////////////////////////////
/// @brief Shares fits without mixing strength-specific observations.
////////////////////////////////////////////////////////////
TEST(FaultCountDataTest, SharedFitsRetainStrengthSpecificObservationsAndRangeReads) {
  const auto root = GetTestResultsPath() / "shared-fault-fit";
  auto data = TestFaultCountDataSample();
  WriteFaultCountData(root / "first.bin", data);
  data.fit.assign(5, {});
  data.fitSource = "first.bin";
  data.exact[1][0] = .75;
  WriteFaultCountData(root / "second.bin", data);
  const auto result = ReadFaultCountData(root / "second.bin", 99, {{20, 22}});
  EXPECT_EQ(result.fit[0], (std::vector<double>{19, 20, 21, 22, 23}));
  EXPECT_DOUBLE_EQ(result.exact[1][0], .75);
  EXPECT_EQ(ReadFaultCountFit(root / "second.bin", 99, {20, 22}), result.fit);
  data.fitSource = "second.bin";
  WriteFaultCountData(root / "third.bin", data);
  EXPECT_THROW(ReadFaultCountData(root / "third.bin", 99), std::runtime_error);
  EXPECT_THROW(ReadFaultCountFit(root / "third.bin", 99, {20, 22}), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Compares fit-only and full reads at range clipping boundaries.
////////////////////////////////////////////////////////////
TEST(FaultCountDataTest, FitOnlyReadsMatchFullReadsAtClippingBoundaries) {
  const auto path = GetTestResultsPath() / "fault-count-fit-only.bin";
  auto data = TestFaultCountDataSample();
  // Metadata is deliberately larger than the fitted interval and probability-ranked.
  data.probability = {{4, 2, 0, 1, 3}, {.5, .3, .1, .07, .03}};
  WriteFaultCountData(path, data);
  for (const auto& range : {std::pair{-10., -5.}, {0., 0.}, {20.5, 24.5}, {99., 100.}, {110., 120.}}) {
    EXPECT_EQ(ReadFaultCountFit(path, 99, range), ReadFaultCountData(path, 99, range).fit);
  }
  EXPECT_THROW(ReadFaultCountFit(path, 95, {20, 22}), std::runtime_error);
  EXPECT_THROW(ReadFaultCountFit(path, 99, {22, 20}), std::invalid_argument);
  data.fit.assign(5, {});
  WriteFaultCountData(path, data);
  EXPECT_EQ(ReadFaultCountFit(path, 99, {20, 22}), data.fit);
}
