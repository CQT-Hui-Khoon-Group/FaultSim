////////////////////////////////////////////////////////////
/// @file test_progress.cpp
/// @brief Unit tests for `ProgressBar` task batching, timing, and logging interaction
///
/// Covers construction, quiet and verbose modes, batch completion, and coarse stress checks
/// while forcing logging to a non-intrusive level during assertions.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Progress/ProgressBar.hpp>

#include <algorithm>
#include <chrono>
#include <functional>
#include <gtest/gtest.h>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

////////////////////////////////////////////////////////////
/// @class TestProgressScopedStreamSilencer
/// @brief RAII redirect of `std::cout` and `std::cerr` for quiet test runs.
////////////////////////////////////////////////////////////
class TestProgressScopedStreamSilencer {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Redirect stdout and stderr into this scope's capture buffers.
    ////////////////////////////////////////////////////////////
    TestProgressScopedStreamSilencer()
        : oldCout_(std::cout.rdbuf(coutSink_.rdbuf())), oldCerr_(std::cerr.rdbuf(cerrSink_.rdbuf())) {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restore the original stdout and stderr stream buffers.
    ////////////////////////////////////////////////////////////
    ~TestProgressScopedStreamSilencer() {
      std::cout.rdbuf(oldCout_);
      std::cerr.rdbuf(oldCerr_);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Read the captured standard-output buffer.
    ///
    /// @return Captured stdout text.
    ////////////////////////////////////////////////////////////
    std::string CoutContents() const {
      return coutSink_.str();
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
/// @class TestProgressScopedLoggingLevel
/// @brief Restores the global `LOGGING` level when destroyed.
////////////////////////////////////////////////////////////
class TestProgressScopedLoggingLevel {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Save and replace the logging level for this scope.
    ///
    /// @param level Logging level to use during the scope.
    ////////////////////////////////////////////////////////////
    explicit TestProgressScopedLoggingLevel(Logging level) : savedLevel_(LOGGING) {
      LOGGING = level;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restore the previous logging level.
    ////////////////////////////////////////////////////////////
    ~TestProgressScopedLoggingLevel() {
      LOGGING = savedLevel_;
    }

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Logging level saved for restoration.
    ////////////////////////////////////////////////////////////
    Logging savedLevel_;
};

////////////////////////////////////////////////////////////
/// @brief Runs @p action with stdout/stderr captured instead of printed to the terminal.
///
/// @param action Code under test that may write progress lines to `std::cout`.
/// @return Captured `std::cout` contents.
////////////////////////////////////////////////////////////
static std::string TestProgressCaptureStdout(const std::function<void()>& action) {
  TestProgressScopedStreamSilencer silencer;
  action();
  return silencer.CoutContents();
}

////////////////////////////////////////////////////////////
/// @brief Wrap named statistics in one decoder/circuit progress entry.
///
/// @param stats Named scalar progress values.
/// @return Progress map keyed by decoder, circuit, and statistic name.
////////////////////////////////////////////////////////////
static ProgressStats TestProgressMakeProgressStats(const std::unordered_map<std::string, double>& stats) {
  return {{"decoder", {{"circuit", stats}}}};
}

////////////////////////////////////////////////////////////
/// @brief Build unequal-width progress entries for table-alignment tests.
///
/// @return Two decoder/circuit entries with distinct labels and NIS statistics.
////////////////////////////////////////////////////////////
static ProgressStats TestProgressMakeProgressTableStats() {
  return {
      {"LongDecoderName",
       {{"CircuitA", {{"Status", 0.0}, {"Mean NIS", 2.14e-6}, {"CI NIS", 4.31e-5}, {"Relative CI NIS", 0.182}}}}},
      {"MWPM",
       {{"CircuitWithLongName",
         {{"Status", 1.0}, {"Mean NIS", 1.91e-6}, {"CI NIS", 1.02e-5}, {"Relative CI NIS", 0.0391}}}}},
  };
}

////////////////////////////////////////////////////////////
/// @brief Test fixture for ProgressBar tests
///
/// Sets `LOGGING` to `NONE` before each test and resets it to `INFO` afterward.
////////////////////////////////////////////////////////////
class ProgressBarTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initialize the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      // Set up quiet mode to avoid output during tests
      LOGGING = Logging::NONE;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Reset the global logging level to INFO.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      // Reset logging level
      LOGGING = Logging::INFO;
    }
};

////////////////////////////////////////////////////////////
/// @brief Test basic construction
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, Construction) {
  // Test with task-only mode
  ProgressBar taskOnly(5);
  EXPECT_NO_THROW(taskOnly.StartTask("TestTask"));
  EXPECT_NO_THROW(taskOnly.EndTask("TestTask"));

  // Test with batch mode
  ProgressBar batchMode(10, 100);
  EXPECT_NO_THROW(batchMode.StartTask("BatchTask"));
  EXPECT_NO_THROW(batchMode.StartBatch());
  EXPECT_NO_THROW(batchMode.UpdateBatch(TestProgressMakeProgressStats({{"test", 1.0}}), 50));
  EXPECT_NO_THROW(batchMode.EndTask("BatchTask"));

  // Test with zero tasks
  ProgressBar zeroTasks(0);
  EXPECT_NO_THROW(zeroTasks.StartTask("ZeroTask"));
  EXPECT_NO_THROW(zeroTasks.EndTask("ZeroTask"));
}

////////////////////////////////////////////////////////////
/// @brief Test task management
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, TaskManagement) {
  ProgressBar progress(3);

  // Test StartTask
  EXPECT_NO_THROW(progress.StartTask("TestTask"));

  // Test EndTask
  EXPECT_NO_THROW(progress.EndTask("TestTask"));

  // Test multiple tasks
  EXPECT_NO_THROW(progress.StartTask("Task2"));
  EXPECT_NO_THROW(progress.EndTask("Task2"));

  // Test with early termination
  EXPECT_NO_THROW(progress.StartTask("Task3"));
  EXPECT_NO_THROW(progress.EndTask("Task3", true));  // Early termination
}

////////////////////////////////////////////////////////////
/// @brief Test batch operations
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, BatchOperations) {
  ProgressBar progress(2, 50);  // 2 tasks, 50 operations per batch

  progress.StartTask("BatchTask");

  // Test StartBatch
  std::unordered_map<std::string, double> stats = {{"error_rate", 0.01}, {"confidence", 0.95}};
  EXPECT_NO_THROW(progress.StartBatch(TestProgressMakeProgressStats(stats)));

  // Test UpdateBatch
  EXPECT_NO_THROW(progress.UpdateBatch(TestProgressMakeProgressStats(stats), 10));

  // Test UpdateBatch with default increment
  EXPECT_NO_THROW(progress.UpdateBatch(TestProgressMakeProgressStats(stats)));

  // Test multiple batch updates
  for (std::size_t i = 0; i < 39; ++i) {
    progress.UpdateBatch(TestProgressMakeProgressStats(stats));
  }

  // Test starting new batch
  EXPECT_NO_THROW(progress.StartBatch(TestProgressMakeProgressStats(stats)));

  progress.EndTask("BatchTask");
}

////////////////////////////////////////////////////////////
/// @brief Test AddTasks functionality
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, AddTasks) {
  ProgressBar progress(2);

  // Test adding tasks
  EXPECT_NO_THROW(progress.AddTasks(3));

  // Test adding zero tasks
  EXPECT_NO_THROW(progress.AddTasks(0));

  // Complete the tasks
  progress.StartTask("Task1");
  progress.EndTask("Task1");
  progress.StartTask("Task2");
  progress.EndTask("Task2");
}

////////////////////////////////////////////////////////////
/// @brief Test statistics handling
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, StatisticsHandling) {
  ProgressBar progress(1, 20);
  progress.StartTask("StatsTask");

  // Test with empty statistics
  std::unordered_map<std::string, double> emptyStats;
  EXPECT_NO_THROW(progress.StartBatch(TestProgressMakeProgressStats(emptyStats)));
  EXPECT_NO_THROW(progress.UpdateBatch(TestProgressMakeProgressStats(emptyStats)));

  // Test with various statistics
  std::unordered_map<std::string, double> stats1 = {{"error_rate", 0.01}};
  std::unordered_map<std::string, double> stats2 = {{"confidence", 0.95}, {"samples", 1000}};
  std::unordered_map<std::string, double> stats3 = {{"temperature", 273.15}, {"pressure", 101.325}, {"humidity", 0.5}};

  EXPECT_NO_THROW(progress.StartBatch(TestProgressMakeProgressStats(stats1)));
  EXPECT_NO_THROW(progress.UpdateBatch(TestProgressMakeProgressStats(stats2)));
  EXPECT_NO_THROW(progress.UpdateBatch(TestProgressMakeProgressStats(stats3)));

  // Test with extreme values
  std::unordered_map<std::string, double> extremeStats = {
      {"very_small", 1e-10}, {"very_large", 1e10}, {"negative", -1.0}, {"zero", 0.0}};

  EXPECT_NO_THROW(progress.UpdateBatch(TestProgressMakeProgressStats(extremeStats)));

  progress.EndTask("StatsTask");
}

////////////////////////////////////////////////////////////
/// @brief Test edge cases
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, EdgeCases) {
  // Test with single task
  ProgressBar singleTask(1);
  EXPECT_NO_THROW(singleTask.StartTask("Single"));
  EXPECT_NO_THROW(singleTask.EndTask("Single"));

  // Test with very large task count
  ProgressBar largeTasks(1000000);
  EXPECT_NO_THROW(largeTasks.StartTask("Large"));
  EXPECT_NO_THROW(largeTasks.EndTask("Large"));

  // Test with very large batch size
  ProgressBar largeBatch(1, 1000000);
  largeBatch.StartTask("LargeBatch");
  largeBatch.StartBatch();
  EXPECT_NO_THROW(largeBatch.UpdateBatch(TestProgressMakeProgressStats({{"test", 1.0}}), 500000));
  largeBatch.EndTask("LargeBatch");

  // Test with zero batch size
  ProgressBar zeroBatch(1, 0);
  zeroBatch.StartTask("ZeroBatch");
  zeroBatch.StartBatch();
  EXPECT_NO_THROW(zeroBatch.UpdateBatch(TestProgressMakeProgressStats({{"test", 1.0}})));
  zeroBatch.EndTask("ZeroBatch");
}

////////////////////////////////////////////////////////////
/// @brief Quiet mode suppresses task and batch output.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, QuietModeBehavior) {
  // Set quiet mode
  LOGGING = Logging::NONE;

  ProgressBar quietProgress(2);

  const std::string output = TestProgressCaptureStdout([&] {
    EXPECT_NO_THROW(quietProgress.StartTask("QuietTask"));
    EXPECT_NO_THROW(quietProgress.EndTask("QuietTask"));
    EXPECT_NO_THROW(quietProgress.StartTask("QuietTask2"));
    EXPECT_NO_THROW(quietProgress.EndTask("QuietTask2"));

    // Test batch operations in quiet mode
    ProgressBar quietBatch(1, 10);
    quietBatch.StartTask("QuietBatch");
    quietBatch.StartBatch();
    quietBatch.UpdateBatch(TestProgressMakeProgressStats({{"test", 1.0}}), 5);
    quietBatch.EndTask("QuietBatch");
  });
  EXPECT_TRUE(output.empty());
}

////////////////////////////////////////////////////////////
/// @brief Test verbose mode behavior
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, VerboseModeBehavior) {
  TestProgressScopedLoggingLevel verboseLevel(Logging::VERBOSE);

  const std::string output = TestProgressCaptureStdout([&] {
    ProgressBar verboseProgress(2);
    verboseProgress.StartTask("VerboseTask");
    verboseProgress.EndTask("VerboseTask");
    verboseProgress.StartTask("VerboseTask2");
    verboseProgress.EndTask("VerboseTask2");
  });

  EXPECT_NE(output.find("Progress[ VerboseTask2 ]"), std::string::npos);
  EXPECT_NE(output.find("Average Time"), std::string::npos);
  EXPECT_NE(output.find("Cumulative Runtime"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Test batch completion scenarios
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, BatchCompletionScenarios) {
  ProgressBar progress(1, 100);
  progress.StartTask("BatchTask");

  // Test completing exactly one batch
  progress.StartBatch();
  for (std::size_t i = 0; i < 100; ++i) {
    progress.UpdateBatch(TestProgressMakeProgressStats({{"iteration", i}}));
  }

  // Test starting next batch
  progress.StartBatch();

  // Test partial batch completion
  progress.UpdateBatch(TestProgressMakeProgressStats({{"partial", 0.5}}), 25);

  progress.EndTask("BatchTask");
}

////////////////////////////////////////////////////////////
/// @brief Resumed cumulative totals can seed the next batch display.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, UpdateBatchSeedsCumulativeTotalsBeforeNextStartBatch) {
  TestProgressScopedLoggingLevel logging(Logging::INFO);
  const std::string output = TestProgressCaptureStdout([&]() {
    ProgressBar progress(1, 100);
    progress.StartTask("ResumeTask");
    progress.StartBatch(TestProgressMakeProgressStats({{"metric", 1.0}}));
    progress.UpdateBatch(TestProgressMakeProgressStats({{"metric", 1.0}}), 200ULL);

    progress.StartBatch(TestProgressMakeProgressStats({{"metric", 1.0}}));
  });

  EXPECT_NE(output.find("Total Trials: 200"), std::string::npos);
  EXPECT_NE(output.find("Batch[ 3 ]"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify table headings, labels and status text appear without extra blank lines.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, BatchTableContainsHeadingsLabelsAndStatusWithoutBlankLines) {
  TestProgressScopedLoggingLevel logging(Logging::INFO);
  const std::string output = TestProgressCaptureStdout([&]() {
    ProgressBar progress(1, 100);
    progress.StartTask("TableTask");
    progress.StartBatch(TestProgressMakeProgressTableStats());
    progress.EndTask("TableTask", true);
  });

  EXPECT_NE(output.find("<Status>"), std::string::npos);
  EXPECT_NE(output.find("<Decoder>"), std::string::npos);
  EXPECT_NE(output.find("<Circuit>"), std::string::npos);
  EXPECT_NE(output.find("<Mean NIS>"), std::string::npos);
  EXPECT_NE(output.find("<CI NIS>"), std::string::npos);
  EXPECT_NE(output.find("Pending"), std::string::npos);
  EXPECT_NE(output.find("Converged"), std::string::npos);
  EXPECT_NE(output.find("LongDecoderName"), std::string::npos);
  EXPECT_NE(output.find("CircuitWithLongName"), std::string::npos);
  EXPECT_EQ(output.find("\n\n"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify batch table uses encountered stat keys for columns.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, BatchTableUsesEncounteredStatKeysForColumns) {
  TestProgressScopedLoggingLevel logging(Logging::INFO);
  const ProgressStats stats = {
      {"DecoderB", {{"CircuitB", {{"Late Metric", 2.0}, {"Phase Error", 2e-3}}}}},
      {"DecoderA", {{"CircuitA", {{"Status", 1.0}, {"Phase Error", 1e-3}, {"Wide Metric", 1e12}}}}},
  };
  std::vector<std::string> expectedHeadings = {"<Status>", "<Decoder>", "<Circuit>"};
  const auto AddExpectedHeading = [&](const std::string& key) {
    const std::string heading = "<" + key + ">";
    if (std::find(expectedHeadings.begin(), expectedHeadings.end(), heading) == expectedHeadings.end()) {
      expectedHeadings.push_back(heading);
    }
  };
  for (const auto& [key, value] : stats.at("DecoderA").at("CircuitA")) {
    (void)(value);
    if (key != "Status") {
      AddExpectedHeading(key);
    }
  }
  for (const auto& [key, value] : stats.at("DecoderB").at("CircuitB")) {
    (void)(value);
    if (key != "Status") {
      AddExpectedHeading(key);
    }
  }

  const std::string output = TestProgressCaptureStdout([&]() {
    ProgressBar progress(1, 100);
    progress.StartTask("DynamicTableTask");
    progress.StartBatch(stats);
    progress.EndTask("DynamicTableTask", true);
  });

  std::size_t previousPosition = 0;
  for (const auto& heading : expectedHeadings) {
    const std::size_t position = output.find(heading);
    ASSERT_NE(position, std::string::npos);
    EXPECT_GE(position, previousPosition);
    previousPosition = position;
  }
  EXPECT_NE(output.find("Converged"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify batch table omits shared decoder and circuit columns.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, BatchTableOmitsSharedDecoderAndCircuitColumns) {
  TestProgressScopedLoggingLevel logging(Logging::INFO);
  const ProgressStats stats = {
      {"MWPM", {{"BellPrepX", {{"Status", 2.0}, {"Mean NIS", 1e-4}}}}},
  };
  const std::string output = TestProgressCaptureStdout([&]() {
    ProgressBar progress(1, 100);
    progress.StartTask("SharedTask");
    progress.StartBatch(stats);
    progress.EndTask("SharedTask", true);
  });

  EXPECT_NE(output.find("Decoder: MWPM"), std::string::npos);
  EXPECT_NE(output.find("Circuit: BellPrepX"), std::string::npos);
  EXPECT_EQ(output.find("<Decoder>"), std::string::npos);
  EXPECT_EQ(output.find("<Circuit>"), std::string::npos);
  EXPECT_NE(output.find("Stable"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify batch redraw clears previously printed table block.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, BatchRedrawClearsPreviouslyPrintedTableBlock) {
  TestProgressScopedLoggingLevel logging(Logging::INFO);
  const ProgressStats oneRow = {
      {"MWPM", {{"CircuitA", {{"Status", 3.0}, {"Mean NIS", 1e-4}}}}},
  };
  const std::string output = TestProgressCaptureStdout([&]() {
    ProgressBar progress(1, 100);
    progress.StartTask("RedrawTask");
    progress.StartBatch(TestProgressMakeProgressTableStats());
    progress.UpdateBatch(oneRow, 25);
    progress.EndTask("RedrawTask", true);
  });

  EXPECT_NE(output.find("\033[4F"), std::string::npos);
  EXPECT_NE(output.find("Stalled"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify batch size zero does not print batch block.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, BatchSizeZeroDoesNotPrintBatchBlock) {
  TestProgressScopedLoggingLevel logging(Logging::INFO);
  const std::string output = TestProgressCaptureStdout([&]() {
    ProgressBar progress(1, 0);
    progress.StartTask("NoBatchTask");
    progress.StartBatch(TestProgressMakeProgressTableStats());
    progress.UpdateBatch(TestProgressMakeProgressTableStats(), 25);
    progress.EndTask("NoBatchTask");
  });

  EXPECT_EQ(output.find("Batch["), std::string::npos);
  EXPECT_EQ(output.find("<Status>"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Require 1,000 quiet-mode batch updates to complete within one millisecond.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, ThousandQuietBatchUpdatesCompleteWithinOneMillisecond) {
  ProgressBar progress(1, 1000);
  progress.StartTask("PerformanceTest");

  auto start = std::chrono::high_resolution_clock::now();

  // Perform many batch operations
  const ProgressStats stats = TestProgressMakeProgressStats({{"iteration", 1.0}});
  for (std::size_t i = 0; i < 1000; ++i) {
    (void)(i);
    progress.UpdateBatch(stats);
  }

  auto end = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

  // 1000 operations should be very fast (less than 1 millisecond)
  EXPECT_LT(duration.count(), 1000);

  progress.EndTask("PerformanceTest");
}

////////////////////////////////////////////////////////////
/// @brief Exercise construction, use, and destruction of 100 quiet-mode progress bars.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, ManyProgressBarsCanBeConstructedUsedAndDestroyed) {
  // Lifetime smoke test; no memory usage or leak detection is performed here.
  std::vector<std::unique_ptr<ProgressBar>> progressBars;

  // Create many progress bars
  for (std::size_t i = 0; i < 100; ++i) {
    progressBars.push_back(std::make_unique<ProgressBar>(i + 1, (i + 1) * 10));
  }

  // Use them
  for (auto& progress : progressBars) {
    progress->StartTask("MemoryTest");
    progress->StartBatch();
    progress->UpdateBatch(TestProgressMakeProgressStats({{"test", 1.0}}), 5);
    progress->EndTask("MemoryTest");
  }

  // Clear them
  progressBars.clear();

  // Reaching this point completes the lifetime smoke test.
  EXPECT_TRUE(true);
}

////////////////////////////////////////////////////////////
/// @brief Test integration with logging system
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, LoggingIntegration) {
  const std::string quietOutput = TestProgressCaptureStdout([&] {
    TestProgressScopedLoggingLevel quietLevel(Logging::NONE);
    ProgressBar quietProgress(1);
    quietProgress.StartTask("Quiet");
    quietProgress.EndTask("Quiet");
  });
  EXPECT_TRUE(quietOutput.find("Progress[ Quiet ]") == std::string::npos);

  const std::string infoOutput = TestProgressCaptureStdout([&] {
    TestProgressScopedLoggingLevel infoLevel(Logging::INFO);
    ProgressBar infoProgress(1);
    infoProgress.StartTask("Info");
    infoProgress.EndTask("Info");
  });
  EXPECT_NE(infoOutput.find("Progress[ Info ]"), std::string::npos);
  EXPECT_NE(infoOutput.find("Average Time"), std::string::npos);

  const std::string verboseOutput = TestProgressCaptureStdout([&] {
    TestProgressScopedLoggingLevel verboseLevel(Logging::VERBOSE);
    ProgressBar verboseProgress(1);
    verboseProgress.StartTask("Verbose");
    verboseProgress.EndTask("Verbose");
  });
  EXPECT_NE(verboseOutput.find("Progress[ Verbose ]"), std::string::npos);
  EXPECT_NE(verboseOutput.find("Average Time"), std::string::npos);
}
