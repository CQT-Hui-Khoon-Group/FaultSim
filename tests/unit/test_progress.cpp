////////////////////////////////////////////////////////////
/// @file test_progress.cpp
/// @brief Unit tests for `ProgressBar` task batching, timing, and logging interaction
///
/// Covers construction, quiet and verbose modes, batch completion, and coarse stress checks
/// while forcing logging to a non-intrusive level during assertions.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Simulation/Progress/ProgressBar.hpp>
#include <Simulation/Logging/Logging.hpp>

#include <algorithm>
#include <chrono>
#include <functional>
#include <thread>
#include <sstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

////////////////////////////////////////////////////////////
/// @class ScopedStreamSilencer
/// @brief RAII redirect of `std::cout` and `std::cerr` for quiet test runs.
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
/// @class ScopedLoggingLevel
/// @brief Restores the global `LOGGING` level when destroyed.
////////////////////////////////////////////////////////////
class ScopedLoggingLevel {
 public:
  ////////////////////////////////////////////////////////////
  /// @brief Save and replace the logging level for this scope.
  ///
  /// @param level Logging level to use during the scope.
  ////////////////////////////////////////////////////////////
  explicit ScopedLoggingLevel(
      Logging level)
      : savedLevel_(LOGGING) {
    LOGGING = level;
  }

  ////////////////////////////////////////////////////////////
  /// @brief Restore the previous logging level.
  ////////////////////////////////////////////////////////////
  ~ScopedLoggingLevel() {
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
std::string CaptureStdout(
    const std::function<void()>& action) {
  ScopedStreamSilencer silencer;
  action();
  return silencer.CoutContents();
}

////////////////////////////////////////////////////////////
/// @brief Wrap named statistics in one decoder/circuit progress entry.
///
/// @param stats Named scalar progress values.
/// @return Progress map keyed by decoder, circuit, and statistic name.
////////////////////////////////////////////////////////////
ProgressStats MakeProgressStats(
    const std::unordered_map<std::string, double>& stats) {
  return {{"decoder", {{"circuit", stats}}}};
}

////////////////////////////////////////////////////////////
/// @brief Build unequal-width progress entries for table-alignment tests.
///
/// @return Two decoder/circuit entries with distinct labels and NIS statistics.
////////////////////////////////////////////////////////////
ProgressStats MakeProgressTableStats() {
  return {
      {"LongDecoderName", {{"CircuitA", {{"Status", 0.0}, {"Mean NIS", 2.14e-6}, {"CI NIS", 4.31e-5}, {"Relative CI NIS", 0.182}}}}},
      {"MWPM", {{"CircuitWithLongName", {{"Status", 1.0}, {"Mean NIS", 1.91e-6}, {"CI NIS", 1.02e-5}, {"Relative CI NIS", 0.0391}}}}},
  };
}

}  // namespace

///////////////////////////////////////////
/// @brief Test fixture for ProgressBar tests
///
/// Sets `LOGGING` to `NONE` before each test and resets it to `INFO` afterward.
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief Test basic construction
///////////////////////////////////////////
TEST_F(ProgressBarTest, Construction) {
    // Test with task-only mode
    ProgressBar taskOnly(5);
    EXPECT_NO_THROW(taskOnly.StartTask("TestTask"));
    EXPECT_NO_THROW(taskOnly.EndTask("TestTask"));
    
    // Test with batch mode
    ProgressBar batchMode(10, 100);
    EXPECT_NO_THROW(batchMode.StartTask("BatchTask"));
    EXPECT_NO_THROW(batchMode.StartBatch());
    EXPECT_NO_THROW(batchMode.UpdateBatch(MakeProgressStats({{"test", 1.0}}), 50));
    EXPECT_NO_THROW(batchMode.EndTask("BatchTask"));
    
    // Test with zero tasks
    ProgressBar zeroTasks(0);
    EXPECT_NO_THROW(zeroTasks.StartTask("ZeroTask"));
    EXPECT_NO_THROW(zeroTasks.EndTask("ZeroTask"));
}

///////////////////////////////////////////
/// @brief Test task management
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief Test batch operations
///////////////////////////////////////////
TEST_F(ProgressBarTest, BatchOperations) {
    ProgressBar progress(2, 50);  // 2 tasks, 50 operations per batch
    
    progress.StartTask("BatchTask");
    
    // Test StartBatch
    std::unordered_map<std::string, double> stats = {{"error_rate", 0.01}, {"confidence", 0.95}};
    EXPECT_NO_THROW(progress.StartBatch(MakeProgressStats(stats)));
    
    // Test UpdateBatch
    EXPECT_NO_THROW(progress.UpdateBatch(MakeProgressStats(stats), 10));
    
    // Test UpdateBatch with default increment
    EXPECT_NO_THROW(progress.UpdateBatch(MakeProgressStats(stats)));
    
    // Test multiple batch updates
    for (std::size_t i = 0; i < 39; ++i) {
        progress.UpdateBatch(MakeProgressStats(stats));
    }
    
    // Test starting new batch
    EXPECT_NO_THROW(progress.StartBatch(MakeProgressStats(stats)));
    
    progress.EndTask("BatchTask");
}

///////////////////////////////////////////
/// @brief Test AddTasks functionality
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief Exercise quiet-mode task and batch calls separated by delays; elapsed values are not asserted.
///////////////////////////////////////////
TEST_F(ProgressBarTest, TimingFunctionality) {
    ProgressBar progress(2);
    
    // Test that timing is initialized
    EXPECT_NO_THROW(progress.StartTask("Task1"));
    
    // Small delay to check measurable time difference
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    
    progress.EndTask("Task1");
    
    // Test timing during batch execution
    ProgressBar batchProgress(1, 10);
    batchProgress.StartTask("BatchTask");
    batchProgress.StartBatch();
    
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    
    batchProgress.UpdateBatch(MakeProgressStats({{"test", 1.0}}), 5);
    batchProgress.EndTask("BatchTask");
}

///////////////////////////////////////////
/// @brief Test statistics handling
///////////////////////////////////////////
TEST_F(ProgressBarTest, StatisticsHandling) {
    ProgressBar progress(1, 20);
    progress.StartTask("StatsTask");
    
    // Test with empty statistics
    std::unordered_map<std::string, double> emptyStats;
    EXPECT_NO_THROW(progress.StartBatch(MakeProgressStats(emptyStats)));
    EXPECT_NO_THROW(progress.UpdateBatch(MakeProgressStats(emptyStats)));
    
    // Test with various statistics
    std::unordered_map<std::string, double> stats1 = {{"error_rate", 0.01}};
    std::unordered_map<std::string, double> stats2 = {{"confidence", 0.95}, {"samples", 1000}};
    std::unordered_map<std::string, double> stats3 = {{"temperature", 273.15}, {"pressure", 101.325}, {"humidity", 0.5}};
    
    EXPECT_NO_THROW(progress.StartBatch(MakeProgressStats(stats1)));
    EXPECT_NO_THROW(progress.UpdateBatch(MakeProgressStats(stats2)));
    EXPECT_NO_THROW(progress.UpdateBatch(MakeProgressStats(stats3)));
    
    // Test with extreme values
    std::unordered_map<std::string, double> extremeStats = {
        {"very_small", 1e-10},
        {"very_large", 1e10},
        {"negative", -1.0},
        {"zero", 0.0}
    };
    
    EXPECT_NO_THROW(progress.UpdateBatch(MakeProgressStats(extremeStats)));
    
    progress.EndTask("StatsTask");
}

///////////////////////////////////////////
/// @brief Test edge cases
///////////////////////////////////////////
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
    EXPECT_NO_THROW(largeBatch.UpdateBatch(MakeProgressStats({{"test", 1.0}}), 500000));
    largeBatch.EndTask("LargeBatch");
    
    // Test with zero batch size
    ProgressBar zeroBatch(1, 0);
    zeroBatch.StartTask("ZeroBatch");
    zeroBatch.StartBatch();
    EXPECT_NO_THROW(zeroBatch.UpdateBatch(MakeProgressStats({{"test", 1.0}})));
    zeroBatch.EndTask("ZeroBatch");
}

///////////////////////////////////////////
/// @brief Test quiet mode behavior
///////////////////////////////////////////
TEST_F(ProgressBarTest, QuietModeBehavior) {
    // Set quiet mode
    LOGGING = Logging::NONE;
    
    ProgressBar quietProgress(2);
    
    // All operations should work without output
    EXPECT_NO_THROW(quietProgress.StartTask("QuietTask"));
    EXPECT_NO_THROW(quietProgress.EndTask("QuietTask"));
    EXPECT_NO_THROW(quietProgress.StartTask("QuietTask2"));
    EXPECT_NO_THROW(quietProgress.EndTask("QuietTask2"));
    
    // Test batch operations in quiet mode
    ProgressBar quietBatch(1, 10);
    quietBatch.StartTask("QuietBatch");
    quietBatch.StartBatch();
    quietBatch.UpdateBatch(MakeProgressStats({{"test", 1.0}}), 5);
    quietBatch.EndTask("QuietBatch");
}

///////////////////////////////////////////
/// @brief Test verbose mode behavior
///////////////////////////////////////////
TEST_F(ProgressBarTest, VerboseModeBehavior) {
    ScopedLoggingLevel verboseLevel(Logging::VERBOSE);

    const std::string output = CaptureStdout([&] {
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

///////////////////////////////////////////
/// @brief Test batch completion scenarios
///////////////////////////////////////////
TEST_F(ProgressBarTest, BatchCompletionScenarios) {
    ProgressBar progress(1, 100);
    progress.StartTask("BatchTask");
    
    // Test completing exactly one batch
    progress.StartBatch();
    for (std::size_t i = 0; i < 100; ++i) {
        progress.UpdateBatch(MakeProgressStats({{"iteration", i}}));
    }
    
    // Test starting next batch
    progress.StartBatch();
    
    // Test partial batch completion
    progress.UpdateBatch(MakeProgressStats({{"partial", 0.5}}), 25);
    
    progress.EndTask("BatchTask");
}

///////////////////////////////////////////
/// @brief Resumed cumulative totals can seed the next batch display.
///////////////////////////////////////////
TEST_F(ProgressBarTest, UpdateBatchSeedsCumulativeTotalsBeforeNextStartBatch) {
    ScopedLoggingLevel logging(Logging::INFO);
    const std::string output = CaptureStdout([&]() {
        ProgressBar progress(1, 100);
        progress.StartTask("ResumeTask");
        progress.StartBatch(MakeProgressStats({{"metric", 1.0}}));
        progress.UpdateBatch(MakeProgressStats({{"metric", 1.0}}), 200ULL);

        progress.StartBatch(MakeProgressStats({{"metric", 1.0}}));
    });

    EXPECT_NE(output.find("Total Trials: 200"), std::string::npos);
    EXPECT_NE(output.find("Batch[ 3 ]"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify batch table uses bracketed headings and aligned rows.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, BatchTableUsesBracketedHeadingsAndAlignedRows) {
    ScopedLoggingLevel logging(Logging::INFO);
    const std::string output = CaptureStdout([&]() {
        ProgressBar progress(1, 100);
        progress.StartTask("TableTask");
        progress.StartBatch(MakeProgressTableStats());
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
    ScopedLoggingLevel logging(Logging::INFO);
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

    const std::string output = CaptureStdout([&]() {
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
    ScopedLoggingLevel logging(Logging::INFO);
    const ProgressStats stats = {
        {"MWPM", {{"BellPrepX", {{"Status", 2.0}, {"Mean NIS", 1e-4}}}}},
    };
    const std::string output = CaptureStdout([&]() {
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
    ScopedLoggingLevel logging(Logging::INFO);
    const ProgressStats oneRow = {
        {"MWPM", {{"CircuitA", {{"Status", 3.0}, {"Mean NIS", 1e-4}}}}},
    };
    const std::string output = CaptureStdout([&]() {
        ProgressBar progress(1, 100);
        progress.StartTask("RedrawTask");
        progress.StartBatch(MakeProgressTableStats());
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
    ScopedLoggingLevel logging(Logging::INFO);
    const std::string output = CaptureStdout([&]() {
        ProgressBar progress(1, 0);
        progress.StartTask("NoBatchTask");
        progress.StartBatch(MakeProgressTableStats());
        progress.UpdateBatch(MakeProgressTableStats(), 25);
        progress.EndTask("NoBatchTask");
    });

    EXPECT_EQ(output.find("Batch["), std::string::npos);
    EXPECT_EQ(output.find("<Status>"), std::string::npos);
}

///////////////////////////////////////////
/// @brief Test progress bar display
///////////////////////////////////////////
TEST_F(ProgressBarTest, ProgressBarDisplay) {
    // Test with different progress values
    ProgressBar progress(1);
    
    // Test 0% progress
    progress.StartTask("DisplayTest");
    
    // Test 100% progress
    progress.EndTask("DisplayTest");
    
    // Test with multiple tasks
    ProgressBar multiProgress(4);
    multiProgress.StartTask("Task1");
    multiProgress.EndTask("Task1");
    
    multiProgress.StartTask("Task2");
    multiProgress.EndTask("Task2");
}

///////////////////////////////////////////
/// @brief Require 1,000 quiet-mode batch updates to complete within one millisecond.
///////////////////////////////////////////
TEST_F(ProgressBarTest, PerformanceManyOperations) {
    ProgressBar progress(1, 1000);
    progress.StartTask("PerformanceTest");
    
    auto start = std::chrono::high_resolution_clock::now();
    
    // Perform many batch operations
    const ProgressStats stats = MakeProgressStats({{"iteration", 1.0}});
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

///////////////////////////////////////////
/// @brief Exercise construction, use, and destruction of 100 quiet-mode progress bars.
///////////////////////////////////////////
TEST_F(ProgressBarTest, MemoryUsage) {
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
        progress->UpdateBatch(MakeProgressStats({{"test", 1.0}}), 5);
        progress->EndTask("MemoryTest");
    }
    
    // Clear them
    progressBars.clear();
    
    // Reaching this point completes the lifetime smoke test.
    EXPECT_TRUE(true);
}

///////////////////////////////////////////
/// @brief Exercise repeated sequential progress updates within one task.
///////////////////////////////////////////
TEST_F(ProgressBarTest, BasicThreadSafety) {
    ProgressBar progress(10, 100);
    
    // Despite the historical test name, no concurrent calls are made here.
    
    progress.StartTask("ThreadTest");
    progress.StartBatch();
    
    // Update the same batch sequentially.
    for (std::size_t i = 0; i < 10; ++i) {
        progress.UpdateBatch(MakeProgressStats({{"thread", i}}), 10);
    }
    
    progress.EndTask("ThreadTest");
}

///////////////////////////////////////////
/// @brief Test integration with logging system
///////////////////////////////////////////
TEST_F(ProgressBarTest, LoggingIntegration) {
    const std::string quietOutput = CaptureStdout([&] {
      ScopedLoggingLevel quietLevel(Logging::NONE);
      ProgressBar quietProgress(1);
      quietProgress.StartTask("Quiet");
      quietProgress.EndTask("Quiet");
    });
    EXPECT_TRUE(quietOutput.find("Progress[ Quiet ]") == std::string::npos);

    const std::string infoOutput = CaptureStdout([&] {
      ScopedLoggingLevel infoLevel(Logging::INFO);
      ProgressBar infoProgress(1);
      infoProgress.StartTask("Info");
      infoProgress.EndTask("Info");
    });
    EXPECT_NE(infoOutput.find("Progress[ Info ]"), std::string::npos);
    EXPECT_NE(infoOutput.find("Average Time"), std::string::npos);

    const std::string verboseOutput = CaptureStdout([&] {
      ScopedLoggingLevel verboseLevel(Logging::VERBOSE);
      ProgressBar verboseProgress(1);
      verboseProgress.StartTask("Verbose");
      verboseProgress.EndTask("Verbose");
    });
    EXPECT_NE(verboseOutput.find("Progress[ Verbose ]"), std::string::npos);
    EXPECT_NE(verboseOutput.find("Average Time"), std::string::npos);
}
