////////////////////////////////////////////////////////////
/// @file test_progress.cpp
/// @brief Unit tests for `ProgressBar` task batching, timing, and logging interaction
///
/// Covers construction, quiet, info and verbose output, batch tables and redraws, and coarse stress checks.
/// Tests run at INFO and capture the output they check, unless they select another level.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Progress/ProgressBar.hpp>
#include <Simulation/Utility/Numeric.hpp>

#include <algorithm>
#include <functional>
#include <gtest/gtest.h>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

////////////////////////////////////////////////////////////
/// @class TestProgressScopedStreamSilencer
/// @brief Resource-acquisition-is-initialization (RAII) redirect of `std::cout` and `std::cerr` for quiet test runs.
////////////////////////////////////////////////////////////
class TestProgressScopedStreamSilencer {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Redirects stdout and stderr into this scope's capture buffers.
    ////////////////////////////////////////////////////////////
    TestProgressScopedStreamSilencer()
        : oldCout(std::cout.rdbuf(coutSink.rdbuf())), oldCerr(std::cerr.rdbuf(cerrSink.rdbuf())) {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restores the original stdout and stderr stream buffers.
    ////////////////////////////////////////////////////////////
    ~TestProgressScopedStreamSilencer() {
      std::cout.rdbuf(oldCout);
      std::cerr.rdbuf(oldCerr);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Reads the captured standard-output buffer.
    ///
    /// @return Captured stdout text.
    ////////////////////////////////////////////////////////////
    std::string CoutContents() const {
      return coutSink.str();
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
/// @class TestProgressScopedLoggingLevel
/// @brief Restores the global `LOGGING` level when destroyed.
////////////////////////////////////////////////////////////
class TestProgressScopedLoggingLevel {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Saves and replaces the logging level for this scope.
    ///
    /// @param level Logging level to use during the scope.
    ////////////////////////////////////////////////////////////
    explicit TestProgressScopedLoggingLevel(Logging level) : savedLevel(LOGGING) {
      LOGGING = level;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restores the previous logging level.
    ////////////////////////////////////////////////////////////
    ~TestProgressScopedLoggingLevel() {
      LOGGING = savedLevel;
    }

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Logging level saved for restoration.
    ////////////////////////////////////////////////////////////
    Logging savedLevel;
};

////////////////////////////////////////////////////////////
/// @brief Runs @p action with stdout/stderr redirected to capture buffers.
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
/// @brief Counts the non-overlapping occurrences of @p pattern in @p text.
///
/// @param text Captured output.
/// @param pattern Nonempty text to count.
/// @return Number of occurrences.
////////////////////////////////////////////////////////////
static std::size_t TestProgressCountOccurrences(const std::string& text, const std::string& pattern) {
  std::size_t count = 0;
  for (std::size_t position = text.find(pattern); position != std::string::npos;
       position = text.find(pattern, position + pattern.size())) {
    ++count;
  }
  return count;
}

////////////////////////////////////////////////////////////
/// @brief Wraps named statistics in one decoder/circuit progress entry.
///
/// @param stats Named scalar progress values.
/// @return Progress map keyed by decoder, circuit, and statistic name.
////////////////////////////////////////////////////////////
static ProgressStats TestProgressMakeProgressStats(const std::unordered_map<std::string, double>& stats) {
  return {{"decoder", {{"circuit", stats}}}};
}

////////////////////////////////////////////////////////////
/// @brief Builds unequal-width progress entries for table-alignment tests.
///
/// @return Two decoder/circuit entries with distinct labels and normalized importance-sampling (NIS) statistics.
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
/// @class ProgressBarTest
/// @brief Test fixture for ProgressBar tests
///
/// Runs each test at the INFO level, so the progress lines a test checks are printed.
////////////////////////////////////////////////////////////
class ProgressBarTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Selects the INFO logging level.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      LOGGING = Logging::INFO;
    }
};

////////////////////////////////////////////////////////////
/// @brief A task-only bar prints its task line with an empty bar, and a batch bar prints the batch line with the
///        trials counted so far and the shared decoder and circuit; neither prints the summary before its last task.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, Construction) {
  const std::string taskOutput = TestProgressCaptureStdout([] {
    ProgressBar taskOnly(5);
    taskOnly.StartTask("TestTask");
    taskOnly.EndTask("TestTask");
  });
  EXPECT_NE(taskOutput.find("Progress[ TestTask ]: ["), std::string::npos) << taskOutput;
  EXPECT_NE(taskOutput.find("0.00%"), std::string::npos) << taskOutput;
  EXPECT_EQ(taskOutput.find("Total Tasks"), std::string::npos) << taskOutput;

  const std::string batchOutput = TestProgressCaptureStdout([] {
    ProgressBar batchMode(10, 100);
    batchMode.StartTask("BatchTask");
    batchMode.StartBatch();
    batchMode.UpdateBatch(TestProgressMakeProgressStats({{"test", 1.0}}), 50);
    batchMode.EndTask("BatchTask");
  });
  EXPECT_NE(batchOutput.find("Progress[ BatchTask ]: ["), std::string::npos) << batchOutput;
  EXPECT_NE(batchOutput.find("Batch[ 1 ]: [ Total Trials: 0 |"), std::string::npos) << batchOutput;
  EXPECT_NE(batchOutput.find("Batch[ 1 ]: [ Total Trials: 50 |"), std::string::npos) << batchOutput;
  EXPECT_NE(batchOutput.find("| Decoder: decoder | Circuit: circuit ]"), std::string::npos) << batchOutput;
  EXPECT_NE(batchOutput.find("<test>"), std::string::npos) << batchOutput;
  EXPECT_EQ(batchOutput.find("Total Tasks"), std::string::npos) << batchOutput;

  // A bar with no tasks is exercised only in quiet mode, where no progress fraction is computed.
  TestProgressScopedLoggingLevel quietLevel(Logging::NONE);
  ProgressBar zeroTasks(0);
  EXPECT_NO_THROW(zeroTasks.StartTask("ZeroTask"));
  EXPECT_NO_THROW(zeroTasks.EndTask("ZeroTask"));
}

////////////////////////////////////////////////////////////
/// @brief Each task start shows the completed fraction, and only an early termination before the last task prints the
///        summary with the task total.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, TaskManagement) {
  ProgressBar progress(3);
  const std::string firstTask = TestProgressCaptureStdout([&] {
    progress.StartTask("TestTask");
    progress.EndTask("TestTask");
  });
  EXPECT_NE(firstTask.find("Progress[ TestTask ]: ["), std::string::npos) << firstTask;
  EXPECT_NE(firstTask.find("0.00%"), std::string::npos) << firstTask;
  EXPECT_EQ(firstTask.find("Total Tasks"), std::string::npos) << firstTask;

  const std::string secondStart = TestProgressCaptureStdout([&] { progress.StartTask("Task2"); });
  EXPECT_NE(secondStart.find("Progress[ Task2 ]: ["), std::string::npos) << secondStart;
  EXPECT_NE(secondStart.find("33.33%"), std::string::npos) << secondStart;

  const std::string earlyEnd = TestProgressCaptureStdout([&] { progress.EndTask("Task2", true); });
  EXPECT_NE(earlyEnd.find("Progress[ Task2 ]: [ Average Time: "), std::string::npos) << earlyEnd;
  EXPECT_NE(earlyEnd.find("| Total Tasks: 3 ]"), std::string::npos) << earlyEnd;
}

////////////////////////////////////////////////////////////
/// @brief Batch lines count the trials of each update, list the statistics as table columns, and a batch started
///        after a full batch takes the next batch number.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, BatchOperations) {
  const std::string output = TestProgressCaptureStdout([] {
    ProgressBar progress(2, 50);
    progress.StartTask("BatchTask");
    const std::unordered_map<std::string, double> stats = {{"error_rate", 0.01}, {"confidence", 0.95}};
    progress.StartBatch(TestProgressMakeProgressStats(stats));
    progress.UpdateBatch(TestProgressMakeProgressStats(stats), 10);
    progress.UpdateBatch(TestProgressMakeProgressStats(stats));
    for (std::size_t i = 0; i < 39; ++i) {
      progress.UpdateBatch(TestProgressMakeProgressStats(stats));
    }
    progress.StartBatch(TestProgressMakeProgressStats(stats));
    progress.EndTask("BatchTask");
  });
  EXPECT_NE(output.find("Batch[ 1 ]: [ Total Trials: 0 |"), std::string::npos) << output;
  EXPECT_NE(output.find("Batch[ 1 ]: [ Total Trials: 10 |"), std::string::npos) << output;
  EXPECT_NE(output.find("Batch[ 1 ]: [ Total Trials: 11 |"), std::string::npos) << output;
  EXPECT_NE(output.find("Batch[ 1 ]: [ Total Trials: 50 |"), std::string::npos) << output;
  EXPECT_NE(output.find("Batch[ 2 ]: [ Total Trials: 50 |"), std::string::npos) << output;
  EXPECT_EQ(output.find("Total Trials: 51"), std::string::npos) << output;
  EXPECT_NE(output.find("<error_rate>"), std::string::npos) << output;
  EXPECT_NE(output.find("<confidence>"), std::string::npos) << output;
  EXPECT_NE(output.find(ToScientificString(0.01)), std::string::npos) << output;
  EXPECT_NE(output.find(ToScientificString(0.95)), std::string::npos) << output;
}

////////////////////////////////////////////////////////////
/// @brief AddTasks raises the total that task starts divide by and moves the cursor up one line; adding zero tasks
///        changes no total.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, AddTasks) {
  ProgressBar progress(2);
  const std::string added = TestProgressCaptureStdout([&] {
    progress.AddTasks(3);
    progress.AddTasks(0);
  });
  EXPECT_EQ(added, "\033[F\033[K\033[F\033[K");

  const std::string output = TestProgressCaptureStdout([&] {
    progress.StartTask("Task1");
    progress.EndTask("Task1");
    progress.StartTask("Task2");
    progress.EndTask("Task2");
  });
  EXPECT_NE(output.find("20.00%"), std::string::npos) << output;
  EXPECT_EQ(output.find("50.00%"), std::string::npos) << output;
  EXPECT_EQ(output.find("Total Tasks"), std::string::npos) << output;
}

////////////////////////////////////////////////////////////
/// @brief Every statistic key passed to a batch becomes a table column with its value, including very small, very
///        large, negative and zero values, and an entry without statistics prints only the shared labels.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, StatisticsHandling) {
  ProgressBar progress(1, 20);
  const std::unordered_map<std::string, double> extremeStats = {
      {"very_small", 1e-10}, {"very_large", 1e10}, {"negative", -1.0}, {"zero", 0.0}};
  const std::string emptyOutput = TestProgressCaptureStdout([&] {
    progress.StartTask("StatsTask");
    progress.StartBatch(TestProgressMakeProgressStats({}));
    progress.UpdateBatch(TestProgressMakeProgressStats({}));
  });
  EXPECT_NE(emptyOutput.find("| Decoder: decoder | Circuit: circuit ]"), std::string::npos) << emptyOutput;
  EXPECT_EQ(emptyOutput.find('<'), std::string::npos) << emptyOutput;

  const std::string output = TestProgressCaptureStdout([&] {
    progress.StartBatch(TestProgressMakeProgressStats({{"error_rate", 0.01}}));
    progress.UpdateBatch(TestProgressMakeProgressStats({{"confidence", 0.95}, {"samples", 1000}}));
    progress.UpdateBatch(
        TestProgressMakeProgressStats({{"temperature", 273.15}, {"pressure", 101.325}, {"humidity", 0.5}}));
    progress.UpdateBatch(TestProgressMakeProgressStats(extremeStats));
    progress.EndTask("StatsTask");
  });
  for (const char* key :
       {"error_rate", "confidence", "samples", "temperature", "pressure", "humidity", "very_small", "zero"}) {
    EXPECT_NE(output.find(std::string("<") + key + ">"), std::string::npos) << key;
  }
  for (const auto& [key, value] : extremeStats) {
    EXPECT_NE(output.find(ToScientificString(value)), std::string::npos) << key;
  }
  EXPECT_NE(output.find(ToScientificString(273.15)), std::string::npos) << output;
  EXPECT_NE(output.find("| Total Tasks: 1 ]"), std::string::npos) << output;
}

////////////////////////////////////////////////////////////
/// @brief A single task prints the summary when it ends, a million-task bar does not after one task, a million-trial
///        batch counts a half-batch update, and a zero batch size prints no batch line.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, EdgeCases) {
  const std::string singleOutput = TestProgressCaptureStdout([] {
    ProgressBar singleTask(1);
    singleTask.StartTask("Single");
    singleTask.EndTask("Single");
  });
  EXPECT_NE(singleOutput.find("0.00%"), std::string::npos) << singleOutput;
  EXPECT_NE(singleOutput.find("| Total Tasks: 1 ]"), std::string::npos) << singleOutput;

  const std::string largeOutput = TestProgressCaptureStdout([] {
    ProgressBar largeTasks(1000000);
    largeTasks.StartTask("Large");
    largeTasks.EndTask("Large");
  });
  EXPECT_NE(largeOutput.find("Progress[ Large ]: ["), std::string::npos) << largeOutput;
  EXPECT_EQ(largeOutput.find("Total Tasks"), std::string::npos) << largeOutput;

  const std::string largeBatchOutput = TestProgressCaptureStdout([] {
    ProgressBar largeBatch(1, 1000000);
    largeBatch.StartTask("LargeBatch");
    largeBatch.StartBatch();
    largeBatch.UpdateBatch(TestProgressMakeProgressStats({{"test", 1.0}}), 500000);
    largeBatch.EndTask("LargeBatch");
  });
  EXPECT_NE(largeBatchOutput.find("Batch[ 1 ]: [ Total Trials: 500000 |"), std::string::npos) << largeBatchOutput;

  const std::string zeroBatchOutput = TestProgressCaptureStdout([] {
    ProgressBar zeroBatch(1, 0);
    zeroBatch.StartTask("ZeroBatch");
    zeroBatch.StartBatch();
    zeroBatch.UpdateBatch(TestProgressMakeProgressStats({{"test", 1.0}}));
    zeroBatch.EndTask("ZeroBatch");
  });
  EXPECT_EQ(zeroBatchOutput.find("Batch["), std::string::npos) << zeroBatchOutput;
  EXPECT_NE(zeroBatchOutput.find("| Total Tasks: 1 ]"), std::string::npos) << zeroBatchOutput;
}

////////////////////////////////////////////////////////////
/// @brief Quiet mode suppresses task and batch output.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, QuietModeBehavior) {
  LOGGING = Logging::NONE;

  ProgressBar quietProgress(2);

  const std::string output = TestProgressCaptureStdout([&] {
    EXPECT_NO_THROW(quietProgress.StartTask("QuietTask"));
    EXPECT_NO_THROW(quietProgress.EndTask("QuietTask"));
    EXPECT_NO_THROW(quietProgress.StartTask("QuietTask2"));
    EXPECT_NO_THROW(quietProgress.EndTask("QuietTask2"));

    ProgressBar quietBatch(1, 10);
    quietBatch.StartTask("QuietBatch");
    quietBatch.StartBatch();
    quietBatch.UpdateBatch(TestProgressMakeProgressStats({{"test", 1.0}}), 5);
    quietBatch.EndTask("QuietBatch");
  });
  EXPECT_TRUE(output.empty());
}

////////////////////////////////////////////////////////////
/// @brief AddTasks prints nothing in quiet mode yet still raises the total that the final informational summary
///        reports.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, QuietAddTasksPrintsNothing) {
  LOGGING = Logging::NONE;
  ProgressBar progress(1);
  const std::string quietOutput = TestProgressCaptureStdout([&] { progress.AddTasks(2); });
  EXPECT_TRUE(quietOutput.empty());

  LOGGING = Logging::INFO;
  const std::string infoOutput = TestProgressCaptureStdout([&] {
    for (std::size_t task = 0; task < 3; ++task) {
      progress.StartTask("Added");
      progress.EndTask("Added");
    }
  });
  EXPECT_NE(infoOutput.find("Total Tasks: 3"), std::string::npos) << infoOutput;
}

////////////////////////////////////////////////////////////
/// @brief Verbose mode prints the task lines and the final summary.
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
/// @brief A full batch of single updates reaches the batch size, the next batch takes the next number, and a partial
///        update in it keeps that number.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, BatchCompletionScenarios) {
  const std::string output = TestProgressCaptureStdout([] {
    ProgressBar progress(1, 100);
    progress.StartTask("BatchTask");
    progress.StartBatch();
    for (std::size_t i = 0; i < 100; ++i) {
      progress.UpdateBatch(TestProgressMakeProgressStats({{"iteration", static_cast<double>(i)}}));
    }
    progress.StartBatch();
    progress.UpdateBatch(TestProgressMakeProgressStats({{"partial", 0.5}}), 25);
    progress.EndTask("BatchTask");
  });
  EXPECT_NE(output.find("Batch[ 1 ]: [ Total Trials: 100 |"), std::string::npos) << output;
  EXPECT_EQ(output.find("Batch[ 2 ]: [ Total Trials: 99 |"), std::string::npos) << output;
  EXPECT_NE(output.find("Batch[ 2 ]: [ Total Trials: 100 |"), std::string::npos) << output;
  EXPECT_NE(output.find("Batch[ 2 ]: [ Total Trials: 125 |"), std::string::npos) << output;
  EXPECT_NE(output.find("| Total Tasks: 1 ]"), std::string::npos) << output;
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
/// @brief The batch table prints its headings, row labels and status text without blank lines.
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
/// @brief The batch table has one column per statistic key, in the order the keys are first met.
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
/// @brief A decoder and circuit shared by every row move to the batch line instead of table columns.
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
/// @brief A batch redraw moves the cursor up over the table block printed before it.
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
/// @brief A zero batch size prints no batch line or table.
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
/// @brief 1,000 single-trial batch updates each redraw the batch line, and the last reports all 1,000 trials in the
///        first batch.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, ThousandBatchUpdatesCountEveryTrial) {
  const std::string output = TestProgressCaptureStdout([] {
    ProgressBar progress(1, 1000);
    progress.StartTask("PerformanceTest");
    const ProgressStats stats = TestProgressMakeProgressStats({{"iteration", 1.0}});
    for (std::size_t i = 0; i < 1000; ++i) {
      progress.UpdateBatch(stats);
    }
    progress.EndTask("PerformanceTest");
  });
  EXPECT_EQ(TestProgressCountOccurrences(output, "Batch[ 1 ]: [ Total Trials: "), 1000U);
  EXPECT_NE(output.find("Batch[ 1 ]: [ Total Trials: 1000 |"), std::string::npos);
  EXPECT_EQ(output.find("Batch[ 2 ]"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief 100 progress bars used side by side each count their own trials, and only the one-task bar prints the
///        summary.
////////////////////////////////////////////////////////////
TEST_F(ProgressBarTest, ManyProgressBarsCanBeConstructedUsedAndDestroyed) {
  // Lifetime check of independent bars; no memory usage or leak detection is performed here.
  const std::string output = TestProgressCaptureStdout([] {
    std::vector<std::unique_ptr<ProgressBar>> progressBars;
    for (std::size_t i = 0; i < 100; ++i) {
      progressBars.push_back(std::make_unique<ProgressBar>(i + 1, (i + 1) * 10));
    }
    for (auto& progress : progressBars) {
      progress->StartTask("MemoryTest");
      progress->StartBatch();
      progress->UpdateBatch(TestProgressMakeProgressStats({{"test", 1.0}}), 5);
      progress->EndTask("MemoryTest");
    }
    progressBars.clear();
  });
  EXPECT_EQ(TestProgressCountOccurrences(output, "Batch[ 1 ]: [ Total Trials: 5 |"), 100U);
  EXPECT_EQ(TestProgressCountOccurrences(output, "Total Tasks:"), 1U);
  EXPECT_NE(output.find("| Total Tasks: 1 ]"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Quiet mode prints no task line, and INFO and VERBOSE print the task line and summary.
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
