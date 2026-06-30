////////////////////////////////////////////////////////////
/// @file ProgressBar.hpp
/// @brief Defines a progress tracking utility for simulations and tasks.
///
/// This file defines the `ProgressBar` class, a general-purpose utility for tracking
/// the progress of tasks and batch-based simulations in FaultSim. It provides both
/// task-level and batch-level progress reporting, and supports displaying real-time
/// statistics such as runtime, task throughput, and custom metrics.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef PROGRESS_BAR_HPP
#define PROGRESS_BAR_HPP

#include <Simulation/Logging/Logging.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

///////////////////////////////////////////
/// Width of the textual progress bar drawn to stdout.
///////////////////////////////////////////
const int BAR_WIDTH = 30;

////////////////////////////////////////////////////////////
/// Progress statistics keyed as decoder -> circuit config -> stat label -> value.
////////////////////////////////////////////////////////////
using ProgressStats = std::unordered_map<std::string, std::unordered_map<std::string, std::unordered_map<std::string, double>>>;

////////////////////////////////////////////////////////////
/// @class ProgressBar
/// @brief Progress tracking and live reporting for long-running simulations.
///
/// The `ProgressBar` class handles progress reporting for multi-stage simulations.
/// It supports both:
/// - Task-level progress: number of completed high-level simulation jobs.
/// - Batch-level progress: finer-grained reporting within each task (e.g. trial batches).
///
/// It provides real-time statistics such as average runtime, total trials, and custom
/// batch metrics.
////////////////////////////////////////////////////////////
class ProgressBar {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a ProgressBar object.
    ///
    /// @param totalTasks Total number of high-level tasks (e.g., parameter sweeps).
    /// @param batchSize Number of operations per batch for fine-grained reporting (optional; defaults to 0 for task-only mode).
    ////////////////////////////////////////////////////////////
    ProgressBar(
        int totalTasks,
        int batchSize = 0);

    ////////////////////////////////////////////////////////////
    /// @brief Starts a new task and displays initial task-level progress.
    ///
    /// Initializes timing and prints an initial progress line for the current task.
    ///
    /// @param taskTag Optional string to label this task (useful when running multiple jobs).
    ////////////////////////////////////////////////////////////
    void StartTask(
        const std::string& taskTag = "");

    ////////////////////////////////////////////////////////////
    /// @brief Dynamically add additional tasks to the total task count.
    ///
    /// This function allows increasing the total number of tasks during runtime,
    /// which is useful for simulations where the number of total tasks may not
    /// be known at initialization.
    ///
    /// @param numAdditionalTasks The number of additional tasks to add. Must be non-negative.
    /// @throws std::invalid_argument If @p numAdditionalTasks is negative.
    ////////////////////////////////////////////////////////////
    void AddTasks(
        int numAdditionalTasks);

    ////////////////////////////////////////////////////////////
    /// @brief Starts a new batch within the current task.
    ///
    /// Resets batch counters and prints the current batch number, cumulative trial count,
    /// and elapsed time since the task started.
    ///
    /// @param statistics Optional map of custom statistics (e.g., accuracy, error rate) to display for this batch.
    ////////////////////////////////////////////////////////////
    void StartBatch(
        const ProgressStats& statistics = {});

    ////////////////////////////////////////////////////////////
    /// @brief Updates the batch progress with new statistics.
    ///
    /// This updates the live batch progress bar, reflecting both cumulative trial count
    /// and custom batch metrics. Should be called periodically during each batch.
    ///
    /// @param statistics Map of custom statistics (e.g., error rate, confidence interval).
    /// @param completedOps Number of additional trials completed since last update (default: 1).
    ////////////////////////////////////////////////////////////
    void UpdateBatch(
        const ProgressStats& statistics, std::uint64_t completedOps = 1);

    ////////////////////////////////////////////////////////////
    /// @brief Ends the current task and updates task-level progress.
    ///
    /// This function should be called after completing a full task to update task counters,
    /// display final statistics, and print the final task-level progress bar.
    ///
    /// @param taskTag Optional task label (same as passed to StartTask).
    /// @param earlyTermination Set to true if task ended before reaching 100% (e.g., convergence detected).
    ////////////////////////////////////////////////////////////
    void EndTask(
        const std::string& taskTag = "",
        bool earlyTermination = false);
    
    ////////////////////////////////////////////////////////////
    /// @brief Grants the progress-bar test fixture access to private counters.
    ////////////////////////////////////////////////////////////
    friend class ProgressBarTest;

  private:
    ///////////////////////////////////////////
    /// Total number of high-level tasks expected.
    ///////////////////////////////////////////
    int totalTasks;

    ///////////////////////////////////////////
    /// Number of completed high-level tasks.
    ///////////////////////////////////////////
    int currentTasksCompleted;

    ///////////////////////////////////////////
    /// Number of operations per batch for batch-level reporting.
    ///////////////////////////////////////////
    int batchSize;

    ///////////////////////////////////////////
    /// Number of operations completed in the current batch.
    ///////////////////////////////////////////
    std::uint64_t currentBatchOperationsCompleted;

    ///////////////////////////////////////////
    /// Total number of operations completed across all tasks.
    ///////////////////////////////////////////
    std::uint64_t totalTaskOperationsCompleted;

    ///////////////////////////////////////////
    /// Number of terminal lines occupied by the current batch display block.
    ///////////////////////////////////////////
    int lastBatchDisplayLineCount = 0;

    ///////////////////////////////////////////
    /// Wall-clock time at which the overall progress started.
    ///////////////////////////////////////////
    std::chrono::high_resolution_clock::time_point startTime;

    ///////////////////////////////////////////
    /// Wall-clock time at which the current task started.
    ///////////////////////////////////////////
    std::chrono::high_resolution_clock::time_point taskStartTime;

    ////////////////////////////////////////////////////////////
    /// @brief Helper function to print the full progress bar.
    ///
    /// Prints both task-level and batch-level progress displays.
    ///
    /// @param progress Value between 0 and 1 representing fractional completion.
    /// @param label Optional progress label to prepend (e.g., task or batch ID).
    /// @param progInfo Extra progress statistics to display beside bar.
    /// @param showBar Whether to draw the bar (true) or print a single-line status (false).
    ////////////////////////////////////////////////////////////
    void DisplayProgress(
        double progress, const std::string& label = "", const std::string progInfo = "", bool showBar = true);

    ////////////////////////////////////////////////////////////
    /// @brief Clears the current batch display block and returns the cursor to its top line.
    ////////////////////////////////////////////////////////////
    void ClearBatchDisplay();

    ////////////////////////////////////////////////////////////
    /// @brief Prints batch progress plus per-decoder/circuit statistics.
    ///
    /// @param progress Fractional completion of the active batch in [0, 1].
    /// @param label Short label shown beside the progress bar.
    /// @param progInfo Additional status text displayed with the bar.
    /// @param statistics Per-decoder/circuit statistics to include below the bar.
    ////////////////////////////////////////////////////////////
    void DisplayBatchProgress(
        double progress, const std::string& label, const std::string& progInfo, const ProgressStats& statistics);

    ////////////////////////////////////////////////////////////
    /// @brief Formats per-decoder/circuit statistics as table rows.
    ///
    /// @param statistics Per-decoder/circuit statistics to render.
    /// @param sharedInfo Shared summary text updated for the rendered statistics block.
    /// @return Formatted table lines. Empty when no statistics are provided.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> DisplayBatchStatistics(
        const ProgressStats& statistics, std::string& sharedInfo);

    ////////////////////////////////////////////////////////////
    /// @brief Converts a numeric status code to the status label shown in batch tables.
    ///
    /// @param status Numeric status code to render.
    /// @return Human-readable status label.
    ////////////////////////////////////////////////////////////
    static std::string StatusLabel(
        double status);

    ////////////////////////////////////////////////////////////
    /// @brief Formats a stat value for display in a batch table cell.
    ///
    /// @param stats Statistic map containing numeric values by key.
    /// @param key Statistic key to format.
    /// @return Formatted value, or a placeholder when the key is absent.
    ////////////////////////////////////////////////////////////
    static std::string FormatStatValue(
        const std::unordered_map<std::string, double>& stats,
        const std::string& key);

    ////////////////////////////////////////////////////////////
    /// @brief Appends a left-aligned value padded to a fixed table-column width.
    ///
    /// @param stream Output stream to append to.
    /// @param value Cell value to append.
    /// @param width Minimum table-column width.
    ////////////////////////////////////////////////////////////
    static void AppendPadded(
        std::ostringstream& stream,
        const std::string& value,
        std::size_t width);
};

#endif  // PROGRESS_BAR_HPP
