////////////////////////////////////////////////////////////
/// @file ProgressBar.cpp
/// @brief Implementation of a progress tracking utility for simulations and tasks.
///
/// This file contains the implementation of the `ProgressBar` class, a general-purpose utility for tracking
/// the progress of tasks and batch-based simulations in FaultSim. It provides both
/// task-level and batch-level progress reporting, and supports displaying real-time
/// statistics such as runtime, task throughput, and custom metrics.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "ProgressBar.hpp"

#include <Simulation/Utility/Numeric.hpp>

#include <algorithm>
#include <sstream>

ProgressBar::ProgressBar(
    std::size_t totalTasks,
    std::uint64_t batchSize)
    : totalTasks(totalTasks),
      currentTasksCompleted(0),
      batchSize(batchSize),
      currentBatchOperationsCompleted(0),
      totalTaskOperationsCompleted(0),
      startTime(std::chrono::high_resolution_clock::now()) {
}

void ProgressBar::StartTask(
    const std::string& taskTag) {
  if (!Quiet()) {
    double progress = static_cast<double>(currentTasksCompleted) / totalTasks;
    double averageTaskTime = 0;
    std::string label = "Progress:";
    if (!taskTag.empty()) {
      label = "Progress[ " + taskTag + " ]:";
    }
    std::chrono::duration<double> currentTime = std::chrono::high_resolution_clock::now() - startTime;
    if (currentTasksCompleted > 0) {
      averageTaskTime = currentTime.count() / currentTasksCompleted;
    }
    std::ostringstream stream;
    stream << "Average Time: "
           << std::fixed << std::setprecision(2) << averageTaskTime << "s"
           << " | Cumulative Runtime: "
           << std::fixed << std::setprecision(2) << currentTime.count() << "s";
    std::string progInfo = stream.str();
    DisplayProgress(progress, label, progInfo);
    taskStartTime = std::chrono::high_resolution_clock::now();
    totalTaskOperationsCompleted = 0;
    lastBatchDisplayLineCount = 0;
    std::cout << "\n";
    std::cout.flush();
  }
}

void ProgressBar::AddTasks(
    std::size_t numAdditionalTasks) {
  totalTasks += numAdditionalTasks;
  std::cout << "\033[F\033[K";
  std::cout.flush();
}

void ProgressBar::StartBatch(
    const ProgressStats& statistics) {
  if (batchSize > 0 && !Quiet()) {
    currentBatchOperationsCompleted = 0;
    const std::uint64_t completedBatches =
        totalTaskOperationsCompleted == 0 ? 0 : ((totalTaskOperationsCompleted - 1) / batchSize) + 1;
    const std::uint64_t batchIndex = completedBatches + 1;
    std::string label = "  Batch[ " + std::to_string(batchIndex) + " ]:";
    double progress = static_cast<double>(currentTasksCompleted) / totalTasks;
    std::chrono::duration<double> currentTime = std::chrono::high_resolution_clock::now() - taskStartTime;
    std::ostringstream stream;
    stream << "Total Trials: "
           << totalTaskOperationsCompleted
           << " | Runtime: "
           << std::fixed << std::setprecision(2) << currentTime.count() << "s";
    std::string progInfo = stream.str();
    DisplayBatchProgress(progress, label, progInfo, statistics);
  }
}

void ProgressBar::UpdateBatch(
    const ProgressStats& statistics,
    std::uint64_t completedOps) {
  if (batchSize > 0 && !Quiet()) {
    currentBatchOperationsCompleted += completedOps;
    totalTaskOperationsCompleted += completedOps;
    const std::uint64_t batchIndex =
        totalTaskOperationsCompleted == 0 ? 0 : ((totalTaskOperationsCompleted - 1) / batchSize) + 1;
    std::string label = "  Batch[ " + std::to_string(batchIndex) + " ]:";
    double batchProgress = static_cast<double>(currentBatchOperationsCompleted) / batchSize;
    std::chrono::duration<double> currentTime = std::chrono::high_resolution_clock::now() - taskStartTime;
    std::ostringstream stream;
    stream << "Total Trials: "
           << totalTaskOperationsCompleted
           << " | Runtime: "
           << std::fixed << std::setprecision(2) << currentTime.count() << "s";
    std::string progInfo = stream.str();
    DisplayBatchProgress(batchProgress, label, progInfo, statistics);
  }
}

void ProgressBar::EndTask(
    const std::string& taskTag,
    bool earlyTermination) {
  if (!Quiet()) {
    currentTasksCompleted++;
    double progress = static_cast<double>(currentTasksCompleted) / totalTasks;
    ClearBatchDisplay();
    std::cout << "\033[2K\033[1F\033[2K";
    std::cout.flush();
    if (progress == 1.0 || earlyTermination) {
      double averageTaskTime = 0;
      std::string label = "Progress:";
      if (!taskTag.empty()) {
        label = "Progress[ " + taskTag + " ]:";
      }
      std::chrono::duration<double> currentTime = std::chrono::high_resolution_clock::now() - startTime;
      if (currentTasksCompleted > 0) {
        averageTaskTime = currentTime.count() / currentTasksCompleted;
      }
      std::ostringstream stream;
      stream << "Average Time: "
             << std::fixed << std::setprecision(2) << averageTaskTime << "s"
             << " | Cumulative Runtime: "
             << std::fixed << std::setprecision(2) << currentTime.count() << "s"
             << " | Total Tasks: " << totalTasks;
      std::string progInfo = stream.str();
      DisplayProgress(progress, label, progInfo, false);
      std::cout << "\n";
      std::cout.flush();
    }
  }
}

void ProgressBar::DisplayProgress(
    double progress, const std::string& label, const std::string progInfo, bool showBar) {
  std::size_t barLength = BAR_WIDTH * progress;
  std::cout << "\r\033[K" << label << " [";
  if (showBar) {
    for (std::size_t i = 0; i < BAR_WIDTH; ++i) {
      if (i < barLength) {
        std::cout << "#";
      } else {
        std::cout << " ";
      }
    }
    std::cout << "][ ";
    std::cout << std::setprecision(2) << std::fixed << (progress * 100.0) << "%";
    if (!progInfo.empty()) {
      std::cout << " | ";
    }
  } else {
    std::cout << " ";
  }
  if (!progInfo.empty()) {
    std::cout << progInfo;
  }
  std::cout << " ]\r";
  std::cout.flush();
}

void ProgressBar::ClearBatchDisplay() {
  if (lastBatchDisplayLineCount == 0) {
    return;
  }
  std::cout << "\033[" << lastBatchDisplayLineCount << "F";
  for (std::size_t i = 0; i < lastBatchDisplayLineCount; ++i) {
    std::cout << "\033[2K";
    if (i + 1 < lastBatchDisplayLineCount) {
      std::cout << "\033[E";
    }
  }
  if (lastBatchDisplayLineCount > 1) {
    std::cout << "\033[" << (lastBatchDisplayLineCount - 1) << "F";
  }
  lastBatchDisplayLineCount = 0;
}

void ProgressBar::DisplayBatchProgress(
    double progress, const std::string& label, const std::string& progInfo, const ProgressStats& statistics) {
  ClearBatchDisplay();

  std::string sharedInfo;
  std::vector<std::string> tableLines = DisplayBatchStatistics(statistics, sharedInfo);
  std::ostringstream batchLine;
  batchLine << "\r\033[2K" << label << " [ " << progInfo << sharedInfo << " ]";
  std::cout << batchLine.str() << "\n";
  lastBatchDisplayLineCount = 1;

  (void)(progress);
  for (const auto& line : tableLines) {
    std::cout << "\r\033[2K" << line << "\n";
    ++lastBatchDisplayLineCount;
  }
  std::cout.flush();
}

std::vector<std::string> ProgressBar::DisplayBatchStatistics(
    const ProgressStats& statistics, std::string& sharedInfo) {
  sharedInfo.clear();
  if (statistics.empty()) {
    return {};
  }

  std::vector<std::pair<std::string, std::string>> rowKeys;
  for (const auto& [decoder, circuitStats] : statistics) {
    for (const auto& [circuit, stats] : circuitStats) {
      (void)(stats);
      rowKeys.emplace_back(decoder, circuit);
    }
  }
  std::sort(rowKeys.begin(), rowKeys.end());
  if (rowKeys.empty()) {
    return {};
  }

  const bool sharedDecoder = std::all_of(rowKeys.begin(), rowKeys.end(), [&](const auto& row) {
    return row.first == rowKeys.front().first;
  });
  const bool sharedCircuit = std::all_of(rowKeys.begin(), rowKeys.end(), [&](const auto& row) {
    return row.second == rowKeys.front().second;
  });
  if (sharedDecoder) {
    sharedInfo += " | Decoder: " + rowKeys.front().first;
  }
  if (sharedCircuit) {
    sharedInfo += " | Circuit: " + rowKeys.front().second;
  }

  std::vector<std::pair<std::string, std::string>> columns;
  const auto AddStatColumn = [&](const std::string& key) {
    const bool alreadyPresent = std::any_of(columns.begin(), columns.end(), [&](const auto& column) {
      return column.first == key;
    });
    if (!alreadyPresent) {
      columns.emplace_back(key, "<" + key + ">");
    }
  };
  const bool hasStatus = std::any_of(rowKeys.begin(), rowKeys.end(), [&](const auto& row) {
    return statistics.at(row.first).at(row.second).contains("Status");
  });
  if (hasStatus) {
    AddStatColumn("Status");
  }
  if (!sharedDecoder) {
    columns.emplace_back("Decoder", "<Decoder>");
  }
  if (!sharedCircuit) {
    columns.emplace_back("Circuit", "<Circuit>");
  }
  const auto AddRowStatColumns = [&](const std::pair<std::string, std::string>& row) {
    for (const auto& [key, value] : statistics.at(row.first).at(row.second)) {
      (void)(value);
      if (key != "Status") {
        AddStatColumn(key);
      }
    }
  };
  AddRowStatColumns(rowKeys.front());
  for (std::size_t i = 1; i < rowKeys.size(); ++i) {
    AddRowStatColumns(rowKeys[i]);
  }

  std::vector<std::vector<std::string>> rows;
  rows.reserve(rowKeys.size());
  for (const auto& [decoder, circuit] : rowKeys) {
    const auto& stats = statistics.at(decoder).at(circuit);
    std::vector<std::string> row;
    row.reserve(columns.size());
    for (const auto& [key, heading] : columns) {
      (void)(heading);
      if (key == "Decoder") {
        row.push_back(decoder);
      } else if (key == "Circuit") {
        row.push_back(circuit);
      } else {
        row.push_back(ProgressBar::FormatStatValue(stats, key));
      }
    }
    rows.push_back(row);
  }

  std::vector<std::size_t> widths(columns.size(), 0);
  for (std::size_t i = 0; i < columns.size(); ++i) {
    widths[i] = columns[i].second.size();
  }
  for (const auto& row : rows) {
    for (std::size_t i = 0; i < row.size(); ++i) {
      widths[i] = std::max(widths[i], row[i].size());
    }
  }

  std::vector<std::string> lines;
  std::ostringstream header;
  header << "    ";
  for (std::size_t i = 0; i < columns.size(); ++i) {
    ProgressBar::AppendPadded(header, columns[i].second, widths[i]);
    if (i + 1 < columns.size()) {
      header << "   ";
    }
  }
  lines.push_back(header.str());

  for (const auto& row : rows) {
    std::ostringstream stream;
    stream << "    ";
    for (std::size_t i = 0; i < row.size(); ++i) {
      ProgressBar::AppendPadded(stream, row[i], widths[i]);
      if (i + 1 < row.size()) {
        stream << "   ";
      }
    }
    lines.push_back(stream.str());
  }
  return lines;
}

std::string ProgressBar::StatusLabel(
    double status) {
  const int code = static_cast<int>(status);
  if (code == 1) {
    return "Converged";
  }
  if (code == 2) {
    return "Stable";
  }
  if (code == 3) {
    return "Stalled";
  }
  return "Pending";
}

std::string ProgressBar::FormatStatValue(
    const std::unordered_map<std::string, double>& stats,
    const std::string& key) {
  const auto it = stats.find(key);
  if (it == stats.end()) {
    return "";
  }
  if (key == "Status") {
    return StatusLabel(it->second);
  }
  return ToScientificString(it->second);
}

void ProgressBar::AppendPadded(
    std::ostringstream& stream,
    const std::string& value,
    std::size_t width) {
  stream << std::left << std::setw(width) << value;
}
