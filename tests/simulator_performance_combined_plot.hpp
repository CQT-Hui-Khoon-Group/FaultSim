////////////////////////////////////////////////////////////
/// @file simulator_performance_combined_plot.hpp
/// @brief Overlay gnuplot for per-simulator performance `Plot_Data.txt` files.
////////////////////////////////////////////////////////////

#ifndef SIMULATOR_PERFORMANCE_COMBINED_PLOT_HPP
#define SIMULATOR_PERFORMANCE_COMBINED_PLOT_HPP

#include <filesystem>

////////////////////////////////////////////////////////////
/// @enum CombinedPlotResult
/// @brief Outcome of attempting the combined simulator performance plot.
////////////////////////////////////////////////////////////
enum class CombinedPlotResult {
  ////////////////////////////////////////////////////////////
  /// Plot data were found and the combined plot was written.
  ////////////////////////////////////////////////////////////
  generated,
  ////////////////////////////////////////////////////////////
  /// No input plot data were available, so no plot was generated.
  ////////////////////////////////////////////////////////////
  skippedNoData,
};

////////////////////////////////////////////////////////////
/// @brief Builds `Visualizations/Performance/Combined/Runtime_vs_QubitCount.png`
///        from `CollatedData/Performance/*/Plot_Data.txt`.
/// Considers the three state backends. A file must begin with at least one readable
/// four-double record; missing, unreadable, or nonnumeric-leading files are skipped.
/// Plots means only, without the stored confidence bounds.
///
/// @param resultsPath Root containing the input and output subdirectories.
/// @return `generated` or `skippedNoData`.
////////////////////////////////////////////////////////////
CombinedPlotResult TryGenerateSimulatorPerformanceCombinedPlot(const std::filesystem::path& resultsPath);

#endif  // SIMULATOR_PERFORMANCE_COMBINED_PLOT_HPP
