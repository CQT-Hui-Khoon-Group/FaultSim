////////////////////////////////////////////////////////////
/// @file simulator_performance_combined_plot.hpp
/// @brief Overlay gnuplot for per-simulator performance `Plot_Data.txt` files.
////////////////////////////////////////////////////////////

#ifndef SIMULATOR_PERFORMANCE_COMBINED_PLOT_HPP
#define SIMULATOR_PERFORMANCE_COMBINED_PLOT_HPP

////////////////////////////////////////////////////////////
/// @enum CombinedPlotResult
/// @brief Outcome of attempting the combined simulator performance plot.
////////////////////////////////////////////////////////////
enum class CombinedPlotResult {
  /// Plot data were found and the combined plot was written.
  generated,
  /// No input plot data were available, so no plot was generated.
  skippedNoData,
};

////////////////////////////////////////////////////////////
/// @brief Builds `Visualizations/Performance/Combined/Runtime_vs_QubitCount.png`
///        from `CollatedData/Performance/*/Plot_Data.txt`.
///
/// @return `generated` or `skippedNoData`.
////////////////////////////////////////////////////////////
CombinedPlotResult TryGenerateSimulatorPerformanceCombinedPlot();

#endif  // SIMULATOR_PERFORMANCE_COMBINED_PLOT_HPP
