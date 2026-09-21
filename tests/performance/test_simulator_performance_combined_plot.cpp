////////////////////////////////////////////////////////////
/// @file test_simulator_performance_combined_plot.cpp
/// @brief Overlay of per-simulator performance plot data.
///
/// The CTest entry for this test depends on the main `FaultSimTests` entry so
/// performance benchmark data exists before the overlay is generated.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Visualization/VisualizationHelpers.hpp>

#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <simulator_performance_combined_plot.hpp>
#include <sstream>
#include <test_paths.hpp>
#include <visualization_test_theme.hpp>

CombinedPlotResult TryGenerateSimulatorPerformanceCombinedPlot() {
  ApplyTestPathRedirects();

  const std::filesystem::path perfRoot = RESULTS_PATH / "CollatedData" / "Performance";
  const std::filesystem::path outDir = RESULTS_PATH / "Visualizations" / "Performance" / "Combined";
  std::filesystem::create_directories(outDir);

  const std::vector<std::string> backends = {"StabilizerState", "StateVector", "DensityMatrix"};
  std::stringstream plotCmd;
  plotCmd << "set terminal pngcairo size 1920,1080 background rgb '" << ThemePlotColor("white", TEST_PLOT_DARK_MODE)
          << "'\n";
  WriteGnuplotTheme(plotCmd, TEST_PLOT_DARK_MODE);
  plotCmd << "set output '" << (outDir / "Runtime_vs_QubitCount.png").string() << "'\n";
  plotCmd << "set title 'Simulator runtime vs qubit count'\n";
  plotCmd << "set xlabel 'Qubit count'\n";
  plotCmd << "set ylabel 'Mean runtime (s)'\n";
  plotCmd << "set logscale xy\n";
  plotCmd << "set key outside right textcolor rgb '" << ThemePlotColor("black", TEST_PLOT_DARK_MODE) << "'\n";

  bool firstSeries = true;
  int colorIndex = 0;
  for (const auto& backend : backends) {
    const std::filesystem::path plotData = perfRoot / backend / "Plot_Data.txt";
    if (!std::filesystem::exists(plotData)) {
      continue;
    }
    std::ifstream in(plotData);
    if (!in.is_open()) {
      continue;
    }
    double q = 0.0;
    double mean = 0.0;
    double lower = 0.0;
    double upper = 0.0;
    bool hasPoint = false;
    while (in >> q >> mean >> lower >> upper) {
      hasPoint = true;
    }
    if (!hasPoint) {
      continue;
    }
    plotCmd << (firstSeries ? "plot " : ", ");
    firstSeries = false;
    plotCmd << "'" << plotData.string() << "' using 1:2 with lines lw 2 lc rgb '"
            << COLORS.at(colorIndex % COLORS.size()) << "' title '" << backend << "'";
    ++colorIndex;
  }

  if (firstSeries) {
    return CombinedPlotResult::skippedNoData;
  }

  ExecuteGnuplotCommand(plotCmd.str());
  return CombinedPlotResult::generated;
}

////////////////////////////////////////////////////////////
/// @brief Generate a combined plot from available backend benchmark results; skip when none exist.
////////////////////////////////////////////////////////////
TEST(SimulatorPerformanceCombinedPlot, OverlayAvailableBackends) {
  const CombinedPlotResult result = TryGenerateSimulatorPerformanceCombinedPlot();
  if (result == CombinedPlotResult::skippedNoData) {
    GTEST_SKIP() << "No performance Plot_Data.txt files found; run simulator perf benchmarks first.";
  }
}
