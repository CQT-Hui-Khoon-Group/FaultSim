////////////////////////////////////////////////////////////
/// @file test_simulator_performance_combined_plot.cpp
/// @brief Overlay of per-simulator performance plot data.
///
/// Uses isolated sample timing records to verify plot generation independently
/// of benchmark execution and other tests' output cleanup.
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

CombinedPlotResult TryGenerateSimulatorPerformanceCombinedPlot(const std::filesystem::path& resultsPath) {
  const std::filesystem::path perfRoot = resultsPath / "CollatedData" / "Performance";
  const std::filesystem::path outDir = resultsPath / "Visualizations" / "Performance" / "Combined";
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
/// @brief Verify three backend timing series produce a nonempty PNG using isolated sample data.
////////////////////////////////////////////////////////////
TEST(SimulatorPerformanceCombinedPlot, OverlayAvailableBackends) {
  const auto resultsPath = GetTestResultsPath() / "SimulatorPerformanceOverlay";
  const auto plotPath = resultsPath / "Visualizations" / "Performance" / "Combined" / "Runtime_vs_QubitCount.png";
  std::filesystem::remove(plotPath);
  for (const auto& backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    const auto dataDirectory = resultsPath / "CollatedData" / "Performance" / backend;
    std::filesystem::create_directories(dataDirectory);
    std::ofstream data(dataDirectory / "Plot_Data.txt");
    ASSERT_TRUE(data.is_open());
    data << "2 0.001 0.0009 0.0011\n4 0.002 0.0018 0.0022\n";
    data.close();
    ASSERT_TRUE(data.good());
  }
  ASSERT_EQ(TryGenerateSimulatorPerformanceCombinedPlot(resultsPath), CombinedPlotResult::generated);
  ASSERT_TRUE(std::filesystem::exists(plotPath));
  EXPECT_GT(std::filesystem::file_size(plotPath), 8u);
  std::ifstream plot(plotPath, std::ios::binary);
  std::string signature(8, '\0');
  ASSERT_TRUE(plot.read(signature.data(), signature.size()));
  EXPECT_EQ(signature, std::string("\x89PNG\r\n\x1a\n", 8));
}
