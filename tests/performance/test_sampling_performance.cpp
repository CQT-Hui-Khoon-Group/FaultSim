////////////////////////////////////////////////////////////
/// @file test_sampling_performance.cpp
/// @brief Performance benchmark for `Sample()` across sampling modes.
///
/// Benchmarks runtime scaling versus number of requested samples for all
/// combinations of weighted/unweighted, with/without replacement, and
/// sequential/parallel execution options exposed by `Sample()`.
/// Also records localization setup costs without hardware-specific pass limits.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Noise/Localization/Localization.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Visualization/Visualization.hpp>

#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iomanip>
#include <iostream>
#include <string>
#include <test_paths.hpp>
#include <vector>
#include <visualization_test_theme.hpp>

////////////////////////////////////////////////////////////
/// @brief Record localization setup costs without machine-dependent failures.
///
/// Correctness remains covered by LocalizationTest. These measurements are
/// diagnostics. End-to-end simulation speed requires separate measurement.
////////////////////////////////////////////////////////////
TEST(LocalizationPerformance, ConstructionAndIdentifiers) {
  const auto start = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < 1000; ++i) {
    Localization circuitLevel("CircuitLevel");
    Localization gateLevel("GateLevel");
    Localization codeCapacity("CodeCapacity");
    Localization phenomenological("Phenomenological");
  }
  const auto constructed = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < 10000; ++i) {
    Localization::ConstructLocalizationIdentifier("CircuitLevel");
    Localization::ConstructLocalizationIdentifier("GateLevel");
    Localization::ConstructLocalizationIdentifier("CodeCapacity");
    Localization::ConstructLocalizationIdentifier("Phenomenological");
  }
  const auto finished = std::chrono::steady_clock::now();
  RecordProperty(
      "construction_ms", std::to_string(std::chrono::duration<double, std::milli>(constructed - start).count()));
  RecordProperty(
      "identifiers_ms", std::to_string(std::chrono::duration<double, std::milli>(finished - constructed).count()));
}

////////////////////////////////////////////////////////////
/// @brief Describes one `Sample()` configuration for performance comparison plots.
///
/// Combines sampling policy flags with gnuplot styling metadata (`colorHex`, `dashType`).
////////////////////////////////////////////////////////////
struct TestSamplingPerformanceSamplingMode {
    ////////////////////////////////////////////////////////////
    /// @brief Legend label for benchmark plots.
    ////////////////////////////////////////////////////////////
    std::string name;

    ////////////////////////////////////////////////////////////
    /// @brief If true, weighted sampling uses the provided weight vector.
    ////////////////////////////////////////////////////////////
    bool weighted = false;

    ////////////////////////////////////////////////////////////
    /// @brief If true, sampling with replacement; otherwise without replacement.
    ////////////////////////////////////////////////////////////
    bool withReplacement = true;

    ////////////////////////////////////////////////////////////
    /// @brief Requests parallel execution where the selected Sample() algorithm supports it.
    ////////////////////////////////////////////////////////////
    bool parallel = false;

    ////////////////////////////////////////////////////////////
    /// @brief Line color for gnuplot curves (hex RGB).
    ////////////////////////////////////////////////////////////
    std::string colorHex;

    ////////////////////////////////////////////////////////////
    /// @brief Gnuplot `dashtype` selector for this series.
    ////////////////////////////////////////////////////////////
    int dashType = 1;
};

////////////////////////////////////////////////////////////
/// @brief Times repeated `Sample()` calls for one mode and returns the mean wall-clock seconds per batch.
///
/// Invokes `Sample()` `repeats` times with identical inputs and aggregates runtimes; touches sample
/// outputs through a volatile sink so the compiler retains the work.
///
/// @param data Population values passed to `Sample()`.
/// @param weights Per-element weights when `mode.weighted` is true; ignored otherwise.
/// @param numSamples Number of samples requested each invocation.
/// @param mode Flags forwarded to `Sample()` plus unused styling fields.
/// @param repeats Number of timed repetitions for this configuration.
/// @return Mean of per-invocation runtimes in seconds across `repeats`.
////////////////////////////////////////////////////////////
static double TestSamplingPerformanceBenchmarkOneMode(
    const std::vector<double>& data,
    const std::vector<double>& weights,
    std::size_t numSamples,
    const TestSamplingPerformanceSamplingMode& mode,
    std::size_t repeats) {
  volatile double sink = 0.0;
  std::vector<double> runtimes;
  runtimes.reserve(repeats);

  for (std::size_t repeat = 0; repeat < repeats; ++repeat) {
    auto start = std::chrono::high_resolution_clock::now();
    const auto [sampledData, sampledWeights] =
        Sample(data, numSamples, mode.withReplacement, mode.weighted ? weights : std::vector<double>{}, mode.parallel);
    auto end = std::chrono::high_resolution_clock::now();
    const double dt = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() / 1e9;
    runtimes.push_back(dt);

    if (!sampledData.empty()) {
      sink += sampledData.front();
    }
    if (!sampledWeights.empty()) {
      sink += sampledWeights.front();
    }
  }

  const double mean = Mean(runtimes);
  sink += mean;
  (void)sink;
  return mean;
}

////////////////////////////////////////////////////////////
/// @brief Measure sampling runtime as the requested sample count grows.
////////////////////////////////////////////////////////////
TEST(SamplingPerformance, BenchmarkSampleScaling) {
  ApplyTestPathRedirects();

  const bool verbose =
      ((std::getenv("FAULTSIM_TEST_DEBUG") != nullptr) || (std::getenv("FAULTSIM_PERF_VERBOSE") != nullptr));

  const std::vector<std::size_t> sampleCounts = {100, 500, 1000, 5000, 10000, 20000, 50000};
  const std::size_t dataSize = 200000;
  const std::size_t repeatsPerPoint = 8;

  std::vector<double> data(dataSize);
  std::vector<double> weights(dataSize);
  for (std::size_t i = 0; i < dataSize; ++i) {
    data[i] = i;
    weights[i] = 1.0 + (i % 97);
  }

  const std::array<TestSamplingPerformanceSamplingMode, 8> modes = {{
      {"Uniform | Replacement | Seq", false, true, false, "#1f77b4", 1},
      {"Uniform | Replacement | Par", false, true, true, "#17becf", 2},
      {"Uniform | NoReplacement | Seq", false, false, false, "#2ca02c", 3},
      {"Uniform | NoReplacement | Par", false, false, true, "#98df8a", 4},
      {"Weighted | Replacement | Seq", true, true, false, "#d62728", 5},
      {"Weighted | Replacement | Par", true, true, true, "#ff9896", 6},
      {"Weighted | NoReplacement | Seq", true, false, false, "#9467bd", 7},
      {"Weighted | NoReplacement | Par", true, false, true, "#c5b0d5", 8},
  }};

  std::filesystem::path resultsPath = RESULTS_PATH;
  std::filesystem::path dataDir = resultsPath / "CollatedData" / "Performance" / "Sampling";
  std::filesystem::path vizDir = resultsPath / "Visualizations" / "Performance" / "Sampling";
  std::filesystem::create_directories(dataDir);
  std::filesystem::create_directories(vizDir);

  std::filesystem::path dataFile = dataDir / "Runtime_Data.txt";
  std::ofstream dataStream(dataFile);
  ASSERT_TRUE(dataStream.is_open()) << "Failed to open benchmark output file: " << dataFile;

  dataStream << "# SampleCount";
  for (const auto& mode : modes) {
    dataStream << " \"" << mode.name << "\"";
  }
  dataStream << "\n";
  dataStream << std::scientific << std::setprecision(15);

  for (std::size_t numSamples : sampleCounts) {
    if (verbose) {
      std::cout << "\nSampling benchmark for n=" << numSamples << std::endl;
    }
    dataStream << numSamples;
    for (const auto& mode : modes) {
      const double meanRuntime =
          TestSamplingPerformanceBenchmarkOneMode(data, weights, numSamples, mode, repeatsPerPoint);
      dataStream << " " << meanRuntime;
      if (verbose) {
        std::cout << "  " << mode.name << ": " << meanRuntime << " s" << std::endl;
      }
    }
    dataStream << "\n";
  }
  dataStream.close();

  std::filesystem::path plotFile = vizDir / "Runtime_vs_SampleCount.png";
  PlotCommandConfig plotConfig;
  plotConfig.darkMode = TEST_PLOT_DARK_MODE;
  plotConfig.plotExtension = "png";
  plotConfig.imageFilename = plotFile.string();
  plotConfig.independentVariable = "Number of Samples";
  plotConfig.dependentVariable = "Mean Runtime (s)";
  plotConfig.subtitle = "Sample() Runtime Scaling by Mode";
  plotConfig.xLogScale = true;
  plotConfig.yLogScale = true;
  plotConfig.plotFont = "Arial,28";
  plotConfig.plotSize = "3240,1440";

  for (std::size_t i = 0; i < modes.size(); ++i) {
    const std::size_t col = i + 2;
    plotConfig.dataFileInfo.emplace_back(
        dataFile.string(), "1:" + std::to_string(col), modes[i].name, modes[i].colorHex, modes[i].dashType);
  }

  EXPECT_NO_THROW(ExecuteGnuplotCommand(BuildGnuplotCommand(plotConfig)));

  if (verbose) {
    std::cout << "\nSampling benchmark completed." << std::endl;
    std::cout << "Data saved to: " << dataFile << std::endl;
    std::cout << "Plot saved to: " << plotFile << std::endl;
  }
}
