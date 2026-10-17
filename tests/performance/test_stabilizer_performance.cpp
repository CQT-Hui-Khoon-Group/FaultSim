////////////////////////////////////////////////////////////
/// @file test_stabilizer_performance.cpp
/// @brief Performance benchmark for the stabilizer simulator
///
/// This test benchmarks the stabilizer simulator by running random Clifford circuits
/// of varying qubit counts and measuring runtime performance. It generates statistics
/// including mean runtime, variance, and 99% confidence intervals.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Random.hpp>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Visualization/Visualization.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <execution>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <test_paths.hpp>
#include <vector>
#include <visualization_test_theme.hpp>

////////////////////////////////////////////////////////////
/// @brief Measures repeated readable and prepared execution on identical Clifford circuits.
///
/// Includes local state copies and mapping validation; timings are reported without pass/fail thresholds.
////////////////////////////////////////////////////////////
TEST(StabilizerPreparedPerformance, RepeatedCircuitExecution) {
  for (const unsigned width : {5u, 20u, 35u}) {
    const CircuitLayout layout = Random::GenerateRandomUniformCliffordCircuit(width, width * 2, true);
    StabilizerState initial(width, std::mt19937(9121));
    std::vector<QubitCoordinates> coordinates;
    for (unsigned q = 0; q < width; ++q)
      coordinates.push_back(EncodeFlatQubitIndex(q));
    initial.RegisterQubits(coordinates);
    const auto start = std::chrono::steady_clock::now();
    const auto prepared = initial.PrepareCircuit(layout);
    const double preparationSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    auto readableCheck = initial;
    auto preparedCheck = initial;
    readableCheck.Evolve(layout);
    preparedCheck.Evolve(*prepared);
    ASSERT_EQ(std::string(readableCheck), std::string(preparedCheck));
    constexpr unsigned shots = 1000;
    std::array<double, 2> elapsed{};
    for (unsigned repeat = 0; repeat < 4; ++repeat) {
      for (unsigned offset = 0; offset < 2; ++offset) {
        const unsigned mode = (repeat + offset) % 2;
        const auto begin = std::chrono::steady_clock::now();
        for (unsigned shot = 0; shot < shots; ++shot) {
          auto state = initial;
          if (mode == 0)
            state.Evolve(layout);
          else
            state.Evolve(*prepared);
        }
        elapsed[mode] += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
      }
    }
    const std::string suffix = "_" + std::to_string(width);
    RecordProperty("preparation_seconds" + suffix, std::to_string(preparationSeconds));
    RecordProperty("readable_seconds_per_trial" + suffix, std::to_string(elapsed[0] / (4 * shots)));
    RecordProperty("prepared_seconds_per_trial" + suffix, std::to_string(elapsed[1] / (4 * shots)));
    std::cout << "Prepared circuit n=" << width << ": preparation=" << preparationSeconds
              << "s, readable=" << elapsed[0] / (4 * shots) << "s/trial, prepared=" << elapsed[1] / (4 * shots)
              << "s/trial\n";
  }
}

////////////////////////////////////////////////////////////
/// @brief Approximates heap and container bytes retained by a `CircuitLayout`.
///
/// Sums nested vector capacities and estimates ordered-map nodes; useful only for verbose benchmark logs,
/// not exact accounting.
///
/// @param layout Clifford circuit layout whose memory footprint is estimated.
/// @return Approximate byte count for logging, with no guaranteed error bound.
////////////////////////////////////////////////////////////
static std::size_t TestStabilizerPerformanceApproximateCircuitLayoutBytes(const CircuitLayout& layout) {
  std::size_t n = sizeof(layout) + layout.capacity() * sizeof(InstructionCycle);
  for (const auto& cycle : layout) {
    // Approximate tree links/color storage separately from each entry's payload.
    n += sizeof(cycle) + cycle.size() * sizeof(void*) * 4;
    for (const auto& [opName, qubitCoords] : cycle) {
      n += sizeof(std::string) + opName.capacity();
      n += sizeof(qubitCoords) + qubitCoords.capacity() * sizeof(QubitCoordinates);
      for (const auto& qc : qubitCoords) {
        n += sizeof(qc) + qc.capacity() * sizeof(std::uint16_t);
      }
    }
  }
  return n;
}

////////////////////////////////////////////////////////////
/// @brief Coerces a confidence-interval lower bound to a strictly positive finite value.
///
/// Gnuplot log-scaled plots require strictly positive y values; when variance is large relative to
/// the mean, raw lower CIs can be non-positive and produce NaNs in log plots.
///
/// @param lowerCI Raw lower confidence bound from normal approximation.
/// @param mean Sample mean used as a scale reference when repairing non-finite or non-positive bounds.
/// @param upperCI Raw upper CI; used to keep the adjusted lower edge below the upper edge when needed.
/// @return A finite strictly positive value suitable for gnuplot log axes.
////////////////////////////////////////////////////////////
static double TestStabilizerPerformanceClampLowerForLogPlot(double lowerCI, double mean, double upperCI) {
  constexpr double positiveFloor = 1e-300;
  double lo = lowerCI;
  if (!std::isfinite(lo) || lo <= 0.0) {
    lo = std::max(mean * 1e-12, std::numeric_limits<double>::min());
  }
  lo = std::max(lo, positiveFloor);
  if (std::isfinite(upperCI) && lo >= upperCI) {
    lo = upperCI * 0.5;
  }
  if (!std::isfinite(lo) || lo <= 0.0) {
    lo = positiveFloor;
  }
  return lo;
}

////////////////////////////////////////////////////////////
/// @brief Sample mean, unbiased variance, and two-sided normal-approximation CI endpoints.
///
/// Matches the aggregate benchmark statistics path used elsewhere in performance tests.
////////////////////////////////////////////////////////////
struct TestStabilizerPerformanceMeanAndCI {
    ////////////////////////////////////////////////////////////
    /// @brief Arithmetic mean of the input samples.
    ////////////////////////////////////////////////////////////
    double mean = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Lower endpoint `mean - z * SE`.
    ////////////////////////////////////////////////////////////
    double lower = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Upper endpoint `mean + z * SE`.
    ////////////////////////////////////////////////////////////
    double upper = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Unbiased sample variance (zero when fewer than two samples).
    ////////////////////////////////////////////////////////////
    double sampleVariance = 0.0;
};

////////////////////////////////////////////////////////////
/// @brief Computes mean, sample variance, and a two-sided confidence interval from runtime samples.
///
/// Uses the normal approximation: half-width is `zScore * (stddev / sqrt(n))`.
///
/// @param samples Per-trial runtimes in seconds (may be empty).
/// @param zScore Standard-normal quantile for the desired confidence level (e.g. from `NormalDistributionQuantile`).
/// @return Aggregated statistics; fields are zero-initialized when `samples` is empty.
////////////////////////////////////////////////////////////
static TestStabilizerPerformanceMeanAndCI TestStabilizerPerformanceComputeMeanAndCI(
    const std::vector<double>& samples,
    double zScore) {
  TestStabilizerPerformanceMeanAndCI out;
  if (samples.empty()) {
    return out;
  }
  out.mean = Mean(samples);
  for (double x : samples) {
    out.sampleVariance += (x - out.mean) * (x - out.mean);
  }
  if (samples.size() > 1) {
    out.sampleVariance /= samples.size() - 1;
  }
  double stdError = std::sqrt(out.sampleVariance / samples.size());
  double halfCI = zScore * stdError;
  out.lower = out.mean - halfCI;
  out.upper = out.mean + halfCI;
  return out;
}

////////////////////////////////////////////////////////////
/// @brief Benchmark the stabilizer simulator with random Clifford circuits
///
/// Tests qubit counts: 1, 5, 10, 50, 100
/// For each qubit count:
///   - Generates 10 random circuits
///   - Runs each circuit 50 times
///   - Computes average runtime, variance, and 99% CI
///   - Writes data to file
///   - Generates plot using gnuplot
////////////////////////////////////////////////////////////
TEST(StabilizerPerformance, BenchmarkRandomCliffordCircuits) {
  ApplyTestPathRedirects();

  const bool verbose =
      ((std::getenv("FAULTSIM_TEST_DEBUG") != nullptr) || (std::getenv("FAULTSIM_PERF_VERBOSE") != nullptr));
  // Qubit counts to test (large n: random n-qubit Cliffords produce many gates; memory grows quickly).
  std::vector<std::size_t> qubitCounts = {1, 5, 10, 50, 100};

  // Test parameters
  const std::size_t numCircuitsPerQubitCount = 10;
  const std::size_t numRunsPerCircuit = 50;
  const double confidenceLevel = 99.0;  // 99% confidence

  // Output paths
  std::filesystem::path resultsPath = RESULTS_PATH;
  std::filesystem::path dataDir = resultsPath / "CollatedData" / "Performance" / "StabilizerState";
  std::filesystem::path vizDir = resultsPath / "Visualizations" / "Performance" / "StabilizerState";

  // Create output directories
  std::filesystem::create_directories(dataDir);
  std::filesystem::create_directories(vizDir);

  // Data file
  std::filesystem::path dataFile = dataDir / "Runtime_Data.txt";
  std::ofstream dataStream(dataFile);
  if (!dataStream.is_open()) {
    FAIL() << "Failed to open data file: " << dataFile;
  }

  // Write header
  dataStream << "# QubitCount MeanRuntime(s) Variance LowerCI UpperCI\n";
  dataStream << std::scientific << std::setprecision(15);

  // Compute z-score for 99% CI
  double zScore = NormalDistributionQuantile(confidenceLevel);

  // Results storage for plotting
  std::vector<std::pair<std::size_t, double>> meanRuntimes;
  std::vector<std::pair<std::size_t, double>> lowerCIs;
  std::vector<std::pair<std::size_t, double>> upperCIs;

  // Process each qubit count
  for (std::size_t numQubits : qubitCounts) {
    if (verbose) {
      std::cout << "\nBenchmarking " << numQubits << " qubits..." << std::endl;
    }

    std::vector<double> allRuntimes;
    allRuntimes.reserve(numCircuitsPerQubitCount * numRunsPerCircuit);

    std::size_t maxCircuitBytes = 0;
    std::size_t circuitsGenerated = 0;

    for (std::size_t circuitIdx = 0; circuitIdx < numCircuitsPerQubitCount; ++circuitIdx) {
      if (verbose) {
        std::cout << "  Circuit " << (circuitIdx + 1) << "/" << numCircuitsPerQubitCount << ": generating..."
                  << std::flush;
      }

      auto circuit = Random::GenerateRandomCliffordUnitaryCircuit(numQubits, 1, circuitIdx);
      circuit.emplace_back();
      for (std::size_t q = 0; q < numQubits; ++q) {
        circuit.back()["MZ"].push_back(EncodeFlatQubitIndex(q));
      }

      std::size_t layoutBytes = TestStabilizerPerformanceApproximateCircuitLayoutBytes(circuit);
      maxCircuitBytes = std::max(maxCircuitBytes, layoutBytes);
      ++circuitsGenerated;

      if (verbose) {
        std::cout << " approx. " << layoutBytes << " B, running " << numRunsPerCircuit << " times in parallel..."
                  << std::endl;
      }

      std::vector<std::size_t> runIndices(numRunsPerCircuit);
      std::iota(runIndices.begin(), runIndices.end(), std::size_t{0});

      std::vector<double> runsForCircuit(numRunsPerCircuit);

      std::for_each(std::execution::par_unseq, runIndices.begin(), runIndices.end(), [&](std::size_t runIdx) {
        StabilizerState state(numQubits);

        auto start = std::chrono::high_resolution_clock::now();

        state.Evolve(circuit);

        auto end = std::chrono::high_resolution_clock::now();

        auto duration = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start);
        double runtimeSeconds = duration.count() / 1e9;

        runsForCircuit[runIdx] = runtimeSeconds;
      });

      TestStabilizerPerformanceMeanAndCI perCircuit = TestStabilizerPerformanceComputeMeanAndCI(runsForCircuit, zScore);
      if (verbose) {
        std::cout << "    Mean (this circuit only): " << perCircuit.mean << " s, CI: [" << perCircuit.lower << ", "
                  << perCircuit.upper << "] s" << std::endl;
      }

      allRuntimes.insert(allRuntimes.end(), runsForCircuit.begin(), runsForCircuit.end());
    }

    if (circuitsGenerated == 0) {
      if (verbose) {
        std::cerr << "  Warning: No circuits generated for " << numQubits << " qubits, skipping..." << std::endl;
      }
      continue;
    }

    if (verbose) {
      std::cout << "  CircuitLayout memory (approx.): max " << maxCircuitBytes << " B among " << circuitsGenerated
                << " generated circuits." << std::endl;
      std::cout << "  Completed " << allRuntimes.size() << " runs." << std::endl;
    }

    if (allRuntimes.empty()) {
      if (verbose) {
        std::cerr << "  Warning: No successful runs for " << numQubits << " qubits, skipping..." << std::endl;
      }
      continue;
    }

    TestStabilizerPerformanceMeanAndCI aggregate = TestStabilizerPerformanceComputeMeanAndCI(allRuntimes, zScore);
    double mean = aggregate.mean;
    double lowerCI = aggregate.lower;
    double upperCI = aggregate.upper;

    // Store results
    meanRuntimes.push_back({numQubits, mean});
    lowerCIs.push_back({numQubits, lowerCI});
    upperCIs.push_back({numQubits, upperCI});

    // Write to data file
    dataStream << numQubits << " " << mean << " " << aggregate.sampleVariance << " " << lowerCI << " " << upperCI
               << "\n";

    if (verbose) {
      std::cout << "  Mean: " << mean << "s, CI: [" << lowerCI << ", " << upperCI << "]s" << std::endl;
    }
  }

  dataStream.close();

  // Generate plot using gnuplot
  if (meanRuntimes.empty()) {
    if (verbose) {
      std::cerr << "No data collected, skipping plot generation." << std::endl;
    }
    return;
  }

  // Create data file for plotting (mean with CI)
  std::filesystem::path plotDataFile = dataDir / "Plot_Data.txt";
  std::ofstream plotDataStream(plotDataFile);
  if (!plotDataStream.is_open()) {
    if (verbose) {
      std::cerr << "Warning: Failed to create plot data file: " << plotDataFile << std::endl;
    }
    return;
  }

  plotDataStream << std::scientific << std::setprecision(15);
  for (std::size_t i = 0; i < meanRuntimes.size(); ++i) {
    std::size_t n = meanRuntimes[i].first;
    double mean = meanRuntimes[i].second;
    double lower = lowerCIs[i].second;
    double upper = upperCIs[i].second;
    // Log-scale y in gnuplot requires positive finite bounds for filledcurves.
    double lowerPlot = TestStabilizerPerformanceClampLowerForLogPlot(lower, mean, upper);
    double upperPlot = upper;
    if (!std::isfinite(upperPlot) || upperPlot <= 0.0) {
      upperPlot = std::max(mean, lowerPlot) * 1.0001;
    }
    upperPlot = std::max(upperPlot, lowerPlot * 1.0000001);
    plotDataStream << n << " " << mean << " " << lowerPlot << " " << upperPlot << "\n";
  }
  plotDataStream.close();

  // Create gnuplot command
  std::filesystem::path plotFile = vizDir / "Runtime_vs_QubitCount.png";

  PlotCommandConfig plotConfig;

  plotConfig.darkMode = TEST_PLOT_DARK_MODE;
  plotConfig.plotExtension = "png";
  plotConfig.imageFilename = plotFile.string();
  plotConfig.independentVariable = "Qubit Count";
  plotConfig.dependentVariable = "Runtime (s)";
  plotConfig.subtitle = "Stabilizer Simulator Performance Benchmark";
  plotConfig.xLogScale = true;
  plotConfig.yLogScale = true;
  plotConfig.plotFont = "Arial,32";
  plotConfig.plotSize = "3240,1440";

  // Add data series: mean line with confidence interval band
  plotConfig.dataFileInfo.emplace_back(
      plotDataFile.string(),
      "1:3:4",  // x:lowerCI:upperCI for confidence band
      "",
      "#FF0000",  // Red for CI band
      -1);

  plotConfig.dataFileInfo.emplace_back(
      plotDataFile.string(),
      "1:2",  // x:mean for main line
      "Mean Runtime",
      "#0000FF",  // Blue for mean line
      1  // Dash type
  );

  try {
    ExecuteGnuplotCommand(BuildGnuplotCommand(plotConfig));
    if (verbose) {
      std::cout << "\nPlot saved to: " << plotFile << std::endl;
    }
  } catch (const std::exception& e) {
    if (verbose) {
      std::cerr << "Warning: Failed to generate plot: " << e.what() << std::endl;
    }
  }

  if (verbose) {
    std::cout << "\nBenchmark completed successfully!" << std::endl;
    std::cout << "Data saved to: " << dataFile << std::endl;
  }
}
