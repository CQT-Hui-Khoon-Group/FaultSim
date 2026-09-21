////////////////////////////////////////////////////////////
/// @file test_statevector_performance.cpp
/// @brief Performance benchmark for the QuEST statevector simulator (collated data only).
///
/// Writes `Runtime_Data.txt` and `Plot_Data.txt` under
/// `RESULTS_PATH/CollatedData/Performance/StateVector/`. Does not write under
/// `Visualizations/Performance/StateVector/`.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Random.hpp>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Simulator/StateVector.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <execution>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iomanip>
#include <numeric>
#include <test_paths.hpp>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Runtime sample mean, sample variance, and a normal confidence interval for the mean.
////////////////////////////////////////////////////////////
struct TestStatevectorPerformanceMeanAndCI {
    ////////////////////////////////////////////////////////////
    /// @brief Mean runtime in seconds.
    ////////////////////////////////////////////////////////////
    double mean = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Lower normal confidence bound for the mean runtime, in seconds.
    ////////////////////////////////////////////////////////////
    double lower = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Upper normal confidence bound for the mean runtime, in seconds.
    ////////////////////////////////////////////////////////////
    double upper = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Sample variance of individual runtimes, in squared seconds.
    ////////////////////////////////////////////////////////////
    double sampleVariance = 0.0;
};

////////////////////////////////////////////////////////////
/// @brief Compute a sample mean, unbiased sample variance, and normal interval for the mean.
///
/// @param samples Timing or scalar observations.
/// @param zScore Normal quantile used to form the mean's interval.
/// @return Mean and interval statistics; all zero for empty input, zero width for one sample.
////////////////////////////////////////////////////////////
static TestStatevectorPerformanceMeanAndCI TestStatevectorPerformanceComputeMeanAndCI(
    const std::vector<double>& samples,
    double zScore) {
  TestStatevectorPerformanceMeanAndCI out;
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
  const double halfCI = zScore * std::sqrt(out.sampleVariance / samples.size());
  out.lower = out.mean - halfCI;
  out.upper = out.mean + halfCI;
  return out;
}

////////////////////////////////////////////////////////////
/// @brief Measure random Clifford circuit execution time across qubit counts.
////////////////////////////////////////////////////////////
TEST(StateVectorPerformance, BenchmarkRandomCliffordCircuits) {
  ApplyTestPathRedirects();

  // Stop at the qubit limit or once the mean runtime reaches 0.01 s.
  constexpr double targetRuntimeLowSeconds = 0.01;
  constexpr std::size_t maxQubitCount = 24;
  const std::size_t numCircuitsPerQubitCount = 3;
  const std::size_t numRunsPerCircuit = 20;
  const double confidenceLevel = 99.0;
  const double zScore = NormalDistributionQuantile(confidenceLevel);

  // Collated data only; overlay plots are produced by `SimulatorPerformanceCombinedPlot`
  // from `CollatedData/Performance/*/Plot_Data.txt` under `Visualizations/Performance/Combined/`.
  const std::filesystem::path dataDir = RESULTS_PATH / "CollatedData" / "Performance" / "StateVector";
  std::filesystem::create_directories(dataDir);

  std::ofstream dataStream(dataDir / "Runtime_Data.txt");
  ASSERT_TRUE(dataStream.is_open());
  dataStream << "# QubitCount MeanRuntime(s) Variance LowerCI UpperCI\n";
  dataStream << std::scientific << std::setprecision(15);

  std::ofstream plotStream(dataDir / "Plot_Data.txt");
  ASSERT_TRUE(plotStream.is_open());
  plotStream << std::scientific << std::setprecision(15);

  bool wroteAnyData = false;
  for (std::size_t numQubits = 1; numQubits <= maxQubitCount; ++numQubits) {
    std::vector<double> allRuntimes;
    for (std::size_t circuitIdx = 0; circuitIdx < numCircuitsPerQubitCount; ++circuitIdx) {
      auto circuit = Random::GenerateRandomCliffordUnitaryCircuit(numQubits, 1, circuitIdx);
      circuit.emplace_back();
      for (std::size_t q = 0; q < numQubits; ++q) {
        circuit.back()["MZ"].push_back(EncodeFlatQubitIndex(q));
      }

      std::vector<double> runsForCircuit(numRunsPerCircuit);
      std::vector<std::size_t> runIndices(numRunsPerCircuit);
      std::iota(runIndices.begin(), runIndices.end(), std::size_t{0});
      std::for_each(runIndices.begin(), runIndices.end(), [&](std::size_t runIdx) {
        (void)runIdx;
        StateVector state(numQubits);
        const auto start = std::chrono::high_resolution_clock::now();
        state.Evolve(circuit);
        const auto end = std::chrono::high_resolution_clock::now();
        runsForCircuit[runIdx] = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() / 1e9;
      });
      allRuntimes.insert(allRuntimes.end(), runsForCircuit.begin(), runsForCircuit.end());
    }

    if (allRuntimes.empty()) {
      continue;
    }
    wroteAnyData = true;
    const TestStatevectorPerformanceMeanAndCI aggregate =
        TestStatevectorPerformanceComputeMeanAndCI(allRuntimes, zScore);
    dataStream << numQubits << " " << aggregate.mean << " " << aggregate.sampleVariance << " " << aggregate.lower << " "
               << aggregate.upper << "\n";
    plotStream << numQubits << " " << aggregate.mean << " " << aggregate.lower << " " << aggregate.upper << "\n";

    if (aggregate.mean >= targetRuntimeLowSeconds) {
      break;
    }
  }
  EXPECT_TRUE(wroteAnyData) << "Native generation benchmark must produce data.";
}
