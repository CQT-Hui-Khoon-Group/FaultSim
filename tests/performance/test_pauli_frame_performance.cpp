////////////////////////////////////////////////////////////
/// @file test_pauli_frame_performance.cpp
/// @brief Performance comparison: tableau simulation with inserted Pauli errors
///        vs. Pauli-frame propagation of those errors through the same circuit.
///
/// For each qubit count, this benchmark:
///   1. Generates one fixed random uniform Clifford circuit of depth N.
///   2. Samples N Pauli error locations (cycle, qubit, X|Y|Z) with a fixed seed.
///   3. Times 100 trials of `StabilizerState::Evolve` on the augmented circuit.
///   4. Times 100 trials of the Pauli-frame walk that applies the same errors via
///      `ToggleX/Y/Z` and the same Cliffords via `ApplyInstructionCycle`.
///   5. Stops the qubit-count sweep after the first N where either simulator's
///      mean runtime crosses 0.1 s, then emits data and a Gnuplot Portable Network Graphics (PNG) plot.
/// The benchmark compares runtime only. Final states can differ because inlined tableau
/// errors follow operation-map iteration order and frame errors precede each ideal cycle.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Random.hpp>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Simulator/PauliFrame.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Numeric.hpp>
#include <Simulation/Visualization/Visualization.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <execution>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <test_paths.hpp>
#include <tuple>
#include <vector>
#include <visualization_test_theme.hpp>

////////////////////////////////////////////////////////////
/// @struct TestPauliFramePerformanceMeanAndCI
/// @brief Runtime sample mean, sample variance, and a normal confidence interval for the mean.
////////////////////////////////////////////////////////////
struct TestPauliFramePerformanceMeanAndCI {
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
/// @brief Computes the mean, sample variance, and two-sided normal-approximation confidence interval (CI).
///
/// @param samples Per-trial runtime samples (seconds).
/// @param zScore Quantile of the standard normal for the desired confidence level.
/// @return Aggregated statistics; zero-initialised when @p samples is empty.
////////////////////////////////////////////////////////////
static TestPauliFramePerformanceMeanAndCI TestPauliFramePerformanceComputeMeanAndCI(
    const std::vector<double>& samples,
    double zScore) {
  TestPauliFramePerformanceMeanAndCI out;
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
/// @brief Coerces the lower CI bound to a strictly positive, finite value.
///
/// Gnuplot's log y-scale rejects zero or negative band edges, which yield not-a-number (NaN) results; this
/// matches the clamp used in the stabilizer benchmark so the filledcurves call
/// remains well-defined when the CI half-width exceeds the mean.
///
/// @param lowerCI Raw lower confidence bound.
/// @param mean Sample mean (used as a positive reference scale).
/// @param upperCI Raw upper confidence bound.
/// @return A finite, positive lower edge suitable for log-scaled plotting.
////////////////////////////////////////////////////////////
static double TestPauliFramePerformanceClampLowerForLogPlot(double lowerCI, double mean, double upperCI) {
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
/// @struct TestPauliFramePerformanceFaultLocation
/// @brief Single-qubit Pauli fault assigned to a benchmark circuit cycle.
////////////////////////////////////////////////////////////
struct TestPauliFramePerformanceFaultLocation {
    ////////////////////////////////////////////////////////////
    /// @brief Zero-based circuit cycle at which this Pauli fault is applied.
    ////////////////////////////////////////////////////////////
    std::size_t cycleIndex = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Zero-based target qubit for this Pauli fault.
    ////////////////////////////////////////////////////////////
    std::size_t qubit = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Single-qubit Pauli fault label.
    ////////////////////////////////////////////////////////////
    char pauli = 'I';
};

////////////////////////////////////////////////////////////
/// @brief Samples @p numFaults Pauli error locations spread over the circuit.
///
/// Locations are drawn uniformly with replacement over `(cycle, qubit)` pairs in the
/// supplied @p baseline circuit; each is assigned a uniform random Pauli letter from
/// `{'X', 'Y', 'Z'}`. The fixed seed ensures the tableau and Pauli-frame paths see
/// the same fault set across all trials.
///
/// @param baseline Generated random Clifford circuit.
/// @param numQubits Number of qubits the circuit acts on.
/// @param numFaults Total number of Pauli errors to inject.
/// @param seed Pseudorandom number generator (PRNG) seed used for both location and Pauli-letter sampling.
/// @return Sampled fault locations in unspecified order.
////////////////////////////////////////////////////////////
static std::vector<TestPauliFramePerformanceFaultLocation> TestPauliFramePerformanceSampleFaultLocations(
    const CircuitLayout& baseline,
    std::size_t numQubits,
    std::size_t numFaults,
    std::uint64_t seed) {
  std::vector<TestPauliFramePerformanceFaultLocation> faults;
  if (baseline.empty() || numQubits == 0 || numFaults == 0) {
    return faults;
  }
  faults.reserve(numFaults);
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<std::size_t> cycleDist(0, baseline.size() - 1);
  std::uniform_int_distribution<std::size_t> qubitDist(0, numQubits - 1);
  std::uniform_int_distribution<int> pauliDist(0, 2);

  ////////////////////////////////////////////////////////////
  /// @brief Nonidentity Pauli labels used to generate benchmark fault operations.
  ////////////////////////////////////////////////////////////
  static constexpr char pauliLetters[3] = {'X', 'Y', 'Z'};
  for (std::size_t i = 0; i < numFaults; ++i) {
    TestPauliFramePerformanceFaultLocation f;
    f.cycleIndex = cycleDist(rng);
    f.qubit = qubitDist(rng);
    f.pauli = pauliLetters[pauliDist(rng)];
    faults.push_back(f);
  }
  return faults;
}

////////////////////////////////////////////////////////////
/// @brief Builds a deep copy of @p baseline with Pauli errors inlined as gates.
///
/// Each fault is appended into the matching cycle's `InstructionCycle` under the
/// key `"X"`, `"Y"`, or `"Z"`, so `StabilizerState::Evolve` applies it as a
/// Clifford gate during the same cycle.
///
/// @param baseline Baseline Clifford circuit (unchanged).
/// @param faults Faults sampled by `TestPauliFramePerformanceSampleFaultLocations`.
/// @return Augmented circuit with the same number of cycles as @p baseline.
////////////////////////////////////////////////////////////
static CircuitLayout TestPauliFramePerformanceBuildAugmentedCircuit(
    const CircuitLayout& baseline,
    const std::vector<TestPauliFramePerformanceFaultLocation>& faults) {
  CircuitLayout augmented = baseline;
  for (const auto& fault : faults) {
    if (fault.cycleIndex >= augmented.size()) {
      continue;
    }
    const std::string label(1, fault.pauli);
    const std::uint16_t qb =
        CheckedIntegerCast<std::uint16_t>(fault.qubit, "PauliFramePerformance fault qubit coordinate");
    augmented[fault.cycleIndex][label].push_back(QubitCoordinates{qb});
  }
  return augmented;
}

////////////////////////////////////////////////////////////
/// @brief Groups fault locations by cycle index for the Pauli-frame walk.
///
/// @param baseline Baseline Clifford circuit (used only for size).
/// @param faults Faults sampled by `TestPauliFramePerformanceSampleFaultLocations`.
/// @return Per-cycle fault lists; the outer vector has size `baseline.size()`.
////////////////////////////////////////////////////////////
static std::vector<std::vector<TestPauliFramePerformanceFaultLocation>> TestPauliFramePerformanceBucketFaultsByCycle(
    const CircuitLayout& baseline,
    const std::vector<TestPauliFramePerformanceFaultLocation>& faults) {
  std::vector<std::vector<TestPauliFramePerformanceFaultLocation>> buckets(baseline.size());
  for (const auto& fault : faults) {
    if (fault.cycleIndex >= buckets.size()) {
      continue;
    }
    buckets[fault.cycleIndex].push_back(fault);
  }
  return buckets;
}

////////////////////////////////////////////////////////////
/// @brief Benchmarks tableau simulation with inserted Paulis against Pauli-frame propagation.
///
/// Runs 100 parallel trials per qubit count for both simulators using a shared
/// circuit and shared fault set, sweeps N along a doubling sequence, and stops
/// after the first row where either simulator's mean runtime reaches 0.1 s.
////////////////////////////////////////////////////////////
TEST(PauliFramePerformance, BenchmarkVsTableauWithPauliErrors) {
  const bool verbose =
      ((std::getenv("FAULTSIM_TEST_DEBUG") != nullptr) || (std::getenv("FAULTSIM_PERF_VERBOSE") != nullptr));

  const std::vector<std::size_t> qubitCounts = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048};
  const std::size_t numTrials = 100;
  const double confidenceLevel = 99.0;
  const double stopThresholdSeconds = 0.1;
  const std::uint64_t faultSeed = 0xFA17ULL;

  std::filesystem::path resultsPath = RESULTS_PATH;
  std::filesystem::path dataDir = resultsPath / "CollatedData" / "Performance" / "PauliFramePropagation";
  std::filesystem::path vizDir = resultsPath / "Visualizations" / "Performance" / "PauliFramePropagation";
  std::filesystem::create_directories(dataDir);
  std::filesystem::create_directories(vizDir);

  std::filesystem::path dataFile = dataDir / "Runtime_Data.txt";
  std::ofstream dataStream(dataFile);
  if (!dataStream.is_open()) {
    FAIL() << "Failed to open data file: " << dataFile;
  }

  dataStream << "# QubitCount TableauMean(s) TableauVar TableauLowerCI TableauUpperCI"
             << " FrameMean(s) FrameVar FrameLowerCI FrameUpperCI\n";
  dataStream << std::scientific << std::setprecision(15);

  const double zScore = NormalDistributionQuantile(confidenceLevel);

  std::vector<std::tuple<std::size_t, TestPauliFramePerformanceMeanAndCI, TestPauliFramePerformanceMeanAndCI>> rows;
  rows.reserve(qubitCounts.size());

  for (std::size_t numQubits : qubitCounts) {
    if (verbose) {
      std::cout << "\nBenchmarking " << numQubits << " qubits..." << std::endl;
    }

    CircuitLayout baseline;
    try {
      baseline = Random::GenerateRandomUniformCliffordCircuit(
          numQubits, numQubits, false, DeriveSeed("PauliFrameBenchmark|" + std::to_string(numQubits)));
    } catch (const std::exception& e) {
      if (verbose) {
        std::cerr << "  Warning: Failed to generate circuit for " << numQubits << " qubits: " << e.what() << std::endl;
      }
      continue;
    }

    const std::vector<TestPauliFramePerformanceFaultLocation> faults =
        TestPauliFramePerformanceSampleFaultLocations(baseline, numQubits, numQubits, faultSeed);
    const CircuitLayout augmented = TestPauliFramePerformanceBuildAugmentedCircuit(baseline, faults);
    const std::vector<std::vector<TestPauliFramePerformanceFaultLocation>> faultsByCycle =
        TestPauliFramePerformanceBucketFaultsByCycle(baseline, faults);

    std::vector<std::size_t> trialIndices(numTrials);
    std::iota(trialIndices.begin(), trialIndices.end(), std::size_t{0});

    std::vector<double> tableauRuntimes(numTrials);
    std::for_each(std::execution::par_unseq, trialIndices.begin(), trialIndices.end(), [&](std::size_t trialIdx) {
      StabilizerState state(numQubits);

      auto start = std::chrono::high_resolution_clock::now();

      state.Evolve(augmented);

      auto end = std::chrono::high_resolution_clock::now();

      auto duration = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start);
      tableauRuntimes[trialIdx] = duration.count() / 1e9;
    });

    std::vector<double> frameRuntimes(numTrials);
    std::for_each(std::execution::par_unseq, trialIndices.begin(), trialIndices.end(), [&](std::size_t trialIdx) {
      PauliFrame frame(numQubits);

      auto start = std::chrono::high_resolution_clock::now();

      for (std::size_t cycleIdx = 0; cycleIdx < baseline.size(); ++cycleIdx) {
        for (const auto& fault : faultsByCycle[cycleIdx]) {
          const std::uint16_t qb =
              CheckedIntegerCast<std::uint16_t>(fault.qubit, "PauliFramePerformance fault qubit coordinate");
          const std::vector<QubitCoordinates> target{QubitCoordinates{qb}};
          switch (fault.pauli) {
            case 'X':
              frame.ToggleX(target);
              break;
            case 'Y':
              frame.ToggleY(target);
              break;
            case 'Z':
              frame.ToggleZ(target);
              break;
            default:
              break;
          }
        }
        frame.ApplyInstructionCycle(baseline[cycleIdx]);
      }

      auto end = std::chrono::high_resolution_clock::now();

      auto duration = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start);
      frameRuntimes[trialIdx] = duration.count() / 1e9;
    });

    const TestPauliFramePerformanceMeanAndCI tableauStats =
        TestPauliFramePerformanceComputeMeanAndCI(tableauRuntimes, zScore);
    const TestPauliFramePerformanceMeanAndCI frameStats =
        TestPauliFramePerformanceComputeMeanAndCI(frameRuntimes, zScore);

    dataStream << numQubits << " " << tableauStats.mean << " " << tableauStats.sampleVariance << " "
               << tableauStats.lower << " " << tableauStats.upper << " " << frameStats.mean << " "
               << frameStats.sampleVariance << " " << frameStats.lower << " " << frameStats.upper << "\n";
    dataStream.flush();

    rows.emplace_back(numQubits, tableauStats, frameStats);

    if (verbose) {
      std::cout << "  Tableau mean: " << tableauStats.mean << " s, CI: [" << tableauStats.lower << ", "
                << tableauStats.upper << "] s\n";
      std::cout << "  Frame   mean: " << frameStats.mean << " s, CI: [" << frameStats.lower << ", " << frameStats.upper
                << "] s" << std::endl;
    }

    if (tableauStats.mean >= stopThresholdSeconds || frameStats.mean >= stopThresholdSeconds) {
      if (verbose) {
        std::cout << "  Reached 0.1 s threshold; stopping qubit-count sweep." << std::endl;
      }
      break;
    }
  }

  dataStream.close();

  if (rows.empty()) {
    if (verbose) {
      std::cerr << "No data collected, skipping plot generation." << std::endl;
    }
    return;
  }

  std::filesystem::path plotDataFile = dataDir / "Plot_Data.txt";
  std::ofstream plotDataStream(plotDataFile);
  if (!plotDataStream.is_open()) {
    if (verbose) {
      std::cerr << "Warning: Failed to create plot data file: " << plotDataFile << std::endl;
    }
    return;
  }

  plotDataStream << "# QubitCount TableauMean TableauLower TableauUpper FrameMean FrameLower FrameUpper\n";
  plotDataStream << std::scientific << std::setprecision(15);
  for (const auto& [n, tab, frm] : rows) {
    double tabLower = TestPauliFramePerformanceClampLowerForLogPlot(tab.lower, tab.mean, tab.upper);
    double tabUpper =
        ((std::isfinite(tab.upper) && tab.upper > 0.0) ? std::max(tab.upper, tabLower * 1.0000001)
                                                       : std::max(tab.mean, tabLower) * 1.0001);
    double frmLower = TestPauliFramePerformanceClampLowerForLogPlot(frm.lower, frm.mean, frm.upper);
    double frmUpper =
        ((std::isfinite(frm.upper) && frm.upper > 0.0) ? std::max(frm.upper, frmLower * 1.0000001)
                                                       : std::max(frm.mean, frmLower) * 1.0001);
    plotDataStream << n << " " << tab.mean << " " << tabLower << " " << tabUpper << " " << frm.mean << " " << frmLower
                   << " " << frmUpper << "\n";
  }
  plotDataStream.close();

  std::filesystem::path plotFile = vizDir / "Runtime_vs_QubitCount.png";

  PlotCommandConfig plotConfig;

  plotConfig.darkMode = TEST_PLOT_DARK_MODE;
  plotConfig.plotExtension = "png";
  plotConfig.imageFilename = plotFile.string();
  plotConfig.independentVariable = "Qubit Count";
  plotConfig.dependentVariable = "Runtime (s)";
  plotConfig.subtitle = "Tableau (with Paulis) vs Pauli-Frame Propagation";
  plotConfig.xLogScale = true;
  plotConfig.yLogScale = true;
  plotConfig.plotFont = "Arial,32";
  plotConfig.plotSize = "3240,1440";

  plotConfig.dataFileInfo.emplace_back(plotDataFile.string(), "1:3:4", "", "#FF6666", -1);
  plotConfig.dataFileInfo.emplace_back(plotDataFile.string(), "1:6:7", "", "#6699FF", -1);
  plotConfig.dataFileInfo.emplace_back(plotDataFile.string(), "1:2", "Tableau (with Paulis)", "#D62728", 1);
  plotConfig.dataFileInfo.emplace_back(plotDataFile.string(), "1:5", "Pauli-Frame Propagation", "#1F77B4", 2);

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
    std::cout << "\nBenchmark completed. Data saved to: " << dataFile << std::endl;
  }
}
