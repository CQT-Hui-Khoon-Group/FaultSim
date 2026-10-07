////////////////////////////////////////////////////////////
/// @file test_statevector_performance.cpp
/// @brief Dense-statevector scaling and frame-factored kernel/resource benchmarks.
///
/// Writes `Runtime_Data.txt` and `Plot_Data.txt` under
/// `RESULTS_PATH/CollatedData/Performance/StateVector/`. Does not write under
/// `Visualizations/Performance/StateVector/`.
/// Frame-factored cases print separate kernel timings without hardware-dependent speed assertions.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Random.hpp>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Simulator/StateVector.hpp>
#include <Simulation/Simulator/FrameFactoredStateVector.hpp>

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
/// @class TestFactoredPerformanceProbe
/// @brief Exposes cached channel application for backend-only profiling.
////////////////////////////////////////////////////////////
class TestFactoredPerformanceProbe : public FrameFactoredStateVector {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Inherits register and RNG construction.
    /// @copydetails FrameFactoredStateVector::FrameFactoredStateVector
    ////////////////////////////////////////////////////////////
    using FrameFactoredStateVector::FrameFactoredStateVector;

    ////////////////////////////////////////////////////////////
    /// @brief Exposes validated expansions to exclude channel preparation from kernel timings.
    /// @copydetails FrameFactoredStateVector::ApplyChannel
    ////////////////////////////////////////////////////////////
    using FrameFactoredStateVector::ApplyChannel;
};

////////////////////////////////////////////////////////////
/// @brief Profiles cached coherent/no-jump channels and contraction at fixed physical widths.
///
/// Reports wall times without hardware-dependent speed assertions. The channel payloads
/// are prepared once; amplitudes must remain small across repeated reset cycles.
////////////////////////////////////////////////////////////
TEST(FrameFactoredPerformance, CachedChannelsAndContraction) {
  const Eigen::MatrixXcd rotation = std::cos(0.19) * I + std::complex<double>(0, -std::sin(0.19)) * Y;
  Eigen::MatrixXcd k0 = Eigen::MatrixXcd::Zero(2, 2), k1 = k0;
  k0(0, 0) = 1;
  k0(1, 1) = std::sqrt(0.83);
  k1(0, 1) = std::sqrt(0.17);
  const auto unitary = ExpandKrausOperators({rotation}, 1);
  const auto damping = ExpandKrausOperators({rotation * k0, rotation * k1}, 1);
  for (const std::size_t width : {32U, 256U, 512U}) {
    for (const bool nonunitary : {false, true}) {
      TestFactoredPerformanceProbe simulator(width, std::mt19937(42));
      const auto start = std::chrono::steady_clock::now();
      for (unsigned repeat = 0; repeat < 1000; ++repeat) {
        simulator.H({0});
        simulator.CNOT({0, width - 1});
        simulator.ApplyChannel(nonunitary ? damping : unitary, {width - 1});
        simulator.RZ({0, width - 1});
        ASSERT_EQ(simulator.GetNumActiveQubits(), 0U);
      }
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      std::cout << "FrameFactored physical=" << width << " kraus=" << nonunitary << " cycles=1000 seconds=" << seconds
                << '\n';
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Separately profiles dense active kernels and copying a nonstabilizer state.
////////////////////////////////////////////////////////////
TEST(FrameFactoredPerformance, DenseActiveKernelsAndClones) {
  const Eigen::MatrixXcd rotation = std::cos(0.17) * I + std::complex<double>(0, -std::sin(0.17)) * Y;
  const auto expansion = ExpandKrausOperators({rotation}, 1);
  TestFactoredPerformanceProbe simulator(12, std::mt19937(7));
  for (std::uint64_t q = 0; q < 12; ++q)
    simulator.ApplyChannel(expansion, {q});
  ASSERT_EQ(simulator.GetNumActiveQubits(), 12U);
  const auto start = std::chrono::steady_clock::now();
  for (unsigned step = 0; step < 4000; ++step)
    simulator.ApplyChannel(expansion, {step % 12});
  const double kernels = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  const auto cloneStart = std::chrono::steady_clock::now();
  for (unsigned repeat = 0; repeat < 1000; ++repeat) {
    auto copy = simulator.Clone();
    ASSERT_EQ(copy->GetNumQubits(), 12U);
  }
  const double clones = std::chrono::duration<double>(std::chrono::steady_clock::now() - cloneStart).count();
  std::cout << "FrameFactored active=12 kernels=4000 seconds=" << kernels << " clones=1000 seconds=" << clones << '\n';
}

////////////////////////////////////////////////////////////
/// @brief Reports cold and reused general-channel plans without hardware speed assertions.
////////////////////////////////////////////////////////////
TEST(FrameFactoredPerformance, GeneralTwoQubitChannelPlans) {
  const std::complex<double> imaginary(0, 1);
  const Eigen::MatrixXcd rotation = std::cos(0.21) * I - imaginary * std::sin(0.21) * Y;
  Eigen::MatrixXcd a = Eigen::MatrixXcd::Zero(4, 4), b = a;
  for (int q = 0; q < 4; ++q) {
    a(q, q) = std::sqrt(0.1 + 0.2 * q);
    b(q, q) = std::sqrt(0.9 - 0.2 * q);
  }
  const Eigen::MatrixXcd entangler = std::cos(0.13) * Eigen::MatrixXcd::Identity(4, 4) -
      imaginary * std::sin(0.13) * Eigen::kroneckerProduct(X, Y).eval();
  const auto expansion = ExpandKrausOperators({entangler * a, entangler.adjoint() * b}, 2);
  const auto initial = ExpandKrausOperators({rotation}, 1);
  for (const unsigned width : {8U, 14U}) {
    TestFactoredPerformanceProbe simulator(width, std::mt19937(83));
    for (unsigned q = 0; q < width; ++q)
      simulator.ApplyChannel(initial, {q});
    const auto start = std::chrono::steady_clock::now();
    simulator.ApplyChannel(expansion, {0, width - 1});
    const auto warm = std::chrono::steady_clock::now();
    for (unsigned iteration = 0; iteration < 64; ++iteration) {
      simulator.H({0});
      simulator.ApplyChannel(expansion, {width - 1, 0});
    }
    const auto end = std::chrono::steady_clock::now();
    EXPECT_EQ(simulator.GetNumQubits(), width);
    EXPECT_NEAR(simulator.PeekPauliExpectation({false, {}}), 1.0, 2e-13);
    std::cout << "FrameFactored general width=" << width
              << " cold_seconds=" << std::chrono::duration<double>(warm - start).count()
              << " warm_64_seconds=" << std::chrono::duration<double>(end - warm).count() << '\n';
  }
}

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
