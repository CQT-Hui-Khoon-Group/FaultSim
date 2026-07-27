////////////////////////////////////////////////////////////
/// @file test_rotated_decoder_initialization_performance.cpp
/// @brief Timing benchmark for rotated-surface-code fault outcomes and decoder initialization.
///
/// Builds distance 3/5/7/9 rotated memory circuits, forces fresh single-fault
/// outcome generation, times MWPM initialization from those outcomes, and
/// writes a timing table plus plot under the performance results directory.
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>

#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/ErrorCorrectionCodeBase.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Paths.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Simulation/Visualization/Visualization.hpp>
#include <test_paths.hpp>

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

struct RotatedDecoderInitializationTiming {
  int distance = 0;
  std::size_t localizedFaultLocations = 0;
  std::size_t faultEventCount = 0;
  std::size_t faultOutcomeCount = 0;
  double faultOutcomeGenerationSeconds = 0.0;
  double coldTopologyInitializationSeconds = 0.0;
  double warmTopologyInitializationSeconds = 0.0;
  double weightRefreshSeconds = 0.0;
};

class ScopedBenchmarkCacheRoot {
 public:
  explicit ScopedBenchmarkCacheRoot(
      const std::filesystem::path& resourcesPath)
      : priorResourcesPath(RESOURCES_PATH),
        priorResetCache(RESET_CACHE),
        priorLogging(LOGGING) {
    RESOURCES_PATH = resourcesPath;
    std::filesystem::create_directories(RESOURCES_PATH);
  }

  ~ScopedBenchmarkCacheRoot() {
    RESET_CACHE = priorResetCache;
    LOGGING = priorLogging;
    RESOURCES_PATH = priorResourcesPath;
  }

  ScopedBenchmarkCacheRoot(const ScopedBenchmarkCacheRoot&) = delete;
  ScopedBenchmarkCacheRoot& operator=(const ScopedBenchmarkCacheRoot&) = delete;

  void ForceColdFaultOutcomeCache() const {
    RESET_CACHE = true;
    LOGGING = Logging::NONE;
  }

  void UseWarmCaches() const {
    RESET_CACHE = false;
    LOGGING = Logging::NONE;
  }

 private:
  std::filesystem::path priorResourcesPath;
  bool priorResetCache = false;
  Logging priorLogging = Logging::INFO;
};

double SecondsSince(
    const std::chrono::high_resolution_clock::time_point& start,
    const std::chrono::high_resolution_clock::time_point& end) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() / 1e9;
}

std::size_t CountFaultOutcomes(
    const std::vector<FaultEvent>& faultEvents) {
  std::size_t outcomeCount = 0;
  for (const FaultEvent& faultEvent : faultEvents) {
    outcomeCount += faultEvent.outcomes.size();
  }
  return outcomeCount;
}

std::tuple<
    std::unordered_map<std::string, CircuitLayout>,
    std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>>
BuildRotatedMemoryBenchmarkCircuits() {
  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      initializationObservableConfigs;

  const std::string circuitId = "RotatedMemoryDecoderInitializationBenchmark";
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const PauliOperator observable{false, {{{0}, 'Z'}}};
  circuitLayouts[circuitId] = {{{"I", {{0, 0}}}}};
  initializationObservableConfigs[initialization].push_back({observable, circuitId});
  return {circuitLayouts, initializationObservableConfigs};
}

RotatedDecoderInitializationTiming MeasureRotatedDecoderInitialization(
    const int distance) {
  constexpr double noiseParameter = 1e-3;
  const std::tuple<double, double, std::size_t> fixedNoiseRange{noiseParameter, noiseParameter, 1};
  const ScopedBenchmarkCacheRoot cacheRoot(
      std::filesystem::path("Testing") / "Resources" / "Performance" / "RotatedDecoderInitialization");
  const auto [circuitLayouts, initializationObservableConfigs] =
      BuildRotatedMemoryBenchmarkCircuits();

  Encoding encoding(
      "RotatedSurfaceCode(" + std::to_string(distance) + ")",
      "StabilizerState");
  Noise noise("Depolarizing[CircuitLevel]", fixedNoiseRange);
  encoding().Initialize(
      circuitLayouts,
      initializationObservableConfigs,
      noise,
      false,
      false,
      "StabilizerState");
  noise.localization().Initialize(encoding, noise);
  noise.localization().ConstructNoiseMap(encoding, noise);

  cacheRoot.ForceColdFaultOutcomeCache();
  const auto faultGenerationStart = std::chrono::high_resolution_clock::now();
  const std::vector<FaultEvent> faultEvents =
      encoding().GetFaultOutcomes(noise, "RotatedMemoryDecoderInitializationBenchmark");
  const auto faultGenerationEnd = std::chrono::high_resolution_clock::now();

  cacheRoot.UseWarmCaches();
  Decoding coldDecoding({"MWPM"});
  const auto coldTopologyInitializationStart = std::chrono::high_resolution_clock::now();
  coldDecoding.Initialize(encoding, noise, "RotatedMemoryDecoderInitializationBenchmark");
  const auto coldTopologyInitializationEnd = std::chrono::high_resolution_clock::now();

  Decoding warmDecoding({"MWPM"});
  const auto warmTopologyInitializationStart = std::chrono::high_resolution_clock::now();
  warmDecoding.Initialize(encoding, noise, "RotatedMemoryDecoderInitializationBenchmark");
  const auto warmTopologyInitializationEnd = std::chrono::high_resolution_clock::now();

  const auto weightRefreshStart = std::chrono::high_resolution_clock::now();
  warmDecoding.RefreshDecoderWeights(
      encoding,
      noise,
      "RotatedMemoryDecoderInitializationBenchmark");
  const auto weightRefreshEnd = std::chrono::high_resolution_clock::now();

  RotatedDecoderInitializationTiming timing;
  timing.distance = distance;
  timing.localizedFaultLocations = noise.localization().GetEncodedLocalizedSchedule().size();
  timing.faultEventCount = faultEvents.size();
  timing.faultOutcomeCount = CountFaultOutcomes(faultEvents);
  timing.faultOutcomeGenerationSeconds = SecondsSince(faultGenerationStart, faultGenerationEnd);
  timing.coldTopologyInitializationSeconds =
      SecondsSince(coldTopologyInitializationStart, coldTopologyInitializationEnd);
  timing.warmTopologyInitializationSeconds =
      SecondsSince(warmTopologyInitializationStart, warmTopologyInitializationEnd);
  timing.weightRefreshSeconds = SecondsSince(weightRefreshStart, weightRefreshEnd);
  return timing;
}

}  // namespace

////////////////////////////////////////////////////////////
/// @brief Benchmarks rotated fault-outcome generation and MWPM initialization.
////////////////////////////////////////////////////////////
TEST(DecodingPerformance, BenchmarkRotatedSurfaceCodeDecoderInitializationScaling) {
  ApplyTestPathRedirects();

  const bool verbose =
      (std::getenv("FAULTSIM_TEST_DEBUG") != nullptr) ||
      (std::getenv("FAULTSIM_PERF_VERBOSE") != nullptr);
  const std::vector<int> distances = {3, 5, 7, 9};

  const std::filesystem::path dataDir = RESULTS_PATH / "CollatedData" / "Performance" / "Decoding";
  const std::filesystem::path vizDir = RESULTS_PATH / "Visualizations" / "Performance" / "Decoding";
  std::filesystem::create_directories(dataDir);
  std::filesystem::create_directories(vizDir);

  const std::filesystem::path dataFile = dataDir / "Rotated_MWPM_Initialization_Timing_Data.txt";
  std::ofstream dataStream(dataFile);
  ASSERT_TRUE(dataStream.is_open()) << "Failed to open benchmark output file: " << dataFile;
  dataStream
      << "# Distance LocalizedFaultLocations FaultEventCount FaultOutcomeCount "
      << "FaultOutcomeGenerationRuntime(s) ColdMWPMTopologyInitializationRuntime(s) "
      << "WarmMWPMTopologyInitializationRuntime(s) WeightRefreshRuntime(s) TotalColdRuntime(s)\n";
  dataStream << std::scientific << std::setprecision(15);

  for (const int distance : distances) {
    const RotatedDecoderInitializationTiming timing =
        MeasureRotatedDecoderInitialization(distance);
    ASSERT_GT(timing.localizedFaultLocations, 0U);
    ASSERT_GT(timing.faultEventCount, 0U);
    ASSERT_GT(timing.faultOutcomeCount, 0U);

    const double totalColdRuntime =
        timing.faultOutcomeGenerationSeconds + timing.coldTopologyInitializationSeconds;
    dataStream << timing.distance
               << " " << timing.localizedFaultLocations
               << " " << timing.faultEventCount
               << " " << timing.faultOutcomeCount
               << " " << timing.faultOutcomeGenerationSeconds
               << " " << timing.coldTopologyInitializationSeconds
               << " " << timing.warmTopologyInitializationSeconds
               << " " << timing.weightRefreshSeconds
               << " " << totalColdRuntime
               << "\n";
    dataStream.flush();

    if (verbose) {
      std::cout << "RotatedSurfaceCode d=" << timing.distance
                << " locations=" << timing.localizedFaultLocations
                << " faultEvents=" << timing.faultEventCount
                << " outcomes=" << timing.faultOutcomeCount
                << " faultGeneration=" << timing.faultOutcomeGenerationSeconds << " s"
                << " coldTopologyInit=" << timing.coldTopologyInitializationSeconds << " s"
                << " warmTopologyInit=" << timing.warmTopologyInitializationSeconds << " s"
                << " weightRefresh=" << timing.weightRefreshSeconds << " s"
                << "\n";
    }
  }
  dataStream.close();

  PlotCommandConfig plotConfig;
  plotConfig.plotExtension = "png";
  plotConfig.imageFilename =
      (vizDir / "Rotated_MWPM_Initialization_Runtime_vs_Distance.png").string();
  plotConfig.independentVariable = "Rotated Surface Code Distance";
  plotConfig.dependentVariable = "Runtime (s)";
  plotConfig.subtitle = "Circuit-level depolarizing memory fault outcomes and MWPM initialization";
  plotConfig.xLogScale = false;
  plotConfig.yLogScale = true;
  plotConfig.xLabelFormat = "%.0f";
  plotConfig.xTics = "3,2,9";
  plotConfig.plotFont = "Arial,32";
  plotConfig.plotSize = "3240,1440";
  plotConfig.dataFileInfo.emplace_back(
      dataFile.string(),
      "1:5",
      "Fault outcome generation",
      "#1F77B4",
      1);
  plotConfig.dataSeriesStyles[0] = "linespoints";
  plotConfig.dataFileInfo.emplace_back(
      dataFile.string(),
      "1:6",
      "Cold MWPM topology",
      "#D62728",
      2);
  plotConfig.dataSeriesStyles[1] = "linespoints";
  plotConfig.dataFileInfo.emplace_back(
      dataFile.string(),
      "1:7",
      "Warm MWPM topology",
      "#2CA02C",
      3);
  plotConfig.dataSeriesStyles[2] = "linespoints";
  plotConfig.dataFileInfo.emplace_back(
      dataFile.string(),
      "1:8",
      "Weight refresh",
      "#9467BD",
      4);
  plotConfig.dataSeriesStyles[3] = "linespoints";
  EXPECT_NO_THROW(ExecuteGnuplotCommand(BuildGnuplotCommand(plotConfig)));
}
