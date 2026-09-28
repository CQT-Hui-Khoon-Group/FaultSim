////////////////////////////////////////////////////////////
/// @file test_rotated_decoder_initialization_performance.cpp
/// @brief Timing benchmark for rotated-surface-code fault outcomes and decoder initialization.
///
/// Builds distance 3/5/7 rotated memory circuits, forces fresh single-fault
/// outcome generation, times MWPM initialization from those outcomes, and
/// writes a timing table plus plot under the performance results directory.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/ErrorCorrectionCodeBase.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Paths.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Simulation/Visualization/Visualization.hpp>

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iomanip>
#include <iostream>
#include <string>
#include <test_paths.hpp>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
#include <visualization_test_theme.hpp>

////////////////////////////////////////////////////////////
/// @brief Per-stage decoder initialization timings and workload sizes.
////////////////////////////////////////////////////////////
struct TestRotatedDecoderInitializationPerformanceRotatedDecoderInitializationTiming {
    ////////////////////////////////////////////////////////////
    /// @brief Rotated-code distance used for this benchmark.
    ////////////////////////////////////////////////////////////
    int distance = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Number of localized physical fault sites.
    ////////////////////////////////////////////////////////////
    std::size_t localizedFaultLocations = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Number of localized fault-event records.
    ////////////////////////////////////////////////////////////
    std::size_t faultEventCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Total number of conditional fault outcomes.
    ////////////////////////////////////////////////////////////
    std::size_t faultOutcomeCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Wall-clock seconds spent constructing fault outcomes.
    ////////////////////////////////////////////////////////////
    double faultOutcomeGenerationSeconds = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Wall-clock seconds for the first decoder initialization; an existing topology may be reused.
    ////////////////////////////////////////////////////////////
    double coldTopologyInitializationSeconds = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Wall-clock seconds for cached decoder-topology initialization.
    ////////////////////////////////////////////////////////////
    double warmTopologyInitializationSeconds = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Wall-clock seconds for the decoder weight refresh.
    ////////////////////////////////////////////////////////////
    double weightRefreshSeconds = 0.0;
};

////////////////////////////////////////////////////////////
/// @brief RAII resource/cache/logging scope for cold and warm initialization benchmarks.
////////////////////////////////////////////////////////////
class TestRotatedDecoderInitializationPerformanceScopedBenchmarkCacheRoot {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Save the resource/cache settings and select this scope's test directory.
    ///
    /// @param resourcesPath Isolated resource directory used by the fixture.
    ////////////////////////////////////////////////////////////
    explicit TestRotatedDecoderInitializationPerformanceScopedBenchmarkCacheRoot(
        const std::filesystem::path& resourcesPath)
        : priorResourcesPath(RESOURCES_PATH), priorResetCache(RESET_CACHE), priorLogging(LOGGING) {
      RESOURCES_PATH = resourcesPath;
      std::filesystem::create_directories(RESOURCES_PATH);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restore the saved resource/cache settings.
    ////////////////////////////////////////////////////////////
    ~TestRotatedDecoderInitializationPerformanceScopedBenchmarkCacheRoot() {
      RESET_CACHE = priorResetCache;
      LOGGING = priorLogging;
      RESOURCES_PATH = priorResourcesPath;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Disable copying of the scope guard to preserve single ownership of cleanup.
    ////////////////////////////////////////////////////////////
    TestRotatedDecoderInitializationPerformanceScopedBenchmarkCacheRoot(
        const TestRotatedDecoderInitializationPerformanceScopedBenchmarkCacheRoot&) = delete;

    ////////////////////////////////////////////////////////////
    /// @brief Disable assignment of the scope guard to preserve single ownership of cleanup.
    ////////////////////////////////////////////////////////////
    TestRotatedDecoderInitializationPerformanceScopedBenchmarkCacheRoot& operator=(
        const TestRotatedDecoderInitializationPerformanceScopedBenchmarkCacheRoot&) = delete;

    ////////////////////////////////////////////////////////////
    /// @brief Enable RESET_CACHE and suppress logging for a cold benchmark pass.
    ////////////////////////////////////////////////////////////
    void ForceColdFaultOutcomeCache() const {
      RESET_CACHE = true;
      LOGGING = Logging::NONE;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Disable RESET_CACHE and suppress logging for a warm benchmark pass.
    ////////////////////////////////////////////////////////////
    void UseWarmCaches() const {
      RESET_CACHE = false;
      LOGGING = Logging::NONE;
    }

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Resource root saved for restoration.
    ////////////////////////////////////////////////////////////
    std::filesystem::path priorResourcesPath;

    ////////////////////////////////////////////////////////////
    /// @brief Cache-reset flag saved for restoration.
    ////////////////////////////////////////////////////////////
    bool priorResetCache = false;

    ////////////////////////////////////////////////////////////
    /// @brief Logging level saved for restoration.
    ////////////////////////////////////////////////////////////
    Logging priorLogging = Logging::INFO;
};

////////////////////////////////////////////////////////////
/// @brief Convert the difference between two timestamps to seconds.
///
/// @param start Start timestamp.
/// @param end End timestamp.
/// @return Elapsed seconds from start to end.
////////////////////////////////////////////////////////////
static double TestRotatedDecoderInitializationPerformanceSecondsSince(
    const std::chrono::high_resolution_clock::time_point& start,
    const std::chrono::high_resolution_clock::time_point& end) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() / 1e9;
}

////////////////////////////////////////////////////////////
/// @brief Sum branch counts across fault events.
///
/// @param faultEvents Localized fault events and their conditional outcomes.
/// @return Total number of stored outcomes.
////////////////////////////////////////////////////////////
static std::size_t TestRotatedDecoderInitializationPerformanceCountFaultOutcomes(
    const std::vector<FaultEvent>& faultEvents) {
  std::size_t outcomeCount = 0;
  for (const FaultEvent& faultEvent : faultEvents) {
    outcomeCount += faultEvent.outcomes.size();
  }
  return outcomeCount;
}

////////////////////////////////////////////////////////////
/// @brief Build the memory circuit and preparation/readout maps for decoder timing.
///
/// @return Circuit-layout map and initialization-to-observable/circuit map.
////////////////////////////////////////////////////////////
static std::tuple<std::unordered_map<std::string, CircuitLayout>, std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>> TestRotatedDecoderInitializationPerformanceBuildRotatedMemoryBenchmarkCircuits() {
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

////////////////////////////////////////////////////////////
/// @brief Time fault-outcome retrieval, two decoder initializations, and weight refresh at one distance.
///
/// Requests fault-cache clearing, then disables clearing before decoder initialization.
/// Existing topology files are not explicitly removed, so the first initialization is not
/// guaranteed to be cold on a repeated run.
///
/// @param distance Code distance.
/// @return Timing record with event and outcome counts.
////////////////////////////////////////////////////////////
static TestRotatedDecoderInitializationPerformanceRotatedDecoderInitializationTiming TestRotatedDecoderInitializationPerformanceMeasureRotatedDecoderInitialization(
    const int distance) {
  constexpr double noiseParameter = 1e-3;
  const std::tuple<double, double, std::size_t> fixedNoiseRange{noiseParameter, noiseParameter, 1};
  const TestRotatedDecoderInitializationPerformanceScopedBenchmarkCacheRoot cacheRoot(
      std::filesystem::path("Testing") / "Resources" / "Performance" / "RotatedDecoderInitialization");
  const auto [circuitLayouts, initializationObservableConfigs] =
      TestRotatedDecoderInitializationPerformanceBuildRotatedMemoryBenchmarkCircuits();

  Encoding encoding("RotatedSurfaceCode(" + std::to_string(distance) + ")", "StabilizerState");
  Noise noise("Depolarizing[CircuitLevel]", fixedNoiseRange);
  encoding().Initialize(circuitLayouts, initializationObservableConfigs, noise, false, false, "StabilizerState");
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
  warmDecoding.RefreshDecoderWeights(encoding, noise, "RotatedMemoryDecoderInitializationBenchmark");
  const auto weightRefreshEnd = std::chrono::high_resolution_clock::now();

  TestRotatedDecoderInitializationPerformanceRotatedDecoderInitializationTiming timing;
  timing.distance = distance;
  timing.localizedFaultLocations = noise.localization().GetEncodedLocalizedSchedule().size();
  timing.faultEventCount = faultEvents.size();
  timing.faultOutcomeCount = TestRotatedDecoderInitializationPerformanceCountFaultOutcomes(faultEvents);
  timing.faultOutcomeGenerationSeconds =
      TestRotatedDecoderInitializationPerformanceSecondsSince(faultGenerationStart, faultGenerationEnd);
  timing.coldTopologyInitializationSeconds = TestRotatedDecoderInitializationPerformanceSecondsSince(
      coldTopologyInitializationStart, coldTopologyInitializationEnd);
  timing.warmTopologyInitializationSeconds = TestRotatedDecoderInitializationPerformanceSecondsSince(
      warmTopologyInitializationStart, warmTopologyInitializationEnd);
  timing.weightRefreshSeconds =
      TestRotatedDecoderInitializationPerformanceSecondsSince(weightRefreshStart, weightRefreshEnd);
  return timing;
}

////////////////////////////////////////////////////////////
/// @brief Benchmarks rotated fault-outcome generation and MWPM initialization.
////////////////////////////////////////////////////////////
TEST(DecodingPerformance, BenchmarkRotatedSurfaceCodeDecoderInitializationScaling) {
  ApplyTestPathRedirects();

  const bool verbose =
      ((std::getenv("FAULTSIM_TEST_DEBUG") != nullptr) || (std::getenv("FAULTSIM_PERF_VERBOSE") != nullptr));
  const std::vector<int> distances = {3, 5, 7};

  const std::filesystem::path dataDir = RESULTS_PATH / "CollatedData" / "Performance" / "Decoding";
  const std::filesystem::path vizDir = RESULTS_PATH / "Visualizations" / "Performance" / "Decoding";
  std::filesystem::create_directories(dataDir);
  std::filesystem::create_directories(vizDir);

  const std::filesystem::path dataFile = dataDir / "Rotated_MWPM_Initialization_Timing_Data.txt";
  std::ofstream dataStream(dataFile);
  ASSERT_TRUE(dataStream.is_open()) << "Failed to open benchmark output file: " << dataFile;
  dataStream << "# Distance LocalizedFaultLocations FaultEventCount FaultOutcomeCount "
             << "FaultOutcomeGenerationRuntime(s) ColdMWPMTopologyInitializationRuntime(s) "
             << "WarmMWPMTopologyInitializationRuntime(s) WeightRefreshRuntime(s) TotalColdRuntime(s)\n";
  dataStream << std::scientific << std::setprecision(15);

  for (const int distance : distances) {
    const TestRotatedDecoderInitializationPerformanceRotatedDecoderInitializationTiming timing =
        TestRotatedDecoderInitializationPerformanceMeasureRotatedDecoderInitialization(distance);
    ASSERT_GT(timing.localizedFaultLocations, 0U);
    ASSERT_GT(timing.faultEventCount, 0U);
    ASSERT_GT(timing.faultOutcomeCount, 0U);

    const double totalColdRuntime = timing.faultOutcomeGenerationSeconds + timing.coldTopologyInitializationSeconds;
    dataStream << timing.distance << " " << timing.localizedFaultLocations << " " << timing.faultEventCount << " "
               << timing.faultOutcomeCount << " " << timing.faultOutcomeGenerationSeconds << " "
               << timing.coldTopologyInitializationSeconds << " " << timing.warmTopologyInitializationSeconds << " "
               << timing.weightRefreshSeconds << " " << totalColdRuntime << "\n";
    dataStream.flush();

    if (verbose) {
      std::cout << "RotatedSurfaceCode d=" << timing.distance << " locations=" << timing.localizedFaultLocations
                << " faultEvents=" << timing.faultEventCount << " outcomes=" << timing.faultOutcomeCount
                << " faultGeneration=" << timing.faultOutcomeGenerationSeconds << " s"
                << " coldTopologyInit=" << timing.coldTopologyInitializationSeconds << " s"
                << " warmTopologyInit=" << timing.warmTopologyInitializationSeconds << " s"
                << " weightRefresh=" << timing.weightRefreshSeconds << " s"
                << "\n";
    }
  }
  dataStream.close();

  PlotCommandConfig plotConfig;

  plotConfig.darkMode = TEST_PLOT_DARK_MODE;
  plotConfig.plotExtension = "png";
  plotConfig.imageFilename = (vizDir / "Rotated_MWPM_Initialization_Runtime_vs_Distance.png").string();
  plotConfig.independentVariable = "Rotated Surface Code Distance";
  plotConfig.dependentVariable = "Runtime (s)";
  plotConfig.subtitle = "Circuit-level depolarizing memory fault outcomes and MWPM initialization";
  plotConfig.xLogScale = false;
  plotConfig.yLogScale = true;
  plotConfig.xLabelFormat = "%.0f";
  plotConfig.xTics = "3,2,9";
  plotConfig.plotFont = "Arial,32";
  plotConfig.plotSize = "3240,1440";
  plotConfig.dataFileInfo.emplace_back(dataFile.string(), "1:5", "Fault outcome generation", "#1F77B4", 1);
  plotConfig.dataSeriesStyles[0] = "linespoints";
  plotConfig.dataFileInfo.emplace_back(dataFile.string(), "1:6", "Cold MWPM topology", "#D62728", 2);
  plotConfig.dataSeriesStyles[1] = "linespoints";
  plotConfig.dataFileInfo.emplace_back(dataFile.string(), "1:7", "Warm MWPM topology", "#2CA02C", 3);
  plotConfig.dataSeriesStyles[2] = "linespoints";
  plotConfig.dataFileInfo.emplace_back(dataFile.string(), "1:8", "Weight refresh", "#9467BD", 4);
  plotConfig.dataSeriesStyles[3] = "linespoints";
  EXPECT_NO_THROW(ExecuteGnuplotCommand(BuildGnuplotCommand(plotConfig)));
}
