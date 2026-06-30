////////////////////////////////////////////////////////////
/// @file test_visualization_pipeline.cpp
/// @brief End-to-end visualization tests for direct-parameter entry points.
///
/// Exercises visualization entry points using direct function parameters, with outputs
/// under the configured `RESULTS_PATH`, and assert that gnuplot produced PNG artifacts.
///
/// **Requirements:** gnuplot on `PATH` (otherwise tests skip). Path globals stay under
/// `Testing/` via `ApplyTestPathRedirects()` (see `test_paths.hpp`).
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Simulation/Visualization/Visualization.hpp>
#include <test_paths.hpp>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

//////////////////////////////////////////////////////////////////////////////////////////////////
/// @namespace (anonymous)
/// @brief Implementation details for visualization pipeline tests.
///
/// Contains small helpers (gnuplot probe, artifact counting, quiet execution)
/// and the `VisualizationPipelineTest` fixture. Kept in an anonymous namespace to limit
/// linkage to this translation unit.
//////////////////////////////////////////////////////////////////////////////////////////////////

namespace {

constexpr const char* DEFAULT_PHYSICAL_METRIC = "ChannelInfidelity(WRST)";

//////////////////////////////////////////////////////////////////////////////////////////////////
/// @brief Returns whether a gnuplot executable is discoverable on this host.
///
/// Used to `GTEST_SKIP()` when plotting cannot run, so CI without gnuplot still passes.
///
/// @return True if `command -v gnuplot` succeeds (Unix/macOS); always false on other platforms.
//////////////////////////////////////////////////////////////////////////////////////////////////
bool GnuplotAvailable() {
#if defined(__unix__) || defined(__APPLE__)
  return std::system("command -v gnuplot >/dev/null 2>&1") == 0;
#else
  return false;
#endif
}

//////////////////////////////////////////////////////////////////////////////////////////////////
/// @brief Counts regular files ending in `.png` under @p root (recursive).
///
/// @param root Directory tree to scan (may be missing; then returns zero).
/// @return Number of PNG files found.
//////////////////////////////////////////////////////////////////////////////////////////////////
std::size_t CountPngUnder(const std::filesystem::path& root) {
  std::size_t n = 0;
  if (!std::filesystem::exists(root)) {
    return 0;
  }
  for (const auto& entry : std::filesystem::recursive_directory_iterator(root)) {
    if (entry.is_regular_file() && entry.path().extension() == ".png") {
      ++n;
    }
  }
  return n;
}

std::vector<std::filesystem::path> FilesWithExtensionUnder(
    const std::filesystem::path& root,
    const std::string& extension) {
  std::vector<std::filesystem::path> files;
  if (!std::filesystem::exists(root)) {
    return files;
  }
  for (const auto& entry : std::filesystem::recursive_directory_iterator(root)) {
    if (entry.is_regular_file() && entry.path().extension() == extension) {
      files.push_back(entry.path());
    }
  }
  return files;
}

std::string ReadTextFile(const std::filesystem::path& path) {
  std::ifstream in(path);
  std::stringstream buffer;
  buffer << in.rdbuf();
  return buffer.str();
}

void WriteChannelInfidelityFitData(
    const std::string& circuitConfig,
    double mean,
    const std::string& simulatorIdentifier = "StabilizerState") {
  const auto experimentPath = Experiment::GetExperimentPath(
      circuitConfig,
      "None",
      "Depolarizing",
      DEFAULT_PHYSICAL_METRIC,
      simulatorIdentifier,
      "NATIVE");
  const std::filesystem::path collatedDir = RESULTS_PATH / "CollatedData" / experimentPath;
  std::filesystem::create_directories(collatedDir);
  WriteData(
      collatedDir / "Fit_Data.txt",
      {{1e-3, 1e-2},
       {mean, mean + 0.01},
       {std::max(1e-6, mean - 0.01), mean},
       {mean + 0.02, mean + 0.03}});
}

void RemoveChannelInfidelityFitData(
    const std::string& circuitConfig,
    const std::string& simulatorIdentifier = "StabilizerState") {
  const auto experimentPath = Experiment::GetExperimentPath(
      circuitConfig,
      "None",
      "Depolarizing",
      DEFAULT_PHYSICAL_METRIC,
      simulatorIdentifier,
      "NATIVE");
  std::filesystem::remove_all(RESULTS_PATH / "CollatedData" / experimentPath);
}

TEST(VisualizationValidationTest, InvalidPhysicalSweepFactorFormsThrow) {
  ApplyTestPathRedirects();
  const std::filesystem::path testRoot =
      std::filesystem::temp_directory_path() / "FaultSimInvalidPhysicalSweepFactorViz";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);

  const auto WriteConfig = [&](const std::string& sweepFactor) {
    const std::filesystem::path configPath =
        testRoot / ("invalid_" + FilesystemPathSanitizer(sweepFactor) + ".ini");
    std::ofstream cfg(configPath);
    cfg
      << "[CodeInit]\n"
      << "CircuitLayouts = Memory(+X)\n"
      << "LogicalMetric = Infidelity\n"
      << "PhysicalMetric = ChannelInfidelity(WRST)\n"
      << "Encodings = None\n"
      << "Noises = Depolarizing\n"
      << "Decoders = NATIVE\n"
      << "Simulators = StabilizerState\n\n"
      << "[CodeSim]\n"
      << "BatchSize = 10\n"
      << "ConvergenceThreshold = 0.1\n"
      << "MinPhysicalMetric = 1e-3\n"
      << "MaxPhysicalMetric = 1e-2\n"
      << "Resolution = 2\n\n"
      << "[DataProcessing]\n"
      << "ConfidenceLevel = 99\n"
      << "MinLogicalView = 0.0\n"
      << "MaxLogicalView = 1.0\n"
      << "MetricAxisLogScale = false\n"
      << "SweptAxisLogScale = false\n"
      << "DisplayShadedUncertainty = false\n"
      << "SweepFactors = " << sweepFactor << "\n"
      << "PlotExtension = svg\n"
      << "Simulate = false\n"
      << "Collate = false\n"
      << "Visualize = true\n"
      << "ResultsDirectory = " << RESULTS_PATH.string() << "\n"
      << "DataDirectory = " << DATA_PATH.string() << "\n"
      << "LogsDirectory = " << (testRoot / "Logs").string() << "\n\n"
      << "[General]\n"
      << "Quiet = true\n"
      << "Verbose = false\n"
      << "QuickSimulation = true\n"
      << "Parallel = false\n";
    return configPath;
  };

  for (const std::string sweepFactor : {
           "ChannelInfidelity()",
           "ChannelInfidelity( WRST )",
           "FaultProbability(AVERAGE)"}) {
    const std::filesystem::path configPath = WriteConfig(sweepFactor);
    EXPECT_THROW(
        ([&] {
          std::vector<std::string> args = {"FaultSim", configPath.string()};
          std::vector<char*> argv;
          argv.reserve(args.size());
          for (auto& arg : args) {
            argv.push_back(arg.data());
          }
          Configurator cfg(argv.size(), argv.data());
          ApplyTestPathRedirects();
          Visualization(cfg);
        }()),
        std::invalid_argument) << sweepFactor;
  }
}

////////////////////////////////////////////////////////////
/// @class ScopedStreamSilencer
/// @brief RAII redirect of `std::cout` and `std::cerr` for quiet visualization pipeline runs.
///
/// Used so verbose visualization logging does not flood the test runner while PNG artifacts are generated.
////////////////////////////////////////////////////////////
class ScopedStreamSilencer {
public:
  ScopedStreamSilencer()
      : oldCout_(std::cout.rdbuf(coutSink_.rdbuf())),
        oldCerr_(std::cerr.rdbuf(cerrSink_.rdbuf())) {}

  ~ScopedStreamSilencer() {
    std::cout.rdbuf(oldCout_);
    std::cerr.rdbuf(oldCerr_);
  }

private:
  std::ostringstream coutSink_;
  std::ostringstream cerrSink_;
  std::streambuf* oldCout_;
  std::streambuf* oldCerr_;
};

class ScopedStreamCapture {
public:
  ScopedStreamCapture()
      : oldCout_(std::cout.rdbuf(coutSink_.rdbuf())),
        oldCerr_(std::cerr.rdbuf(cerrSink_.rdbuf())) {}

  ~ScopedStreamCapture() {
    std::cout.rdbuf(oldCout_);
    std::cerr.rdbuf(oldCerr_);
  }

  std::string Output() const {
    return coutSink_.str() + cerrSink_.str();
  }

private:
  std::ostringstream coutSink_;
  std::ostringstream cerrSink_;
  std::streambuf* oldCout_;
  std::streambuf* oldCerr_;
};

////////////////////////////////////////////////////////////
/// @brief Runs a visualization callback with `std::cout` and `std::cerr` silenced.
///
/// Installs `ScopedStreamSilencer` for the duration of `visualize`.
///
/// @param visualize Nullary callable that invokes the visualization entry point under test.
////////////////////////////////////////////////////////////
void RunVisualizationQuiet(const std::function<void()>& visualize) {
  ScopedStreamSilencer silence;
  visualize();
}

constexpr double MIN_CHANNEL_INFIDELITY = 1e-9;
constexpr double MAX_CHANNEL_INFIDELITY = 1e-1;
constexpr int DEFAULT_RESOLUTION = 9;
constexpr int REJECTION_RANGES_RESOLUTION = 3;
constexpr int DISTRIBUTION_RESOLUTION = 4;
const std::string PLOT_EXTENSION = "png";
const std::vector<std::string> DEFAULT_NOISES = {
    "Unitary(Z)", 
    "Unitary(7)",
    "Nonunitary(3|2)",
    "Nonunitary(4|3)",
    "NonunitaryWithFixedRatios(3|2)",
    "NonunitaryWithFixedRatios(4|3)",
    "AmplitudeDamping"};

///////////////////////////////////////////
/// @brief Google Test fixture for full `Visualization()` pipeline runs.
///
/// Writes artifacts to the configured results directory (typically `Results/` relative
/// to test working directory, e.g. `build/Results`).
/// Skips the suite if gnuplot is unavailable. `TearDown` restores path globals so other
/// translation units see consistent global state.
///
/// @note Tests intentionally do not delete generated plot/data artifacts.
///////////////////////////////////////////
class VisualizationPipelineTest : public ::testing::Test {
protected:
  ///////////////////////////////////////////
  /// @brief Prepares test environment for visualization runs.
  ///
  /// Skips with `GTEST_SKIP` when gnuplot is not on PATH.
  ///////////////////////////////////////////
  void SetUp() override {
    if (!GnuplotAvailable()) {
      GTEST_SKIP() << "gnuplot not found on PATH";
    }
    LOGGING = Logging::INFO;
    ApplyTestPathRedirects();
  }
};

}  // namespace

TEST_F(VisualizationPipelineTest, PhysicalDiagnosticProgressLabelsIncludeAverageMetric) {
  std::filesystem::remove_all(
      RESULTS_PATH / "Visualizations" / "ChannelStrength" /
      FilesystemPathSanitizer("ChannelInfidelity(AVG)"));

  std::string output;
  {
    ScopedStreamCapture capture;
    EXPECT_NO_THROW(VisualizeChannelStrength(
        {"Depolarizing"},
        1e-5,
        2e-5,
        2,
        "ChannelInfidelity(AVG)",
        PLOT_EXTENSION));
    output = capture.Output();
  }

  EXPECT_NE(
      output.find("Channel Strength | Average Channel Infidelity | Depolarizing"),
      std::string::npos);
  EXPECT_NE(
      output.find("Visualization | Channel Strength | Average Channel Infidelity"),
      std::string::npos);
}

TEST_F(VisualizationPipelineTest, PhysicalDiagnosticProgressLabelsIncludeWorstCaseMetric) {
  std::filesystem::remove_all(
      RESULTS_PATH / "Visualizations" / "FaultProbability" /
      FilesystemPathSanitizer("ChannelInfidelity(WRST)"));

  std::string output;
  {
    ScopedStreamCapture capture;
    EXPECT_NO_THROW(VisualizeFaultProbability(
        {"Depolarizing"},
        1e-5,
        2e-5,
        2,
        "ChannelInfidelity(WRST)",
        PLOT_EXTENSION));
    output = capture.Output();
  }

  EXPECT_NE(
      output.find("Fault Probability | Worst-Case Channel Infidelity | Depolarizing"),
      std::string::npos);
  EXPECT_NE(
      output.find("Visualization | Fault Probability | Worst-Case Channel Infidelity"),
      std::string::npos);
}

///////////////////////////////////////////
/// @brief `ChannelStrength` sweep: real channel strength vs infidelity curves.
///
/// Verifies: PNG outputs exist under `Visualizations/ChannelStrength/`.
///////////////////////////////////////////
TEST_F(VisualizationPipelineTest, ChannelStrength_RealChannel) {
  const std::filesystem::path resultsRoot = RESULTS_PATH;
  EXPECT_NO_THROW(RunVisualizationQuiet([] {
    VisualizeChannelStrength(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DEFAULT_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION);
  }));
  EXPECT_GE(CountPngUnder(resultsRoot / "Visualizations" / "ChannelStrength"), 1u);
}

///////////////////////////////////////////
/// @brief `FaultProbability` sweep: sampling-based non-identity mass vs channel infidelity.
///
/// Verifies: PNG outputs exist under `Visualizations/FaultProbability/`.
///////////////////////////////////////////
TEST_F(VisualizationPipelineTest, DISABLED_FaultProbability_RealChannel) {
  const std::filesystem::path resultsRoot = RESULTS_PATH;
  EXPECT_NO_THROW(RunVisualizationQuiet([] {
    VisualizeFaultProbability(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DEFAULT_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION);
  }));
  EXPECT_GE(CountPngUnder(resultsRoot / "Visualizations" / "FaultProbability"), 1u);
}

///////////////////////////////////////////
/// @brief `Negativity` sweep: exact-distribution negativity across mixed channels.
///
/// Uses the shared `DEFAULT_NOISES` set to verify nonunitary handling in a mixed-channel run.
/// Verifies: PNG outputs under `Visualizations/Negativity/`.
///////////////////////////////////////////
TEST_F(VisualizationPipelineTest, Negativity_NonunitaryChannel) {
  const std::filesystem::path resultsRoot = RESULTS_PATH;
  EXPECT_NO_THROW(RunVisualizationQuiet([&] {
    VisualizeNegativity(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DEFAULT_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION);
  }));
  EXPECT_GE(CountPngUnder(resultsRoot / "Visualizations" / "Negativity"), 1u);
}

///////////////////////////////////////////
/// @brief `ProxyNegativity` sweep: normalized negativity measure vs channel infidelity.
///
/// Uses the shared `DEFAULT_NOISES` set to verify nonunitary handling in a mixed-channel run.
/// Verifies: PNG outputs under `Visualizations/ProxyNegativity/`.
///////////////////////////////////////////
TEST_F(VisualizationPipelineTest, ProxyNegativity_NonunitaryChannel) {
  const std::filesystem::path resultsRoot = RESULTS_PATH;
  EXPECT_NO_THROW(RunVisualizationQuiet([&] {
    VisualizeProxyNegativity(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DEFAULT_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION,
        false);
  }));
  EXPECT_GE(CountPngUnder(resultsRoot / "Visualizations" / "ProxyNegativity"), 1u);
}

///////////////////////////////////////////
/// @brief `StratifiedTrialWeight` sweep: trial weights vs fault count from channel statistics.
///
/// Verifies: PNG outputs under `Visualizations/StratifiedTrialWeight/`.
///////////////////////////////////////////
TEST_F(VisualizationPipelineTest, StratifiedTrialWeight_RealChannel) {
  const std::filesystem::path resultsRoot = RESULTS_PATH;
  EXPECT_NO_THROW(RunVisualizationQuiet([] {
    VisualizeStratifiedTrialWeight(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DEFAULT_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION);
  }));
  EXPECT_GE(CountPngUnder(resultsRoot / "Visualizations" / "StratifiedTrialWeight"), 1u);
}

TEST_F(VisualizationPipelineTest, ChannelInfidelityCompositeCreatesComponentPlotsWithoutCombinedSideEffects) {
  const std::filesystem::path testRoot =
      std::filesystem::temp_directory_path() / "FaultSimChannelInfidelityCompositeViz";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);
  std::filesystem::remove_all(RESULTS_PATH / "Visualizations" / "ChannelInfidelity");

  const std::string compositeCircuit = "Memory(AVG)";
  const std::string explicitComponentCircuit = "Memory(+X)";
  WriteChannelInfidelityFitData(compositeCircuit, 0.10);
  WriteChannelInfidelityFitData(explicitComponentCircuit, 0.20);
  for (const auto& componentCircuit : Circuit::GetComponentCircuitConfigurations(compositeCircuit)) {
    WriteChannelInfidelityFitData(componentCircuit, componentCircuit == explicitComponentCircuit ? 0.20 : 0.80);
  }

  const std::filesystem::path configPath = testRoot / "channel_infidelity.ini";
  {
    std::ofstream cfg(configPath);
    ASSERT_TRUE(cfg.is_open());
    cfg
      << "[CodeInit]\n"
      << "CircuitLayouts = " << compositeCircuit << ", " << explicitComponentCircuit << "\n"
      << "LogicalMetric = Infidelity\n"
            << "PhysicalMetric = ChannelInfidelity(WRST)\n"
      << "Encodings = None\n"
      << "Noises = Depolarizing\n"
      << "Decoders = NATIVE\n"
      << "Simulators = StabilizerState\n\n"
      << "[CodeSim]\n"
      << "BatchSize = 10\n"
      << "ConvergenceThreshold = 0.1\n"
      << "MinPhysicalMetric = 1e-3\n"
      << "MaxPhysicalMetric = 1e-2\n"
      << "Resolution = 2\n\n"
      << "[DataProcessing]\n"
      << "ConfidenceLevel = 99\n"
      << "MinLogicalView = 0.0\n"
      << "MaxLogicalView = 1.0\n"
      << "MetricAxisLogScale = false\n"
      << "SweptAxisLogScale = false\n"
      << "DisplayShadedUncertainty = false\n"
      << "SweepFactors = ChannelInfidelity\n"
      << "PlotExtension = svg\n"
      << "Simulate = false\n"
      << "Collate = false\n"
      << "Visualize = true\n"
      << "ResultsDirectory = " << RESULTS_PATH.string() << "\n"
      << "DataDirectory = " << DATA_PATH.string() << "\n"
      << "LogsDirectory = " << (testRoot / "Logs").string() << "\n\n"
      << "[General]\n"
      << "Quiet = true\n"
      << "Verbose = false\n"
      << "QuickSimulation = true\n"
      << "Parallel = false\n";
  }

  std::vector<std::string> args = {"FaultSim", configPath.string()};
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  Configurator cfg(argv.size(), argv.data());
  ApplyTestPathRedirects();

  EXPECT_NO_THROW(RunVisualizationQuiet([&] {
    Visualization(cfg);
  }));

  const std::filesystem::path channelVizRoot =
      RESULTS_PATH / "Visualizations" / "ChannelInfidelity" / FilesystemPathSanitizer(DEFAULT_PHYSICAL_METRIC);
  const auto combinedFiles = FilesWithExtensionUnder(channelVizRoot, ".svg");
  std::vector<std::filesystem::path> combinedPlots;
  std::copy_if(combinedFiles.begin(), combinedFiles.end(), std::back_inserter(combinedPlots), [](const auto& path) {
    return path.filename().string().rfind("Combined_Plot_", 0) == 0;
  });
  ASSERT_EQ(combinedPlots.size(), 1u);

  const auto compositePlotDir = channelVizRoot / Experiment::GetExperimentPath(
      compositeCircuit,
      "None",
      "Depolarizing",
      DEFAULT_PHYSICAL_METRIC,
      "StabilizerState",
      "NATIVE");
  EXPECT_GE(FilesWithExtensionUnder(compositePlotDir, ".svg").size(), 1u);
  for (const auto& componentCircuit : Circuit::GetComponentCircuitConfigurations(compositeCircuit)) {
    const auto componentPlotDir = channelVizRoot / Experiment::GetExperimentPath(
        componentCircuit,
        "None",
        "Depolarizing",
        DEFAULT_PHYSICAL_METRIC,
        "StabilizerState",
        "NATIVE");
    EXPECT_GE(FilesWithExtensionUnder(componentPlotDir, ".svg").size(), 1u)
        << "missing component plot for " << componentCircuit;
  }

  const std::string combinedSvg = ReadTextFile(combinedPlots.front());
  EXPECT_NE(combinedSvg.find(compositeCircuit), std::string::npos);
  EXPECT_NE(combinedSvg.find(explicitComponentCircuit), std::string::npos);
  for (const std::string sideEffectOnlyComponent : {"Memory(-X)", "Memory(+Y)", "Memory(-Y)", "Memory(+Z)", "Memory(-Z)"}) {
    EXPECT_EQ(combinedSvg.find(sideEffectOnlyComponent), std::string::npos)
        << "side-effect component should not appear in combined plot legend";
  }
}

TEST_F(VisualizationPipelineTest, ChannelInfidelityAveragePlotUsesConfiguredPhysicalViewBounds) {
  const std::filesystem::path testRoot =
      std::filesystem::temp_directory_path() / "FaultSimChannelInfidelityAverageViewBoundsViz";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);
  std::filesystem::remove_all(RESULTS_PATH / "Visualizations" / "ChannelInfidelity");

  const std::string circuitConfig = "Memory(+X)";
  RemoveChannelInfidelityFitData(circuitConfig);
  WriteChannelInfidelityFitData(circuitConfig, 0.10);

  const std::filesystem::path configPath = testRoot / "channel_infidelity_avg_view.ini";
  {
    std::ofstream cfg(configPath);
    ASSERT_TRUE(cfg.is_open());
    cfg
      << "[CodeInit]\n"
      << "CircuitLayouts = " << circuitConfig << "\n"
      << "LogicalMetric = Infidelity\n"
      << "PhysicalMetric = ChannelInfidelity(WRST)\n"
      << "Encodings = None\n"
      << "Noises = Depolarizing\n"
      << "Decoders = NATIVE\n"
      << "Simulators = StabilizerState\n\n"
      << "[CodeSim]\n"
      << "BatchSize = 10\n"
      << "ConvergenceThreshold = 0.1\n"
      << "MinPhysicalMetric = 1e-3\n"
      << "MaxPhysicalMetric = 1e-2\n"
      << "Resolution = 2\n\n"
      << "[DataProcessing]\n"
      << "ConfidenceLevel = 99\n"
      << "MinLogicalView = 0.0\n"
      << "MaxLogicalView = 1.0\n"
      << "MinPhysicalView = 1e-5\n"
      << "MaxPhysicalView = 1e-3\n"
      << "MetricAxisLogScale = false\n"
      << "SweptAxisLogScale = true\n"
      << "DisplayShadedUncertainty = false\n"
      << "SweepFactors = ChannelInfidelity(AVG)\n"
      << "PlotExtension = svg\n"
      << "Simulate = false\n"
      << "Collate = false\n"
      << "Visualize = true\n"
      << "ResultsDirectory = " << RESULTS_PATH.string() << "\n"
      << "DataDirectory = " << DATA_PATH.string() << "\n"
      << "LogsDirectory = " << (testRoot / "Logs").string() << "\n\n"
      << "[General]\n"
      << "Quiet = true\n"
      << "Verbose = false\n"
      << "QuickSimulation = true\n"
      << "Parallel = false\n";
  }

  std::vector<std::string> args = {"FaultSim", configPath.string()};
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  Configurator cfg(argv.size(), argv.data());
  ApplyTestPathRedirects();

  EXPECT_NO_THROW(RunVisualizationQuiet([&] {
    Visualization(cfg);
  }));

  const std::filesystem::path channelVizRoot =
      RESULTS_PATH / "Visualizations" / "ChannelInfidelity" / FilesystemPathSanitizer("ChannelInfidelity(AVG)");
  const auto svgFiles = FilesWithExtensionUnder(channelVizRoot, ".svg");
  std::vector<std::filesystem::path> combinedPlots;
  std::copy_if(svgFiles.begin(), svgFiles.end(), std::back_inserter(combinedPlots), [](const auto& path) {
    return path.filename().string().rfind("Combined_Plot_", 0) == 0;
  });
  ASSERT_EQ(combinedPlots.size(), 1u);

  const std::string svg = ReadTextFile(combinedPlots.front());
  EXPECT_NE(svg.find("1.0e-05"), std::string::npos);
  EXPECT_NE(svg.find("1.0e-03"), std::string::npos);
}

TEST_F(VisualizationPipelineTest, ChannelInfidelitySingleSimulatorSubtitleIncludesSimulator) {
  const std::filesystem::path testRoot =
      std::filesystem::temp_directory_path() / "FaultSimChannelInfidelitySingleSimulatorViz";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);
  std::filesystem::remove_all(RESULTS_PATH / "Visualizations" / "ChannelInfidelity");

  const std::string circuitConfig = "Memory(+Z)";
  RemoveChannelInfidelityFitData(circuitConfig, "StabilizerState");
  WriteChannelInfidelityFitData(circuitConfig, 0.10, "StabilizerState");

  const std::filesystem::path configPath = testRoot / "channel_infidelity_single_simulator.ini";
  {
    std::ofstream cfg(configPath);
    ASSERT_TRUE(cfg.is_open());
    cfg
      << "[CodeInit]\n"
      << "CircuitLayouts = " << circuitConfig << "\n"
      << "LogicalMetric = Infidelity\n"
            << "PhysicalMetric = ChannelInfidelity(WRST)\n"
      << "Encodings = None\n"
      << "Noises = Depolarizing\n"
      << "Decoders = NATIVE\n"
      << "Simulators = StabilizerState\n\n"
      << "[CodeSim]\n"
      << "BatchSize = 10\n"
      << "ConvergenceThreshold = 0.1\n"
      << "MinPhysicalMetric = 1e-3\n"
      << "MaxPhysicalMetric = 1e-2\n"
      << "Resolution = 2\n\n"
      << "[DataProcessing]\n"
      << "ConfidenceLevel = 99\n"
      << "MinLogicalView = 0.0\n"
      << "MaxLogicalView = 1.0\n"
      << "MetricAxisLogScale = false\n"
      << "SweptAxisLogScale = false\n"
      << "DisplayShadedUncertainty = false\n"
      << "SweepFactors = ChannelInfidelity\n"
      << "PlotExtension = svg\n"
      << "Simulate = false\n"
      << "Collate = false\n"
      << "Visualize = true\n"
      << "ResultsDirectory = " << RESULTS_PATH.string() << "\n"
      << "DataDirectory = " << DATA_PATH.string() << "\n"
      << "LogsDirectory = " << (testRoot / "Logs").string() << "\n\n"
      << "[General]\n"
      << "Quiet = true\n"
      << "Verbose = false\n"
      << "QuickSimulation = true\n"
      << "Parallel = false\n";
  }

  std::vector<std::string> args = {"FaultSim", configPath.string()};
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  Configurator cfg(argv.size(), argv.data());
  ApplyTestPathRedirects();

  EXPECT_NO_THROW(RunVisualizationQuiet([&] {
    Visualization(cfg);
  }));

  const std::filesystem::path channelVizRoot =
      RESULTS_PATH / "Visualizations" / "ChannelInfidelity" / FilesystemPathSanitizer(DEFAULT_PHYSICAL_METRIC);
  const auto svgFiles = FilesWithExtensionUnder(channelVizRoot, ".svg");
  std::vector<std::filesystem::path> combinedPlots;
  std::copy_if(svgFiles.begin(), svgFiles.end(), std::back_inserter(combinedPlots), [](const auto& path) {
    return path.filename().string().rfind("Combined_Plot_", 0) == 0;
  });
  ASSERT_EQ(combinedPlots.size(), 1u);
  const std::string combinedSvg = ReadTextFile(combinedPlots.front());
  EXPECT_NE(combinedSvg.find("Simulator: StabilizerState"), std::string::npos);
}

TEST_F(VisualizationPipelineTest, ChannelInfidelityMissingSimulatorPrintsOneSummaryAndNoEmptyDirectory) {
  const std::filesystem::path testRoot =
      std::filesystem::temp_directory_path() / "FaultSimChannelInfidelityMissingSimulatorViz";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);
  std::filesystem::remove_all(RESULTS_PATH / "Visualizations" / "ChannelInfidelity");

  const std::string circuitConfig = "Memory(+Z)";
  RemoveChannelInfidelityFitData(circuitConfig, "StateVector");
  RemoveChannelInfidelityFitData(circuitConfig, "DensityMatrix");
  WriteChannelInfidelityFitData(circuitConfig, 0.10, "StateVector");

  const std::filesystem::path configPath = testRoot / "channel_infidelity_missing_simulator.ini";
  {
    std::ofstream cfg(configPath);
    ASSERT_TRUE(cfg.is_open());
    cfg
      << "[CodeInit]\n"
      << "CircuitLayouts = " << circuitConfig << "\n"
      << "LogicalMetric = Infidelity\n"
            << "PhysicalMetric = ChannelInfidelity(WRST)\n"
      << "Encodings = None\n"
      << "Noises = Depolarizing\n"
      << "Decoders = NATIVE\n"
      << "Simulators = StateVector, DensityMatrix\n\n"
      << "[CodeSim]\n"
      << "BatchSize = 10\n"
      << "ConvergenceThreshold = 0.1\n"
      << "MinPhysicalMetric = 1e-3\n"
      << "MaxPhysicalMetric = 1e-2\n"
      << "Resolution = 2\n\n"
      << "[DataProcessing]\n"
      << "ConfidenceLevel = 99\n"
      << "MinLogicalView = 0.0\n"
      << "MaxLogicalView = 1.0\n"
      << "MetricAxisLogScale = false\n"
      << "SweptAxisLogScale = false\n"
      << "DisplayShadedUncertainty = false\n"
      << "SweepFactors = ChannelInfidelity\n"
      << "PlotExtension = svg\n"
      << "Simulate = false\n"
      << "Collate = false\n"
      << "Visualize = true\n"
      << "ResultsDirectory = " << RESULTS_PATH.string() << "\n"
      << "DataDirectory = " << DATA_PATH.string() << "\n"
      << "LogsDirectory = " << (testRoot / "Logs").string() << "\n\n"
      << "[General]\n"
      << "Quiet = false\n"
      << "Verbose = false\n"
      << "QuickSimulation = true\n"
      << "Parallel = false\n";
  }

  std::vector<std::string> args = {"FaultSim", configPath.string()};
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  Configurator cfg(argv.size(), argv.data());
  ApplyTestPathRedirects();

  std::string output;
  {
    ScopedStreamCapture capture;
    EXPECT_NO_THROW(Visualization(cfg));
    output = capture.Output();
  }

  EXPECT_EQ(output.find("Visualization: skipping missing collated data"), std::string::npos);
  EXPECT_NE(
      output.find("Visualization skipped 1 ChannelInfidelity plot terms (1 missing, 0 malformed)."),
      std::string::npos) << output;

  const std::filesystem::path channelVizRoot =
      RESULTS_PATH / "Visualizations" / "ChannelInfidelity" / FilesystemPathSanitizer(DEFAULT_PHYSICAL_METRIC);
  const auto validPlotDir = channelVizRoot / Experiment::GetExperimentPath(
      circuitConfig,
      "None",
      "Depolarizing",
      DEFAULT_PHYSICAL_METRIC,
      "StateVector",
      "NATIVE");
  const auto missingPlotDir = channelVizRoot / Experiment::GetExperimentPath(
      circuitConfig,
      "None",
      "Depolarizing",
      DEFAULT_PHYSICAL_METRIC,
      "DensityMatrix",
      "NATIVE");
  EXPECT_TRUE(std::filesystem::exists(validPlotDir));
  EXPECT_FALSE(std::filesystem::exists(missingPlotDir));

  const auto svgFiles = FilesWithExtensionUnder(channelVizRoot, ".svg");
  std::vector<std::filesystem::path> combinedPlots;
  std::copy_if(svgFiles.begin(), svgFiles.end(), std::back_inserter(combinedPlots), [](const auto& path) {
    return path.filename().string().rfind("Combined_Plot_", 0) == 0;
  });
  ASSERT_EQ(combinedPlots.size(), 1u);
  const std::string combinedSvg = ReadTextFile(combinedPlots.front());
  EXPECT_NE(combinedSvg.find("Simulator: StateVector"), std::string::npos);
}

///////////////////////////////////////////
/// @brief `RejectionRanges` sweep: localization rejection bars vs reference infidelities.
///
/// Relies on base INI noise `Depolarizing[CircuitLevel]` (`Uniform` is not a registered
/// localization in `Localization.cpp`). Uses resolution 3 to reduce work when caches are cold.
/// Verifies: PNG outputs under `Visualizations/RejectionRanges/`.
///////////////////////////////////////////
TEST_F(VisualizationPipelineTest, DISABLED_RejectionRanges_RealChannel) {
  const std::filesystem::path resultsRoot = RESULTS_PATH;
  EXPECT_NO_THROW(RunVisualizationQuiet([&] {
    VisualizeRejectionRanges(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        REJECTION_RANGES_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION);
  }));
  EXPECT_GE(CountPngUnder(resultsRoot / "Visualizations" / "RejectionRanges"), 1u);
}

///////////////////////////////////////////
/// @brief `SamplingDistribution` and `ExactDistribution` sweeps (normalized and full).
///
/// Drives both distribution types via two `-sf` entries; uses resolution 4 to limit slice
/// count. Verifies: at least two PNGs under `Visualizations/` (multiple subfolders).
///////////////////////////////////////////
TEST_F(VisualizationPipelineTest, DISABLED_SamplingAndExactDistributions_RealChannel) {
  const std::filesystem::path resultsRoot = RESULTS_PATH;
  EXPECT_NO_THROW(RunVisualizationQuiet([&] {
    VisualizeDistributions(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DISTRIBUTION_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION,
        "SamplingDistribution",
        true);
    VisualizeDistributions(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DISTRIBUTION_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION,
        "SamplingDistribution",
        false);
    VisualizeDistributions(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DISTRIBUTION_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION,
        "ExactDistribution",
        true);
    VisualizeDistributions(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DISTRIBUTION_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION,
        "ExactDistribution",
        false);
  }));
  EXPECT_GE(CountPngUnder(resultsRoot / "Visualizations"), 2u);
}

TEST_F(VisualizationPipelineTest, FaultCountSweep_OverlayPlotPipeline) {
  const std::filesystem::path testRoot = std::filesystem::temp_directory_path() / "FaultSimFaultCountVizPipeline";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);

  const std::filesystem::path configPath = testRoot / "faultcount.ini";
  const std::filesystem::path resultDir = RESULTS_PATH;
  const std::filesystem::path dataDir = DATA_PATH;
  const std::filesystem::path logsDir = testRoot / "Logs";
  {
    std::ofstream cfg(configPath);
    ASSERT_TRUE(cfg.is_open());
    cfg
      << "[CodeInit]\n"
      << "CircuitLayouts = Random(Uniform|3|2|17|1)\n"
      << "LogicalMetric = Infidelity\n"
            << "PhysicalMetric = ChannelInfidelity(WRST)\n"
      << "Encodings = None\n"
      << "Noises = Depolarizing\n"
      << "Decoders = NATIVE\n\n"
      << "[CodeSim]\n"
      << "BatchSize = 10\n"
      << "ConvergenceThreshold = 0.1\n"
      << "MinPhysicalMetric = 1e-3\n"
      << "MaxPhysicalMetric = 1e-3\n"
      << "Resolution = 1\n\n"
      << "[DataProcessing]\n"
      << "ConfidenceLevel = 99\n"
      << "MinLogicalView = 0.0\n"
      << "MaxLogicalView = 1.0\n"
      << "MetricAxisLogScale = false\n"
      << "SweptAxisLogScale = false\n"
      << "DisplayShadedUncertainty = false\n"
      << "SweepFactors = FaultCount(1:2)\n"
      << "PlotExtension = png\n"
      << "Simulate = false\n"
      << "Collate = false\n"
      << "Visualize = true\n"
      << "ResultsDirectory = " << resultDir.string() << "\n"
      << "DataDirectory = " << dataDir.string() << "\n"
      << "LogsDirectory = " << logsDir.string() << "\n\n"
      << "[General]\n"
      << "Quiet = true\n"
      << "Verbose = false\n"
      << "QuickSimulation = true\n"
      << "Parallel = false\n";
  }

  std::vector<std::string> args = {"FaultSim", configPath.string()};
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  Configurator cfg(argv.size(), argv.data());
  ApplyTestPathRedirects();

  const auto experimentPath = Experiment::GetExperimentPath(
      "Random(Uniform|3|2|17|1)",
      "None",
      "Depolarizing",
      DEFAULT_PHYSICAL_METRIC,
      "StabilizerState",
      "NATIVE");
  const std::filesystem::path collatedDir =
      RESULTS_PATH / "CollatedData" / experimentPath / ToScientificString(1e-3);
  std::filesystem::create_directories(collatedDir);
  WriteData(
      collatedDir / "NIS_Data_Real.txt",
      {{1.0, 2.0, 3.0},
       {0.95, 0.90, 0.80},
       {0.001, 0.002, 0.003},
       {0.93, 0.88, 0.78},
       {0.97, 0.92, 0.82}});
  WriteData(
      collatedDir / "NIS_Data_Fit.txt",
      {{1.0, 2.0, 3.0, 4.0},
       {0.95, 0.91, 0.84, 0.79},
       {0.001, 0.002, 0.002, 0.003},
       {0.93, 0.89, 0.82, 0.77},
       {0.97, 0.93, 0.86, 0.81}});

  const std::filesystem::path resultsRoot = RESULTS_PATH;
  EXPECT_NO_THROW(RunVisualizationQuiet([&] {
    Visualization(cfg);
  }));
  EXPECT_GE(CountPngUnder(resultsRoot / "Visualizations" / "FaultCount"), 1u);

  const std::filesystem::path faultCountPlotDir =
      resultsRoot / "Visualizations" / "FaultCount" / experimentPath / ToScientificString(1e-3);
  const std::string safeCircuit = SanitizeFilenameToken("Random(Uniform|3|2|17|1)");
  const std::filesystem::path fitExpectationFile =
      faultCountPlotDir / (safeCircuit + "_NIS_FitExpectation.txt");
  const std::filesystem::path exactExpectationFile =
      faultCountPlotDir / (safeCircuit + "_NIS_ExactExpectation.txt");
  const std::filesystem::path probabilityPlotDataFile =
      faultCountPlotDir / (safeCircuit + "_FaultProbability_PlotData.txt");

  ASSERT_TRUE(std::filesystem::exists(fitExpectationFile));
  const auto fitExpectationData = ReadData(fitExpectationFile);
  ASSERT_GE(fitExpectationData.size(), 4u);
  ASSERT_EQ(fitExpectationData[0].size(), 4u);
  EXPECT_DOUBLE_EQ(fitExpectationData[0][0], 1.0);
  EXPECT_DOUBLE_EQ(fitExpectationData[0][1], 2.0);
  EXPECT_DOUBLE_EQ(fitExpectationData[0][2], 3.0);
  EXPECT_DOUBLE_EQ(fitExpectationData[0][3], 4.0);

  ASSERT_TRUE(std::filesystem::exists(exactExpectationFile));
  const auto exactExpectationData = ReadData(exactExpectationFile);
  ASSERT_GE(exactExpectationData.size(), 4u);
  ASSERT_EQ(exactExpectationData[0].size(), 2u);
  EXPECT_DOUBLE_EQ(exactExpectationData[0][0], 1.0);
  EXPECT_DOUBLE_EQ(exactExpectationData[0][1], 2.0);

  ASSERT_TRUE(std::filesystem::exists(probabilityPlotDataFile));
  const auto probabilityPlotData = ReadData(probabilityPlotDataFile);
  ASSERT_GE(probabilityPlotData.size(), 2u);
  ASSERT_EQ(probabilityPlotData[0].size(), 2u);
  EXPECT_DOUBLE_EQ(probabilityPlotData[0][0], 1.0);
  EXPECT_DOUBLE_EQ(probabilityPlotData[0][1], 2.0);
}
