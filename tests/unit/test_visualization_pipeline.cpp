////////////////////////////////////////////////////////////
/// @file test_visualization_pipeline.cpp
/// @brief Visualization entry-point tests using parameter calls and configuration fixtures.
///
/// Checks metric conversion, generated data, labels, and PNG/SVG artifacts under
/// the configured `RESULTS_PATH`. No simulation is needed for the synthetic result fixtures.
///
/// Plotting fixture tests skip when gnuplot is absent from `PATH`; identifier validation
/// does not require it. `ApplyTestPathRedirects()` restores test output roots after parsing.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <visualization_test_theme.hpp>
#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Simulation/Visualization/Visualization.hpp>
#include <test_paths.hpp>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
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

////////////////////////////////////////////////////////////
/// @brief Worst-case channel-infidelity metric used by this fixture.
////////////////////////////////////////////////////////////
constexpr const char* DEFAULT_PHYSICAL_METRIC = "ChannelInfidelity(WRST)";

////////////////////////////////////////////////////////////
/// @brief Inspect IEEE-754 exponent bits without relying on floating-point finiteness optimizations.
///
/// @param value Value to classify.
/// @return True for finite doubles.
////////////////////////////////////////////////////////////
bool IsIeeeFinite(double value) {
  const std::uint64_t bits = std::bit_cast<std::uint64_t>(value);
  return (bits & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

////////////////////////////////////////////////////////////
/// @brief Inspect IEEE-754 exponent and mantissa bits for NaN.
///
/// @param value Value to classify.
/// @return True for a NaN bit pattern.
////////////////////////////////////////////////////////////
bool IsIeeeNan(double value) {
  const std::uint64_t bits = std::bit_cast<std::uint64_t>(value);
  return (bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL &&
         (bits & 0x000fffffffffffffULL) != 0;
}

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

////////////////////////////////////////////////////////////
/// @brief Find regular files recursively beneath a test output root.
///
/// @param root Root directory to search.
/// @param extension Required filename extension, including its leading dot.
/// @return Matching paths in traversal order; empty if the root does not exist.
////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Read a text fixture into a string.
///
/// @param path Filesystem path to inspect.
/// @return Stream contents; an unreadable stream yields no extracted text.
////////////////////////////////////////////////////////////
std::string ReadTextFile(const std::filesystem::path& path) {
  std::ifstream in(path);
  std::stringstream buffer;
  buffer << in.rdbuf();
  return buffer.str();
}

////////////////////////////////////////////////////////////
/// @brief Write a two-point fitted-curve fixture under the selected experiment result path.
///
/// @param circuitConfig Circuit configuration identifier.
/// @param mean Mean at the first point; the second point uses mean + 0.01.
/// @param simulatorIdentifier Simulator backend identifier.
/// @param noisePlacement Before/after placement used in the fixture's cache identity.
////////////////////////////////////////////////////////////
void WriteChannelInfidelityFitData(
    const std::string& circuitConfig,
    double mean,
    const std::string& simulatorIdentifier = "StabilizerState",
    NoisePlacement noisePlacement = NoisePlacement::after) {
  const auto experimentPath = Experiment::GetExperimentPath(
      circuitConfig,
      "None",
      "Depolarizing",
      DEFAULT_PHYSICAL_METRIC,
      simulatorIdentifier,
      "NATIVE",
      noisePlacement);
  const std::filesystem::path collatedDir = RESULTS_PATH / "CollatedData" / experimentPath;
  std::filesystem::create_directories(collatedDir);
  const std::vector<std::vector<double>> fitData = {
      {1e-3, 1e-2},
      {mean, mean + 0.01},
      {1e-4, 1e-4},
      {std::max(1e-6, mean - 0.01), mean},
      {mean + 0.02, mean + 0.03}};
  WriteData(collatedDir / "Fit_Data.txt", fitData);
  if (simulatorIdentifier == "StabilizerState") {
    WriteData(collatedDir / "NIS_Fit_Data.txt", fitData);
  }
}

////////////////////////////////////////////////////////////
/// @brief Remove the selected experiment's collated fixture directory.
///
/// @param circuitConfig Circuit configuration identifier.
/// @param simulatorIdentifier Simulator backend identifier.
/// @param noisePlacement Before/after placement used in the fixture's cache identity.
////////////////////////////////////////////////////////////
void RemoveChannelInfidelityFitData(
    const std::string& circuitConfig,
    const std::string& simulatorIdentifier = "StabilizerState",
    NoisePlacement noisePlacement = NoisePlacement::after) {
  const auto experimentPath = Experiment::GetExperimentPath(
      circuitConfig,
      "None",
      "Depolarizing",
      DEFAULT_PHYSICAL_METRIC,
      simulatorIdentifier,
      "NATIVE",
      noisePlacement);
  std::filesystem::remove_all(RESULTS_PATH / "CollatedData" / experimentPath);
}

////////////////////////////////////////////////////////////
/// @brief Verify invalid physical sweep factor forms throw.
////////////////////////////////////////////////////////////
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
      << "CircuitLayouts = Random(Brickwork|2|2|2)\n"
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
      << "[DataProcessing]\nDarkMode = True\n"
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
  ////////////////////////////////////////////////////////////
  /// @brief Redirect stdout and stderr into this scope's capture buffers.
  ////////////////////////////////////////////////////////////
  ScopedStreamSilencer()
      : oldCout_(std::cout.rdbuf(coutSink_.rdbuf())),
        oldCerr_(std::cerr.rdbuf(cerrSink_.rdbuf())) {}

  ////////////////////////////////////////////////////////////
  /// @brief Restore the original stdout and stderr stream buffers.
  ////////////////////////////////////////////////////////////
  ~ScopedStreamSilencer() {
    std::cout.rdbuf(oldCout_);
    std::cerr.rdbuf(oldCerr_);
  }

private:
  ////////////////////////////////////////////////////////////
  /// @brief Buffer receiving redirected standard output.
  ////////////////////////////////////////////////////////////
  std::ostringstream coutSink_;
  ////////////////////////////////////////////////////////////
  /// @brief Buffer receiving redirected standard error.
  ////////////////////////////////////////////////////////////
  std::ostringstream cerrSink_;
  ////////////////////////////////////////////////////////////
  /// @brief Original standard-output stream buffer, restored at scope exit.
  ////////////////////////////////////////////////////////////
  std::streambuf* oldCout_;
  ////////////////////////////////////////////////////////////
  /// @brief Original standard-error stream buffer, restored at scope exit.
  ////////////////////////////////////////////////////////////
  std::streambuf* oldCerr_;
};

////////////////////////////////////////////////////////////
/// @brief RAII capture of stdout and stderr with restoration on destruction.
////////////////////////////////////////////////////////////
class ScopedStreamCapture {
public:
  ////////////////////////////////////////////////////////////
  /// @brief Redirect stdout and stderr into this scope's capture buffers.
  ////////////////////////////////////////////////////////////
  ScopedStreamCapture()
      : oldCout_(std::cout.rdbuf(coutSink_.rdbuf())),
        oldCerr_(std::cerr.rdbuf(cerrSink_.rdbuf())) {}

  ////////////////////////////////////////////////////////////
  /// @brief Restore the original stdout and stderr stream buffers.
  ////////////////////////////////////////////////////////////
  ~ScopedStreamCapture() {
    std::cout.rdbuf(oldCout_);
    std::cerr.rdbuf(oldCerr_);
  }

  ////////////////////////////////////////////////////////////
  /// @brief Concatenate the captured stdout and stderr buffers.
  ///
  /// @return Stdout text followed by stderr text, not chronological interleaving.
  ////////////////////////////////////////////////////////////
  std::string Output() const {
    return coutSink_.str() + cerrSink_.str();
  }

private:
  ////////////////////////////////////////////////////////////
  /// @brief Buffer receiving redirected standard output.
  ////////////////////////////////////////////////////////////
  std::ostringstream coutSink_;
  ////////////////////////////////////////////////////////////
  /// @brief Buffer receiving redirected standard error.
  ////////////////////////////////////////////////////////////
  std::ostringstream cerrSink_;
  ////////////////////////////////////////////////////////////
  /// @brief Original standard-output stream buffer, restored at scope exit.
  ////////////////////////////////////////////////////////////
  std::streambuf* oldCout_;
  ////////////////////////////////////////////////////////////
  /// @brief Original standard-error stream buffer, restored at scope exit.
  ////////////////////////////////////////////////////////////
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

////////////////////////////////////////////////////////////
/// @brief Lower physical-metric bound for plotting fixtures.
////////////////////////////////////////////////////////////
constexpr double MIN_CHANNEL_INFIDELITY = 1e-9;
////////////////////////////////////////////////////////////
/// @brief Upper physical-metric bound for plotting fixtures.
////////////////////////////////////////////////////////////
constexpr double MAX_CHANNEL_INFIDELITY = 1e-1;
////////////////////////////////////////////////////////////
/// @brief Default number of physical-metric points in plotting tests.
////////////////////////////////////////////////////////////
constexpr int DEFAULT_RESOLUTION = 9;
////////////////////////////////////////////////////////////
/// @brief Number of diagnostic rejection-range grid points.
////////////////////////////////////////////////////////////
constexpr int REJECTION_RANGES_RESOLUTION = 3;
////////////////////////////////////////////////////////////
/// @brief Number of distribution-sweep grid points.
////////////////////////////////////////////////////////////
constexpr int DISTRIBUTION_RESOLUTION = 4;
////////////////////////////////////////////////////////////
/// @brief Image format requested by the plotting fixtures.
////////////////////////////////////////////////////////////
const std::string PLOT_EXTENSION = "png";
////////////////////////////////////////////////////////////
/// @brief Noise identifiers exercised by the default visualization workload.
////////////////////////////////////////////////////////////
const std::vector<std::string> DEFAULT_NOISES = {
    "Unitary(Z)",
    "NonunitaryWithFixedRatios(3|2)",
    "NonunitaryWithFixedRatios(4|3)",
    "AmplitudeDamping"};

///////////////////////////////////////////
/// @brief Google Test fixture for full `Visualization()` pipeline runs.
///
/// Setup redirects paths to the test roots and sets informational logging.
/// Each fixture test skips if gnuplot is unavailable. There is no fixture teardown;
/// individual tests perform any additional cleanup or path redirection they require.
///
/// @note Many tests retain generated artifacts; others remove their own output trees.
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

////////////////////////////////////////////////////////////
/// @brief Verify physical metric conversion accepts equivalent active mappings.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, PhysicalMetricConversionAcceptsEquivalentActiveMappings) {
  const std::tuple<double, double, std::size_t> noiseRange = {1e-5, 1e-1, 5};
  Noise noise(
      "Depolarizing[GateLevel(1|1|0.5)]",
      noiseRange,
      "ChannelInfidelity(WRST)");
  Encoding encoding("None");
  const CircuitLayout layout = {
      {{"H", {{0}}}, {"CNOT", {{1}, {2}}}}
  };
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {"MetricConversionCircuit", layout}
  };
  const std::unordered_map<
      PauliEigenstate,
      std::vector<std::pair<PauliOperator, std::string>>> initObs = {
      {PauliEigenstate{},
       {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}, {{2}, 'Z'}}},
         "MetricConversionCircuit"}}}
  };
  encoding().Initialize(
      circuitLayouts,
      initObs,
      noise,
      false,
      false);
  noise.localization().Initialize(
      encoding,
      noise);

  const auto& schedule =
      noise.localization().GetEncodedLocalizedSchedule();
  const auto& multipliers =
      noise.localization().GetEncodedLocalizedMultipliers();
  ASSERT_EQ(schedule.size(), 2u);
  ASSERT_EQ(multipliers.size(), 2u);

  const double convertedValue =
      ConvertChannelPhysicalMetricValue(
          noise,
          1e-3,
          "ChannelInfidelity(WRST)",
          "ChannelInfidelity(AVG)");
  const double reverseConvertedValue =
      ConvertChannelPhysicalMetricValue(
          noise,
          1e-3,
          "ChannelInfidelity(AVG)",
          "ChannelInfidelity(WRST)");

  EXPECT_TRUE(IsIeeeFinite(convertedValue));
  EXPECT_TRUE(IsIeeeFinite(reverseConvertedValue));

  std::vector<double> configuredEquivalentValues;
  std::vector<double> reverseConfiguredEquivalentValues;
  configuredEquivalentValues.reserve(schedule.size());
  reverseConfiguredEquivalentValues.reserve(schedule.size());
  for (std::size_t index = 0; index < schedule.size(); ++index) {
    const auto& [location, channelIndex] = schedule[index];
    const std::size_t numQubits =
        location.qubits.size() == 2 &&
                TWO_QUBIT_OPERATIONS.contains(location.operationType)
            ? 2
            : 1;
    const double multiplier = multipliers[index];
    const auto krausOperators = noise.GetChannel(channelIndex)()
                                    .GetKrausOperators(
                                        multiplier * 1e-3,
                                        numQubits);
    configuredEquivalentValues.push_back(
        CalculateAverageChannelInfidelity(krausOperators) / multiplier);
    reverseConfiguredEquivalentValues.push_back(
        noise.GetChannel(channelIndex)().ResolveChannelInfidelity(
            multiplier * 1e-3,
            numQubits,
            "ChannelInfidelity(AVG)") / multiplier);
  }

  EXPECT_NEAR(
      configuredEquivalentValues[0],
      configuredEquivalentValues[1],
      1e-10);
  EXPECT_NEAR(convertedValue, configuredEquivalentValues[0], 1e-10);
  EXPECT_NEAR(
      reverseConfiguredEquivalentValues[0],
      reverseConfiguredEquivalentValues[1],
      1e-10);
  EXPECT_NEAR(
      reverseConvertedValue,
      reverseConfiguredEquivalentValues[0],
      1e-10);
}

////////////////////////////////////////////////////////////
/// @brief Verify physical metric conversion rejects different active mappings.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, PhysicalMetricConversionRejectsDifferentActiveMappings) {
  const std::string noiseFilename =
      "test_visualization_metric_conversion_mismatch.json";
  WriteTestNoiseConfigFile(
      noiseFilename,
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    {
      "gateType": "H",
      "channel": "Depolarizing(X:1|Y:1|Z:1)",
      "channelInfidelity": 1.0
    },
    {
      "gateType": "X",
      "channel": "AmplitudeDamping",
      "channelInfidelity": 1.0
    }
  ]
})json");

  const std::tuple<double, double, std::size_t> noiseRange = {1e-5, 1e-1, 5};
  Noise noise(
      noiseFilename,
      noiseRange,
      "ChannelInfidelity(WRST)");
  Encoding encoding("None");
  const CircuitLayout layout = {
      {{"H", {{0}}}, {"X", {{1}}}}
  };
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {"MetricConversionCircuit", layout}
  };
  const std::unordered_map<
      PauliEigenstate,
      std::vector<std::pair<PauliOperator, std::string>>> initObs = {
      {PauliEigenstate{},
       {{PauliOperator{false, {{{0}, 'Z'}, {{1}, 'Z'}}},
         "MetricConversionCircuit"}}}
  };
  encoding().Initialize(
      circuitLayouts,
      initObs,
      noise,
      false,
      false);
  noise.localization().Initialize(
      encoding,
      noise);

  const auto& schedule =
      noise.localization().GetEncodedLocalizedSchedule();
  ASSERT_EQ(schedule.size(), 2u);
  EXPECT_NE(schedule[0].second, schedule[1].second);

  const double convertedValue =
      ConvertChannelPhysicalMetricValue(
          noise,
          1e-3,
          "ChannelInfidelity(WRST)",
          "ChannelInfidelity(AVG)");
  const double reverseConvertedValue =
      ConvertChannelPhysicalMetricValue(
          noise,
          1e-3,
          "ChannelInfidelity(AVG)",
          "ChannelInfidelity(WRST)");

  std::filesystem::remove(NOISE_CONFIG_DIR / noiseFilename);

  EXPECT_TRUE(IsIeeeNan(convertedValue));
  EXPECT_TRUE(IsIeeeNan(reverseConvertedValue));
}

////////////////////////////////////////////////////////////
/// @brief Verify physical metric conversion ignores unused configured channels.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, PhysicalMetricConversionIgnoresUnusedConfiguredChannels) {
  const std::string noiseFilename =
      "test_visualization_metric_conversion_unused_channel.json";
  WriteTestNoiseConfigFile(
      noiseFilename,
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    {
      "gateType": "H",
      "channel": "Depolarizing(X:1|Y:1|Z:1)",
      "channelInfidelity": 1.0
    },
    {
      "gateType": "X",
      "channel": "AmplitudeDamping",
      "channelInfidelity": 1.0
    }
  ]
})json");

  const std::tuple<double, double, std::size_t> noiseRange = {1e-5, 1e-1, 5};
  Noise noise(
      noiseFilename,
      noiseRange,
      "ChannelInfidelity(WRST)");
  Encoding encoding("None");
  const CircuitLayout layout = {
      {{"H", {{0}}}}
  };
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {"MetricConversionCircuit", layout}
  };
  const std::unordered_map<
      PauliEigenstate,
      std::vector<std::pair<PauliOperator, std::string>>> initObs = {
      {PauliEigenstate{},
       {{PauliOperator{false, {{{0}, 'Z'}}},
         "MetricConversionCircuit"}}}
  };
  encoding().Initialize(
      circuitLayouts,
      initObs,
      noise,
      false,
      false);
  noise.localization().Initialize(
      encoding,
      noise);

  const auto& schedule =
      noise.localization().GetEncodedLocalizedSchedule();
  ASSERT_EQ(schedule.size(), 1u);

  const double convertedValue =
      ConvertChannelPhysicalMetricValue(
          noise,
          1e-3,
          "ChannelInfidelity(WRST)",
          "ChannelInfidelity(AVG)");
  const double expectedValue =
      CalculateAverageChannelInfidelity(
          noise.GetChannel(schedule.front().second)().GetKrausOperators(
              1e-3,
              1));

  std::filesystem::remove(NOISE_CONFIG_DIR / noiseFilename);

  EXPECT_TRUE(IsIeeeFinite(convertedValue));
  EXPECT_NEAR(convertedValue, expectedValue, 1e-10);
}

////////////////////////////////////////////////////////////
/// @brief Verify physical diagnostic progress labels include average metric.
////////////////////////////////////////////////////////////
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
        PLOT_EXTENSION, 0.0, TEST_PLOT_DARK_MODE));
    output = capture.Output();
  }

  EXPECT_NE(
      output.find("Channel Strength | Average Channel Infidelity | Depolarizing"),
      std::string::npos);
  EXPECT_NE(
      output.find("Visualization | Channel Strength | Average Channel Infidelity"),
      std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify physical diagnostic progress labels include worst case metric.
////////////////////////////////////////////////////////////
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
        PLOT_EXTENSION, 0.0, TEST_PLOT_DARK_MODE));
    output = capture.Output();
  }

  EXPECT_NE(
      output.find("Fault Probability | Worst-Case Channel Infidelity | Depolarizing"),
      std::string::npos);
  EXPECT_NE(
      output.find("Visualization | Fault Probability | Worst-Case Channel Infidelity"),
      std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify one qubit channel diagnostics match average metric.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, OneQubitChannelDiagnosticsMatchAverageMetric) {
  constexpr double minPhysicalMetric = 1e-3;
  constexpr double maxPhysicalMetric = 2e-3;
  constexpr std::size_t resolution = 2;
  const std::string physicalMetric = "ChannelInfidelity(AVG)";
  const std::string plotExtension = "svg";
  const std::string noiseScheme =
      "NonunitaryWithFixedRatios(3|2)[GateLevel(0)]";

  EXPECT_NO_THROW(RunVisualizationQuiet([&] {
    VisualizeChannelStrength(
        {noiseScheme},
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension, 0.0, TEST_PLOT_DARK_MODE);
    VisualizeFaultProbability(
        {noiseScheme},
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension, 0.0, TEST_PLOT_DARK_MODE);
    VisualizeNegativity(
        {noiseScheme},
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension, 0.0, TEST_PLOT_DARK_MODE);
    VisualizeProxyNegativity(
        {noiseScheme},
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension,
        false, 0.0, TEST_PLOT_DARK_MODE);
    VisualizeStratifiedTrialWeight(
        {noiseScheme},
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension, 0.0, TEST_PLOT_DARK_MODE);
    VisualizeDistributions(
        {noiseScheme},
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension,
        "QuasiDistribution",
        false, 0.0, TEST_PLOT_DARK_MODE);
    VisualizeDistributions(
        {noiseScheme},
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension,
        "SamplingDistribution",
        false, 0.0, TEST_PLOT_DARK_MODE);
  }));

  const auto noiseRange =
      std::make_tuple(minPhysicalMetric, maxPhysicalMetric, resolution);
  Noise noise(noiseScheme, noiseRange, physicalMetric);
  const Channel& channel = noise.GetChannel(0);
  const std::filesystem::path physicalMetricPath =
      FilesystemPathSanitizer(physicalMetric);
  const std::filesystem::path relativeSeriesPath =
      std::filesystem::path(noise.GetNoiseIdentifier(true)) /
      "Channel_0" /
      channel().GetChannelIdentifier(true) /
      "1Q";

  const double channelInfidelity =
      channel().ResolveChannelInfidelity(
          minPhysicalMetric,
          1,
          physicalMetric);
  const double channelStrength =
      channel().GetStrength(channelInfidelity, 1);
  const auto quasiDistribution =
      channel().GetQuasiDistribution(channelInfidelity, 1);
  const auto samplingDistribution =
      channel().GetSamplingDistribution(channelInfidelity, 1);

  const auto strengthData = ReadData(
      RESULTS_PATH / "CollatedData" / "ChannelStrength" /
      physicalMetricPath / relativeSeriesPath /
      "ChannelStrength_Data.txt");
  ASSERT_EQ(strengthData.size(), 2u);
  ASSERT_EQ(strengthData[0].size(), resolution);
  EXPECT_NEAR(
      strengthData[0][0],
      channelStrength,
      std::max(1e-10, std::abs(channelStrength) * 5e-4));
  EXPECT_NEAR(strengthData[1][0], minPhysicalMetric, 1e-12);

  double faultProbability = 0.0;
  for (const auto& [operation, probability] : samplingDistribution) {
    if (operation != "I") {
      faultProbability += probability;
    }
  }
  const auto faultProbabilityData = ReadData(
      RESULTS_PATH / "CollatedData" / "FaultProbability" /
      physicalMetricPath / relativeSeriesPath /
      "FaultProbability_Data.txt");
  ASSERT_EQ(faultProbabilityData.size(), 2u);
  EXPECT_NEAR(faultProbabilityData[0][0], minPhysicalMetric, 1e-12);
  EXPECT_NEAR(
      faultProbabilityData[1][0],
      faultProbability,
      std::max(1e-10, std::abs(faultProbability) * 5e-4));

  double negativity = 0.0;
  for (const auto& [operation, quasiProbability] : quasiDistribution) {
    (void)operation;
    if (quasiProbability < 0.0) {
      negativity += std::abs(quasiProbability);
    }
  }
  const auto negativityData = ReadData(
      RESULTS_PATH / "CollatedData" / "Negativity" /
      physicalMetricPath / relativeSeriesPath /
      "Negativity_Data.txt");
  ASSERT_EQ(negativityData.size(), 2u);
  EXPECT_NEAR(negativityData[0][0], minPhysicalMetric, 1e-12);
  EXPECT_NEAR(
      negativityData[1][0],
      negativity,
      std::max(1e-10, std::abs(negativity) * 5e-4));

  const double identityWeight =
      quasiDistribution.contains("I")
          ? quasiDistribution.at("I")
          : 0.0;
  const double proxyNegativity =
      negativity / (1.0 - identityWeight);
  const auto proxyNegativityData = ReadData(
      RESULTS_PATH / "CollatedData" / "ProxyNegativity" /
      physicalMetricPath / relativeSeriesPath /
      "ProxyNegativity_Data.txt");
  ASSERT_EQ(proxyNegativityData.size(), 2u);
  EXPECT_NEAR(proxyNegativityData[0][0], minPhysicalMetric, 1e-12);
  EXPECT_NEAR(
      proxyNegativityData[1][0],
      proxyNegativity,
      std::max(1e-10, std::abs(proxyNegativity) * 5e-4));

  const double referenceChannelInfidelity =
      channel().ResolveChannelInfidelity(
          1e-5,
          1,
          physicalMetric);
  const auto referenceDistribution =
      channel().GetQuasiDistribution(referenceChannelInfidelity, 1);
  double referenceNegativity = 0.0;
  for (const auto& [operation, quasiProbability] : referenceDistribution) {
    (void)operation;
    if (quasiProbability < 0.0) {
      referenceNegativity += std::abs(quasiProbability);
    }
  }
  const double referenceIdentityWeight =
      referenceDistribution.contains("I")
          ? referenceDistribution.at("I")
          : 0.0;
  const double trialWeightBase =
      1.0 + 2.0 * referenceNegativity /
      (1.0 - referenceIdentityWeight);
  const auto stratifiedWeightData = ReadData(
      RESULTS_PATH / "CollatedData" / "StratifiedTrialWeight" /
      physicalMetricPath / relativeSeriesPath /
      "StratifiedTrialWeight_Data.txt");
  ASSERT_EQ(stratifiedWeightData.size(), 2u);
  ASSERT_GE(stratifiedWeightData[0].size(), 2u);
  EXPECT_NEAR(stratifiedWeightData[0][1], 1.0, 1e-12);
  EXPECT_NEAR(
      stratifiedWeightData[1][1],
      trialWeightBase,
      std::max(1e-10, std::abs(trialWeightBase) * 5e-4));

  const auto noiseParameters =
      GenerateRange(
          minPhysicalMetric,
          maxPhysicalMetric,
          resolution);
  const auto CompareDistributionData =
      [&](const std::string& distributionType, bool sampling) {
        std::vector<std::unordered_map<std::string, double>> distributions;
        std::set<std::string> operationLabels;
        for (const double noiseParameter : noiseParameters) {
          const double resolvedInfidelity =
              channel().ResolveChannelInfidelity(
                  noiseParameter,
                  1,
                  physicalMetric);
          const auto distribution =
              sampling
                  ? channel().GetSamplingDistribution(
                        resolvedInfidelity,
                        1)
                  : channel().GetQuasiDistribution(
                        resolvedInfidelity,
                        1);
          for (const auto& [operation, weight] : distribution) {
            (void)weight;
            operationLabels.insert(operation);
          }
          distributions.push_back(distribution);
        }

        const auto data = ReadData(
            RESULTS_PATH / "CollatedData" /
            distributionType / physicalMetricPath /
            relativeSeriesPath /
            (ToScientificString(minPhysicalMetric) +
             "_Data.txt"));
        ASSERT_EQ(data.size(), 2u);
        ASSERT_EQ(data[1].size(), operationLabels.size());

        std::size_t operationIndex = 0;
        for (const std::string& operation : operationLabels) {
          const double expectedWeight =
              distributions[0].contains(operation)
                  ? distributions[0].at(operation)
                  : 0.0;
          EXPECT_NEAR(
              data[1][operationIndex],
              expectedWeight,
              std::max(
                  1e-10,
                  std::abs(expectedWeight) * 5e-4));
          ++operationIndex;
        }
      };

  CompareDistributionData("QuasiDistribution", false);
  CompareDistributionData("SamplingDistribution", true);
}

////////////////////////////////////////////////////////////
/// @brief Verify channel diagnostics use full noise registry and arity specific paths.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, ChannelDiagnosticsUseFullNoiseRegistryAndAritySpecificPaths) {
  const std::string noiseFilename =
      "test_visualization_multi_channel.json";
  WriteTestNoiseConfigFile(
      noiseFilename,
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    {
      "gateType": "H",
      "channel": "NonunitaryWithFixedRatios(3|2)",
      "channelInfidelity": 1.0
    },
    {
      "gateType": "I",
      "channel": "NonunitaryWithFixedRatios(4|3)",
      "channelInfidelity": 1.0
    }
  ]
})json");

  constexpr double minPhysicalMetric = 1e-3;
  constexpr double maxPhysicalMetric = 2e-3;
  constexpr std::size_t resolution = 2;
  const std::string physicalMetric = "ChannelInfidelity(WRST)";
  const std::string plotExtension = "svg";
  const std::vector<std::string> noiseSchemes = {
      noiseFilename,
      "NonunitaryWithFixedRatios(3|2)[GateLevel(1)]"};

  const std::filesystem::path physicalMetricPath =
      FilesystemPathSanitizer(physicalMetric);
  for (const std::string diagnostic : {
           "ChannelStrength",
           "FaultProbability",
           "Negativity",
           "ProxyNegativity",
           "StratifiedTrialWeight",
           "QuasiDistribution",
           "SamplingDistribution"}) {
    std::filesystem::remove_all(
        RESULTS_PATH / "Visualizations" / diagnostic / physicalMetricPath);
    std::filesystem::remove_all(
        RESULTS_PATH / "CollatedData" / diagnostic / physicalMetricPath);
  }

  EXPECT_NO_THROW(RunVisualizationQuiet([&] {
    VisualizeChannelStrength(
        noiseSchemes,
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension, 0.0, TEST_PLOT_DARK_MODE);
    VisualizeFaultProbability(
        noiseSchemes,
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension, 0.0, TEST_PLOT_DARK_MODE);
    VisualizeNegativity(
        noiseSchemes,
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension, 0.0, TEST_PLOT_DARK_MODE);
    VisualizeProxyNegativity(
        noiseSchemes,
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension,
        false, 0.0, TEST_PLOT_DARK_MODE);
    VisualizeStratifiedTrialWeight(
        noiseSchemes,
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension, 0.0, TEST_PLOT_DARK_MODE);
    VisualizeDistributions(
        noiseSchemes,
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension,
        "QuasiDistribution",
        false, 0.0, TEST_PLOT_DARK_MODE);
    VisualizeDistributions(
        noiseSchemes,
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        plotExtension,
        "SamplingDistribution",
        false, 0.0, TEST_PLOT_DARK_MODE);
  }));

  const auto noiseRange =
      std::make_tuple(minPhysicalMetric, maxPhysicalMetric, resolution);
  Noise multiChannelNoise(noiseFilename, noiseRange, physicalMetric);
  ASSERT_EQ(multiChannelNoise.GetChannelCount(), 2u);
  for (std::size_t channelIndex = 0;
       channelIndex < multiChannelNoise.GetChannelCount();
       ++channelIndex) {
    const Channel& channel =
        multiChannelNoise.GetChannel(channelIndex);
    const std::filesystem::path relativeSeriesPath =
        std::filesystem::path(multiChannelNoise.GetNoiseIdentifier(true)) /
        ("Channel_" + std::to_string(channelIndex)) /
        channel().GetChannelIdentifier(true) /
        "1Q";

    EXPECT_TRUE(std::filesystem::exists(
        RESULTS_PATH / "CollatedData" / "ChannelStrength" /
        physicalMetricPath / relativeSeriesPath /
        "ChannelStrength_Data.txt"));
    EXPECT_TRUE(std::filesystem::exists(
        RESULTS_PATH / "CollatedData" / "FaultProbability" /
        physicalMetricPath / relativeSeriesPath /
        "FaultProbability_Data.txt"));
    EXPECT_TRUE(std::filesystem::exists(
        RESULTS_PATH / "CollatedData" / "Negativity" /
        physicalMetricPath / relativeSeriesPath /
        "Negativity_Data.txt"));
    EXPECT_TRUE(std::filesystem::exists(
        RESULTS_PATH / "CollatedData" / "ProxyNegativity" /
        physicalMetricPath / relativeSeriesPath /
        "ProxyNegativity_Data.txt"));
    EXPECT_TRUE(std::filesystem::exists(
        RESULTS_PATH / "CollatedData" / "StratifiedTrialWeight" /
        physicalMetricPath / relativeSeriesPath /
        "StratifiedTrialWeight_Data.txt"));
    EXPECT_TRUE(std::filesystem::exists(
        RESULTS_PATH / "CollatedData" / "QuasiDistribution" /
        physicalMetricPath / relativeSeriesPath /
        "3D_Data.txt"));
    EXPECT_TRUE(std::filesystem::exists(
        RESULTS_PATH / "CollatedData" / "SamplingDistribution" /
        physicalMetricPath / relativeSeriesPath /
        "3D_Data.txt"));
  }

  Noise twoQubitNoise(
      "NonunitaryWithFixedRatios(3|2)[GateLevel(1)]",
      noiseRange,
      physicalMetric);
  ASSERT_TRUE(twoQubitNoise.UseTwoQubitChannels());
  const Channel& twoQubitChannel =
      twoQubitNoise.GetChannel(0);
  for (const std::size_t arity : {1u, 2u}) {
    const std::filesystem::path relativeSeriesPath =
        std::filesystem::path(twoQubitNoise.GetNoiseIdentifier(true)) /
        "Channel_0" /
        twoQubitChannel().GetChannelIdentifier(true) /
        (std::to_string(arity) + "Q");

    EXPECT_TRUE(std::filesystem::exists(
        RESULTS_PATH / "CollatedData" / "ChannelStrength" /
        physicalMetricPath / relativeSeriesPath /
        "ChannelStrength_Data.txt"));
    EXPECT_TRUE(std::filesystem::exists(
        RESULTS_PATH / "CollatedData" / "FaultProbability" /
        physicalMetricPath / relativeSeriesPath /
        "FaultProbability_Data.txt"));
    EXPECT_TRUE(std::filesystem::exists(
        RESULTS_PATH / "CollatedData" / "Negativity" /
        physicalMetricPath / relativeSeriesPath /
        "Negativity_Data.txt"));
    EXPECT_TRUE(std::filesystem::exists(
        RESULTS_PATH / "CollatedData" / "ProxyNegativity" /
        physicalMetricPath / relativeSeriesPath /
        "ProxyNegativity_Data.txt"));
    EXPECT_TRUE(std::filesystem::exists(
        RESULTS_PATH / "CollatedData" / "StratifiedTrialWeight" /
        physicalMetricPath / relativeSeriesPath /
        "StratifiedTrialWeight_Data.txt"));
    EXPECT_TRUE(std::filesystem::exists(
        RESULTS_PATH / "CollatedData" / "QuasiDistribution" /
        physicalMetricPath / relativeSeriesPath /
        "3D_Data.txt"));
    EXPECT_TRUE(std::filesystem::exists(
        RESULTS_PATH / "CollatedData" / "SamplingDistribution" /
        physicalMetricPath / relativeSeriesPath /
        "3D_Data.txt"));
  }

  for (const std::string diagnostic : {
           "ChannelStrength",
           "FaultProbability",
           "Negativity",
           "ProxyNegativity",
           "StratifiedTrialWeight"}) {
    const auto plots = FilesWithExtensionUnder(
        RESULTS_PATH / "Visualizations" / diagnostic / physicalMetricPath,
        ".svg");
    std::string combinedPlot;
    for (const auto& plot : plots) {
      if (plot.filename().string().find("Combined_") == 0) {
        combinedPlot += ReadTextFile(plot);
      }
    }
    EXPECT_NE(
        combinedPlot.find(
            twoQubitChannel().GetChannelIdentifier()),
        std::string::npos);
    EXPECT_NE(combinedPlot.find("1Q"), std::string::npos);
    EXPECT_NE(combinedPlot.find("2Q"), std::string::npos);
  }

  std::filesystem::remove(NOISE_CONFIG_DIR / noiseFilename);
}

////////////////////////////////////////////////////////////
/// @brief Verify distribution sweep writes complete operation union at every point.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, DistributionSweepWritesCompleteOperationUnionAtEveryPoint) {
  constexpr double minPhysicalMetric = 1e-9;
  constexpr double maxPhysicalMetric = 1e-2;
  constexpr std::size_t resolution = 3;
  const std::string physicalMetric = "ChannelInfidelity(WRST)";
  const std::string noiseScheme = "Unitary(Z)";
  const auto noiseRange =
      std::make_tuple(minPhysicalMetric, maxPhysicalMetric, resolution);

  Noise noise(noiseScheme, noiseRange, physicalMetric);
  const Channel& channel = noise.GetChannel(0);
  const std::filesystem::path physicalMetricPath =
      FilesystemPathSanitizer(physicalMetric);
  const std::filesystem::path relativeSeriesPath =
      std::filesystem::path(noise.GetNoiseIdentifier(true)) /
      "Channel_0" /
      channel().GetChannelIdentifier(true) /
      "1Q";
  const std::filesystem::path dataRoot =
      RESULTS_PATH / "CollatedData" / "QuasiDistribution" /
      physicalMetricPath / relativeSeriesPath;
  std::filesystem::remove_all(dataRoot);

  EXPECT_NO_THROW(RunVisualizationQuiet([&] {
    VisualizeDistributions(
        {noiseScheme},
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        "svg",
        "QuasiDistribution",
        false, 0.0, TEST_PLOT_DARK_MODE);
  }));

  std::set<std::string> operationUnion;
  const auto noiseParameters =
      GenerateRange(
          minPhysicalMetric,
          maxPhysicalMetric,
          resolution);
  for (const double noiseParameter : noiseParameters) {
    const double channelInfidelity =
        channel().ResolveChannelInfidelity(
            noiseParameter,
            1,
            physicalMetric);
    const auto distribution =
        channel().GetQuasiDistribution(
            channelInfidelity,
            1);
    for (const auto& [operation, weight] : distribution) {
      (void)weight;
      operationUnion.insert(operation);
    }
  }

  ASSERT_FALSE(operationUnion.empty());
  const auto combinedData =
      ReadData(dataRoot / "3D_Data.txt");
  ASSERT_EQ(combinedData.size(), 3u);
  EXPECT_EQ(
      combinedData[0].size(),
      operationUnion.size() * resolution);

  for (const double noiseParameter : noiseParameters) {
    const auto sliceData =
        ReadData(
            dataRoot /
            (ToScientificString(noiseParameter) +
             "_Data.txt"));
    ASSERT_EQ(sliceData.size(), 2u);
    EXPECT_EQ(
        sliceData[0].size(),
        operationUnion.size());
  }

  constexpr double approximationTolerance = 0.05;
  Noise approximateNoise(
      noiseScheme,
      noiseRange,
      physicalMetric,
      NoisePlacement::after,
      approximationTolerance);
  EXPECT_EQ(
      approximateNoise.GetNoiseIdentifier(),
      noise.GetNoiseIdentifier());
  EXPECT_NE(
      approximateNoise.GetNoiseCacheIdentifier(),
      noise.GetNoiseCacheIdentifier());
  EXPECT_NO_THROW(RunVisualizationQuiet([&] {
    VisualizeDistributions(
        {noiseScheme},
        minPhysicalMetric,
        maxPhysicalMetric,
        resolution,
        physicalMetric,
        "svg",
        "QuasiDistribution",
        false,
        approximationTolerance, TEST_PLOT_DARK_MODE);
  }));
  const std::filesystem::path approximateDataRoot =
      RESULTS_PATH / "CollatedData" / "QuasiDistribution" /
      physicalMetricPath /
      approximateNoise.GetNoiseCacheIdentifier(true) /
      "Channel_0" /
      channel().GetChannelIdentifier(true) /
      "1Q";
  EXPECT_TRUE(std::filesystem::exists(
      approximateDataRoot / "3D_Data.txt"));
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
        PLOT_EXTENSION, 0.0, TEST_PLOT_DARK_MODE);
  }));
  EXPECT_GE(CountPngUnder(resultsRoot / "Visualizations" / "ChannelStrength"), 1u);
}

///////////////////////////////////////////
/// @brief `FaultProbability` sweep: sampling-based non-identity mass vs channel infidelity.
///
/// Verifies: PNG outputs exist under `Visualizations/FaultProbability/`.
///////////////////////////////////////////
TEST_F(VisualizationPipelineTest, FaultProbability_RealChannel) {
  const std::filesystem::path resultsRoot = RESULTS_PATH;
  EXPECT_NO_THROW(RunVisualizationQuiet([] {
    VisualizeFaultProbability(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DEFAULT_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION, 0.0, TEST_PLOT_DARK_MODE);
  }));
  EXPECT_GE(CountPngUnder(resultsRoot / "Visualizations" / "FaultProbability"), 1u);
}

///////////////////////////////////////////
/// @brief `Negativity` sweep: quasi-distribution negativity across mixed channels.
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
        PLOT_EXTENSION, 0.0, TEST_PLOT_DARK_MODE);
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
        false, 0.0, TEST_PLOT_DARK_MODE);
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
        PLOT_EXTENSION, 0.0, TEST_PLOT_DARK_MODE);
  }));
  EXPECT_GE(CountPngUnder(resultsRoot / "Visualizations" / "StratifiedTrialWeight"), 1u);
}

////////////////////////////////////////////////////////////
/// @brief Verify channel infidelity composite creates component plots without combined side effects.
////////////////////////////////////////////////////////////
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
      << "[DataProcessing]\nDarkMode = True\n"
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

////////////////////////////////////////////////////////////
/// @brief Verify channel infidelity average plot uses configured physical view bounds.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, ChannelInfidelityAveragePlotUsesConfiguredPhysicalViewBounds) {
  const std::filesystem::path testRoot =
      std::filesystem::temp_directory_path() / "FaultSimChannelInfidelityAverageViewBoundsViz";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);
  std::filesystem::remove_all(RESULTS_PATH / "Visualizations" / "ChannelInfidelity");

  const std::string circuitConfig = "Memory(+X)";
  RemoveChannelInfidelityFitData(circuitConfig);
  WriteChannelInfidelityFitData(circuitConfig, 0.10);
  const auto experimentPath = Experiment::GetExperimentPath(
      circuitConfig,
      "None",
      "Depolarizing",
      DEFAULT_PHYSICAL_METRIC,
      "StabilizerState",
      "NATIVE");
  WriteData(
      RESULTS_PATH / "CollatedData" / experimentPath / "RIS_Fit_Data.txt",
      {{1e-3, 1e-2},
       {0.11, 0.12},
       {1e-4, 1e-4},
       {0.10, 0.11},
       {0.12, 0.13}});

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
      << "[DataProcessing]\nDarkMode = True\n"
      << "ConfidenceLevel = 99\n"
      << "MinLogicalView = 0.0\n"
      << "MaxLogicalView = 1.0\n"
      << "MinPhysicalView = 1e-5\n"
      << "MaxPhysicalView = 1e-3\n"
      << "MetricAxisLogScale = false\n"
      << "SweptAxisLogScale = true\n"
      << "DisplayShadedUncertainty = false\n"
      << "SweepFactors = ChannelInfidelity(AVG)\n"
      << "Estimator = NIS, RIS\n"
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
  const std::string combinedSvg = ReadTextFile(combinedPlots.front());
  EXPECT_NE(combinedSvg.find("Estimator: NIS"), std::string::npos);
  EXPECT_NE(combinedSvg.find("Estimator: RIS"), std::string::npos);

  const std::string svg = ReadTextFile(combinedPlots.front());
  EXPECT_NE(svg.find("1.0e-05"), std::string::npos);
  EXPECT_NE(svg.find("1.0e-03"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify channel infidelity single simulator subtitle includes simulator.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, ChannelInfidelitySingleSimulatorSubtitleIncludesSimulator) {
  const std::filesystem::path testRoot =
      std::filesystem::temp_directory_path() / "FaultSimChannelInfidelitySingleSimulatorViz";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);
  std::filesystem::remove_all(RESULTS_PATH / "Visualizations" / "ChannelInfidelity");

  const std::string circuitConfig = "Memory(+Z)";
  RemoveChannelInfidelityFitData(circuitConfig, "StabilizerState", NoisePlacement::before);
  WriteChannelInfidelityFitData(
      circuitConfig, 0.10, "StabilizerState", NoisePlacement::before);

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
      << "NoisePlacement = Before\n"
      << "Decoders = NATIVE\n"
      << "Simulators = StabilizerState\n\n"
      << "[CodeSim]\n"
      << "BatchSize = 10\n"
      << "ConvergenceThreshold = 0.1\n"
      << "MinPhysicalMetric = 1e-3\n"
      << "MaxPhysicalMetric = 1e-2\n"
      << "Resolution = 2\n\n"
      << "[DataProcessing]\nDarkMode = True\n"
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
  EXPECT_NE(combinedSvg.find("Noise Placement: Before"), std::string::npos);
  EXPECT_NE(
      combinedPlots.front().string().find("NoisePlacement/Before"),
      std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Verify channel infidelity missing simulator prints one summary and no empty directory.
////////////////////////////////////////////////////////////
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
      << "[DataProcessing]\nDarkMode = True\n"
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

////////////////////////////////////////////////////////////
/// @brief Verify channel infidelity metric conversion omits empty term and defers warning.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, ChannelInfidelityMetricConversionOmitsEmptyTermAndDefersWarning) {
  const std::filesystem::path testRoot =
      std::filesystem::temp_directory_path() /
      "FaultSimChannelInfidelityMetricConversionWarningViz";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);

  const std::string noiseFilename =
      "test_visualization_absolute_metric_conversion.json";
  WriteTestNoiseConfigFile(
      noiseFilename,
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": false,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    {
      "gateType": "I",
      "channel": "Depolarizing(X:1|Y:1|Z:1)",
      "channelInfidelity": 0.5
    }
  ]
})json");

  const std::string circuitConfig = "Memory(+X)";
  const auto experimentPath = Experiment::GetExperimentPath(
      circuitConfig,
      "None",
      noiseFilename,
      DEFAULT_PHYSICAL_METRIC,
      "StabilizerState",
      "NATIVE");
  const std::filesystem::path collatedDir =
      RESULTS_PATH / "CollatedData" / experimentPath;
  std::filesystem::remove_all(collatedDir);
  std::filesystem::create_directories(collatedDir);
  WriteData(
      collatedDir / "Fit_Data.txt",
      {{1e-3, 1e-2},
       {0.1, 0.2},
       {1e-4, 1e-4},
       {0.09, 0.19},
       {0.11, 0.21}});
  WriteData(
      collatedDir / "NIS_Fit_Data.txt",
      {{1e-3, 1e-2},
       {0.1, 0.2},
       {1e-4, 1e-4},
       {0.09, 0.19},
       {0.11, 0.21}});

  const std::filesystem::path visualizationRoot =
      RESULTS_PATH / "Visualizations" / "ChannelInfidelity" /
      FilesystemPathSanitizer("ChannelInfidelity(AVG)");
  std::filesystem::remove_all(visualizationRoot);

  const auto WriteConfig = [&](bool quiet) {
    const std::filesystem::path configPath =
        testRoot / (quiet ? "quiet.ini" : "warning.ini");
    std::ofstream cfg(configPath);
    cfg
      << "[CodeInit]\n"
      << "CircuitLayouts = " << circuitConfig << "\n"
      << "LogicalMetric = Infidelity\n"
      << "PhysicalMetric = ChannelInfidelity(WRST)\n"
      << "Encodings = None\n"
      << "Noises = " << noiseFilename << "\n"
      << "Decoders = NATIVE\n"
      << "Simulators = StabilizerState\n\n"
      << "[CodeSim]\n"
      << "BatchSize = 10\n"
      << "ConvergenceThreshold = 0.1\n"
      << "MinPhysicalMetric = 1e-3\n"
      << "MaxPhysicalMetric = 1e-2\n"
      << "Resolution = 2\n\n"
      << "[DataProcessing]\nDarkMode = True\n"
      << "ConfidenceLevel = 99\n"
      << "MinLogicalView = 0.0\n"
      << "MaxLogicalView = 1.0\n"
      << "MetricAxisLogScale = false\n"
      << "SweptAxisLogScale = false\n"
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
      << "Quiet = " << (quiet ? "true" : "false") << "\n"
      << "Verbose = false\n"
      << "QuickSimulation = true\n"
      << "Parallel = false\n";
    return configPath;
  };

  const auto RunConfig = [&](const std::filesystem::path& configPath) {
    std::vector<std::string> args = {"FaultSim", configPath.string()};
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (auto& arg : args) {
      argv.push_back(arg.data());
    }
    Configurator cfg(argv.size(), argv.data());
    ApplyTestPathRedirects();
    Visualization(cfg);
  };

  std::string warningOutput;
  {
    ScopedStreamCapture capture;
    EXPECT_NO_THROW(RunConfig(WriteConfig(false)));
    warningOutput = capture.Output();
  }

  EXPECT_NE(
      warningOutput.find(
          "Visualization skipped 2 ChannelInfidelity data points across 1 plot terms "
          "because active localized AVG/WRST mappings disagreed; 1 plot terms had no "
          "convertible points."),
      std::string::npos) << warningOutput;
  EXPECT_EQ(
      warningOutput.find("ChannelInfidelity plot terms ("),
      std::string::npos) << warningOutput;
  EXPECT_TRUE(
      FilesWithExtensionUnder(visualizationRoot, ".svg").empty());

  std::string quietOutput;
  {
    ScopedStreamCapture capture;
    EXPECT_NO_THROW(RunConfig(WriteConfig(true)));
    quietOutput = capture.Output();
  }

  EXPECT_EQ(
      quietOutput.find("active localized AVG/WRST mappings disagreed"),
      std::string::npos) << quietOutput;

  std::filesystem::remove(NOISE_CONFIG_DIR / noiseFilename);
}

////////////////////////////////////////////////////////////
/// @brief Verify channel infidelity metric conversion preserves rows and plots gaps.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, ChannelInfidelityMetricConversionPreservesRowsAndPlotsGaps) {
  const std::filesystem::path testRoot =
      std::filesystem::temp_directory_path() /
      "FaultSimChannelInfidelityMetricConversionGapViz";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);

  const std::string noiseFilename =
      "test_visualization_pointwise_metric_conversion.json";
  WriteTestNoiseConfigFile(
      noiseFilename,
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": true,
    "measurement": false
  },
  "physicalNoise": [
    {
      "gateType": "RX",
      "channel": "Depolarizing(X:1|Y:1|Z:1)",
      "channelInfidelity": 1.0
    },
    {
      "gateType": "I",
      "channel": "AmplitudeDamping",
      "channelInfidelity": 1.0
    }
  ]
})json");

  const std::string circuitConfig = "Memory(+X)";
  const auto experimentPath = Experiment::GetExperimentPath(
      circuitConfig,
      "None",
      noiseFilename,
      DEFAULT_PHYSICAL_METRIC,
      "StabilizerState",
      "NATIVE");
  const std::filesystem::path collatedDir =
      RESULTS_PATH / "CollatedData" / experimentPath;
  std::filesystem::remove_all(collatedDir);
  std::filesystem::create_directories(collatedDir);
  WriteData(
      collatedDir / "Fit_Data.txt",
      {{0.0, 1e-3},
       {0.1, 0.2},
       {1e-4, 1e-4},
       {0.09, 0.19},
       {0.11, 0.21}});
  WriteData(
      collatedDir / "NIS_Fit_Data.txt",
      {{0.0, 1e-3},
       {0.1, 0.2},
       {1e-4, 1e-4},
       {0.09, 0.19},
       {0.11, 0.21}});

  const std::filesystem::path visualizationRoot =
      RESULTS_PATH / "Visualizations" / "ChannelInfidelity" /
      FilesystemPathSanitizer("ChannelInfidelity(AVG)");
  std::filesystem::remove_all(visualizationRoot);

  const std::filesystem::path configPath =
      testRoot / "pointwise_conversion.ini";
  {
    std::ofstream cfg(configPath);
    cfg
      << "[CodeInit]\n"
      << "CircuitLayouts = " << circuitConfig << "\n"
      << "LogicalMetric = Infidelity\n"
      << "PhysicalMetric = ChannelInfidelity(WRST)\n"
      << "Encodings = None\n"
      << "Noises = " << noiseFilename << "\n"
      << "Decoders = NATIVE\n"
      << "Simulators = StabilizerState\n\n"
      << "[CodeSim]\n"
      << "BatchSize = 10\n"
      << "ConvergenceThreshold = 0.1\n"
      << "MinPhysicalMetric = 1e-3\n"
      << "MaxPhysicalMetric = 1e-2\n"
      << "Resolution = 2\n\n"
      << "[DataProcessing]\nDarkMode = True\n"
      << "ConfidenceLevel = 99\n"
      << "MinLogicalView = 0.0\n"
      << "MaxLogicalView = 1.0\n"
      << "MetricAxisLogScale = false\n"
      << "SweptAxisLogScale = false\n"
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

  EXPECT_NE(
      output.find(
          "Visualization skipped 1 ChannelInfidelity data points across 1 plot terms "
          "because active localized AVG/WRST mappings disagreed; 0 plot terms had no "
          "convertible points."),
      std::string::npos) << output;

  const std::filesystem::path plotDir =
      visualizationRoot / experimentPath;
  const std::filesystem::path convertedData =
      plotDir /
      ("NIS_Fit_Data_" +
       FilesystemPathSanitizer("ChannelInfidelity(AVG)") +
       ".txt");
  ASSERT_TRUE(std::filesystem::exists(convertedData));

  std::ifstream convertedStream(convertedData);
  ASSERT_TRUE(convertedStream.is_open());
  std::vector<std::vector<std::string>> convertedRows;
  std::string convertedLine;
  while (std::getline(convertedStream, convertedLine)) {
    std::istringstream lineStream(convertedLine);
    std::vector<std::string> row;
    std::string token;
    while (lineStream >> token) {
      row.push_back(token);
    }
    convertedRows.push_back(std::move(row));
  }

  ASSERT_EQ(convertedRows.size(), 2u);
  ASSERT_EQ(convertedRows[0].size(), 4u);
  ASSERT_EQ(convertedRows[1].size(), 4u);
  EXPECT_TRUE(IsIeeeFinite(std::stod(convertedRows[0][0])));
  EXPECT_TRUE(IsIeeeNan(std::stod(convertedRows[1][0])));
  EXPECT_DOUBLE_EQ(std::stod(convertedRows[0][1]), 0.1);
  EXPECT_DOUBLE_EQ(std::stod(convertedRows[1][1]), 0.2);
  EXPECT_DOUBLE_EQ(std::stod(convertedRows[0][2]), 0.09);
  EXPECT_DOUBLE_EQ(std::stod(convertedRows[1][2]), 0.19);
  EXPECT_DOUBLE_EQ(std::stod(convertedRows[0][3]), 0.11);
  EXPECT_DOUBLE_EQ(std::stod(convertedRows[1][3]), 0.21);
  EXPECT_FALSE(
      FilesWithExtensionUnder(plotDir, ".svg").empty());

  std::filesystem::remove(NOISE_CONFIG_DIR / noiseFilename);
}

///////////////////////////////////////////
/// @brief Circuit-specific rejection-range plots include references and diagnostics.
///////////////////////////////////////////
TEST_F(VisualizationPipelineTest, RejectionRangesIncludeReferenceDiagnostics) {
  const std::filesystem::path testRoot =
      std::filesystem::temp_directory_path() /
      "FaultSimRejectionRangeVisualization";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);

  const std::filesystem::path configPath =
      testRoot / "rejection_ranges.ini";
  {
    std::ofstream config(configPath);
    ASSERT_TRUE(config.is_open());
    config
      << "[CodeInit]\n"
      << "CircuitLayouts = Memory(+X)\n"
      << "LogicalMetric = Infidelity\n"
      << "PhysicalMetric = ChannelInfidelity(WRST)\n"
      << "Encodings = None\n"
      << "Noises = Depolarizing[GateLevel(1|1|0.333)]\n"
      << "Decoders = Native\n"
      << "Simulators = StabilizerState\n\n"
      << "[CodeSim]\n"
      << "BatchSize = 10\n"
      << "ConvergenceThreshold = 0.1\n"
      << "MinPhysicalMetric = 1e-4\n"
      << "MaxPhysicalMetric = 1e-2\n"
      << "Resolution = 3\n"
      << "UseRejectionSampling = True\n"
      << "MinimumRejectionAcceptance = 0.85\n\n"
      << "[DataProcessing]\nDarkMode = True\n"
      << "ConfidenceLevel = 95\n"
      << "SweepFactors = RejectionRanges\n"
      << "PlotExtension = png\n"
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

  std::vector<std::string> arguments = {
      "FaultSim", configPath.string()};
  std::vector<char*> argv;
  argv.reserve(arguments.size());
  for (auto& argument : arguments) {
    argv.push_back(argument.data());
  }
  Configurator cfg(argv.size(), argv.data());
  ApplyTestPathRedirects();

  const std::filesystem::path visualizationRoot =
      RESULTS_PATH / "Visualizations" / "RejectionRanges" /
      FilesystemPathSanitizer(DEFAULT_PHYSICAL_METRIC);
  const std::filesystem::path dataRoot =
      RESULTS_PATH / "CollatedData" / "RejectionRanges" /
      FilesystemPathSanitizer(DEFAULT_PHYSICAL_METRIC);
  std::filesystem::remove_all(visualizationRoot);
  std::filesystem::remove_all(dataRoot);

  const bool priorResetCache = RESET_CACHE;
  RESET_CACHE = true;
  EXPECT_NO_THROW(RunVisualizationQuiet([&] {
    VisualizeRejectionRanges(cfg, DEFAULT_PHYSICAL_METRIC);
  }));
  RESET_CACHE = priorResetCache;
  EXPECT_GE(CountPngUnder(visualizationRoot), 2u);

  const auto dataFiles =
      FilesWithExtensionUnder(dataRoot, ".txt");
  ASSERT_FALSE(dataFiles.empty());
  std::unordered_map<std::string, std::string> coldData;
  bool foundDiagnosticRow = false;
  for (const auto& dataFile : dataFiles) {
    std::ifstream input(dataFile);
    std::ostringstream contents;
    contents << input.rdbuf();
    coldData[dataFile.string()] = contents.str();
    input.clear();
    input.seekg(0);
    std::string line;
    while (std::getline(input, line)) {
      if (line.empty()) {
        continue;
      }
      std::istringstream row(line);
      std::vector<std::string> columns;
      std::string column;
      while (row >> column) {
        columns.push_back(column);
      }
      if (columns.size() == 10u) {
        foundDiagnosticRow = true;
        break;
      }
    }
  }
  EXPECT_TRUE(foundDiagnosticRow);

  EXPECT_NO_THROW(RunVisualizationQuiet([&] {
    VisualizeRejectionRanges(cfg, DEFAULT_PHYSICAL_METRIC);
  }));
  for (const auto& dataFile :
       FilesWithExtensionUnder(dataRoot, ".txt")) {
    ASSERT_TRUE(coldData.contains(dataFile.string()));
    std::ifstream cachedInput(dataFile);
    std::ostringstream cachedContents;
    cachedContents << cachedInput.rdbuf();
    EXPECT_EQ(cachedContents.str(), coldData.at(dataFile.string()));
  }

  std::filesystem::remove_all(visualizationRoot);
  std::filesystem::remove_all(dataRoot);
  std::filesystem::remove_all(testRoot);
}

///////////////////////////////////////////
/// @brief `SamplingDistribution` and `QuasiDistribution` sweeps (normalized and full).
///
/// Calls both distribution plotting functions directly; uses resolution 4 to limit slice
/// count. Verifies: at least two PNGs under `Visualizations/` (multiple subfolders).
///////////////////////////////////////////
TEST_F(VisualizationPipelineTest, SamplingAndQuasiDistributions_RealChannel) {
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
        true, 0.0, TEST_PLOT_DARK_MODE);
    VisualizeDistributions(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DISTRIBUTION_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION,
        "SamplingDistribution",
        false, 0.0, TEST_PLOT_DARK_MODE);
    VisualizeDistributions(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DISTRIBUTION_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION,
        "QuasiDistribution",
        true, 0.0, TEST_PLOT_DARK_MODE);
    VisualizeDistributions(
        DEFAULT_NOISES,
        MIN_CHANNEL_INFIDELITY,
        MAX_CHANNEL_INFIDELITY,
        DISTRIBUTION_RESOLUTION,
        DEFAULT_PHYSICAL_METRIC,
        PLOT_EXTENSION,
        "QuasiDistribution",
        false, 0.0, TEST_PLOT_DARK_MODE);
  }));
  EXPECT_GE(CountPngUnder(resultsRoot / "Visualizations"), 2u);
}

////////////////////////////////////////////////////////////
/// @brief Verify circuit sweeps retain each estimator's numeric curve and confidence bounds.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, CircuitSweepKeepsEstimatorSeriesSeparate) {
  const std::filesystem::path sweepRoot = RESULTS_PATH / "Visualizations" /
      "Circuit(QubitCount)" / "NoisePlacement" / "AFTER";
  std::filesystem::remove_all(sweepRoot);
  const std::filesystem::path testRoot =
      std::filesystem::temp_directory_path() /
      "FaultSimCircuitEstimatorSweepViz";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);

  const std::vector<std::string> circuits = {
      "Random(Uniform|2|2|17|1)",
      "Random(Uniform|3|2|17|1)"};
  const std::vector<std::pair<std::string, double>> estimators = {
      {"IS", 0.10}, {"NIS", 0.20}, {"RIS", 0.30}};
  for (const auto& circuit : circuits) {
    const auto experimentPath = Experiment::GetExperimentPath(
        circuit,
        "None",
        "Depolarizing",
        DEFAULT_PHYSICAL_METRIC,
        "StabilizerState",
        "NATIVE");
    const std::filesystem::path collatedDir =
        RESULTS_PATH / "CollatedData" / experimentPath;
    std::filesystem::create_directories(collatedDir);
    for (const auto& [estimator, mean] : estimators) {
      WriteData(
          collatedDir / (estimator + "_Fit_Data.txt"),
          {{1e-3}, {mean}, {1e-4}, {mean - 0.01}, {mean + 0.01}});
    }
  }

  const std::filesystem::path configPath = testRoot / "circuit_sweep.ini";
  {
    std::ofstream cfg(configPath);
    ASSERT_TRUE(cfg.is_open());
    cfg
      << "[CodeInit]\n"
      << "CircuitLayouts = " << circuits[0] << ", " << circuits[1] << "\n"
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
      << "MaxPhysicalMetric = 1e-3\n"
      << "Resolution = 1\n\n"
      << "[DataProcessing]\nDarkMode = True\n"
      << "ConfidenceLevel = 99\n"
      << "MinLogicalView = 0.0\n"
      << "MaxLogicalView = 1.0\n"
      << "MetricAxisLogScale = false\n"
      << "SweptAxisLogScale = false\n"
      << "DisplayShadedUncertainty = false\n"
      << "SweepFactors = Circuit(QubitCount)\n"
      << "Estimator = IS, NIS, RIS\n"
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

  EXPECT_NO_THROW(RunVisualizationQuiet([&] { Visualization(cfg); }));

  const std::filesystem::path visualizationRoot =
      RESULTS_PATH / "Visualizations" / "Circuit(QubitCount)" /
      "NoisePlacement" / "AFTER";
  const auto svgFiles = FilesWithExtensionUnder(visualizationRoot, ".svg");
  const auto combined = std::find_if(
      svgFiles.begin(), svgFiles.end(), [](const auto& path) {
        return path.filename().string().rfind("Combined_Plot_", 0) == 0;
      });
  ASSERT_NE(combined, svgFiles.end());
  const std::string svg = ReadTextFile(*combined);
  EXPECT_NE(svg.find("Estimator: IS"), std::string::npos);
  EXPECT_NE(svg.find("Estimator: NIS"), std::string::npos);
  EXPECT_NE(svg.find("Estimator: RIS"), std::string::npos);
  const auto dataFiles = FilesWithExtensionUnder(visualizationRoot, ".txt");
  for (const auto& [estimator, mean] : estimators) {
    const auto dataFile = std::find_if(dataFiles.begin(), dataFiles.end(), [&](const auto& path) {
      return path.filename() == "Composite_Data.txt" && path.parent_path().filename() == estimator;
    });
    ASSERT_NE(dataFile, dataFiles.end()) << estimator;
    const auto data = ReadData(*dataFile);
    ASSERT_EQ(data.size(), 4u);
    for (const auto& column : data) {
      ASSERT_EQ(column.size(), 2u);
    }
    EXPECT_DOUBLE_EQ(data[0][0], 2.0);
    EXPECT_DOUBLE_EQ(data[0][1], 3.0);
    for (std::size_t row = 0; row < 2; ++row) {
      EXPECT_NEAR(data[1][row], mean, 1e-12) << estimator;
      EXPECT_NEAR(data[2][row], mean - 0.01, 1e-12) << estimator;
      EXPECT_NEAR(data[3][row], mean + 0.01, 1e-12) << estimator;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Verify fault count sweep overlay plot pipeline.
////////////////////////////////////////////////////////////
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
      << "[DataProcessing]\nDarkMode = True\n"
      << "ConfidenceLevel = 99\n"
      << "MinLogicalView = 0.0\n"
      << "MaxLogicalView = 1.0\n"
      << "MetricAxisLogScale = false\n"
      << "SweptAxisLogScale = false\n"
      << "DisplayShadedUncertainty = false\n"
      << "SweepFactors = FaultCount(1:2)\n"
      << "Estimator = NIS, RIS\n"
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
  WriteData(
      collatedDir / "RIS_Data_Real.txt",
      {{1.0, 2.0, 3.0},
       {0.96, 0.91, 0.81},
       {0.0008, 0.0018, 0.0028},
       {0.94, 0.89, 0.79},
       {0.98, 0.93, 0.83}});
  WriteData(
      collatedDir / "RIS_Data_Fit.txt",
      {{1.0, 2.0, 3.0, 4.0},
       {0.96, 0.92, 0.85, 0.80},
       {0.0008, 0.0018, 0.0018, 0.0028},
       {0.94, 0.90, 0.83, 0.78},
       {0.98, 0.94, 0.87, 0.82}});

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
  const std::filesystem::path risFitExpectationFile =
      faultCountPlotDir / (safeCircuit + "_RIS_FitExpectation.txt");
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
  ASSERT_TRUE(std::filesystem::exists(risFitExpectationFile));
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

////////////////////////////////////////////////////////////
/// @brief Verify a CliNR parent fault-count plot averages its two applicable stabilizer-set fixtures.
////////////////////////////////////////////////////////////
TEST_F(VisualizationPipelineTest, FaultCountSweepCliNRAveragesApplicableStabilizerSets) {
  const std::filesystem::path testRoot =
      std::filesystem::temp_directory_path() /
      "FaultSimCliNRFaultCountVizPipeline";
  std::filesystem::remove_all(testRoot);
  std::filesystem::create_directories(testRoot);

  const std::filesystem::path configPath = testRoot / "faultcount_clinr.ini";
  {
    std::ofstream cfg(configPath);
    ASSERT_TRUE(cfg.is_open());
    cfg
      << "[CodeInit]\n"
      << "CircuitLayouts = Memory(+Z)\n"
      << "LogicalMetric = Infidelity\n"
      << "PhysicalMetric = ChannelInfidelity(WRST)\n"
      << "Encodings = CliNR(2|1:2)\n"
      << "Noises = Depolarizing\n"
      << "Decoders = NATIVE\n\n"
      << "[CodeSim]\n"
      << "BatchSize = 10\n"
      << "ConvergenceThreshold = 0.1\n"
      << "MinPhysicalMetric = 1e-3\n"
      << "MaxPhysicalMetric = 1e-3\n"
      << "Resolution = 1\n\n"
      << "[DataProcessing]\nDarkMode = True\n"
      << "ConfidenceLevel = 99\n"
      << "MinLogicalView = 0.0\n"
      << "MaxLogicalView = 1.0\n"
      << "MetricAxisLogScale = false\n"
      << "SweptAxisLogScale = false\n"
      << "DisplayShadedUncertainty = false\n"
      << "SweepFactors = FaultCount(1:2)\n"
      << "Estimator = NIS\n"
      << "PlotExtension = png\n"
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

  const std::string circuitConfig = "Memory(+Z)";
  const std::vector<std::pair<std::string, double>> componentMeans = {
      {"CliNR(1|1)", 0.9},
      {"CliNR(1|2)", 0.7}};
  for (const auto& [componentEncoding, mean] : componentMeans) {
    const auto experimentPath = Experiment::GetExperimentPath(
        circuitConfig,
        componentEncoding,
        "Depolarizing",
        cfg.physicalMetric,
        "StabilizerState",
        "NATIVE",
        cfg.noisePlacement,
        cfg.decompositionApproximationTolerance);
    const std::filesystem::path collatedDir =
        RESULTS_PATH / "CollatedData" / experimentPath /
        ToScientificString(1e-3);
    std::filesystem::create_directories(collatedDir);
    const std::vector<std::vector<double>> series = {
        {1.0, 2.0},
        {mean, mean - 0.1},
        {1e-4, 1e-4},
        {mean - 0.02, mean - 0.12},
        {mean + 0.02, mean - 0.08}};
    WriteData(collatedDir / "NIS_Data_Real.txt", series);
    WriteData(collatedDir / "NIS_Data_Fit.txt", series);
  }

  EXPECT_NO_THROW(RunVisualizationQuiet([&] { Visualization(cfg); }));

  const auto parentExperimentPath = Experiment::GetExperimentPath(
      circuitConfig,
      cfg.encodings.front(),
      "Depolarizing",
      cfg.physicalMetric,
      "StabilizerState",
      "NATIVE",
      cfg.noisePlacement,
      cfg.decompositionApproximationTolerance);
  const std::filesystem::path faultCountPlotDir =
      RESULTS_PATH / "Visualizations" / "FaultCount" /
      parentExperimentPath / ToScientificString(1e-3);
  const std::string safeCircuit = SanitizeFilenameToken(circuitConfig);
  const auto averagedExact = ReadData(
      faultCountPlotDir /
      (safeCircuit + "_NIS_ExactExpectation.txt"));
  ASSERT_GE(averagedExact.size(), 2u);
  ASSERT_EQ(averagedExact[1].size(), 2u);
  EXPECT_NEAR(averagedExact[1][0], 0.8, 1e-12);
  EXPECT_NEAR(averagedExact[1][1], 0.7, 1e-12);
}
