////////////////////////////////////////////////////////////
/// @file Visualization.cpp
/// @brief Plotting implementation for circuit simulations and noise diagnostics.
///
/// Implements the public plotting entry points declared in Visualization.hpp, rendering GNUplot figures from
/// collated results and channel diagnostics.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Visualization.hpp"

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Collation/Collation.hpp>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Channel/Channel.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Progress/ProgressBar.hpp>
#include <Simulation/Utility/Operations.hpp>
#include <Simulation/Utility/Process.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Simulation/Visualization/CircuitTrace.hpp>
#include <Simulation/Visualization/VisualizationHelpers.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <execution>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <regex>
#include <set>
#include <stdexcept>
#include <syncstream>
#include <tuple>
#include <unordered_map>

////////////////////////////////////////////////////////////
/// @brief Factor applied to the smallest resolved channel strength to set the x-range minimum of strength plots.
////////////////////////////////////////////////////////////
static constexpr double VISUALIZATION_STRENGTH_AXIS_LOWER_FACTOR = 0.5;

////////////////////////////////////////////////////////////
/// @brief Factor applied to the largest resolved channel strength to set the x-range maximum of strength plots.
////////////////////////////////////////////////////////////
static constexpr double VISUALIZATION_STRENGTH_AXIS_UPPER_FACTOR = 1.5;

////////////////////////////////////////////////////////////
/// @brief Factor applied to the smallest plotted value to set the y-range minimum of channel diagnostic plots.
////////////////////////////////////////////////////////////
static constexpr double VISUALIZATION_Y_RANGE_LOWER_FACTOR = 0.9;

////////////////////////////////////////////////////////////
/// @brief Relative spread of a proxy-negativity series below which its y-range is widened.
////////////////////////////////////////////////////////////
static constexpr double VISUALIZATION_FLAT_SERIES_RELATIVE_SPREAD = 1e-1;

////////////////////////////////////////////////////////////
/// @brief Factor that lowers the y-range minimum of a flat proxy-negativity series.
////////////////////////////////////////////////////////////
static constexpr double VISUALIZATION_FLAT_SERIES_LOWER_FACTOR = 0.25;

////////////////////////////////////////////////////////////
/// @brief Factor that raises the y-range maximum of a flat proxy-negativity series.
////////////////////////////////////////////////////////////
static constexpr double VISUALIZATION_FLAT_SERIES_UPPER_FACTOR = 2.0;

////////////////////////////////////////////////////////////
/// @brief Factor applied to the smallest value to set the y-range minimum of the combined proxy-negativity plot.
////////////////////////////////////////////////////////////
static constexpr double VISUALIZATION_COMBINED_PROXY_NEGATIVITY_LOWER_FACTOR = 0.4;

////////////////////////////////////////////////////////////
/// @brief Trial weight at which a stratified trial-weight series stops.
////////////////////////////////////////////////////////////
static constexpr double VISUALIZATION_TRIAL_WEIGHT_LIMIT = 1000000.0;

////////////////////////////////////////////////////////////
/// @brief Physical metric value at which stratified trial weights are evaluated.
////////////////////////////////////////////////////////////
static constexpr double VISUALIZATION_TRIAL_WEIGHT_REFERENCE_METRIC = 1e-5;

////////////////////////////////////////////////////////////
/// @brief Number of fault counts, starting from zero, evaluated for each stratified trial-weight series.
////////////////////////////////////////////////////////////
static constexpr std::size_t VISUALIZATION_TRIAL_WEIGHT_FAULT_COUNT_LIMIT = 1000;

////////////////////////////////////////////////////////////
/// @brief Smallest x-range padding on each side of a sweep plot whose points share one x value.
////////////////////////////////////////////////////////////
static constexpr double VISUALIZATION_SINGLETON_SWEEP_MIN_PADDING = 1e-6;

////////////////////////////////////////////////////////////
/// @brief X-range padding on each side of a sweep plot whose points share one x value, relative to that value.
////////////////////////////////////////////////////////////
static constexpr double VISUALIZATION_SINGLETON_SWEEP_RELATIVE_PADDING = 0.01;

////////////////////////////////////////////////////////////
/// @brief Smallest y-range minimum of a sweep plot with a logarithmic y-axis.
////////////////////////////////////////////////////////////
static constexpr double VISUALIZATION_LOG_AXIS_FLOOR = 1e-16;

////////////////////////////////////////////////////////////
/// @brief Largest number of legend entries kept beside the plot; more entries move the legend below it.
////////////////////////////////////////////////////////////
static constexpr int VISUALIZATION_SIDE_LEGEND_MAX_ENTRIES = 12;

////////////////////////////////////////////////////////////
/// @brief Width and height, in pixels, a canvas must exceed before a bottom legend enlarges it.
////////////////////////////////////////////////////////////
static constexpr int VISUALIZATION_MIN_EXPANDABLE_CANVAS_SIZE = 100;

////////////////////////////////////////////////////////////
/// @brief Legend font size assumed when the configured key font names no size.
////////////////////////////////////////////////////////////
static constexpr int VISUALIZATION_DEFAULT_KEY_FONT_SIZE = 20;

////////////////////////////////////////////////////////////
/// @brief Canvas pixels added per legend row and key-font point when a bottom legend enlarges the canvas.
////////////////////////////////////////////////////////////
static constexpr double VISUALIZATION_LEGEND_ROW_PIXELS_PER_POINT = 2.2;

////////////////////////////////////////////////////////////
/// @brief Padding on each side of a linear axis whose equal finite limits are zero.
////////////////////////////////////////////////////////////
static constexpr double VISUALIZATION_SINGLETON_ZERO_PADDING = 0.5;

////////////////////////////////////////////////////////////
/// @brief Padding on each side of a linear axis with equal nonzero finite limits, relative to the limit.
////////////////////////////////////////////////////////////
static constexpr double VISUALIZATION_SINGLETON_LINEAR_RELATIVE_PADDING = 0.05;

////////////////////////////////////////////////////////////
/// @brief GNUplot point type, a filled circle, used for a series without an explicit point type.
////////////////////////////////////////////////////////////
static constexpr int VISUALIZATION_DEFAULT_POINT_TYPE = 7;

////////////////////////////////////////////////////////////
/// @brief Smallest difference allowed between conversions of one value through different active mappings.
////////////////////////////////////////////////////////////
static constexpr double VISUALIZATION_CONVERSION_ABSOLUTE_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Relative difference allowed between conversions of one value through different active mappings.
////////////////////////////////////////////////////////////
static constexpr double VISUALIZATION_CONVERSION_RELATIVE_TOLERANCE = 1e-3;

////////////////////////////////////////////////////////////
/// @brief Smallest probability coverage, as a fraction, used to choose the automatic fault-count plot range.
///
/// ComputeSignificantFaultCountRange() applies the same lower clamp to the coverage it receives.
////////////////////////////////////////////////////////////
static constexpr double VISUALIZATION_MIN_CONFIDENCE_COVERAGE = 1e-12;

const std::vector<std::string>& GetVisualizationDecoders(
    const Configurator& cfg,
    const std::string& encoding,
    const std::string& circuit,
    std::map<std::pair<std::string, std::string>, std::vector<std::string>>& selections) {
  const auto key = std::make_pair(encoding, circuit);
  if (const auto found = selections.find(key); found != selections.end()) {
    return found->second;
  }
  auto decoders = cfg.decoders;
  for (const auto& component : Circuit::GetComponentCircuitConfigurations(circuit)) {
    for (const auto& concrete : Encoding::GetComponentEncodingSchemes(
             encoding, component, {cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution})) {
      Encoding probe(concrete);
      decoders = Encoding::FilterSupportedDecoders(probe(), decoders);
    }
  }
  return selections.emplace(key, std::move(decoders)).first->second;
}

void Visualization(const Configurator& cfg) {
  for (const auto& sweepFactor : cfg.sweepFactors) {
    const auto [sweepFactorRoot, sweepFactorAttribute] = ParseParameterizedIdentifier(sweepFactor);
    if (sweepFactorRoot == "CircuitDiagrams") {
      VisualizeCircuitDiagrams(
          cfg,
          (RemoveWhitespace(sweepFactor) == "CircuitDiagrams")
              ? CIRCUIT_DIAGRAM_DEFAULT_RECORD_LIMIT
              : ParseSize(sweepFactorAttribute, "SweepFactors CircuitDiagrams"));
    } else if (sweepFactorRoot == "ChannelInfidelity") {
      RequireExactPhysicalSweepFactor(sweepFactor, sweepFactorRoot, sweepFactorAttribute);
      VisualizeChannelInfidelitySweepCurves(
          cfg, CanonicalChannelPhysicalMetric(sweepFactorAttribute, "SweepFactors ChannelInfidelity"));
    } else if (sweepFactor == "ChannelStrength") {
      VisualizeChannelStrength(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric("", "SweepFactors ChannelStrength"),
          cfg.plotExtension,
          cfg.decompositionApproximationTolerance,
          cfg.darkMode);
    } else if (sweepFactorRoot == "ChannelStrength") {
      RequireExactPhysicalSweepFactor(sweepFactor, sweepFactorRoot, sweepFactorAttribute);
      VisualizeChannelStrength(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric(sweepFactorAttribute, "SweepFactors ChannelStrength"),
          cfg.plotExtension,
          cfg.decompositionApproximationTolerance,
          cfg.darkMode);
    } else if (sweepFactor == "StratifiedTrialWeight") {
      VisualizeStratifiedTrialWeight(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric("", "SweepFactors StratifiedTrialWeight"),
          cfg.plotExtension,
          cfg.decompositionApproximationTolerance,
          cfg.darkMode);
    } else if (sweepFactorRoot == "StratifiedTrialWeight") {
      RequireExactPhysicalSweepFactor(sweepFactor, sweepFactorRoot, sweepFactorAttribute);
      VisualizeStratifiedTrialWeight(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric(sweepFactorAttribute, "SweepFactors StratifiedTrialWeight"),
          cfg.plotExtension,
          cfg.decompositionApproximationTolerance,
          cfg.darkMode);
    } else if (sweepFactor == "Negativity") {
      VisualizeNegativity(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric("", "SweepFactors Negativity"),
          cfg.plotExtension,
          cfg.decompositionApproximationTolerance,
          cfg.darkMode);
    } else if (sweepFactorRoot == "Negativity") {
      RequireExactPhysicalSweepFactor(sweepFactor, sweepFactorRoot, sweepFactorAttribute);
      VisualizeNegativity(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric(sweepFactorAttribute, "SweepFactors Negativity"),
          cfg.plotExtension,
          cfg.decompositionApproximationTolerance,
          cfg.darkMode);
    } else if (sweepFactor == "RejectionRanges") {
      VisualizeRejectionRanges(cfg, CanonicalChannelPhysicalMetric("", "SweepFactors RejectionRanges"));
    } else if (sweepFactorRoot == "RejectionRanges") {
      RequireExactPhysicalSweepFactor(sweepFactor, sweepFactorRoot, sweepFactorAttribute);
      VisualizeRejectionRanges(
          cfg, CanonicalChannelPhysicalMetric(sweepFactorAttribute, "SweepFactors RejectionRanges"));
    } else if (sweepFactor == "ProxyNegativity") {
      VisualizeProxyNegativity(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric("", "SweepFactors ProxyNegativity"),
          cfg.plotExtension,
          cfg.verbose,
          cfg.decompositionApproximationTolerance,
          cfg.darkMode);
    } else if (sweepFactorRoot == "ProxyNegativity") {
      RequireExactPhysicalSweepFactor(sweepFactor, sweepFactorRoot, sweepFactorAttribute);
      VisualizeProxyNegativity(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric(sweepFactorAttribute, "SweepFactors ProxyNegativity"),
          cfg.plotExtension,
          cfg.verbose,
          cfg.decompositionApproximationTolerance,
          cfg.darkMode);
    } else if (sweepFactor == "FaultProbability") {
      VisualizeFaultProbability(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric("", "SweepFactors FaultProbability"),
          cfg.plotExtension,
          cfg.decompositionApproximationTolerance,
          cfg.darkMode);
    } else if (sweepFactorRoot == "FaultProbability") {
      RequireExactPhysicalSweepFactor(sweepFactor, sweepFactorRoot, sweepFactorAttribute);
      VisualizeFaultProbability(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric(sweepFactorAttribute, "SweepFactors FaultProbability"),
          cfg.plotExtension,
          cfg.decompositionApproximationTolerance,
          cfg.darkMode);
    } else if (sweepFactorRoot == "SamplingDistribution" || sweepFactorRoot == "QuasiDistribution") {
      RequireExactPhysicalSweepFactor(sweepFactor, sweepFactorRoot, sweepFactorAttribute);
      const std::string diagnosticPhysicalMetric =
          CanonicalChannelPhysicalMetric(sweepFactorAttribute, "SweepFactors " + sweepFactorRoot);
      VisualizeDistributions(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          diagnosticPhysicalMetric,
          cfg.plotExtension,
          sweepFactorRoot,
          true,
          cfg.decompositionApproximationTolerance,
          cfg.darkMode);
      VisualizeDistributions(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          diagnosticPhysicalMetric,
          cfg.plotExtension,
          sweepFactorRoot,
          false,
          cfg.decompositionApproximationTolerance,
          cfg.darkMode);
    } else if (sweepFactorRoot == "FaultCount") {
      if (std::find(cfg.simulators.begin(), cfg.simulators.end(), "StabilizerState") != cfg.simulators.end()) {
        VisualizeFaultCountInternal(cfg, sweepFactorAttribute);
      }
    } else {
      VisualizeSweepFactorCurves(cfg, sweepFactorRoot, sweepFactorAttribute);
    }
  }
}

void VisualizeChannelInfidelitySweepCurves(const Configurator& cfg, const std::string& requestedPhysicalMetric) {
  std::map<std::pair<std::string, std::string>, std::vector<std::string>> decoderSelections;
  const auto phaseStart = std::chrono::steady_clock::now();
  const auto styles = BuildMetricSeriesStyles(cfg);

  bool monoCircuit = (cfg.circuitConfigs.size() == 1);
  bool monoDecoder = (cfg.decoders.size() == 1);
  bool monoNoise = (cfg.noises.size() == 1);
  bool monoEncoding = (cfg.encodings.size() == 1);
  bool monoSimulator = (cfg.simulators.size() == 1);
  const bool plotInfidelity = (cfg.logicalMetric == "Infidelity");
  const std::string dependentVariable = "Logical " + cfg.logicalMetric;
  const bool displayLinearReference = (cfg.displayLinearReference && plotInfidelity);
  const std::string physicalAxisLabel = PhysicalMetricDisplayLabel(requestedPhysicalMetric);
  const std::string visualizationProgressLabel = "Visualization | Channel Infidelity | " + physicalAxisLabel;
  auto AppendPlotTerm = [](std::string base, const std::string& term) {
    if (term.empty()) {
      return base;
    }
    return base.empty() ? term : base + " | " + term;
  };

  std::filesystem::path outputDir =
      RESULTS_PATH / "Visualizations" / "ChannelInfidelity" / SanitizeFilenameToken(requestedPhysicalMetric);
  const std::filesystem::path combinedOutputDir =
      outputDir / "NoisePlacement" / NoisePlacementToString(cfg.noisePlacement);
  std::filesystem::path inputDir = RESULTS_PATH / "CollatedData";
  if (ShouldInvalidateDataCache("Visualization", "")) {
    ClearCachePath(combinedOutputDir);
  }
  std::filesystem::create_directories(combinedOutputDir);

  std::filesystem::path combinedImageFilename =
      combinedOutputDir / ("Combined_Plot_" + GetTimestamp() + "." + cfg.plotExtension);
  PlotCommandConfig combinedPlotCommandConfig;
  combinedPlotCommandConfig.darkMode = cfg.darkMode;
  combinedPlotCommandConfig.plotExtension = cfg.plotExtension;
  combinedPlotCommandConfig.imageFilename = combinedImageFilename.string();
  combinedPlotCommandConfig.dependentVariable = dependentVariable;
  combinedPlotCommandConfig.independentVariable = physicalAxisLabel;
  combinedPlotCommandConfig.xLogScale = cfg.sweptAxisLogScale;
  combinedPlotCommandConfig.yLogScale = cfg.metricAxisLogScale;
  combinedPlotCommandConfig.useErrorBarsForUncertainty = (!cfg.displayShadedUncertainty);
  combinedPlotCommandConfig.displayLinearReference = displayLinearReference;
  combinedPlotCommandConfig.subtitle = MakeMonoSubtitle(
      monoCircuit,
      cfg.circuitConfigs[0],
      monoDecoder,
      cfg.decoders[0],
      monoNoise,
      cfg.noises[0],
      monoEncoding,
      cfg.encodings[0]);
  if (monoSimulator) {
    combinedPlotCommandConfig.subtitle =
        AppendPlotTerm(combinedPlotCommandConfig.subtitle, "Simulator: " + cfg.simulators.front());
  }
  combinedPlotCommandConfig.subtitle = AppendPlotTerm(
      combinedPlotCommandConfig.subtitle, "Noise Placement: " + NoisePlacementToString(cfg.noisePlacement));

  double combinedXMax = 0.0;
  double combinedXMin = 1.0;
  double combinedYMax = 0.0;
  double combinedYMin = 1.0;

  std::size_t numPlotTasks = 0;
  for (const auto& circuitConfig : cfg.circuitConfigs) {
    numPlotTasks += 1;
    const auto componentCircuitConfigs = Circuit::GetComponentCircuitConfigurations(circuitConfig);
    if (componentCircuitConfigs.size() > 1) {
      numPlotTasks += componentCircuitConfigs.size();
    }
  }
  std::size_t simulatorSeriesCount = 0;
  for (const auto& simulatorIdentifier : cfg.simulators) {
    simulatorSeriesCount += ((simulatorIdentifier == "StabilizerState") ? cfg.estimators.size() : 1);
  }
  numPlotTasks *= cfg.decoders.size() * cfg.noises.size() * cfg.encodings.size() * simulatorSeriesCount;
  ProgressBar progressBar(numPlotTasks + 1);
  std::size_t skippedMissingDataTerms = 0;
  std::size_t skippedMalformedDataTerms = 0;
  std::size_t skippedStaleDataTerms = 0;
  std::size_t skippedMetricConversionPoints = 0;
  std::set<std::filesystem::path> warnedFolders;
  std::size_t affectedMetricConversionTerms = 0;
  std::size_t emptyMetricConversionTerms = 0;
  std::vector<std::string> renderCommands;
  std::set<std::filesystem::path> clearedDirectories;
  double dataReadSeconds = 0;
  double dataWriteSeconds = 0;

  auto RenderChannelInfidelityPlot = [&](const std::string& targetCircuitConfig,
                                         const std::string& decoder,
                                         const std::string& noise,
                                         const std::string& encoding,
                                         const std::string& simulatorIdentifier,
                                         const std::string& estimator,
                                         const std::string& color,
                                         int dashType,
                                         int pointType,
                                         bool appendToCombined) {
    progressBar.StartTask();

    std::filesystem::path experimentPath = Experiment::GetExperimentPath(
        targetCircuitConfig,
        encoding,
        noise,
        cfg.physicalMetric,
        simulatorIdentifier,
        decoder,
        cfg.noisePlacement,
        cfg.decompositionApproximationTolerance);

    const std::string estimatorSuffix = (estimator.empty() ? "" : "_" + estimator);
    std::filesystem::path imageFilename =
        outputDir / experimentPath / ("Plot" + estimatorSuffix + "_" + GetTimestamp() + "." + cfg.plotExtension);
    if (ShouldInvalidateDataCache("Visualization", "") &&
        clearedDirectories.insert(imageFilename.parent_path()).second) {
      ClearCachePath(imageFilename.parent_path());
    }

    const std::string fitDataFilename = (estimator.empty() ? "Fit_Data.txt" : estimator + "_Fit_Data.txt");
    std::filesystem::path dataFilename = inputDir / experimentPath / fitDataFilename;
    if (!std::filesystem::exists(dataFilename)) {
      ++skippedMissingDataTerms;
      progressBar.EndTask("Channel Infidelity | " + physicalAxisLabel);
      return;
    }
    if (!CollatedFolderIsCurrent(
            dataFilename.parent_path(), ConfiguredCollationSettings(cfg, simulatorIdentifier), warnedFolders)) {
      ++skippedStaleDataTerms;
      progressBar.EndTask("Channel Infidelity | " + physicalAxisLabel);
      return;
    }
    const auto readStart = std::chrono::steady_clock::now();
    auto stored = ReadCollatedDataIfReadable(dataFilename);
    dataReadSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - readStart).count();
    if (!stored.has_value()) {
      ++skippedMissingDataTerms;
      progressBar.EndTask("Channel Infidelity | " + physicalAxisLabel);
      return;
    }
    const auto& dataVectors = *stored;
    if (dataVectors.size() < COLLATED_SERIES_COLUMNS || dataVectors[0].empty()) {
      ++skippedMalformedDataTerms;
      progressBar.EndTask("Channel Infidelity | " + physicalAxisLabel);
      return;
    }
    std::vector<double> channelInfidelities = dataVectors[0];
    std::vector<double> metricMeans = dataVectors[1];
    std::vector<double> lowerCIs = dataVectors[3];
    std::vector<double> upperCIs = dataVectors[4];
    if (metricMeans.size() != channelInfidelities.size() || lowerCIs.size() != channelInfidelities.size() ||
        upperCIs.size() != channelInfidelities.size()) {
      ++skippedMalformedDataTerms;
      progressBar.EndTask("Channel Infidelity | " + physicalAxisLabel);
      return;
    }
    for (std::size_t dataIndex = 0; dataIndex < metricMeans.size(); ++dataIndex) {
      MapCollatedInfidelityToSweepPlotMetric(
          plotInfidelity, metricMeans[dataIndex], lowerCIs[dataIndex], upperCIs[dataIndex]);
    }

    if (requestedPhysicalMetric != cfg.physicalMetric) {
      const auto noiseRange = std::make_tuple(cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution);
      Circuit conversionCircuit(
          targetCircuitConfig,
          noise,
          noiseRange,
          cfg.physicalMetric,
          encoding,
          {decoder},
          simulatorIdentifier,
          cfg.quickSimulation,
          cfg.noisePlacement,
          cfg.decompositionApproximationTolerance);
      const Noise& conversionNoise = conversionCircuit().noise;
      bool termContainsSkippedConversion = false;
      std::size_t validMetricConversionPoints = 0;
      for (double& channelInfidelity : channelInfidelities) {
        channelInfidelity = ConvertChannelPhysicalMetricValue(
            conversionNoise, channelInfidelity, cfg.physicalMetric, requestedPhysicalMetric);
        if (std::isnan(channelInfidelity)) {
          ++skippedMetricConversionPoints;
          termContainsSkippedConversion = true;
        } else {
          ++validMetricConversionPoints;
        }
      }
      if (termContainsSkippedConversion) {
        ++affectedMetricConversionTerms;
      }
      if (validMetricConversionPoints == 0) {
        ++emptyMetricConversionTerms;
        progressBar.EndTask("Channel Infidelity | " + physicalAxisLabel);
        return;
      }
    }

    std::filesystem::path plotDataFilename = dataFilename;
    std::string shadedUncertaintyColumns = "1:4:5";
    std::string errorBarUncertaintyColumns = "1:2:4:5";
    std::filesystem::create_directories(imageFilename.parent_path());
    if (!plotInfidelity || requestedPhysicalMetric != cfg.physicalMetric) {
      plotDataFilename = imageFilename.parent_path() /
          ((estimator.empty() ? "" : estimator + "_") + "Fit_Data_" + SanitizeFilenameToken(requestedPhysicalMetric) +
           (plotInfidelity ? "" : "_Fidelity") + ".txt");
      const auto writeStart = std::chrono::steady_clock::now();
      WriteData(plotDataFilename, {channelInfidelities, metricMeans, lowerCIs, upperCIs});
      dataWriteSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - writeStart).count();
      shadedUncertaintyColumns = "1:3:4";
      errorBarUncertaintyColumns = "1:2:3:4";
    }

    double xMin = cfg.minPhysicalView;
    double xMax = cfg.maxPhysicalView;
    double yMin = cfg.minLogicalView;
    double yMax = cfg.maxLogicalView;

    // A singleton has no horizontal area to shade; retain its interval as error bars.
    const bool singleton = std::all_of(channelInfidelities.begin(), channelInfidelities.end(), [&](double x) {
      return x == channelInfidelities.front();
    });
    const bool shadeUncertainty = (cfg.displayShadedUncertainty && !singleton);

    PlotCommandConfig plotCommandConfig;
    plotCommandConfig.darkMode = cfg.darkMode;
    plotCommandConfig.plotExtension = cfg.plotExtension;
    plotCommandConfig.imageFilename = imageFilename.string();
    plotCommandConfig.dependentVariable = dependentVariable;
    plotCommandConfig.independentVariable = physicalAxisLabel;
    plotCommandConfig.subtitle = AppendPlotTerm(
        AppendPlotTerm(
            MakeMonoSubtitle(true, targetCircuitConfig, true, decoder, true, noise, true, encoding),
            "Simulator: " + simulatorIdentifier),
        "Noise Placement: " + NoisePlacementToString(cfg.noisePlacement));
    if (!estimator.empty()) {
      plotCommandConfig.subtitle = AppendPlotTerm(plotCommandConfig.subtitle, "Estimator: " + estimator);
    }
    plotCommandConfig.xMax = xMax;
    plotCommandConfig.xMin = xMin;
    plotCommandConfig.yMax = yMax;
    plotCommandConfig.yMin = yMin;
    plotCommandConfig.xLogScale = cfg.sweptAxisLogScale;
    plotCommandConfig.yLogScale = cfg.metricAxisLogScale;
    plotCommandConfig.useErrorBarsForUncertainty = !shadeUncertainty;
    plotCommandConfig.displayLinearReference = displayLinearReference;
    plotCommandConfig.dataFileInfo.emplace_back(
        plotDataFilename.string(),
        shadeUncertainty ? shadedUncertaintyColumns : errorBarUncertaintyColumns,
        "",
        color,
        -1);
    plotCommandConfig.dataFileInfo.emplace_back(plotDataFilename.string(), "1:2", "", color, dashType);
    plotCommandConfig.dataSeriesPointTypes[0] = 0;
    // Mark collated evaluation points, never the dense physical-fit grid.
    std::filesystem::path markerFile;
    if (pointType != 0) {
      const auto source =
          dataFilename.parent_path() / (estimator.empty() ? "Collated_Data.txt" : estimator + "_Collated_Data.txt");
      if (auto read = ReadCollatedDataIfReadable(source)) {
        auto& points = *read;
        if (points.size() >= 2 && points[0].size() == points[1].size()) {
          if (!plotInfidelity) {
            for (auto& value : points[1]) {
              value = 1.0 - value;
            }
          }
          if (requestedPhysicalMetric != cfg.physicalMetric) {
            Circuit conversionCircuit(
                targetCircuitConfig,
                noise,
                std::make_tuple(cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution),
                cfg.physicalMetric,
                encoding,
                {decoder},
                simulatorIdentifier,
                cfg.quickSimulation,
                cfg.noisePlacement,
                cfg.decompositionApproximationTolerance);
            for (auto& value : points[0]) {
              value = ConvertChannelPhysicalMetricValue(
                  conversionCircuit().noise, value, cfg.physicalMetric, requestedPhysicalMetric);
            }
          }
          markerFile = imageFilename.parent_path() / (estimator + "_MetricMarkers.txt");
          WriteData(markerFile, {points[0], points[1]});
          plotCommandConfig.dataSeriesStyles[2] = "points";
          plotCommandConfig.dataSeriesPointTypes[2] = pointType;
          plotCommandConfig.dataFileInfo.emplace_back(markerFile.string(), "1:2", "", color, -1);
        }
      }
    }

    renderCommands.push_back(BuildGnuplotCommand(plotCommandConfig));

    if (appendToCombined) {
      combinedXMax = std::max(combinedXMax, xMax);
      combinedYMax = std::max(combinedYMax, yMax);
      combinedXMin = std::min(combinedXMin, xMin);
      combinedYMin = std::min(combinedYMin, yMin);

      combinedPlotCommandConfig.dataFileInfo.emplace_back(
          plotDataFilename.string(),
          shadeUncertainty ? shadedUncertaintyColumns : errorBarUncertaintyColumns,
          "",
          color,
          -1);
      if (singleton) {
        combinedPlotCommandConfig.dataSeriesStyles[combinedPlotCommandConfig.dataFileInfo.size() - 1] = "yerrorbars";
      }
      std::string monoPlotLabel = MakeMonoSubtitle(
          !monoCircuit, targetCircuitConfig, !monoDecoder, decoder, !monoNoise, noise, !monoEncoding, encoding);
      if (!monoSimulator) {
        monoPlotLabel = AppendPlotTerm(monoPlotLabel, "Simulator: " + simulatorIdentifier);
      }
      if (!estimator.empty()) {
        monoPlotLabel = AppendPlotTerm(monoPlotLabel, "Estimator: " + estimator);
      }
      combinedPlotCommandConfig.dataFileInfo.emplace_back(
          plotDataFilename.string(), "1:2", monoPlotLabel, color, dashType);
      const auto curveIndex = combinedPlotCommandConfig.dataFileInfo.size() - 1;
      combinedPlotCommandConfig.dataSeriesPointTypes[curveIndex - 1] = 0;
      if (!markerFile.empty()) {
        const auto markerIndex = combinedPlotCommandConfig.dataFileInfo.size();
        combinedPlotCommandConfig.dataSeriesStyles[markerIndex] = "points";
        combinedPlotCommandConfig.dataSeriesPointTypes[markerIndex] = pointType;
        combinedPlotCommandConfig.dataFileInfo.emplace_back(markerFile.string(), "1:2", monoPlotLabel, color, -1);
        // One legend entry combines the curve's dash and the marker's shape.
        combinedPlotCommandConfig.dataSeriesStyles[curveIndex] = "linespoints-key";
        combinedPlotCommandConfig.dataSeriesPointTypes[curveIndex] = pointType;
        std::get<2>(combinedPlotCommandConfig.dataFileInfo.back()).clear();
      }
    }

    progressBar.EndTask();
  };

  for (const auto& circuitConfig : cfg.circuitConfigs) {
    const auto componentCircuitConfigs = Circuit::GetComponentCircuitConfigurations(circuitConfig);
    const bool hasCompositeComponents = (componentCircuitConfigs.size() > 1);
    for (std::size_t decoderIndex = 0; decoderIndex < cfg.decoders.size(); ++decoderIndex) {
      const auto& decoder = cfg.decoders[decoderIndex];
      for (const auto& noise : cfg.noises) {
        for (const auto& encoding : cfg.encodings) {
          for (std::size_t simulatorIndex = 0; simulatorIndex < cfg.simulators.size(); ++simulatorIndex) {
            const auto& simulatorIdentifier = cfg.simulators[simulatorIndex];
            const auto& decoders = GetVisualizationDecoders(cfg, encoding, circuitConfig, decoderSelections);
            if (std::find(decoders.begin(), decoders.end(), decoder) == decoders.end()) {
              continue;
            }
            const std::vector<std::string> estimatorSeries =
                ((simulatorIdentifier == "StabilizerState") ? cfg.estimators : std::vector<std::string>{""});
            for (std::size_t estimatorIndex = 0; estimatorIndex < estimatorSeries.size(); ++estimatorIndex) {
              const auto& estimator = estimatorSeries[estimatorIndex];
              const auto style =
                  styles.Get(circuitConfig, noise, encoding, simulatorIdentifier, decoder, estimator, cfg.darkMode);
              RenderChannelInfidelityPlot(
                  circuitConfig,
                  decoder,
                  noise,
                  encoding,
                  simulatorIdentifier,
                  estimator,
                  style.color,
                  style.dashType,
                  style.pointType,
                  true);
              if (hasCompositeComponents) {
                for (const auto& componentCircuitConfig : componentCircuitConfigs) {
                  const auto componentStyle = styles.Get(
                      componentCircuitConfig, noise, encoding, simulatorIdentifier, decoder, estimator, cfg.darkMode);
                  RenderChannelInfidelityPlot(
                      componentCircuitConfig,
                      decoder,
                      noise,
                      encoding,
                      simulatorIdentifier,
                      estimator,
                      componentStyle.color,
                      componentStyle.dashType,
                      componentStyle.pointType,
                      false);
                }
              }
            }
          }
        }
      }
    }
  }

  combinedPlotCommandConfig.xMax = combinedXMax;
  combinedPlotCommandConfig.xMin = combinedXMin;
  combinedPlotCommandConfig.yMax = combinedYMax;
  combinedPlotCommandConfig.yMin = combinedYMin;

  auto ReportSkippedPlotData = [&]() {
    const auto skippedTotal = skippedMissingDataTerms + skippedMalformedDataTerms + skippedStaleDataTerms;
    if (Verbose() && skippedTotal > 0) {
      std::cerr << "Warning: Visualization skipped " << skippedTotal << " ChannelInfidelity plot terms ("
                << skippedMissingDataTerms << " missing, " << skippedMalformedDataTerms << " malformed, "
                << skippedStaleDataTerms << " from other collation settings).\n";
    }
    if (Verbose() && skippedMetricConversionPoints > 0) {
      std::cerr << "Warning: Visualization skipped " << skippedMetricConversionPoints
                << " ChannelInfidelity data points across " << affectedMetricConversionTerms
                << " plot terms because active localized AVG/WRST mappings disagreed; " << emptyMetricConversionTerms
                << " plot terms had no convertible points.\n";
    }
  };

  if (combinedPlotCommandConfig.dataFileInfo.empty()) {
    ExecuteGnuplotCommands(renderCommands);
    progressBar.StartTask();
    progressBar.EndTask(visualizationProgressLabel);
    ReportSkippedPlotData();
    return;
  }

  progressBar.StartTask();
  renderCommands.push_back(BuildGnuplotCommand(combinedPlotCommandConfig));
  if (!Quiet()) {
    std::cout << "ChannelInfidelity: rendering " << renderCommands.size() << " plots in parallel" << std::endl;
  }
  const auto renderStart = std::chrono::steady_clock::now();
  ExecuteGnuplotCommands(renderCommands);
  if (!Quiet()) {
    std::cout << "ChannelInfidelity: phase seconds: preparation="
              << std::chrono::duration<double>(renderStart - phaseStart).count()
              << " rendering=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - renderStart).count()
              << " data-read=" << dataReadSeconds << " data-write=" << dataWriteSeconds << '\n';
  }
  progressBar.EndTask(visualizationProgressLabel);
  ReportSkippedPlotData();
}

void VisualizeChannelStrength(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    std::size_t resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension,
    const double decompositionApproximationTolerance,
    bool darkMode) {
  const auto noiseRange = std::make_tuple(minNoiseParameter, maxNoiseParameter, resolution);
  std::vector<Noise> configuredNoises;
  configuredNoises.reserve(noises.size());
  std::size_t seriesCount = 0;
  for (const std::string& noiseScheme : noises) {
    configuredNoises.emplace_back(
        noiseScheme, noiseRange, physicalMetric, NoisePlacement::AFTER, decompositionApproximationTolerance);
    const Noise& noise = configuredNoises.back();
    seriesCount += noise.GetChannelCount() * (noise.UseTwoQubitChannels() ? 2 : 1);
  }

  const std::filesystem::path physicalMetricPath = SanitizeFilenameToken(physicalMetric);
  const std::string physicalMetricLabel = PhysicalMetricDisplayLabel(physicalMetric);
  std::filesystem::path outputDir = RESULTS_PATH / "Visualizations" / "ChannelStrength" / physicalMetricPath;
  std::filesystem::path dataDir = RESULTS_PATH / "CollatedData" / "ChannelStrength" / physicalMetricPath;
  if (ShouldInvalidateDataCache("Visualization", "")) {
    ClearCachePath(outputDir);
    ClearCachePath(dataDir);
  }
  std::filesystem::create_directories(outputDir);
  std::filesystem::create_directories(dataDir);

  std::filesystem::path combinedImageFilename = outputDir / ("Combined_ChannelStrength." + plotExtension);
  PlotCommandConfig combinedPlotConfig;
  combinedPlotConfig.darkMode = darkMode;
  combinedPlotConfig.plotExtension = plotExtension;
  combinedPlotConfig.imageFilename = combinedImageFilename.string();
  combinedPlotConfig.independentVariable = "Channel Strength";
  combinedPlotConfig.dependentVariable = physicalMetricLabel;
  combinedPlotConfig.yMin = minNoiseParameter;
  combinedPlotConfig.yMax = maxNoiseParameter;

  std::vector<double> noiseParameters = GenerateRange(minNoiseParameter, maxNoiseParameter, resolution);

  ProgressBar progressBar(seriesCount + 1);
  int colorIndex = 0;
  double combinedXMin = std::numeric_limits<double>::max();
  double combinedXMax = -std::numeric_limits<double>::max();
  double combinedYMin = std::numeric_limits<double>::max();
  double combinedYMax = -std::numeric_limits<double>::max();
  for (const Noise& noise : configuredNoises) {
    std::vector<std::size_t> arities = {1};
    if (noise.UseTwoQubitChannels()) {
      arities.push_back(2);
    }

    for (std::size_t channelIndex = 0; channelIndex < noise.GetChannelCount(); ++channelIndex) {
      const Channel& channel = noise.GetChannel(channelIndex);
      const std::string channelIdentifier = channel().GetChannelIdentifier();
      const std::string channelIdentifierPath = channel().GetChannelIdentifier(true);

      for (const std::size_t arity : arities) {
        const std::string seriesLabel = channelIdentifier + " | " + std::to_string(arity) + "Q";
        progressBar.StartTask("Channel Strength | " + physicalMetricLabel + " | " + seriesLabel);

        const std::filesystem::path relativeSeriesPath = std::filesystem::path(noise.GetNoiseCacheIdentifier(true)) /
            ("Channel_" + std::to_string(channelIndex)) / channelIdentifierPath / (std::to_string(arity) + "Q");
        const std::filesystem::path channelDataDir = dataDir / relativeSeriesPath;
        const std::filesystem::path channelOutputDir = outputDir / relativeSeriesPath;
        std::filesystem::create_directories(channelDataDir);
        std::filesystem::create_directories(channelOutputDir);

        const std::filesystem::path imageFilename = channelOutputDir / ("ChannelStrength." + plotExtension);
        PlotCommandConfig plotConfig;
        plotConfig.darkMode = darkMode;
        plotConfig.plotExtension = plotExtension;
        plotConfig.imageFilename = imageFilename.string();
        plotConfig.independentVariable = "Channel Strength";
        plotConfig.dependentVariable = physicalMetricLabel;
        plotConfig.subtitle = noise.GetNoiseIdentifier() + " | " + seriesLabel;
        plotConfig.yMin = minNoiseParameter;
        plotConfig.yMax = maxNoiseParameter;

        std::vector<double> channelStrengths;
        std::vector<double> achievedInfidelities;
        double channelXMin = std::numeric_limits<double>::max();
        double channelXMax = -std::numeric_limits<double>::max();
        for (const double noiseParameter : noiseParameters) {
          const double channelInfidelity = channel().ResolveChannelInfidelity(noiseParameter, arity, physicalMetric);
          const double channelStrength = channel().GetStrength(channelInfidelity, arity);
          channelStrengths.push_back(channelStrength);
          achievedInfidelities.push_back(
              (physicalMetric == "ChannelInfidelity(AVG)")
                  ? CalculateAverageChannelInfidelity(channel().GetKrausOperators(channelInfidelity, arity))
                  : channelInfidelity);
          channelXMin = std::min(channelXMin, channelStrength);
          channelXMax = std::max(channelXMax, channelStrength);
        }

        plotConfig.xMin = channelXMin * VISUALIZATION_STRENGTH_AXIS_LOWER_FACTOR;
        plotConfig.xMax = channelXMax * VISUALIZATION_STRENGTH_AXIS_UPPER_FACTOR;
        plotConfig.yMin = *std::min_element(achievedInfidelities.begin(), achievedInfidelities.end());
        plotConfig.yMax = *std::max_element(achievedInfidelities.begin(), achievedInfidelities.end());
        combinedYMin = std::min(combinedYMin, plotConfig.yMin);
        combinedYMax = std::max(combinedYMax, plotConfig.yMax);
        combinedXMin = std::min(combinedXMin, channelXMin);
        combinedXMax = std::max(combinedXMax, channelXMax);

        const std::filesystem::path dataFile = channelDataDir / "ChannelStrength_Data.txt";
        WriteData(dataFile, {channelStrengths, achievedInfidelities});

        const int dashIndex = static_cast<int>((arity - 1) % DASH_TYPES.size());
        plotConfig.dataFileInfo.emplace_back(dataFile.string(), "1:2", "", COLORS[colorIndex], DASH_TYPES[dashIndex]);
        combinedPlotConfig.dataFileInfo.emplace_back(
            dataFile.string(), "1:2", seriesLabel, COLORS[colorIndex], DASH_TYPES[dashIndex]);

        ExecuteGnuplotCommand(BuildGnuplotCommand(plotConfig));
        progressBar.EndTask();
        colorIndex = (colorIndex + 1) % COLORS.size();
      }
    }
  }

  if (combinedPlotConfig.dataFileInfo.empty()) {
    progressBar.StartTask();
    progressBar.EndTask("Visualization | Channel Strength | " + physicalMetricLabel);
    return;
  }

  combinedPlotConfig.xMin = combinedXMin * VISUALIZATION_STRENGTH_AXIS_LOWER_FACTOR;
  combinedPlotConfig.xMax = combinedXMax * VISUALIZATION_STRENGTH_AXIS_UPPER_FACTOR;
  combinedPlotConfig.yMin = combinedYMin;
  combinedPlotConfig.yMax = combinedYMax;

  progressBar.StartTask();
  ExecuteGnuplotCommand(BuildGnuplotCommand(combinedPlotConfig));
  progressBar.EndTask("Visualization | Channel Strength | " + physicalMetricLabel);
}

void VisualizeFaultProbability(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    std::size_t resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension,
    const double decompositionApproximationTolerance,
    bool darkMode) {
  const auto noiseRange = std::make_tuple(minNoiseParameter, maxNoiseParameter, resolution);
  std::vector<Noise> configuredNoises;
  configuredNoises.reserve(noises.size());
  std::size_t seriesCount = 0;
  for (const std::string& noiseScheme : noises) {
    configuredNoises.emplace_back(
        noiseScheme, noiseRange, physicalMetric, NoisePlacement::AFTER, decompositionApproximationTolerance);
    const Noise& noise = configuredNoises.back();
    seriesCount += noise.GetChannelCount() * (noise.UseTwoQubitChannels() ? 2 : 1);
  }

  const std::filesystem::path physicalMetricPath = SanitizeFilenameToken(physicalMetric);
  const std::string physicalMetricLabel = PhysicalMetricDisplayLabel(physicalMetric);
  std::filesystem::path outputDir = RESULTS_PATH / "Visualizations" / "FaultProbability" / physicalMetricPath;
  std::filesystem::path dataDir = RESULTS_PATH / "CollatedData" / "FaultProbability" / physicalMetricPath;
  if (ShouldInvalidateDataCache("Visualization", "")) {
    ClearCachePath(outputDir);
    ClearCachePath(dataDir);
  }
  std::filesystem::create_directories(outputDir);
  std::filesystem::create_directories(dataDir);

  std::filesystem::path combinedImageFilename =
      outputDir / ("Combined_FaultProbability_" + GetTimestamp() + "." + plotExtension);
  PlotCommandConfig combinedPlotConfig;
  combinedPlotConfig.darkMode = darkMode;
  combinedPlotConfig.plotExtension = plotExtension;
  combinedPlotConfig.imageFilename = combinedImageFilename.string();
  combinedPlotConfig.independentVariable = physicalMetricLabel;
  combinedPlotConfig.dependentVariable = "Fault Probability";
  combinedPlotConfig.xMin = minNoiseParameter;
  combinedPlotConfig.xMax = maxNoiseParameter;

  std::vector<double> noiseParameters = GenerateRange(minNoiseParameter, maxNoiseParameter, resolution);

  ProgressBar progressBar(seriesCount + 1);
  int colorIndex = 0;
  double combinedYMin = std::numeric_limits<double>::max();
  double combinedYMax = -std::numeric_limits<double>::max();
  for (const Noise& noise : configuredNoises) {
    std::vector<std::size_t> arities = {1};
    if (noise.UseTwoQubitChannels()) {
      arities.push_back(2);
    }

    for (std::size_t channelIndex = 0; channelIndex < noise.GetChannelCount(); ++channelIndex) {
      const Channel& channel = noise.GetChannel(channelIndex);
      const std::string channelIdentifier = channel().GetChannelIdentifier();
      const std::string channelIdentifierPath = channel().GetChannelIdentifier(true);

      for (const std::size_t arity : arities) {
        const std::string seriesLabel = channelIdentifier + " | " + std::to_string(arity) + "Q";
        progressBar.StartTask("Fault Probability | " + physicalMetricLabel + " | " + seriesLabel);

        const std::filesystem::path relativeSeriesPath = std::filesystem::path(noise.GetNoiseCacheIdentifier(true)) /
            ("Channel_" + std::to_string(channelIndex)) / channelIdentifierPath / (std::to_string(arity) + "Q");
        const std::filesystem::path channelDataDir = dataDir / relativeSeriesPath;
        const std::filesystem::path channelOutputDir = outputDir / relativeSeriesPath;
        std::filesystem::create_directories(channelDataDir);
        std::filesystem::create_directories(channelOutputDir);

        const std::filesystem::path imageFilename = channelOutputDir / ("FaultProbability." + plotExtension);
        PlotCommandConfig plotConfig;
        plotConfig.darkMode = darkMode;
        plotConfig.plotExtension = plotExtension;
        plotConfig.imageFilename = imageFilename.string();
        plotConfig.independentVariable = physicalMetricLabel;
        plotConfig.dependentVariable = "Fault Probability";
        plotConfig.subtitle = noise.GetNoiseIdentifier() + " | " + seriesLabel;
        plotConfig.xMin = minNoiseParameter;
        plotConfig.xMax = maxNoiseParameter;

        std::vector<double> faultProbabilities;
        double channelYMin = std::numeric_limits<double>::max();
        double channelYMax = -std::numeric_limits<double>::max();
        for (const double noiseParameter : noiseParameters) {
          const double channelInfidelity = channel().ResolveChannelInfidelity(noiseParameter, arity, physicalMetric);
          const auto& samplingDistribution = channel().GetSamplingDistribution(
              channelInfidelity, arity, noise.GetDecompositionApproximationTolerance());

          double faultProbability = 0.0;
          for (const auto& [operation, probability] : samplingDistribution) {
            if (operation != "I") {
              faultProbability += probability;
            }
          }

          faultProbabilities.push_back(faultProbability);
          channelYMin = std::min(channelYMin, faultProbability);
          channelYMax = std::max(channelYMax, faultProbability);
        }

        plotConfig.yMin = VISUALIZATION_Y_RANGE_LOWER_FACTOR * channelYMin;
        plotConfig.yMax = VISUALIZATION_Y_RANGE_UPPER_FACTOR * channelYMax;
        combinedYMin = std::min(combinedYMin, channelYMin);
        combinedYMax = std::max(combinedYMax, channelYMax);

        const std::filesystem::path dataFile = channelDataDir / "FaultProbability_Data.txt";
        WriteData(dataFile, {noiseParameters, faultProbabilities});

        const int dashIndex = static_cast<int>((arity - 1) % DASH_TYPES.size());
        plotConfig.dataFileInfo.emplace_back(dataFile.string(), "1:2", "", COLORS[colorIndex], DASH_TYPES[dashIndex]);
        combinedPlotConfig.dataFileInfo.emplace_back(
            dataFile.string(), "1:2", seriesLabel, COLORS[colorIndex], DASH_TYPES[dashIndex]);

        ExecuteGnuplotCommand(BuildGnuplotCommand(plotConfig));
        progressBar.EndTask();
        colorIndex = (colorIndex + 1) % COLORS.size();
      }
    }
  }

  if (combinedPlotConfig.dataFileInfo.empty()) {
    progressBar.StartTask();
    progressBar.EndTask("Visualization | Fault Probability | " + physicalMetricLabel);
    return;
  }

  combinedPlotConfig.yMin = VISUALIZATION_Y_RANGE_LOWER_FACTOR * combinedYMin;
  combinedPlotConfig.yMax = VISUALIZATION_Y_RANGE_UPPER_FACTOR * combinedYMax;

  progressBar.StartTask();
  ExecuteGnuplotCommand(BuildGnuplotCommand(combinedPlotConfig));
  progressBar.EndTask("Visualization | Fault Probability | " + physicalMetricLabel);
}

void VisualizeNegativity(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    std::size_t resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension,
    const double decompositionApproximationTolerance,
    bool darkMode) {
  const auto noiseRange = std::make_tuple(minNoiseParameter, maxNoiseParameter, resolution);
  std::vector<Noise> configuredNoises;
  configuredNoises.reserve(noises.size());
  std::size_t seriesCount = 0;
  for (const std::string& noiseScheme : noises) {
    configuredNoises.emplace_back(
        noiseScheme, noiseRange, physicalMetric, NoisePlacement::AFTER, decompositionApproximationTolerance);
    const Noise& noise = configuredNoises.back();
    seriesCount += noise.GetChannelCount() * (noise.UseTwoQubitChannels() ? 2 : 1);
  }

  const std::filesystem::path physicalMetricPath = SanitizeFilenameToken(physicalMetric);
  const std::string physicalMetricLabel = PhysicalMetricDisplayLabel(physicalMetric);
  std::filesystem::path outputDir = RESULTS_PATH / "Visualizations" / "Negativity" / physicalMetricPath;
  std::filesystem::path dataDir = RESULTS_PATH / "CollatedData" / "Negativity" / physicalMetricPath;
  if (ShouldInvalidateDataCache("Visualization", "")) {
    ClearCachePath(outputDir);
    ClearCachePath(dataDir);
  }
  std::filesystem::create_directories(outputDir);
  std::filesystem::create_directories(dataDir);

  std::filesystem::path combinedImageFilename =
      outputDir / ("Combined_Negativity_" + GetTimestamp() + "." + plotExtension);
  PlotCommandConfig combinedPlotConfig;
  combinedPlotConfig.darkMode = darkMode;
  combinedPlotConfig.plotExtension = plotExtension;
  combinedPlotConfig.imageFilename = combinedImageFilename.string();
  combinedPlotConfig.independentVariable = physicalMetricLabel;
  combinedPlotConfig.dependentVariable = "Negativity";
  combinedPlotConfig.xMin = minNoiseParameter;
  combinedPlotConfig.xMax = maxNoiseParameter;

  std::vector<double> noiseParameters = GenerateRange(minNoiseParameter, maxNoiseParameter, resolution);

  ProgressBar progressBar(seriesCount + 1);
  int colorIndex = 0;
  double combinedYMin = std::numeric_limits<double>::max();
  double combinedYMax = -std::numeric_limits<double>::max();
  for (const Noise& noise : configuredNoises) {
    std::vector<std::size_t> arities = {1};
    if (noise.UseTwoQubitChannels()) {
      arities.push_back(2);
    }

    for (std::size_t channelIndex = 0; channelIndex < noise.GetChannelCount(); ++channelIndex) {
      const Channel& channel = noise.GetChannel(channelIndex);
      const std::string channelIdentifier = channel().GetChannelIdentifier();
      const std::string channelIdentifierPath = channel().GetChannelIdentifier(true);

      for (const std::size_t arity : arities) {
        const std::string seriesLabel = channelIdentifier + " | " + std::to_string(arity) + "Q";
        progressBar.StartTask("Negativity | " + physicalMetricLabel + " | " + seriesLabel);

        const std::filesystem::path relativeSeriesPath = std::filesystem::path(noise.GetNoiseCacheIdentifier(true)) /
            ("Channel_" + std::to_string(channelIndex)) / channelIdentifierPath / (std::to_string(arity) + "Q");
        const std::filesystem::path channelDataDir = dataDir / relativeSeriesPath;
        const std::filesystem::path channelOutputDir = outputDir / relativeSeriesPath;

        std::vector<double> validNoiseParameters;
        std::vector<double> negativities;
        double channelYMin = std::numeric_limits<double>::max();
        double channelYMax = -std::numeric_limits<double>::max();
        for (const double noiseParameter : noiseParameters) {
          std::unordered_map<std::string, double> quasiDistribution;
          try {
            const double channelInfidelity = channel().ResolveChannelInfidelity(noiseParameter, arity, physicalMetric);
            quasiDistribution = channel().GetQuasiDistribution(
                channelInfidelity, arity, noise.GetDecompositionApproximationTolerance());
          } catch (const std::exception&) {
            continue;
          }

          double negativity = 0.0;
          for (const auto& [operation, quasiProbability] : quasiDistribution) {
            (void)operation;
            if (quasiProbability < 0.0) {
              negativity += std::abs(quasiProbability);
            }
          }

          if (negativity == 0.0) {
            continue;
          }

          validNoiseParameters.push_back(noiseParameter);
          negativities.push_back(negativity);
          channelYMin = std::min(channelYMin, negativity);
          channelYMax = std::max(channelYMax, negativity);
        }

        if (negativities.empty()) {
          progressBar.EndTask();
          continue;
        }

        std::filesystem::create_directories(channelDataDir);
        std::filesystem::create_directories(channelOutputDir);

        const std::filesystem::path imageFilename = channelOutputDir / ("Negativity." + plotExtension);
        PlotCommandConfig plotConfig;
        plotConfig.darkMode = darkMode;
        plotConfig.plotExtension = plotExtension;
        plotConfig.imageFilename = imageFilename.string();
        plotConfig.independentVariable = physicalMetricLabel;
        plotConfig.dependentVariable = "Negativity";
        plotConfig.subtitle = noise.GetNoiseIdentifier() + " | " + seriesLabel;
        plotConfig.xMin = minNoiseParameter;
        plotConfig.xMax = maxNoiseParameter;
        plotConfig.yMin = channelYMin * VISUALIZATION_Y_RANGE_LOWER_FACTOR;
        plotConfig.yMax = channelYMax * VISUALIZATION_Y_RANGE_UPPER_FACTOR;

        combinedYMin = std::min(combinedYMin, channelYMin);
        combinedYMax = std::max(combinedYMax, channelYMax);

        const std::filesystem::path dataFile = channelDataDir / "Negativity_Data.txt";
        WriteData(dataFile, {validNoiseParameters, negativities});

        const int dashIndex = static_cast<int>((arity - 1) % DASH_TYPES.size());
        plotConfig.dataFileInfo.emplace_back(dataFile.string(), "1:2", "", COLORS[colorIndex], DASH_TYPES[dashIndex]);
        combinedPlotConfig.dataFileInfo.emplace_back(
            dataFile.string(), "1:2", seriesLabel, COLORS[colorIndex], DASH_TYPES[dashIndex]);

        ExecuteGnuplotCommand(BuildGnuplotCommand(plotConfig));
        progressBar.EndTask();
        colorIndex = (colorIndex + 1) % COLORS.size();
      }
    }
  }

  if (combinedPlotConfig.dataFileInfo.empty()) {
    progressBar.StartTask();
    progressBar.EndTask("Visualization | Negativity | " + physicalMetricLabel);
    return;
  }

  combinedPlotConfig.yMin = combinedYMin * VISUALIZATION_Y_RANGE_LOWER_FACTOR;
  combinedPlotConfig.yMax = combinedYMax * VISUALIZATION_Y_RANGE_UPPER_FACTOR;

  progressBar.StartTask();
  ExecuteGnuplotCommand(BuildGnuplotCommand(combinedPlotConfig));
  progressBar.EndTask("Visualization | Negativity | " + physicalMetricLabel);
}

void VisualizeProxyNegativity(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    std::size_t resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension,
    bool verbose,
    const double decompositionApproximationTolerance,
    bool darkMode) {
  const auto noiseRange = std::make_tuple(minNoiseParameter, maxNoiseParameter, resolution);
  std::vector<Noise> configuredNoises;
  configuredNoises.reserve(noises.size());
  std::size_t seriesCount = 0;
  for (const std::string& noiseScheme : noises) {
    configuredNoises.emplace_back(
        noiseScheme, noiseRange, physicalMetric, NoisePlacement::AFTER, decompositionApproximationTolerance);
    const Noise& noise = configuredNoises.back();
    seriesCount += noise.GetChannelCount() * (noise.UseTwoQubitChannels() ? 2 : 1);
  }

  std::map<std::string, double> maxProxyNegativities;

  const std::filesystem::path physicalMetricPath = SanitizeFilenameToken(physicalMetric);
  const std::string physicalMetricLabel = PhysicalMetricDisplayLabel(physicalMetric);
  std::filesystem::path outputDir = RESULTS_PATH / "Visualizations" / "ProxyNegativity" / physicalMetricPath;
  std::filesystem::path dataDir = RESULTS_PATH / "CollatedData" / "ProxyNegativity" / physicalMetricPath;
  if (ShouldInvalidateDataCache("Visualization", "")) {
    ClearCachePath(outputDir);
    ClearCachePath(dataDir);
  }
  std::filesystem::create_directories(outputDir);
  std::filesystem::create_directories(dataDir);

  std::filesystem::path combinedImageFilename =
      outputDir / ("Combined_ProxyNegativity_" + GetTimestamp() + "." + plotExtension);
  PlotCommandConfig combinedPlotConfig;
  combinedPlotConfig.darkMode = darkMode;
  combinedPlotConfig.plotExtension = plotExtension;
  combinedPlotConfig.imageFilename = combinedImageFilename.string();
  combinedPlotConfig.independentVariable = physicalMetricLabel;
  combinedPlotConfig.dependentVariable = "Proxy Negativity";
  combinedPlotConfig.xMin = minNoiseParameter;
  combinedPlotConfig.xMax = maxNoiseParameter;

  std::vector<double> noiseParameters = GenerateRange(minNoiseParameter, maxNoiseParameter, resolution);

  ProgressBar progressBar(seriesCount + 1);
  int colorIndex = 0;
  double combinedYMin = std::numeric_limits<double>::max();
  double combinedYMax = -std::numeric_limits<double>::max();
  for (const Noise& noise : configuredNoises) {
    std::vector<std::size_t> arities = {1};
    if (noise.UseTwoQubitChannels()) {
      arities.push_back(2);
    }

    for (std::size_t channelIndex = 0; channelIndex < noise.GetChannelCount(); ++channelIndex) {
      const Channel& channel = noise.GetChannel(channelIndex);
      const std::string channelIdentifier = channel().GetChannelIdentifier();
      const std::string channelIdentifierPath = channel().GetChannelIdentifier(true);

      for (const std::size_t arity : arities) {
        const std::string seriesLabel = channelIdentifier + " | " + std::to_string(arity) + "Q";
        progressBar.StartTask("Proxy Negativity | " + physicalMetricLabel + " | " + seriesLabel);

        const std::filesystem::path relativeSeriesPath = std::filesystem::path(noise.GetNoiseCacheIdentifier(true)) /
            ("Channel_" + std::to_string(channelIndex)) / channelIdentifierPath / (std::to_string(arity) + "Q");
        const std::filesystem::path channelDataDir = dataDir / relativeSeriesPath;
        const std::filesystem::path channelOutputDir = outputDir / relativeSeriesPath;

        std::vector<double> validNoiseParameters;
        std::vector<double> proxyNegativities;
        double channelYMin = std::numeric_limits<double>::max();
        double channelYMax = -std::numeric_limits<double>::max();
        for (const double noiseParameter : noiseParameters) {
          std::unordered_map<std::string, double> quasiDistribution;
          try {
            const double channelInfidelity = channel().ResolveChannelInfidelity(noiseParameter, arity, physicalMetric);
            quasiDistribution = channel().GetQuasiDistribution(
                channelInfidelity, arity, noise.GetDecompositionApproximationTolerance());
          } catch (const std::exception&) {
            continue;
          }

          double identityWeight = 0.0;
          if (quasiDistribution.contains("I")) {
            identityWeight = quasiDistribution.at("I");
          }
          const double gamma = 1.0 - identityWeight;

          double proxyNegativity = 0.0;
          for (const auto& [operation, quasiProbability] : quasiDistribution) {
            (void)operation;
            if (quasiProbability < 0.0) {
              proxyNegativity += std::abs(quasiProbability) / gamma;
            }
          }

          if (proxyNegativity == 0.0) {
            continue;
          }

          validNoiseParameters.push_back(noiseParameter);
          proxyNegativities.push_back(proxyNegativity);
          channelYMin = std::min(channelYMin, proxyNegativity);
          channelYMax = std::max(channelYMax, proxyNegativity);
        }

        if (proxyNegativities.empty()) {
          progressBar.EndTask();
          continue;
        }

        maxProxyNegativities[noise.GetNoiseIdentifier() + " | " + seriesLabel] = channelYMax;
        std::filesystem::create_directories(channelDataDir);
        std::filesystem::create_directories(channelOutputDir);

        combinedYMin = std::min(combinedYMin, channelYMin);
        combinedYMax = std::max(combinedYMax, channelYMax);
        if (std::abs(channelYMin - channelYMax) / channelYMax < VISUALIZATION_FLAT_SERIES_RELATIVE_SPREAD) {
          channelYMin *= VISUALIZATION_FLAT_SERIES_LOWER_FACTOR;
          channelYMax *= VISUALIZATION_FLAT_SERIES_UPPER_FACTOR;
        }

        const std::filesystem::path imageFilename = channelOutputDir / ("ProxyNegativity." + plotExtension);
        PlotCommandConfig plotConfig;
        plotConfig.darkMode = darkMode;
        plotConfig.plotExtension = plotExtension;
        plotConfig.imageFilename = imageFilename.string();
        plotConfig.independentVariable = physicalMetricLabel;
        plotConfig.dependentVariable = "Proxy Negativity";
        plotConfig.subtitle = noise.GetNoiseIdentifier() + " | " + seriesLabel;
        plotConfig.xMin = minNoiseParameter;
        plotConfig.xMax = maxNoiseParameter;
        plotConfig.yMin = channelYMin * VISUALIZATION_Y_RANGE_LOWER_FACTOR;
        plotConfig.yMax = channelYMax * VISUALIZATION_Y_RANGE_UPPER_FACTOR;

        const std::filesystem::path dataFile = channelDataDir / "ProxyNegativity_Data.txt";
        WriteData(dataFile, {validNoiseParameters, proxyNegativities});

        const int dashIndex = static_cast<int>((arity - 1) % DASH_TYPES.size());
        plotConfig.dataFileInfo.emplace_back(dataFile.string(), "1:2", "", COLORS[colorIndex], DASH_TYPES[dashIndex]);
        combinedPlotConfig.dataFileInfo.emplace_back(
            dataFile.string(), "1:2", seriesLabel, COLORS[colorIndex], DASH_TYPES[dashIndex]);

        ExecuteGnuplotCommand(BuildGnuplotCommand(plotConfig));
        progressBar.EndTask();
        colorIndex = (colorIndex + 1) % COLORS.size();
      }
    }
  }

  if (combinedPlotConfig.dataFileInfo.empty()) {
    progressBar.StartTask();
    progressBar.EndTask("Visualization | Proxy Negativity | " + physicalMetricLabel);
    return;
  }

  combinedPlotConfig.yMin = combinedYMin * VISUALIZATION_COMBINED_PROXY_NEGATIVITY_LOWER_FACTOR;
  combinedPlotConfig.yMax = combinedYMax * VISUALIZATION_Y_RANGE_UPPER_FACTOR;

  progressBar.StartTask();
  ExecuteGnuplotCommand(BuildGnuplotCommand(combinedPlotConfig));
  progressBar.EndTask("Visualization | Proxy Negativity | " + physicalMetricLabel);

  if (verbose) {
    std::cout << "Maximum Proxy Negativity for each channel:\n";
    for (const auto& [channelScheme, maxProxyNegativity] : maxProxyNegativities) {
      std::cout << channelScheme << "\t" << maxProxyNegativity << std::endl;
    }
    std::cout << "\n";
  }
}

void VisualizeStratifiedTrialWeight(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    std::size_t resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension,
    const double decompositionApproximationTolerance,
    bool darkMode) {
  const auto noiseRange = std::make_tuple(minNoiseParameter, maxNoiseParameter, resolution);
  std::vector<Noise> configuredNoises;
  configuredNoises.reserve(noises.size());
  std::size_t seriesCount = 0;
  for (const std::string& noiseScheme : noises) {
    configuredNoises.emplace_back(
        noiseScheme, noiseRange, physicalMetric, NoisePlacement::AFTER, decompositionApproximationTolerance);
    const Noise& noise = configuredNoises.back();
    seriesCount += noise.GetChannelCount() * (noise.UseTwoQubitChannels() ? 2 : 1);
  }

  const std::filesystem::path physicalMetricPath = SanitizeFilenameToken(physicalMetric);
  const std::string physicalMetricLabel = PhysicalMetricDisplayLabel(physicalMetric);
  std::filesystem::path outputDir = RESULTS_PATH / "Visualizations" / "StratifiedTrialWeight" / physicalMetricPath;
  std::filesystem::path dataDir = RESULTS_PATH / "CollatedData" / "StratifiedTrialWeight" / physicalMetricPath;
  if (ShouldInvalidateDataCache("Visualization", "")) {
    ClearCachePath(outputDir);
    ClearCachePath(dataDir);
  }
  std::filesystem::create_directories(outputDir);
  std::filesystem::create_directories(dataDir);

  std::filesystem::path combinedImageFilename =
      outputDir / ("Combined_StratifiedTrialWeight_" + GetTimestamp() + "." + plotExtension);
  PlotCommandConfig combinedPlotConfig;
  combinedPlotConfig.darkMode = darkMode;
  combinedPlotConfig.plotExtension = plotExtension;
  combinedPlotConfig.imageFilename = combinedImageFilename.string();
  combinedPlotConfig.independentVariable = "Fault Count k";
  combinedPlotConfig.dependentVariable = "Trial Weight w_k";
  combinedPlotConfig.xLogScale = false;
  combinedPlotConfig.yLogScale = true;
  combinedPlotConfig.xLabelFormat = "%.0f";

  ProgressBar progressBar(seriesCount + 1);

  int colorIndex = 0;
  std::size_t minMaxFaultIndex = std::numeric_limits<std::size_t>::max();
  double combinedYMin = std::numeric_limits<double>::max();
  double combinedYMax = -std::numeric_limits<double>::max();
  for (const Noise& noise : configuredNoises) {
    std::vector<std::size_t> arities = {1};
    if (noise.UseTwoQubitChannels()) {
      arities.push_back(2);
    }

    for (std::size_t channelIndex = 0; channelIndex < noise.GetChannelCount(); ++channelIndex) {
      const Channel& channel = noise.GetChannel(channelIndex);
      const std::string channelIdentifier = channel().GetChannelIdentifier();
      const std::string channelIdentifierPath = channel().GetChannelIdentifier(true);

      for (const std::size_t arity : arities) {
        const std::string seriesLabel = channelIdentifier + " | " + std::to_string(arity) + "Q";
        progressBar.StartTask("Stratified Trial Weight | " + physicalMetricLabel + " | " + seriesLabel);

        const std::filesystem::path relativeSeriesPath = std::filesystem::path(noise.GetNoiseCacheIdentifier(true)) /
            ("Channel_" + std::to_string(channelIndex)) / channelIdentifierPath / (std::to_string(arity) + "Q");
        const std::filesystem::path channelDataDir = dataDir / relativeSeriesPath;
        const std::filesystem::path channelOutputDir = outputDir / relativeSeriesPath;

        std::unordered_map<std::string, double> quasiDistribution;
        try {
          const double channelInfidelity =
              channel().ResolveChannelInfidelity(VISUALIZATION_TRIAL_WEIGHT_REFERENCE_METRIC, arity, physicalMetric);
          quasiDistribution =
              channel().GetQuasiDistribution(channelInfidelity, arity, noise.GetDecompositionApproximationTolerance());
        } catch (const std::exception&) {
          progressBar.EndTask();
          continue;
        }

        double identityWeight = 0.0;
        if (quasiDistribution.contains("I")) {
          identityWeight = quasiDistribution.at("I");
        }
        const double gamma = 1.0 - identityWeight;

        double proxyNegativity = 0.0;
        for (const auto& [operation, quasiProbability] : quasiDistribution) {
          (void)operation;
          if (quasiProbability < 0.0) {
            proxyNegativity += std::abs(quasiProbability) / gamma;
          }
        }

        std::vector<double> faultCounts;
        std::vector<double> trialWeights;
        bool foundMaxFaultIndex = false;
        std::size_t maxFaultIndex = 0;
        const double base = 1.0 + 2.0 * proxyNegativity;

        for (std::size_t faultIndex = 0; faultIndex < VISUALIZATION_TRIAL_WEIGHT_FAULT_COUNT_LIMIT; ++faultIndex) {
          const double trialWeight = std::pow(base, faultIndex);
          faultCounts.push_back(faultIndex);
          trialWeights.push_back(trialWeight);
          if (trialWeight >= VISUALIZATION_TRIAL_WEIGHT_LIMIT) {
            foundMaxFaultIndex = true;
            maxFaultIndex = faultIndex;
            break;
          }
        }

        if (!foundMaxFaultIndex) {
          maxFaultIndex = faultCounts.size() - 1;
        }

        if (trialWeights.empty()) {
          progressBar.EndTask();
          continue;
        }

        std::filesystem::create_directories(channelDataDir);
        std::filesystem::create_directories(channelOutputDir);

        minMaxFaultIndex = std::min(minMaxFaultIndex, maxFaultIndex);
        const double channelYMin = *std::min_element(trialWeights.begin(), trialWeights.end());
        const double channelYMax = *std::max_element(trialWeights.begin(), trialWeights.end());
        combinedYMin = std::min(combinedYMin, channelYMin);
        combinedYMax = std::max(combinedYMax, channelYMax);

        const std::filesystem::path imageFilename = channelOutputDir / ("StratifiedTrialWeight." + plotExtension);
        PlotCommandConfig plotConfig;
        plotConfig.darkMode = darkMode;
        plotConfig.plotExtension = plotExtension;
        plotConfig.imageFilename = imageFilename.string();
        plotConfig.independentVariable = "Fault Count k";
        plotConfig.dependentVariable = "Trial Weight w_k";
        plotConfig.subtitle = noise.GetNoiseIdentifier() + " | " + seriesLabel;
        plotConfig.xLogScale = false;
        plotConfig.yLogScale = true;
        plotConfig.xLabelFormat = "%.0f";
        plotConfig.xMin = 0.0;
        plotConfig.xMax = maxFaultIndex;
        plotConfig.yMin = channelYMin * VISUALIZATION_Y_RANGE_LOWER_FACTOR;
        plotConfig.yMax = channelYMax * VISUALIZATION_Y_RANGE_UPPER_FACTOR;

        const std::filesystem::path dataFile = channelDataDir / "StratifiedTrialWeight_Data.txt";
        WriteData(dataFile, {faultCounts, trialWeights});

        const int dashIndex = static_cast<int>((arity - 1) % DASH_TYPES.size());
        plotConfig.dataFileInfo.emplace_back(dataFile.string(), "1:2", "", COLORS[colorIndex], DASH_TYPES[dashIndex]);
        combinedPlotConfig.dataFileInfo.emplace_back(
            dataFile.string(), "1:2", seriesLabel, COLORS[colorIndex], DASH_TYPES[dashIndex]);

        ExecuteGnuplotCommand(BuildGnuplotCommand(plotConfig));
        progressBar.EndTask();
        colorIndex = (colorIndex + 1) % COLORS.size();
      }
    }
  }

  if (combinedPlotConfig.dataFileInfo.empty()) {
    progressBar.StartTask();
    progressBar.EndTask("Visualization | Stratified Trial Weight | " + physicalMetricLabel);
    return;
  }

  combinedPlotConfig.xMin = 0.0;
  combinedPlotConfig.xMax = minMaxFaultIndex;
  combinedPlotConfig.yMin = combinedYMin * VISUALIZATION_Y_RANGE_LOWER_FACTOR;
  combinedPlotConfig.yMax = combinedYMax * VISUALIZATION_Y_RANGE_UPPER_FACTOR;

  progressBar.StartTask();
  ExecuteGnuplotCommand(BuildGnuplotCommand(combinedPlotConfig));
  progressBar.EndTask("Visualization | Stratified Trial Weight | " + physicalMetricLabel);
}

void VisualizeRejectionRanges(const Configurator& cfg, const std::string& physicalMetric) {
  std::map<std::pair<std::string, std::string>, std::vector<std::string>> decoderSelections;
  const std::string physicalMetricLabel = PhysicalMetricDisplayLabel(physicalMetric);
  const std::filesystem::path physicalMetricPath = SanitizeFilenameToken(physicalMetric);
  const std::filesystem::path outputDir = RESULTS_PATH / "Visualizations" / "RejectionRanges" / physicalMetricPath;
  const std::filesystem::path dataDir = RESULTS_PATH / "CollatedData" / "RejectionRanges" / physicalMetricPath;
  if (ShouldInvalidateDataCache("Visualization", "")) {
    ClearCachePath(outputDir);
    ClearCachePath(dataDir);
  }
  std::filesystem::create_directories(outputDir);
  std::filesystem::create_directories(dataDir);

  const std::filesystem::path combinedDataFile = dataDir / "Combined_RejectionRanges_Data.txt";
  std::ofstream combinedOutput(combinedDataFile);
  if (!combinedOutput.is_open()) {
    throw std::runtime_error("VisualizeRejectionRanges: failed to open " + combinedDataFile.string() + ".");
  }

  std::unordered_map<int, std::string> seriesLabels;
  const std::vector<std::string> rejectionRangeColors = {
      "#1F4E79", "#7A3E00", "#3B6B35", "#6A3D7A", "#7A3030", "#315E66"};
  const bool monoCircuit = (cfg.circuitConfigs.size() == 1);
  const bool monoNoise = (cfg.noises.size() == 1);
  const bool monoEncoding = (cfg.encodings.size() == 1);
  std::string combinedTitle = "Rejection Ranges | " + physicalMetricLabel;
  if (monoCircuit || monoEncoding) {
    combinedTitle += "\\n";
    if (monoCircuit) {
      combinedTitle += "Circuit: " + cfg.circuitConfigs.front();
    }
    if (monoEncoding) {
      if (monoCircuit) {
        combinedTitle += " | ";
      }
      combinedTitle += "Encoding: " + cfg.encodings.front();
    }
  }
  if (monoNoise) {
    combinedTitle += "\\nNoise: " + cfg.noises.front();
  }
  std::string commonLocalizationIdentifier;
  bool monoLocalization = true;
  std::size_t disabledConfigurationCount = 0;
  std::size_t absoluteConfigurationCount = 0;
  std::size_t failedConfigurationCount = 0;
  int yPosition = 1;
  double combinedDisplayedMinimum = cfg.minPhysicalMetric;
  double combinedDisplayedMaximum = cfg.maxPhysicalMetric;

  const std::size_t configurationCount = cfg.circuitConfigs.size() * cfg.noises.size() * cfg.encodings.size();
  ProgressBar progressBar(configurationCount + 1);
  const auto noiseRange = std::make_tuple(cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution);

  for (const auto& circuitConfig : cfg.circuitConfigs) {
    for (const auto& noiseScheme : cfg.noises) {
      for (const auto& encodingScheme : cfg.encodings) {
        const std::string taskLabel = circuitConfig + " | " + encodingScheme + " | " + noiseScheme;
        progressBar.StartTask("Rejection Ranges | " + physicalMetricLabel + " | " + taskLabel);

        if (!cfg.useRejectionSampling) {
          ++disabledConfigurationCount;
          progressBar.EndTask();
          continue;
        }

        try {
          const auto& decoders = GetVisualizationDecoders(cfg, encodingScheme, circuitConfig, decoderSelections);
          if (decoders.empty()) {
            progressBar.EndTask();
            continue;
          }
          Circuit circuit(
              circuitConfig,
              noiseScheme,
              noiseRange,
              physicalMetric,
              encodingScheme,
              decoders,
              "StabilizerState",
              cfg.quickSimulation,
              cfg.noisePlacement,
              cfg.decompositionApproximationTolerance);
          if (!circuit().noise.RelativePhysicalMetricValues()) {
            ++absoluteConfigurationCount;
            progressBar.EndTask();
            continue;
          }
          const std::string localizationIdentifier = circuit().noise.localization().GetLocalizationIdentifier();
          if (commonLocalizationIdentifier.empty()) {
            commonLocalizationIdentifier = localizationIdentifier;
          } else if (commonLocalizationIdentifier != localizationIdentifier) {
            monoLocalization = false;
          }

          const auto simulatedReferenceParameters = circuit().noise.localization().GetNoiseParameters(
              circuit().GetCircuitIdentifier(true),
              circuit().noise,
              circuit().encoding,
              cfg.minimumRejectionAcceptance);
          if (simulatedReferenceParameters.empty()) {
            ++failedConfigurationCount;
            progressBar.EndTask();
            continue;
          }

          std::vector<double> referenceParameters = simulatedReferenceParameters;
          std::sort(referenceParameters.begin(), referenceParameters.end());

          std::string seriesLabel;
          if (!monoCircuit) {
            seriesLabel = circuit().GetCircuitIdentifier();
          }
          if (!monoEncoding) {
            if (!seriesLabel.empty()) {
              seriesLabel += " | ";
            }
            seriesLabel += circuit().encoding().GetEncodingIdentifier();
          }
          if (!monoNoise) {
            if (!seriesLabel.empty()) {
              seriesLabel += " | ";
            }
            seriesLabel += circuit().noise.GetNoiseIdentifier();
          }
          if (!seriesLabel.empty()) {
            seriesLabel += " | ";
          }
          seriesLabel += "References: " + std::to_string(referenceParameters.size());
          seriesLabels[yPosition] = seriesLabel;

          const std::filesystem::path seriesDataDir = dataDir / circuit().GetCircuitIdentifier(true) /
              circuit().encoding().GetEncodingIdentifier(true) / circuit().noise.GetNoiseCacheIdentifier(true);
          const std::filesystem::path seriesOutputDir = outputDir / circuit().GetCircuitIdentifier(true) /
              circuit().encoding().GetEncodingIdentifier(true) / circuit().noise.GetNoiseCacheIdentifier(true);
          std::filesystem::create_directories(seriesDataDir);
          std::filesystem::create_directories(seriesOutputDir);
          const std::filesystem::path seriesDataFile = seriesDataDir / "RejectionRanges_Data.txt";
          std::ofstream seriesOutput(seriesDataFile);
          if (!seriesOutput.is_open()) {
            throw std::runtime_error("VisualizeRejectionRanges: failed to open " + seriesDataFile.string() + ".");
          }

          double displayedMinimum = cfg.minPhysicalMetric;
          double displayedMaximum = cfg.maxPhysicalMetric;
          for (std::size_t index = 0; index < referenceParameters.size(); ++index) {
            const double referenceParameter = referenceParameters[index];
            double worstAcceptance = 1.0;
            std::size_t lowerFaultCount = 0;
            std::size_t upperFaultCount = 0;
            const auto [rangeMinimum, rangeMaximum] =
                circuit().noise.localization().GetCoveredRange(referenceParameter);
            const auto diagnosticIt =
                circuit().noise.localization().coveredRanges.find(QuantizeDouble(referenceParameter));
            if (diagnosticIt != circuit().noise.localization().coveredRanges.end()) {
              std::tie(std::ignore, std::ignore, worstAcceptance, lowerFaultCount, upperFaultCount) =
                  diagnosticIt->second;
            }
            displayedMinimum = std::min({displayedMinimum, referenceParameter, rangeMinimum});
            displayedMaximum = std::max({displayedMaximum, referenceParameter, rangeMaximum});
            combinedDisplayedMinimum = std::min(combinedDisplayedMinimum, displayedMinimum);
            combinedDisplayedMaximum = std::max(combinedDisplayedMaximum, displayedMaximum);
            const std::size_t colorIndex = static_cast<std::size_t>((yPosition - 1) / 2) % rejectionRangeColors.size();

            const auto WriteRange = [&](std::ostream& output) {
              output << ToScientificString(referenceParameter) << "\t" << yPosition << "\t"
                     << ToScientificString(rangeMinimum) << "\t" << ToScientificString(rangeMaximum) << "\t"
                     << yPosition - 0.4 << "\t" << yPosition + 0.4 << "\t"
                     << "\"" << rejectionRangeColors[colorIndex] << "\"\t" << worstAcceptance << "\t" << lowerFaultCount
                     << "\t" << upperFaultCount << "\n";
            };
            WriteRange(seriesOutput);
            WriteRange(combinedOutput);
          }
          seriesOutput.close();

          const std::filesystem::path plotFile = seriesOutputDir / ("Plot_" + GetTimestamp() + "." + cfg.plotExtension);
          std::string channelIdentifier = circuit().noise.GetNoiseIdentifier();
          const std::string localizationSuffix = "[" + localizationIdentifier + "]";
          if (channelIdentifier.ends_with(localizationSuffix)) {
            channelIdentifier.erase(channelIdentifier.size() - localizationSuffix.size());
          }
          ExecuteGnuplotCommand(BuildRejectionRangesGnuplotCommand(
              plotFile.string(),
              seriesDataFile.string(),
              "Rejection Ranges | " + physicalMetricLabel + "\\nCircuit: " + circuit().GetCircuitIdentifier() +
                  " | Encoding: " + circuit().encoding().GetEncodingIdentifier() + "\\nNoise: " + channelIdentifier +
                  " | Localization: " + localizationIdentifier,
              {{yPosition, "References: " + std::to_string(referenceParameters.size())}},
              cfg.plotExtension,
              physicalMetricLabel,
              displayedMinimum,
              displayedMaximum,
              cfg.darkMode));
          yPosition += 2;
        } catch (const std::exception& exception) {
          ++failedConfigurationCount;
          if (Verbose()) {
            std::cerr << "Warning: rejection-range visualization failed for " << taskLabel << ": " << exception.what()
                      << "\n";
          }
        }

        progressBar.EndTask();
      }
    }
  }
  combinedOutput.close();

  if (!seriesLabels.empty()) {
    if (monoLocalization && !commonLocalizationIdentifier.empty()) {
      const std::string localizationSuffix = "[" + commonLocalizationIdentifier + "]";
      std::size_t titlePosition = combinedTitle.find(localizationSuffix);
      if (titlePosition != std::string::npos) {
        combinedTitle.erase(titlePosition, localizationSuffix.size());
      }
      for (auto& [position, label] : seriesLabels) {
        (void)position;
        const std::size_t labelPosition = label.find(localizationSuffix);
        if (labelPosition != std::string::npos) {
          label.erase(labelPosition, localizationSuffix.size());
        }
      }
      combinedTitle += "\\nLocalization: " + commonLocalizationIdentifier;
    }
    const std::filesystem::path combinedPlot =
        outputDir / ("Combined_Plot_" + GetTimestamp() + "." + cfg.plotExtension);
    ExecuteGnuplotCommand(BuildRejectionRangesGnuplotCommand(
        combinedPlot.string(),
        combinedDataFile.string(),
        combinedTitle,
        seriesLabels,
        cfg.plotExtension,
        physicalMetricLabel,
        combinedDisplayedMinimum,
        combinedDisplayedMaximum,
        cfg.darkMode));
  }

  progressBar.EndTask("Visualization | Rejection Ranges | " + physicalMetricLabel);

  if (Verbose() && (disabledConfigurationCount > 0 || absoluteConfigurationCount > 0 || failedConfigurationCount > 0)) {
    std::cerr << "Warning: Rejection-range visualization omitted " << disabledConfigurationCount
              << " configurations with rejection sampling disabled and " << absoluteConfigurationCount
              << " configurations using absolute localized physical metrics; " << failedConfigurationCount
              << " configurations failed during initialization or range calculation.\n";
  }
}

void VisualizeDistributions(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    std::size_t resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension,
    const std::string& distributionType,
    bool normalize,
    const double decompositionApproximationTolerance,
    bool darkMode) {
  bool isSampling = (distributionType == "SamplingDistribution");
  std::string formattedDistributionType = (isSampling ? "Sampling Distribution" : "Quasi Distribution");
  std::string yAxisLabel = (isSampling ? "Probability" : "Quasi-Probability");
  std::string locDistributionType = distributionType;
  if (normalize) {
    yAxisLabel = "Normalized " + yAxisLabel;
    formattedDistributionType = "Normalized " + formattedDistributionType;
    locDistributionType += "Norm";
  }

  const std::filesystem::path physicalMetricPath = SanitizeFilenameToken(physicalMetric);
  const std::string physicalMetricLabel = PhysicalMetricDisplayLabel(physicalMetric);
  const std::filesystem::path outputDir = RESULTS_PATH / "Visualizations" / locDistributionType / physicalMetricPath;
  const std::filesystem::path dataDir = RESULTS_PATH / "CollatedData" / locDistributionType / physicalMetricPath;
  if (ShouldInvalidateDataCache("Visualization", "")) {
    ClearCachePath(outputDir);
    ClearCachePath(dataDir);
  }
  std::filesystem::create_directories(outputDir);
  std::filesystem::create_directories(dataDir);

  std::vector<double> noiseParameters = GenerateRange(minNoiseParameter, maxNoiseParameter, resolution);

  const auto noiseRange = std::make_tuple(minNoiseParameter, maxNoiseParameter, resolution);
  std::vector<Noise> configuredNoises;
  configuredNoises.reserve(noises.size());
  std::size_t seriesCount = 0;
  for (const std::string& noiseScheme : noises) {
    configuredNoises.emplace_back(
        noiseScheme, noiseRange, physicalMetric, NoisePlacement::AFTER, decompositionApproximationTolerance);
    const Noise& noise = configuredNoises.back();
    seriesCount += noise.GetChannelCount() * (noise.UseTwoQubitChannels() ? 2 : 1);
  }

  ProgressBar progressBar(seriesCount + 1);
  for (const Noise& noise : configuredNoises) {
    std::vector<std::size_t> arities = {1};
    if (noise.UseTwoQubitChannels()) {
      arities.push_back(2);
    }

    for (std::size_t channelIndex = 0; channelIndex < noise.GetChannelCount(); ++channelIndex) {
      const Channel& channel = noise.GetChannel(channelIndex);
      const std::string channelIdentifier = channel().GetChannelIdentifier();
      const std::string channelIdentifierPath = channel().GetChannelIdentifier(true);

      for (const std::size_t arity : arities) {
        const std::string seriesLabel = channelIdentifier + " | " + std::to_string(arity) + "Q";
        progressBar.StartTask(formattedDistributionType + " | " + physicalMetricLabel + " | " + seriesLabel);

        const std::filesystem::path relativeSeriesPath = std::filesystem::path(noise.GetNoiseCacheIdentifier(true)) /
            ("Channel_" + std::to_string(channelIndex)) / channelIdentifierPath / (std::to_string(arity) + "Q");
        const std::filesystem::path channelOutputDir = outputDir / relativeSeriesPath;
        const std::filesystem::path channelDataDir = dataDir / relativeSeriesPath;
        std::filesystem::create_directories(channelOutputDir / "Slices");
        std::filesystem::create_directories(channelDataDir);

        auto GetDistribution = [&channel, &noise, arity, isSampling, normalize, &physicalMetric](
                                   const double noiseParameter) {
          std::unordered_map<std::string, double> distribution;
          const double channelInfidelity = channel().ResolveChannelInfidelity(noiseParameter, arity, physicalMetric);
          if (isSampling) {
            distribution = channel().GetSamplingDistribution(
                channelInfidelity, arity, noise.GetDecompositionApproximationTolerance());
          } else {
            distribution = channel().GetQuasiDistribution(
                channelInfidelity, arity, noise.GetDecompositionApproximationTolerance());
          }

          if (normalize) {
            double identityWeight = 0.0;
            if (distribution.contains("I")) {
              identityWeight = distribution.at("I");
              distribution.erase("I");
            }
            for (auto& [operation, weight] : distribution) {
              (void)operation;
              weight /= (1.0 - identityWeight);
            }
          }

          return distribution;
        };

        std::vector<std::unordered_map<std::string, double>> distributions;
        distributions.reserve(noiseParameters.size());
        std::set<std::string> operationLabelSet;
        for (const double noiseParameter : noiseParameters) {
          auto distribution = GetDistribution(noiseParameter);
          for (const auto& [operation, weight] : distribution) {
            (void)weight;
            operationLabelSet.insert(operation);
          }
          distributions.push_back(std::move(distribution));
        }

        const std::vector<std::string> operationLabels(operationLabelSet.begin(), operationLabelSet.end());
        std::unordered_map<std::string, double> operationLabelIndex;
        for (std::size_t index = 0; index < operationLabels.size(); ++index) {
          operationLabelIndex[operationLabels[index]] = index + 0.5;
        }

        std::string xTicsCommand = "(";
        for (std::size_t index = 0; index < operationLabels.size(); ++index) {
          if (index > 0) {
            xTicsCommand += ", ";
          }
          const std::string& operation = operationLabels[index];
          xTicsCommand += GnuplotSingleQuoted(operation) + " " + std::to_string(operationLabelIndex.at(operation));
        }
        xTicsCommand += ")";

        std::vector<double> combinedOpIndexData;
        std::vector<double> combinedWeightData;
        std::vector<double> noiseParameterData;

        for (std::size_t parameterIndex = 0; parameterIndex < noiseParameters.size(); ++parameterIndex) {
          const double noiseParameter = noiseParameters[parameterIndex];
          const auto& distribution = distributions[parameterIndex];
          double maxWeight = 0.0;
          double minWeight = std::numeric_limits<double>::max();

          std::vector<double> opIndexData;
          std::vector<double> weightData;
          for (const std::string& operation : operationLabels) {
            const double weight = (distribution.contains(operation) ? distribution.at(operation) : 0.0);
            const double operationIndex = operationLabelIndex.at(operation);
            opIndexData.push_back(operationIndex);
            weightData.push_back(weight);
            maxWeight = std::max(maxWeight, weight);
            minWeight = std::min(minWeight, weight);
            combinedOpIndexData.push_back(operationIndex);
            combinedWeightData.push_back(weight);
            noiseParameterData.push_back(noiseParameter);
          }

          std::string distDataFilename = ToScientificString(noiseParameter) + "_Data";
          if (normalize) {
            distDataFilename += "_Norm";
          }
          distDataFilename += ".txt";
          const std::filesystem::path distDataFilePath = channelDataDir / distDataFilename;
          WriteData(distDataFilePath, {opIndexData, weightData});

          std::string distImageFilename = ToScientificString(noiseParameter) + "_Plot";
          if (normalize) {
            distImageFilename += "_Norm";
          }
          const std::filesystem::path distImageFilePath =
              channelOutputDir / "Slices" / (distImageFilename + "." + plotExtension);

          PlotCommandConfig plotConfig;
          plotConfig.darkMode = darkMode;
          plotConfig.plotExtension = plotExtension;
          plotConfig.imageFilename = distImageFilePath.string();
          plotConfig.independentVariable = "Noise Operation";
          plotConfig.dependentVariable = yAxisLabel;
          plotConfig.subtitle = noise.GetNoiseIdentifier() + " | " + seriesLabel + " | " + physicalMetricLabel + ": " +
              ToScientificString(noiseParameter);
          plotConfig.xMin = 0.0;
          plotConfig.xMax = operationLabels.size();
          plotConfig.yMin = std::min(0.0, minWeight);
          plotConfig.yMax = maxWeight;
          plotConfig.xLogScale = false;
          plotConfig.yLogScale = false;
          plotConfig.xTics = xTicsCommand;
          plotConfig.dataFileInfo.emplace_back(distDataFilePath.string(), "1:2", "", "#FF0000", -1);
          ExecuteGnuplotCommand(BuildGnuplotCommand(plotConfig, true));
        }

        std::string dist3DDataFilename = "3D_Data";
        if (normalize) {
          dist3DDataFilename += "_Norm";
        }
        dist3DDataFilename += ".txt";
        const std::filesystem::path dist3DDataFilePath = channelDataDir / dist3DDataFilename;
        WriteData(dist3DDataFilePath, {combinedOpIndexData, noiseParameterData, combinedWeightData});

        std::string dist3DImageFilename = "3D_Plot";
        if (normalize) {
          dist3DImageFilename += "_Norm";
        }
        const std::filesystem::path dist3DImageFilePath =
            channelOutputDir / (dist3DImageFilename + "." + plotExtension);

        std::string plot3DCommands = "set terminal " + PLOT_EXTENSIONS.at(plotExtension) +
            " enhanced font 'Arial,32' size 3240,1440 background rgb '" + ThemePlotColor("white", darkMode) +
            "'\n"
            "set output " +
            GnuplotSingleQuoted(dist3DImageFilePath.string()) +
            "\n"
            "set title " +
            FormatGnuplotHeading("3D " + formattedDistributionType + "\n" + noise.GetNoiseIdentifier() + " | " +
                                 seriesLabel) +
            "\n"
            "set ylabel " +
            GnuplotSingleQuoted(physicalMetricLabel) +
            "\n"
            "set xlabel 'Noise Operation'\n"
            "set zlabel " +
            GnuplotSingleQuoted(yAxisLabel) +
            "\n"
            "set boxwidth 0.9 relative\n"
            "set view 60,30\n"
            "set style fill solid 1.0 border lc rgb '" +
            ThemePlotColor("black", darkMode) +
            "'\n"
            "set logscale y\n"
            "set format z \"%.1e\"\n"
            "set format y \"%.1e\"\n"
            "set grid lc rgb '" +
            ThemePlotColor("#cccccc", darkMode) +
            "'\n"
            "set hidden3d\n"
            "set xrange [0:" +
            std::to_string(operationLabels.size()) + "]\n";
        plot3DCommands += "set xtics " + xTicsCommand + "\n";
        plot3DCommands += "splot " + GnuplotSingleQuoted(dist3DDataFilePath.string()) +
            " using 1:2:3 with boxes lc rgb \"#FF0000\" notitle\n";
        std::ostringstream themed3D;
        WriteGnuplotTheme(themed3D, darkMode);
        const auto terminalEnd = plot3DCommands.find('\n') + 1;
        plot3DCommands.insert(terminalEnd, themed3D.str());
        ExecuteGnuplotCommand(plot3DCommands);
        progressBar.EndTask();
      }
    }
  }

  progressBar.StartTask();
  progressBar.EndTask("Visualization | " + formattedDistributionType + " | " + physicalMetricLabel);
}

void VisualizeSweepFactorCurves(
    const Configurator& cfg,
    const std::string& sweepFactorRoot,
    const std::string& sweepFactorAttribute) {
  std::map<std::pair<std::string, std::string>, std::vector<std::string>> decoderSelections;
  std::filesystem::path outputDir = RESULTS_PATH / "Visualizations" /
      (sweepFactorRoot + "(" + sweepFactorAttribute + ")") / "NoisePlacement" /
      NoisePlacementToString(cfg.noisePlacement);
  std::filesystem::path inputDir = RESULTS_PATH / "CollatedData";
  if (ShouldInvalidateDataCache("Visualization", "")) {
    ClearCachePath(outputDir);
  }
  std::filesystem::create_directories(outputDir);

  const bool plotInfidelity = (cfg.logicalMetric == "Infidelity");
  const std::string sweepDependentVariable = (plotInfidelity ? "Logical Infidelity" : "Logical Fidelity");
  const bool sweepYLogScale = (cfg.metricAxisLogScale && plotInfidelity);

  std::string formattedSweepFactorAttribute;
  std::unordered_map<std::string, std::unordered_map<std::string, double>> relevantSweepFactorInfo;
  if (sweepFactorRoot == "Circuit") {
    std::tie(formattedSweepFactorAttribute, relevantSweepFactorInfo) =
        Circuit::GetRelevantCircuitInfo(cfg.circuitConfigs, sweepFactorAttribute);
  } else if (sweepFactorRoot == "Encoding") {
    std::tie(formattedSweepFactorAttribute, relevantSweepFactorInfo) =
        Encoding::GetRelevantEncodingInfo(cfg.encodings, sweepFactorAttribute);
  }

  const auto channelInfidelities = GenerateRange(cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution);
  std::set<std::filesystem::path> warnedFolders;
  std::size_t skippedStaleDataTerms = 0;

  std::size_t numConfigs = channelInfidelities.size() * cfg.decoders.size() * cfg.noises.size() * cfg.encodings.size() *
      cfg.circuitConfigs.size() * relevantSweepFactorInfo.size();
  MetricSeriesStyles styles(cfg.decoders.size() > 1);
  for (const auto& [sweepType, components] : relevantSweepFactorInfo) {
    (void)components;
    const auto& outer = ((sweepFactorRoot == "Circuit") ? cfg.encodings : cfg.circuitConfigs);
    for (const auto& factor : outer) {
      for (const auto& noise : cfg.noises) {
        for (const auto& simulator : cfg.simulators) {
          styles.Register(
              (sweepFactorRoot == "Circuit") ? sweepType : factor,
              noise,
              (sweepFactorRoot == "Circuit") ? factor : sweepType,
              simulator);
        }
      }
    }
  }
  if (sweepFactorRoot == "Circuit") {
    numConfigs /= cfg.circuitConfigs.size();
  } else if (sweepFactorRoot == "Encoding") {
    numConfigs /= cfg.encodings.size();
  }
  std::size_t simulatorSeriesCount = 0;
  for (const auto& simulator : cfg.simulators) {
    simulatorSeriesCount += ((simulator == "StabilizerState") ? cfg.estimators.size() : 1);
  }
  numConfigs *= simulatorSeriesCount;

  ProgressBar progressBar(numConfigs + channelInfidelities.size());
  for (const auto& channelInfidelity : channelInfidelities) {
    bool monoEncoding = (cfg.encodings.size() == 1);
    bool monoDecoder = (cfg.decoders.size() == 1);
    bool monoNoise = (cfg.noises.size() == 1);
    bool monoCircuit = (cfg.circuitConfigs.size() == 1);

    if (sweepFactorRoot == "Circuit") {
      monoCircuit = (relevantSweepFactorInfo.size() == 1);
    } else if (sweepFactorRoot == "Encoding") {
      monoEncoding = (relevantSweepFactorInfo.size() == 1);
    }
    std::filesystem::path combinedImageFilename = outputDir /
        ("Combined_Plot_" + ToScientificString(channelInfidelity) + "_" + GetTimestamp() + "." + cfg.plotExtension);

    PlotCommandConfig combinedPlotCommandConfig;
    combinedPlotCommandConfig.darkMode = cfg.darkMode;
    combinedPlotCommandConfig.plotExtension = cfg.plotExtension;
    combinedPlotCommandConfig.imageFilename = combinedImageFilename.string();
    combinedPlotCommandConfig.dependentVariable = sweepDependentVariable;
    combinedPlotCommandConfig.independentVariable = formattedSweepFactorAttribute;
    combinedPlotCommandConfig.xLogScale = cfg.sweptAxisLogScale;
    combinedPlotCommandConfig.yLogScale = sweepYLogScale;
    combinedPlotCommandConfig.useErrorBarsForUncertainty = (!cfg.displayShadedUncertainty);
    combinedPlotCommandConfig.xLabelFormat = "%.0f";

    if (sweepFactorRoot == "Circuit") {
      combinedPlotCommandConfig.subtitle = MakeMonoSubtitle(
          monoCircuit,
          relevantSweepFactorInfo.begin()->first,
          monoDecoder,
          cfg.decoders[0],
          monoNoise,
          cfg.noises[0],
          monoEncoding,
          cfg.encodings[0]);
    } else if (sweepFactorRoot == "Encoding") {
      combinedPlotCommandConfig.subtitle = MakeMonoSubtitle(
          monoCircuit,
          cfg.circuitConfigs[0],
          monoDecoder,
          cfg.decoders[0],
          monoNoise,
          cfg.noises[0],
          monoEncoding,
          relevantSweepFactorInfo.begin()->first);
    }
    combinedPlotCommandConfig.subtitle += (combinedPlotCommandConfig.subtitle.empty() ? "" : " | ") +
        std::string("Noise Placement: ") + NoisePlacementToString(cfg.noisePlacement);

    double combinedXMax = 0.0;
    double combinedXMin = std::numeric_limits<double>::max();
    double combinedYMax = -std::numeric_limits<double>::max();
    double combinedYMin = std::numeric_limits<double>::max();

    std::string encodingIdentifier;
    std::string circuitIdentifier;

    std::vector<std::string> outermostFactors;
    if (sweepFactorRoot == "Circuit") {
      outermostFactors = cfg.encodings;
    } else if (sweepFactorRoot == "Encoding") {
      outermostFactors = cfg.circuitConfigs;
    }

    for (const auto& outermostFactor : outermostFactors) {
      if (sweepFactorRoot == "Circuit") {
        encodingIdentifier = Encoding::ConstructEncodingIdentifier(outermostFactor, true);
      } else if (sweepFactorRoot == "Encoding") {
        circuitIdentifier = Circuit::ConstructCircuitIdentifier(outermostFactor, true);
      }

      for (const auto& decoder : cfg.decoders) {
        const auto decoderIdentifier = Decoding::ConstructDecoderIdentifier(decoder, true);

        for (const auto& noise : cfg.noises) {
          const auto noiseIdentifier =
              Noise::ConstructNoiseCacheIdentifier(noise, cfg.decompositionApproximationTolerance, true);

          for (const auto& [sweepFactorType, componentSweepFactor] : relevantSweepFactorInfo) {
            for (const auto& simulator : cfg.simulators) {
              const bool supported =
                  std::any_of(componentSweepFactor.begin(), componentSweepFactor.end(), [&](const auto& entry) {
                    const auto& decoders = GetVisualizationDecoders(
                        cfg,
                        (sweepFactorRoot == "Encoding") ? entry.first : outermostFactor,
                        (sweepFactorRoot == "Circuit") ? entry.first : outermostFactor,
                        decoderSelections);
                    return std::find(decoders.begin(), decoders.end(), decoder) != decoders.end();
                  });
              if (!supported) {
                continue;
              }
              const std::vector<std::string> estimatorSeries =
                  ((simulator == "StabilizerState") ? cfg.estimators : std::vector<std::string>{""});
              for (const auto& estimator : estimatorSeries) {
                progressBar.StartTask();

                std::filesystem::path configStem;
                configStem /= sweepFactorType;
                if (sweepFactorRoot != "Encoding") {
                  configStem /= encodingIdentifier;
                }
                if (sweepFactorRoot != "Circuit") {
                  configStem /= circuitIdentifier;
                }
                configStem /= noiseIdentifier;
                configStem /= decoderIdentifier;
                configStem /= Simulator::ConstructSimulatorIdentifier(simulator, true);
                if (!estimator.empty()) {
                  configStem /= estimator;
                }
                std::filesystem::path imageFilename = outputDir / configStem /
                    ("Plot_" + ToScientificString(channelInfidelity) + "_" + GetTimestamp() + "." + cfg.plotExtension);
                std::filesystem::create_directories(imageFilename.parent_path());

                double xMin = std::numeric_limits<double>::max();
                double xMax = -std::numeric_limits<double>::max();
                double yMin = std::numeric_limits<double>::max();
                double yMax = -std::numeric_limits<double>::max();

                std::vector<double> x;
                std::vector<double> y;
                std::vector<double> yLowerCI;
                std::vector<double> yUpperCI;
                std::map<std::int64_t, std::unordered_map<std::string, std::vector<std::vector<double>>>>
                    componentResultsBySweepValue;
                for (const auto& [sweepFactorSubtype, component] : componentSweepFactor) {
                  if (sweepFactorRoot == "Circuit") {
                    circuitIdentifier = Circuit::ConstructCircuitIdentifier(sweepFactorSubtype, true);
                  } else if (sweepFactorRoot == "Encoding") {
                    encodingIdentifier = Encoding::ConstructEncodingIdentifier(sweepFactorSubtype, true);
                  }

                  const std::string& circuitConfig =
                      ((sweepFactorRoot == "Circuit") ? sweepFactorSubtype : outermostFactor);
                  const std::string& encodingScheme =
                      ((sweepFactorRoot == "Encoding") ? sweepFactorSubtype : outermostFactor);
                  const auto& decoders =
                      GetVisualizationDecoders(cfg, encodingScheme, circuitConfig, decoderSelections);
                  if (std::find(decoders.begin(), decoders.end(), decoder) == decoders.end()) {
                    continue;
                  }
                  xMin = std::min(xMin, component);
                  xMax = std::max(xMax, component);

                  const std::filesystem::path experimentPath = Experiment::GetExperimentPath(
                      circuitConfig,
                      encodingScheme,
                      noise,
                      cfg.physicalMetric,
                      simulator,
                      decoder,
                      cfg.noisePlacement,
                      cfg.decompositionApproximationTolerance);
                  const std::string fitDataFilename =
                      (estimator.empty() ? "Fit_Data.txt" : estimator + "_Fit_Data.txt");
                  const std::filesystem::path dataFilename = inputDir / experimentPath / fitDataFilename;
                  if (!std::filesystem::exists(dataFilename)) {
                    continue;
                  }
                  if (!CollatedFolderIsCurrent(
                          dataFilename.parent_path(), ConfiguredCollationSettings(cfg, simulator), warnedFolders)) {
                    ++skippedStaleDataTerms;
                    continue;
                  }
                  const auto stored = ReadCollatedDataIfReadable(dataFilename);
                  if (!stored.has_value() || stored->size() < COLLATED_SERIES_COLUMNS || stored->front().empty()) {
                    continue;
                  }
                  const EstimatorStats targetStats = InterpolateCollatedColumns(*stored, channelInfidelity);
                  if (std::isnan(targetStats.mean) || std::isnan(targetStats.variance) ||
                      std::isnan(targetStats.lowerCI) || std::isnan(targetStats.upperCI)) {
                    continue;
                  }
                  componentResultsBySweepValue[QuantizeDouble(component)].emplace(
                      sweepFactorSubtype,
                      std::vector<std::vector<double>>{
                          {component},
                          {targetStats.mean},
                          {targetStats.variance},
                          {targetStats.lowerCI},
                          {targetStats.upperCI}});
                }
                for (const auto& [sweepLane, componentResults] : componentResultsBySweepValue) {
                  const double component = RepresentativeDouble(sweepLane);
                  const auto aggregatedResults = UniformAverageKeyedDataVectors(
                      componentResults, std::tuple<int, int, int>{2, 3, 4}, cfg.confidenceLevel);

                  double plotMean = aggregatedResults[1][0];
                  double plotLower = aggregatedResults[3][0];
                  double plotUpper = aggregatedResults[4][0];
                  MapCollatedInfidelityToSweepPlotMetric(plotInfidelity, plotMean, plotLower, plotUpper);

                  x.push_back(component);
                  y.push_back(plotMean);
                  yLowerCI.push_back(plotLower);
                  yUpperCI.push_back(plotUpper);

                  xMin = std::min(xMin, component);
                  xMax = std::max(xMax, component);
                  const double viewLow = (plotInfidelity ? cfg.minLogicalView : (1.0 - cfg.maxLogicalView));
                  const double viewHigh = (plotInfidelity ? cfg.maxLogicalView : (1.0 - cfg.minLogicalView));
                  yMin = std::min(yMin, plotLower);
                  yMin = std::max(yMin, viewLow);
                  yMax = std::max(yMax, plotUpper);
                  yMax = std::min(yMax, viewHigh);
                }
                if (x.empty()) {
                  progressBar.EndTask("Visualization | " + sweepFactorRoot);
                  continue;
                }
                if (xMin == xMax) {
                  const double xPadding = std::max(
                      VISUALIZATION_SINGLETON_SWEEP_MIN_PADDING,
                      std::abs(xMin) * VISUALIZATION_SINGLETON_SWEEP_RELATIVE_PADDING);
                  xMin -= xPadding;
                  xMax += xPadding;
                }
                if (sweepYLogScale) {
                  yMin = std::max(VISUALIZATION_LOG_AXIS_FLOOR, yMin);
                }

                combinedXMax = std::max(combinedXMax, xMax);
                combinedYMax = std::max(combinedYMax, yMax);
                combinedXMin = std::min(combinedXMin, xMin);
                combinedYMin = std::min(combinedYMin, yMin);

                std::filesystem::path rootDataFile = outputDir / configStem / ("Composite_Data.txt");
                WriteData(rootDataFile, {x, y, yLowerCI, yUpperCI});

                PlotCommandConfig plotCommandConfig;
                plotCommandConfig.darkMode = cfg.darkMode;
                plotCommandConfig.plotExtension = cfg.plotExtension;
                plotCommandConfig.imageFilename = imageFilename.string();
                plotCommandConfig.dependentVariable = sweepDependentVariable;
                plotCommandConfig.independentVariable = formattedSweepFactorAttribute;
                plotCommandConfig.xLogScale = cfg.sweptAxisLogScale;
                plotCommandConfig.yLogScale = sweepYLogScale;
                plotCommandConfig.useErrorBarsForUncertainty = (!cfg.displayShadedUncertainty);
                plotCommandConfig.xLabelFormat = "%.0f";
                if (sweepFactorRoot == "Circuit") {
                  plotCommandConfig.subtitle =
                      MakeMonoSubtitle(true, sweepFactorType, true, decoder, true, noise, true, outermostFactor);
                } else if (sweepFactorRoot == "Encoding") {
                  plotCommandConfig.subtitle =
                      MakeMonoSubtitle(true, outermostFactor, true, decoder, true, noise, true, sweepFactorType);
                }
                plotCommandConfig.subtitle += (plotCommandConfig.subtitle.empty() ? "" : " | ") +
                    std::string("Noise Placement: ") + NoisePlacementToString(cfg.noisePlacement);
                plotCommandConfig.subtitle += " | Simulator: " + simulator;
                if (!estimator.empty()) {
                  plotCommandConfig.subtitle += " | Estimator: " + estimator;
                }
                plotCommandConfig.xMax = xMax;
                plotCommandConfig.xMin = xMin;
                plotCommandConfig.yMax = yMax;
                plotCommandConfig.yMin = yMin;
                const auto style = styles.Get(
                    (sweepFactorRoot == "Circuit") ? sweepFactorType : outermostFactor,
                    noise,
                    (sweepFactorRoot == "Circuit") ? outermostFactor : sweepFactorType,
                    simulator,
                    decoder,
                    estimator,
                    cfg.darkMode);
                const auto& seriesColor = style.color;
                plotCommandConfig.dataFileInfo.emplace_back(
                    rootDataFile.string(), cfg.displayShadedUncertainty ? "1:3:4" : "1:2:3:4", "", seriesColor, -1);
                plotCommandConfig.dataFileInfo.emplace_back(
                    rootDataFile.string(), "1:2", "", seriesColor, style.dashType);
                plotCommandConfig.dataSeriesPointTypes[0] = style.pointType;
                if (style.pointType != 0) {
                  plotCommandConfig.dataSeriesStyles[1] = "linespoints";
                  plotCommandConfig.dataSeriesPointTypes[1] = style.pointType;
                }

                ExecuteGnuplotCommand(BuildGnuplotCommand(plotCommandConfig));

                combinedPlotCommandConfig.dataFileInfo.emplace_back(
                    rootDataFile.string(), cfg.displayShadedUncertainty ? "1:3:4" : "1:2:3:4", "", seriesColor, -1);
                std::string monoPlotLabel;

                if (sweepFactorRoot == "Circuit") {
                  monoPlotLabel = MakeMonoSubtitle(
                      !monoCircuit,
                      sweepFactorType,
                      !monoDecoder,
                      decoder,
                      !monoNoise,
                      noise,
                      !monoEncoding,
                      outermostFactor);
                } else if (sweepFactorRoot == "Encoding") {
                  monoPlotLabel = MakeMonoSubtitle(
                      !monoCircuit,
                      outermostFactor,
                      !monoDecoder,
                      decoder,
                      !monoNoise,
                      noise,
                      !monoEncoding,
                      sweepFactorType);
                }
                monoPlotLabel += (monoPlotLabel.empty() ? "" : " | ") + std::string("Simulator: ") + simulator;
                if (!estimator.empty()) {
                  monoPlotLabel += " | Estimator: " + estimator;
                }
                combinedPlotCommandConfig.dataFileInfo.emplace_back(
                    rootDataFile.string(), "1:2", monoPlotLabel, seriesColor, style.dashType);
                const auto curveIndex = combinedPlotCommandConfig.dataFileInfo.size() - 1;
                combinedPlotCommandConfig.dataSeriesPointTypes[curveIndex - 1] = style.pointType;
                if (style.pointType != 0) {
                  combinedPlotCommandConfig.dataSeriesStyles[curveIndex] = "linespoints";
                  combinedPlotCommandConfig.dataSeriesPointTypes[curveIndex] = style.pointType;
                }

                progressBar.EndTask();
              }
            }
          }
        }
      }
    }

    combinedPlotCommandConfig.xMax = combinedXMax;
    combinedPlotCommandConfig.xMin = combinedXMin;
    combinedPlotCommandConfig.yMax = combinedYMax;
    combinedPlotCommandConfig.yMin = combinedYMin;
    if (combinedPlotCommandConfig.dataFileInfo.empty()) {
      progressBar.StartTask();
      if (channelInfidelity != channelInfidelities.back()) {
        progressBar.EndTask();
      }
      continue;
    }
    if (combinedPlotCommandConfig.xMin == combinedPlotCommandConfig.xMax) {
      const double xPadding = std::max(
          VISUALIZATION_SINGLETON_SWEEP_MIN_PADDING,
          std::abs(combinedPlotCommandConfig.xMin) * VISUALIZATION_SINGLETON_SWEEP_RELATIVE_PADDING);
      combinedPlotCommandConfig.xMin -= xPadding;
      combinedPlotCommandConfig.xMax += xPadding;
    }

    progressBar.StartTask();
    ExecuteGnuplotCommand(BuildGnuplotCommand(combinedPlotCommandConfig));
    if (channelInfidelity != channelInfidelities.back()) {
      progressBar.EndTask();
    }
  }
  progressBar.EndTask("Visualization | " + formattedSweepFactorAttribute);
  if (Verbose() && skippedStaleDataTerms > 0) {
    std::cerr << "Warning: Visualization skipped " << skippedStaleDataTerms << " " << sweepFactorRoot
              << " plot terms from other collation settings.\n";
  }
}

std::string BuildGnuplotCommand(const PlotCommandConfig& cfg, bool withBoxes) {
  const auto legendEntries = std::count_if(cfg.dataFileInfo.begin(), cfg.dataFileInfo.end(), [](const auto& series) {
    return !std::get<2>(series).empty();
  });
  const bool bottomLegend = (legendEntries > VISUALIZATION_SIDE_LEGEND_MAX_ENTRIES);
  std::string plotSize = cfg.plotSize;
  // Reserve separate space for dense comparison legends to preserve the plot's horizontal area.
  if (bottomLegend && (cfg.plotExtension == "png" || cfg.plotExtension == "svg")) {
    std::istringstream dimensions(cfg.plotSize);
    double width = 0;
    double height = 0;
    char comma = 0;
    if ((dimensions >> width >> comma >> height) && comma == ',' && width > VISUALIZATION_MIN_EXPANDABLE_CANVAS_SIZE &&
        height > VISUALIZATION_MIN_EXPANDABLE_CANVAS_SIZE) {
      double fontSize = VISUALIZATION_DEFAULT_KEY_FONT_SIZE;
      std::istringstream(cfg.keyFont.substr(cfg.keyFont.find_last_of(',') + 1)) >> fontSize;
      std::ostringstream expanded;
      const double expandedHeight =
          height + ((legendEntries + 1) / 2 + 2) * std::max(1.0, fontSize) * VISUALIZATION_LEGEND_ROW_PIXELS_PER_POINT;
      expanded << width << ',' << expandedHeight;
      plotSize = expanded.str();
    }
  }
  std::stringstream gnuplotCommand;
  // Each plot is self-contained when several plots share one renderer process.
  gnuplotCommand << "unset output\nreset session\n";
  gnuplotCommand << "set terminal " << PLOT_EXTENSIONS.at(cfg.plotExtension) << " enhanced font "
                 << GnuplotSingleQuoted(cfg.plotFont) << " size " << plotSize << " background rgb '"
                 << ThemePlotColor("white", cfg.darkMode) << "'\n";
  WriteGnuplotTheme(gnuplotCommand, cfg.darkMode);
  if (bottomLegend) {
    // Center the plot and its outside legend on the canvas, leaving label room.
    gnuplotCommand << "set lmargin at screen 0.08\nset rmargin at screen 0.92\n";
  }
  gnuplotCommand << "set output " << GnuplotSingleQuoted(cfg.imageFilename) << "\n";
  const std::string heading =
      cfg.dependentVariable + " vs " + cfg.independentVariable + (cfg.subtitle.empty() ? "" : "\n" + cfg.subtitle);
  gnuplotCommand << "set title " << FormatGnuplotHeading(heading, cfg.plotSize, cfg.plotFont) << "\n"
                 << "set xlabel " << GnuplotSingleQuoted(cfg.independentVariable) << "\n"
                 << "set ylabel " << GnuplotSingleQuoted(cfg.dependentVariable) << "\n"
                 << "set style fill solid 0.2\n";
  const std::string generatedXTics =
      ((cfg.xLogScale && cfg.xTics.empty() && cfg.xMinorTics.empty())
           ? BuildLogScaleTics(cfg.xMin, cfg.xMax, cfg.xLabelFormat)
           : "");
  const std::string generatedYTics =
      ((cfg.yLogScale && cfg.yTics.empty() && cfg.yMinorTics.empty())
           ? BuildLogScaleTics(cfg.yMin, cfg.yMax, cfg.yLabelFormat)
           : "");
  const std::string generatedY2Tics =
      ((cfg.enableY2Axis && cfg.y2LogScale) ? BuildLogScaleTics(cfg.y2Min, cfg.y2Max, "%1.1e") : "");
  if (!cfg.yLabelFormat.empty()) {
    gnuplotCommand << "set format y " << GnuplotSingleQuoted(cfg.yLabelFormat) << "\n";
  }
  if (!cfg.xLabelFormat.empty()) {
    gnuplotCommand << "set format x " << GnuplotSingleQuoted(cfg.xLabelFormat) << "\n";
  }
  if (cfg.xTics.empty()) {
    if (generatedXTics.empty()) {
      gnuplotCommand << "set xtics auto\n";
    } else {
      gnuplotCommand << "set xtics " << generatedXTics << "\n";
    }
  } else {
    gnuplotCommand << "set xtics " << cfg.xTics << "\n";
  }
  if (cfg.yTics.empty()) {
    if (generatedYTics.empty()) {
      gnuplotCommand << "set ytics auto\n";
    } else {
      gnuplotCommand << "set ytics " << generatedYTics << "\n";
    }
  } else {
    gnuplotCommand << "set ytics " << cfg.yTics << "\n";
  }
  if (cfg.enableY2Axis) {
    gnuplotCommand << "set y2label " << GnuplotSingleQuoted(cfg.y2Label) << "\n";
    gnuplotCommand << "set format y2 '%1.1e'\n";
    if (generatedY2Tics.empty()) {
      gnuplotCommand << "set y2tics auto\n";
    } else {
      gnuplotCommand << "set y2tics " << generatedY2Tics << "\n";
    }
    gnuplotCommand << "set ytics nomirror\n";
  }
  bool hasBoxSeries = withBoxes;
  for (std::size_t i = 0; i < cfg.dataFileInfo.size(); ++i) {
    if (cfg.dataSeriesStyles.contains(i) && cfg.dataSeriesStyles.at(i) == "boxes") {
      hasBoxSeries = true;
      break;
    }
  }
  if (hasBoxSeries) {
    gnuplotCommand << "set boxwidth " << cfg.barBoxWidth;
    if (cfg.barBoxWidthIsRelative) {
      gnuplotCommand << " relative";
    }
    gnuplotCommand << "\n";
  }
  if (!cfg.xMinorTics.empty()) {
    gnuplotCommand << "set mxtics " << cfg.xMinorTics << "\n";
  }
  if (!cfg.yMinorTics.empty()) {
    gnuplotCommand << "set mytics " << cfg.yMinorTics << "\n";
  }
  gnuplotCommand << "set grid xtics ytics mxtics mytics lt 1 lw 1 lc rgb '" << ThemePlotColor("#B0B0B0", cfg.darkMode)
                 << "', lt 1 lw 0.5 lc rgb '" << ThemePlotColor("#C0C0C0", cfg.darkMode) << "' front\n";
  if (cfg.yLogScale) {
    gnuplotCommand << "set logscale y\n";
  }
  if (cfg.xLogScale) {
    gnuplotCommand << "set logscale x\n";
  }
  if (cfg.enableY2Axis && cfg.y2LogScale) {
    gnuplotCommand << "set logscale y2\n";
  }
  if (!std::isnan(cfg.xMin) && !std::isnan(cfg.xMax)) {
    double xMin = cfg.xMin;
    double xMax = cfg.xMax;
    // Equal physical-view defaults are valid for one sampled strength, but not for GNUplot.
    if (std::isfinite(xMin) && xMin == xMax) {
      if (cfg.xLogScale && xMin > 0.0) {
        xMin /= 2.0;
        xMax *= 2.0;
      } else if (!cfg.xLogScale) {
        const double padding =
            ((xMin == 0.0) ? VISUALIZATION_SINGLETON_ZERO_PADDING
                           : std::abs(xMin) * VISUALIZATION_SINGLETON_LINEAR_RELATIVE_PADDING);
        xMin -= padding;
        xMax += padding;
      }
    }
    gnuplotCommand << "set xrange [" << xMin << ":" << xMax << "]\n";
  }
  if (!std::isnan(cfg.yMin) && !std::isnan(cfg.yMax)) {
    gnuplotCommand << "set yrange [" << cfg.yMin << ":" << cfg.yMax << "]\n";
  }
  if (cfg.enableY2Axis && !std::isnan(cfg.y2Min) && !std::isnan(cfg.y2Max)) {
    gnuplotCommand << "set y2range [" << cfg.y2Min << ":" << cfg.y2Max << "]\n";
  }
  gnuplotCommand << "unset label\n";
  int faultCountLabelIndex = 1;
  for (const auto& [faultCount, labelText] : cfg.faultCountTrialCountLabels) {
    gnuplotCommand << "set label " << faultCountLabelIndex << " " << GnuplotSingleQuoted(labelText) << " at "
                   << faultCount << ", graph 1 offset char 0, 0.6 center font " << GnuplotSingleQuoted(cfg.keyFont)
                   << " textcolor rgb '" << ThemePlotColor("black", cfg.darkMode) << "'\n";
    faultCountLabelIndex++;
  }
  gnuplotCommand << "set key " << (bottomLegend ? "outside bottom center horizontal columns 2" : "outside right")
                 << " font " << GnuplotSingleQuoted(cfg.keyFont) << " box lc rgb '"
                 << ThemePlotColor("black", cfg.darkMode) << "' spacing 1.5 sample 2 textcolor rgb '"
                 << ThemePlotColor("black", cfg.darkMode) << "'\n"
                 << "plot \\\n";

  std::size_t dataFileIndex = 0;
  for (const auto& [dataFilename, dataColumns, dataLabel, rawDataColor, dashIndex] : cfg.dataFileInfo) {
    const auto dataColor = ThemePlotColor(rawDataColor, cfg.darkMode);
    const int pointType =
        (cfg.dataSeriesPointTypes.contains(dataFileIndex) ? cfg.dataSeriesPointTypes.at(dataFileIndex)
                                                          : VISUALIZATION_DEFAULT_POINT_TYPE);
    const std::string seriesStyle =
        (cfg.dataSeriesStyles.contains(dataFileIndex) ? cfg.dataSeriesStyles.at(dataFileIndex) : "");
    const std::string seriesAxes =
        (cfg.dataSeriesAxes.contains(dataFileIndex) ? cfg.dataSeriesAxes.at(dataFileIndex) : "");
    std::size_t numColons = std::count(dataColumns.begin(), dataColumns.end(), ':');
    const std::string quotedDataFilename = GnuplotSingleQuoted(dataFilename);
    if (seriesStyle == "boxes") {
      gnuplotCommand << quotedDataFilename << " using " << dataColumns << " with boxes fs "
                     << (cfg.darkMode ? "transparent " : "") << "pattern " << cfg.barFillPattern << " border lc rgb '"
                     << ThemePlotColor("#202020", cfg.darkMode) << "' lw 1 fc rgb '" << dataColor << "' ";
    } else if (seriesStyle == "points") {
      gnuplotCommand << quotedDataFilename << " using " << dataColumns << " with points pt " << pointType << " ps "
                     << ((pointType == 0) ? "0" : "1.3") << " lc rgb '" << dataColor << "' ";
    } else if (seriesStyle == "linespoints") {
      gnuplotCommand << quotedDataFilename << " using " << dataColumns << " with linespoints pt " << pointType << " ps "
                     << ((pointType == 0) ? "0" : "1.3") << " lw 2 lc rgb '" << dataColor << "' ";
      if (dashIndex != -1) {
        gnuplotCommand << "dt " << dashIndex << " ";
      }
    } else if (seriesStyle == "yerrorbars") {
      gnuplotCommand << quotedDataFilename << " using " << dataColumns << " with yerrorbars pt " << pointType << " ps "
                     << ((pointType == 0) ? "0" : "1.3") << " lw 2 lc rgb '" << dataColor << "' ";
    } else if (seriesStyle == "filledcurves") {
      gnuplotCommand << quotedDataFilename << " using " << dataColumns
                     << " with filledcurves fs transparent solid 0.2 fc rgb '" << dataColor << "' ";
    } else if (numColons == 1 && !withBoxes) {
      gnuplotCommand << quotedDataFilename << " using " << dataColumns << " with lines lw 2 lc rgb '" << dataColor
                     << "' ";
      if (dashIndex != -1) {
        gnuplotCommand << "dt " << dashIndex << " ";
      }
    } else if (numColons == 1 && withBoxes) {
      gnuplotCommand << quotedDataFilename << " using " << dataColumns << " with boxes fc rgb '" << dataColor << "' ";
    } else if (numColons == 2) {
      gnuplotCommand << quotedDataFilename << " using " << dataColumns
                     << " with filledcurves fs transparent solid 0.2 fc rgb '" << dataColor << "' ";
    } else if (numColons == 3 && cfg.useErrorBarsForUncertainty) {
      gnuplotCommand << quotedDataFilename << " using " << dataColumns << " with yerrorbars pt " << pointType << " ps "
                     << ((pointType == 0) ? "0" : "1.3") << " lw 2 lc rgb '" << dataColor << "' ";
    } else {
      throw std::invalid_argument(
          "BuildGnuplotCommand: unsupported columns '" + dataColumns + "' for data file '" + dataFilename +
          "'; a series without a style override needs 2 or 3 columns, or 4 with error-bar uncertainty.");
    }
    if (!seriesAxes.empty()) {
      gnuplotCommand << "axes " << seriesAxes << " ";
    }
    if (seriesStyle == "linespoints-key" && !dataLabel.empty()) {
      gnuplotCommand << "notitle, keyentry with linespoints lw 2 lc rgb '" << dataColor << "' dt "
                     << ((dashIndex == -1) ? 1 : dashIndex) << " pt " << pointType << " ps "
                     << ((pointType == 0) ? "0" : "1.3") << " title " << GnuplotSingleQuoted(dataLabel);
    } else if (dataLabel.empty()) {
      gnuplotCommand << "notitle";
    } else {
      gnuplotCommand << "title " << GnuplotSingleQuoted(dataLabel);
    }
    if (dataFileIndex != cfg.dataFileInfo.size() - 1 || cfg.displayLinearReference) {
      gnuplotCommand << ", \\\n";
    }
    dataFileIndex++;
  }
  if (cfg.displayLinearReference) {
    gnuplotCommand << "x with lines lw 2 lc rgb '" << ThemePlotColor("#000000", cfg.darkMode) << "' dt 2 notitle";
  }
  gnuplotCommand << "\nunset output\n";
  return gnuplotCommand.str();
}

void ExecuteGnuplotCommand(const std::string& gnuplotCommands) {
  RenderScratch scratch;
  const auto command = "TMPDIR=" + ShellPath(scratch.directory) + " exec " + GnuplotCommand();
  const int status = RunShellCommand(command, [&](const auto& write) { write(gnuplotCommands); });
  if (status != 0) {
    throw std::runtime_error("Gnuplot rendering failed.");
  }
}

void ExecuteGnuplotCommands(const std::vector<std::string>& commands) {
  std::vector<std::size_t> indices(commands.size());
  std::iota(indices.begin(), indices.end(), 0);
  std::vector<std::exception_ptr> failures(commands.size());
  std::vector<std::array<double, 3>> phases(commands.size());
  const auto Execute = [&](const std::size_t index) {
    try {
      const auto start = std::chrono::steady_clock::now();
      RenderScratch scratch;
      std::map<std::string, std::filesystem::path> inputs;
      std::map<std::string, std::filesystem::path> outputs;
      // Only rewrite the two path forms emitted by BuildGnuplotCommand. The
      // retained command and tabular artifacts always refer to final paths.
      const std::regex paths("(set output )?('(?:[^']|'')+')( using |\\n)");
      const auto& command = commands[index];
      std::string staged;
      std::size_t position = 0;
      for (std::sregex_iterator it(command.begin(), command.end(), paths), end; it != end; ++it) {
        const auto& match = *it;
        const bool output = match[1].matched;
        if (!output && match[3] != " using ") {
          continue;
        }
        const std::string literal = match[2];
        std::string path;
        for (std::size_t character = 1; character + 1 < literal.size(); ++character) {
          path += literal[character];
          if (literal[character] == '\'') {
            ++character;
          }
        }
        if (!output && !std::filesystem::is_regular_file(path)) {
          continue;
        }
        auto& mapping = (output ? outputs : inputs);
        auto found = mapping.find(path);
        if (found == mapping.end()) {
          const auto local = scratch.directory /
              ((output ? "plot-" : "data-") + std::to_string(mapping.size()) +
               std::filesystem::path(path).extension().string());
          if (!output) {
            std::filesystem::copy_file(path, local);
          }
          found = mapping.emplace(path, local).first;
        }
        const auto begin = static_cast<std::size_t>(match.position(2));
        staged.append(command, position, begin - position);
        staged += GnuplotSingleQuoted(found->second.string());
        position = begin + match.length(2);
      }
      staged.append(command, position);
      const auto prepared = std::chrono::steady_clock::now();
      ExecuteGnuplotCommand(staged);
      const auto rendered = std::chrono::steady_clock::now();
      for (const auto& [target, local] : outputs) {
        RenderScratch::Publish(local, target);
      }
      phases[index] = {
          std::chrono::duration<double>(prepared - start).count(),
          std::chrono::duration<double>(rendered - prepared).count(),
          std::chrono::duration<double>(std::chrono::steady_clock::now() - rendered).count()};
    } catch (...) {
      failures[index] = std::current_exception();
    }
  };
  // par, not par_unseq: workers run gnuplot processes and catch and store exceptions.
  std::for_each(std::execution::par, indices.begin(), indices.end(), Execute);
  for (const auto& failure : failures) {
    if (failure) {
      std::rethrow_exception(failure);
    }
  }
  std::array<double, 3> sums{};
  for (const auto& phase : phases) {
    for (std::size_t i = 0; i < sums.size(); ++i) {
      sums[i] += phase[i];
    }
  }
  if (!Quiet()) {
    std::osyncstream(std::cout) << "Plot sessions: count=" << commands.size() << " worker seconds: staging=" << sums[0]
                                << " renderer=" << sums[1] << " publication=" << sums[2] << '\n';
  }
}

std::string CanonicalChannelPhysicalMetric(const std::string& attribute, const std::string& context) {
  if (attribute.empty() || attribute == "WRST") {
    return "ChannelInfidelity(WRST)";
  }
  if (attribute == "AVG") {
    return "ChannelInfidelity(AVG)";
  }
  throw std::invalid_argument(context + ": unsupported physical metric attribute '" + attribute + "'.");
}

void RequireExactPhysicalSweepFactor(
    const std::string& sweepFactor,
    const std::string& sweepFactorRoot,
    const std::string& sweepFactorAttribute) {
  if (sweepFactorAttribute.empty()) {
    if (sweepFactor == sweepFactorRoot) {
      return;
    }
  } else if (sweepFactor == sweepFactorRoot + "(" + sweepFactorAttribute + ")") {
    return;
  }
  throw std::invalid_argument("Unsupported physical sweep factor form: " + sweepFactor);
}

double ConvertChannelPhysicalMetricValue(
    const Noise& noise,
    double value,
    const std::string& storedPhysicalMetric,
    const std::string& requestedPhysicalMetric) {
  if (storedPhysicalMetric == requestedPhysicalMetric) {
    return value;
  }

  const bool averageToWorst =
      (storedPhysicalMetric == "ChannelInfidelity(AVG)" && requestedPhysicalMetric == "ChannelInfidelity(WRST)");
  const bool worstToAverage =
      (storedPhysicalMetric == "ChannelInfidelity(WRST)" && requestedPhysicalMetric == "ChannelInfidelity(AVG)");
  if (!averageToWorst && !worstToAverage) {
    throw std::invalid_argument(
        "ConvertChannelPhysicalMetricValue: unsupported conversion from " + storedPhysicalMetric + " to " +
        requestedPhysicalMetric + ".");
  }

  if (!noise.RelativePhysicalMetricValues()) {
    return std::numeric_limits<double>::quiet_NaN();
  }

  std::set<std::tuple<std::uint8_t, std::size_t, double>> activeSignatures;
  for (std::size_t scheduleIndex = 0; scheduleIndex < noise.localization().GetFaultLocationCount(); ++scheduleIndex) {
    const auto& [circuitLocation, channelIndex] = noise.localization().GetEncodedLocalizedSchedule().at(scheduleIndex);
    const double physicalMetricMultiplier = noise.localization().GetEncodedLocalizedMultipliers().at(scheduleIndex);
    if (!std::isfinite(physicalMetricMultiplier) || physicalMetricMultiplier <= 0.0) {
      throw std::runtime_error(
          "ConvertChannelPhysicalMetricValue: active physical-metric multiplier must be finite and positive.");
    }

    std::size_t channelQubitArity = 1;
    if (noise.UseTwoQubitChannels() && circuitLocation.qubits.size() == 2 &&
        TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
      channelQubitArity = 2;
    }
    activeSignatures.emplace(channelIndex, channelQubitArity, physicalMetricMultiplier);
  }

  bool haveReference = false;
  double referenceValue = 0.0;
  for (const auto& [channelIndex, channelQubitArity, physicalMetricMultiplier] : activeSignatures) {
    const auto& channel = noise.GetChannel(channelIndex);
    const double effectiveStoredValue = physicalMetricMultiplier * value;
    double effectiveConvertedValue = effectiveStoredValue;
    if (averageToWorst) {
      effectiveConvertedValue =
          channel().ResolveChannelInfidelity(effectiveStoredValue, channelQubitArity, storedPhysicalMetric);
    } else {
      const double resolvedInfidelity =
          channel().ResolveChannelInfidelity(effectiveStoredValue, channelQubitArity, storedPhysicalMetric);
      const auto krausOperators = channel().GetKrausOperators(resolvedInfidelity, channelQubitArity);
      effectiveConvertedValue = CalculateAverageChannelInfidelity(krausOperators);
    }
    const double candidateValue = effectiveConvertedValue / physicalMetricMultiplier;
    if (!std::isfinite(candidateValue)) {
      return std::numeric_limits<double>::quiet_NaN();
    }

    if (!haveReference) {
      referenceValue = candidateValue;
      haveReference = true;
      continue;
    }

    const double allowedDifference = std::max(
        VISUALIZATION_CONVERSION_ABSOLUTE_TOLERANCE,
        VISUALIZATION_CONVERSION_RELATIVE_TOLERANCE * std::max(std::abs(referenceValue), std::abs(candidateValue)));
    if (std::abs(referenceValue - candidateValue) > allowedDifference) {
      return std::numeric_limits<double>::quiet_NaN();
    }
  }

  return haveReference ? referenceValue : std::numeric_limits<double>::quiet_NaN();
}

void VisualizeFaultCountInternal(const Configurator& cfg, const std::string& sweepFactorAttribute) {
  std::map<std::pair<std::string, std::string>, std::vector<std::string>> decoderSelections;
  if (cfg.estimators.empty()) {
    throw std::invalid_argument("FaultCount requires an estimator.");
  }
  const auto start = std::chrono::steady_clock::now();
  const auto input = RESULTS_PATH / "CollatedData";
  const auto output = RESULTS_PATH / "Visualizations" / "FaultCount";
  const auto parameters = GenerateRange(cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution);
  auto styles = BuildMetricSeriesStyles(cfg);
  // Fault-count figures also publish concrete encodings behind requested overhead groups.
  for (const auto& circuit : cfg.circuitConfigs) {
    for (const auto& component : Circuit::GetComponentCircuitConfigurations(circuit)) {
      for (const auto& requestedEncoding : cfg.encodings) {
        for (const auto& encoding : Encoding::GetComponentEncodingSchemes(
                 requestedEncoding, component, {cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution})) {
          for (const auto& noise : cfg.noises) {
            styles.Register(component, noise, encoding, "StabilizerState");
          }
        }
      }
    }
  }
  const auto coverage = std::clamp(cfg.confidenceLevel / 100.0, VISUALIZATION_MIN_CONFIDENCE_COVERAGE, 1.0);
  const auto settings = ConfiguredCollationSettings(cfg, "StabilizerState");
  std::set<std::filesystem::path> warnedFolders;
  std::size_t skippedStaleFolders = 0;
  double rendering = 0;
  double loading = 0;
  std::size_t plots = 0;
  std::set<std::filesystem::path> renderedContexts;
  for (const auto& circuit : cfg.circuitConfigs) {
    for (const auto& requestedEncoding : cfg.encodings) {
      for (const auto& noise : cfg.noises) {
        for (const auto& decoder : cfg.decoders) {
          auto components = Circuit::GetComponentCircuitConfigurations(circuit);
          std::set<std::string> encodingTargets{requestedEncoding};
          for (const auto& component : components) {
            for (const auto& leaf : Encoding::GetComponentEncodingSchemes(
                     requestedEncoding, component, {cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution})) {
              encodingTargets.insert(leaf);
            }
          }
          for (const auto& encoding : encodingTargets) {
            const auto& decoders = GetVisualizationDecoders(cfg, encoding, circuit, decoderSelections);
            if (std::find(decoders.begin(), decoders.end(), decoder) == decoders.end()) {
              continue;
            }
            auto targets = components;
            const bool composite = (components.size() > 1);
            if (composite) {
              targets.push_back(circuit);
            }
            const auto Context = [&](const std::string& target) {
              return Experiment::GetExperimentPath(
                  target,
                  encoding,
                  noise,
                  cfg.physicalMetric,
                  "StabilizerState",
                  decoder,
                  cfg.noisePlacement,
                  cfg.decompositionApproximationTolerance);
            };
            std::erase_if(
                targets, [&](const std::string& target) { return !renderedContexts.insert(Context(target)).second; });
            std::set<std::string> staleTargets;
            for (const auto& target : targets) {
              const auto folder = input / Context(target);
              if (std::filesystem::exists(folder) && !CollatedFolderIsCurrent(folder, settings, warnedFolders)) {
                staleTargets.insert(target);
                ++skippedStaleFolders;
              }
            }
            // Rounded parameter directories cannot be prepared concurrently with one another.
            std::size_t next = 0;
            while (next < parameters.size()) {
              const auto first = next;
              std::set<std::string> directories;
              while (next < parameters.size() && directories.insert(ToScientificString(parameters[next])).second) {
                ++next;
              }
              std::vector<std::size_t> indices(next - first);
              std::iota(indices.begin(), indices.end(), 0);
              std::vector<std::vector<std::string>> commands(indices.size());
              std::vector<std::exception_ptr> failures(indices.size());
              std::vector<double> reads(indices.size());
              // par, not par_unseq: workers read and write files and catch exceptions.
              std::for_each(std::execution::par, indices.begin(), indices.end(), [&](std::size_t i) {
                try {
                  const double parameter = parameters[first + i];
                  const auto strength = ToScientificString(parameter);
                  std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>
                      exact, fit;
                  std::map<std::string, FaultCountData> metadata;
                  const auto loadStart = std::chrono::steady_clock::now();
                  for (const auto& target : targets) {
                    for (const auto& estimator : cfg.estimators) {
                      const auto file = input / Context(target) / strength / (estimator + "_FaultCount.bin");
                      bool unavailable = staleTargets.contains(target);
                      std::optional<FaultCountData> data;
                      if (!unavailable && std::filesystem::exists(file)) {
                        try {
                          data = ReadFaultCountData(file, cfg.confidenceLevel, std::nullopt, true);
                        } catch (const std::runtime_error&) {
                          unavailable = true;
                        }
                      }
                      if (!data.has_value()) {
                        bool leaf = false;
                        if (!composite || target != circuit) {
                          const auto leafEncodings = Encoding::GetComponentEncodingSchemes(
                              requestedEncoding, target, {parameter, parameter, 1});
                          leaf =
                              (std::find(leafEncodings.begin(), leafEncodings.end(), encoding) != leafEncodings.end());
                        }
                        if (leaf && (unavailable || !std::filesystem::exists(file.parent_path()))) {
                          continue;
                        }
                        if (leaf) {
                          throw std::runtime_error("Missing constituent fault-count product: " + file.string());
                        }
                        // Remove only named derived figures for an unavailable aggregate.
                        // Raw records and valid constituent products are never touched.
                        const auto directory = output / Context(target) / strength;
                        const auto prefix =
                            ((composite && target == circuit) ? "Combined" : SanitizeFilenameToken(target));
                        for (const auto* suffix :
                             {"_FaultCountExpectation", "_FaultCountVariance", "_AcceptanceProbability"}) {
                          std::filesystem::remove(directory / (prefix + suffix + "." + cfg.plotExtension));
                        }
                        std::filesystem::remove(directory / (prefix + "_AcceptanceProbability.gnuplot"));
                        continue;
                      }
                      if (data->exact[0].empty()) {
                        continue;  // Explicitly unavailable aggregate grid.
                      }
                      exact[estimator][target] = std::move(data->exact);
                      fit[estimator][target] = std::move(data->fit);
                      metadata.try_emplace(target, std::move(*data));
                    }
                  }
                  reads[i] = std::chrono::duration<double>(std::chrono::steady_clock::now() - loadStart).count();
                  for (const auto& target : targets) {
                    if (!metadata.contains(target)) {
                      continue;
                    }
                    const bool combined = (composite && target == circuit);
                    const auto directory = output / Context(target) / strength;
                    const auto safe = SanitizeFilenameToken(target);
                    const auto probabilityFile =
                        directory / (combined ? "FaultProbability_Data.txt" : safe + "_FaultProbability_Data.txt");
                    const auto& data = metadata.at(target);
                    WriteData(probabilityFile, data.probability);
                    const auto acceptanceCommand = PrepareAcceptanceProbabilityPlot(
                        cfg,
                        data,
                        directory,
                        combined ? "Combined_AcceptanceProbability" : safe + "_AcceptanceProbability",
                        target + " | " + encoding + " | " + decoder + "\n" + noise + " | " + cfg.physicalMetric + ": " +
                            strength);
                    if (!acceptanceCommand.empty()) {
                      commands[i].push_back(acceptanceCommand);
                    }
                    auto prepared = PrepareFaultCountPlotsForTarget(
                        cfg,
                        target,
                        encoding,
                        noise,
                        decoder,
                        directory,
                        combined ? "Combined_FaultCountExpectation" : safe + "_FaultCountExpectation",
                        combined ? "Combined_FaultCountVariance" : safe + "_FaultCountVariance",
                        data.probability,
                        exact,
                        fit,
                        combined ? components : std::vector<std::string>{target},
                        cfg.estimators.front(),
                        parameter,
                        coverage,
                        sweepFactorAttribute,
                        data.conditional ? "P(k|A)" : "P(k)",
                        &styles);
                    commands[i].insert(
                        commands[i].end(),
                        std::make_move_iterator(prepared.begin()),
                        std::make_move_iterator(prepared.end()));
                  }
                } catch (...) {
                  failures[i] = std::current_exception();
                }
              });
              for (const auto& failure : failures) {
                if (failure) {
                  std::rethrow_exception(failure);
                }
              }
              loading += std::accumulate(reads.begin(), reads.end(), 0.0);
              std::vector<std::string> sessions;
              for (const auto& group : commands) {
                plots += group.size();
                if (commands.size() >= UsableCoreCount()) {
                  std::string session;
                  for (const auto& command : group) {
                    session += command;
                  }
                  if (!session.empty()) {
                    sessions.push_back(std::move(session));
                  }
                } else {
                  sessions.insert(sessions.end(), group.begin(), group.end());
                }
              }
              const auto renderStart = std::chrono::steady_clock::now();
              if (!Quiet()) {
                std::cout << "FaultCount: rendering "
                          << std::accumulate(
                                 commands.begin(),
                                 commands.end(),
                                 std::size_t{0},
                                 [](std::size_t n, const auto& group) { return n + group.size(); })
                          << " plots in " << sessions.size() << " sessions" << std::endl;
              }
              ExecuteGnuplotCommands(sessions);
              rendering += std::chrono::duration<double>(std::chrono::steady_clock::now() - renderStart).count();
            }
          }
        }
      }
    }
  }
  const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  if (!Quiet()) {
    std::cout << "FaultCount: elapsed=" << elapsed << " s; plots=" << plots
              << "; wall seconds: preparation=" << elapsed - rendering << " rendering=" << rendering
              << "; worker seconds: collated-and-counts=" << loading << std::endl;
  }
  if (Verbose() && skippedStaleFolders > 0) {
    std::cerr << "Warning: Visualization skipped " << skippedStaleFolders
              << " FaultCount collated folders from other collation settings.\n";
  }
}
