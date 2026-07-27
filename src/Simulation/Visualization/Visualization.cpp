////////////////////////////////////////////////////////////
/// @file Visualization.cpp
/// @brief Plotting and data visualization implementation for quantum error correction analysis.
///
/// This file implements visualization functions that generate plots and data
/// visualizations for quantum error correction analysis in FaultSim. The functions support
/// various plot types including physical-metric sweeps, fault fidelity distributions, confidence
/// bands, and comparative analysis plots, utilizing GNUplot for automated report generation
/// and figure creation.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Visualization/VisualizationHelpers.hpp>

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Noise/Channel/Channel.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Progress/ProgressBar.hpp>
#include <Simulation/Utility/Operations.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <tuple>

void Visualization(
    const Configurator& cfg) {
  for (const auto& sweepFactor : cfg.sweepFactors) {
    const auto [sweepFactorRoot, sweepFactorAttribute] = ParseParameterizedIdentifier(sweepFactor);
    if (sweepFactorRoot == "ChannelInfidelity") {
      RequireExactPhysicalSweepFactor(sweepFactor, sweepFactorRoot, sweepFactorAttribute);
      VisualizeChannelInfidelitySweepCurves(
          cfg,
          CanonicalChannelPhysicalMetric(sweepFactorAttribute, "SweepFactors ChannelInfidelity"));
    } else if (sweepFactor == "ChannelStrength") {
      VisualizeChannelStrength(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric("", "SweepFactors ChannelStrength"),
          cfg.plotExtension);
    } else if (sweepFactorRoot == "ChannelStrength") {
      RequireExactPhysicalSweepFactor(sweepFactor, sweepFactorRoot, sweepFactorAttribute);
      VisualizeChannelStrength(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric(sweepFactorAttribute, "SweepFactors ChannelStrength"),
          cfg.plotExtension);
    } else if (sweepFactor == "StratifiedTrialWeight") {
      VisualizeStratifiedTrialWeight(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric("", "SweepFactors StratifiedTrialWeight"),
          cfg.plotExtension);
    } else if (sweepFactorRoot == "StratifiedTrialWeight") {
      RequireExactPhysicalSweepFactor(sweepFactor, sweepFactorRoot, sweepFactorAttribute);
      VisualizeStratifiedTrialWeight(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric(sweepFactorAttribute, "SweepFactors StratifiedTrialWeight"),
          cfg.plotExtension);
    } else if (sweepFactor == "Negativity") {
      VisualizeNegativity(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric("", "SweepFactors Negativity"),
          cfg.plotExtension);
    } else if (sweepFactorRoot == "Negativity") {
      RequireExactPhysicalSweepFactor(sweepFactor, sweepFactorRoot, sweepFactorAttribute);
      VisualizeNegativity(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric(sweepFactorAttribute, "SweepFactors Negativity"),
          cfg.plotExtension);
    } else if (sweepFactor == "RejectionRanges") {
      VisualizeRejectionRanges(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric("", "SweepFactors RejectionRanges"),
          cfg.plotExtension);
    } else if (sweepFactorRoot == "RejectionRanges") {
      RequireExactPhysicalSweepFactor(sweepFactor, sweepFactorRoot, sweepFactorAttribute);
      VisualizeRejectionRanges(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric(sweepFactorAttribute, "SweepFactors RejectionRanges"),
          cfg.plotExtension);
    } else if (sweepFactor == "ProxyNegativity") {
      VisualizeProxyNegativity(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric("", "SweepFactors ProxyNegativity"),
          cfg.plotExtension,
          cfg.verbose);
    } else if (sweepFactorRoot == "ProxyNegativity") {
      RequireExactPhysicalSweepFactor(sweepFactor, sweepFactorRoot, sweepFactorAttribute);
      VisualizeProxyNegativity(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric(sweepFactorAttribute, "SweepFactors ProxyNegativity"),
          cfg.plotExtension,
          cfg.verbose);
    } else if (sweepFactor == "FaultProbability") {
      VisualizeFaultProbability(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric("", "SweepFactors FaultProbability"),
          cfg.plotExtension);
    } else if (sweepFactorRoot == "FaultProbability") {
      RequireExactPhysicalSweepFactor(sweepFactor, sweepFactorRoot, sweepFactorAttribute);
      VisualizeFaultProbability(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          CanonicalChannelPhysicalMetric(sweepFactorAttribute, "SweepFactors FaultProbability"),
          cfg.plotExtension);
    } else if (sweepFactorRoot == "SamplingDistribution" ||
               sweepFactorRoot == "ExactDistribution") {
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
          true);
      VisualizeDistributions(
          cfg.noises,
          cfg.minPhysicalMetric,
          cfg.maxPhysicalMetric,
          cfg.resolution,
          diagnosticPhysicalMetric,
          cfg.plotExtension,
          sweepFactorRoot,
          false);
    } else if (sweepFactorRoot == "FaultCount") {
      if (std::find(cfg.simulators.begin(), cfg.simulators.end(), "StabilizerState") != cfg.simulators.end()) {
        VisualizeFaultCountInternal(cfg, sweepFactorAttribute);
      }
    } else {
      VisualizeSweepFactorCurves(cfg, sweepFactorRoot, sweepFactorAttribute);
    }
  }
}

void VisualizeChannelInfidelitySweepCurves(
    const Configurator& cfg,
    const std::string& requestedPhysicalMetric) {
  int colorIndex = 0;

  bool monoCircuit = (cfg.circuitConfigs.size() == 1);
  bool monoDecoder = (cfg.decoders.size() == 1);
  bool monoNoise = (cfg.noises.size() == 1);
  bool monoEncoding = (cfg.encodings.size() == 1);
  bool monoSimulator = (cfg.simulators.size() == 1);
  const bool plotInfidelity = (cfg.logicalMetric == "Infidelity");
  const std::string dependentVariable = "Logical " + cfg.logicalMetric;
  const bool displayLinearReference = cfg.displayLinearReference && plotInfidelity;
  const std::string physicalAxisLabel = PhysicalMetricDisplayLabel(requestedPhysicalMetric);
  const std::string visualizationProgressLabel = "Visualization | Channel Infidelity | " + physicalAxisLabel;
  auto AppendPlotTerm = [](std::string base, const std::string& term) {
    if (term.empty()) {
      return base;
    }
    return base.empty() ? term : base + " | " + term;
  };

  std::filesystem::path outputDir = RESULTS_PATH / "Visualizations" / "ChannelInfidelity" /
      FilesystemPathSanitizer(requestedPhysicalMetric);
  std::filesystem::path inputDir = RESULTS_PATH / "CollatedData";
  if (ShouldInvalidateDataCache("Visualization", "")) {
    ClearCachePath(outputDir);
  }
  std::filesystem::create_directories(outputDir);

  std::filesystem::path combinedImageFilename = outputDir / ("Combined_Plot_" + GetTimestamp() + "." + cfg.plotExtension);
  PlotCommandConfig combinedPlotCommandConfig;
  combinedPlotCommandConfig.plotExtension = cfg.plotExtension;
  combinedPlotCommandConfig.imageFilename = combinedImageFilename.string();
  combinedPlotCommandConfig.dependentVariable = dependentVariable;
  combinedPlotCommandConfig.independentVariable = physicalAxisLabel;
  combinedPlotCommandConfig.xLogScale = cfg.sweptAxisLogScale;
  combinedPlotCommandConfig.yLogScale = cfg.metricAxisLogScale;
  combinedPlotCommandConfig.useErrorBarsForUncertainty = !cfg.displayShadedUncertainty;
  combinedPlotCommandConfig.displayLinearReference = displayLinearReference;
  combinedPlotCommandConfig.subtitle = MakeMonoSubtitle(monoCircuit, cfg.circuitConfigs[0], monoDecoder, cfg.decoders[0], monoNoise, cfg.noises[0], monoEncoding, cfg.encodings[0]);
  if (monoSimulator) {
    combinedPlotCommandConfig.subtitle =
        AppendPlotTerm(combinedPlotCommandConfig.subtitle, "Simulator: " + cfg.simulators.front());
  }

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
  numPlotTasks *= cfg.decoders.size() * cfg.noises.size() * cfg.encodings.size() * cfg.simulators.size();
  ProgressBar progressBar(numPlotTasks + 1);
  std::size_t skippedMissingDataTerms = 0;
  std::size_t skippedMalformedDataTerms = 0;
  std::size_t skippedMetricConversionPoints = 0;
  std::size_t affectedMetricConversionTerms = 0;
  std::size_t emptyMetricConversionTerms = 0;

  auto RenderChannelInfidelityPlot = [&](
      const std::string& targetCircuitConfig,
      const std::string& decoder,
      const std::string& noise,
      const std::string& encoding,
      const std::string& simulatorIdentifier,
      const std::string& color,
      int dashType,
      bool appendToCombined) {
    progressBar.StartTask();

    std::filesystem::path experimentPath = Experiment::GetExperimentPath(
        targetCircuitConfig,
        encoding,
        noise,
        cfg.physicalMetric,
        simulatorIdentifier,
        decoder);

    std::filesystem::path imageFilename = outputDir / experimentPath / ("Plot_" + GetTimestamp() + "." + cfg.plotExtension);

    std::filesystem::path dataFilename = inputDir / experimentPath / "Fit_Data.txt";
    if (!std::filesystem::exists(dataFilename)) {
      ++skippedMissingDataTerms;
      progressBar.EndTask("Channel Infidelity | " + physicalAxisLabel);
      return;
    }
    auto dataVectors = ReadData(dataFilename);
    if (dataVectors.size() < 4 || dataVectors[0].empty()) {
      ++skippedMalformedDataTerms;
      progressBar.EndTask("Channel Infidelity | " + physicalAxisLabel);
      return;
    }
    std::vector<double> channelInfidelities = dataVectors[0];
    std::vector<double> metricMeans = dataVectors[1];
    std::vector<double> lowerCIs = dataVectors[2];
    std::vector<double> upperCIs = dataVectors[3];
    if (metricMeans.size() != channelInfidelities.size() ||
        lowerCIs.size() != channelInfidelities.size() ||
        upperCIs.size() != channelInfidelities.size()) {
      ++skippedMalformedDataTerms;
      progressBar.EndTask("Channel Infidelity | " + physicalAxisLabel);
      return;
    }
    for (std::size_t dataIndex = 0; dataIndex < metricMeans.size(); ++dataIndex) {
      MapCollatedInfidelityToSweepPlotMetric(
          plotInfidelity,
          metricMeans[dataIndex],
          lowerCIs[dataIndex],
          upperCIs[dataIndex]);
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
          cfg.quickSimulation);
      const Noise& conversionNoise = conversionCircuit().noise;
      bool termContainsSkippedConversion = false;
      std::size_t validMetricConversionPoints = 0;
      for (double& channelInfidelity : channelInfidelities) {
        channelInfidelity = ConvertChannelPhysicalMetricValue(
            conversionNoise,
            channelInfidelity,
            cfg.physicalMetric,
            requestedPhysicalMetric);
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
    std::filesystem::create_directories(imageFilename.parent_path());
    if (!plotInfidelity || requestedPhysicalMetric != cfg.physicalMetric) {
      plotDataFilename = imageFilename.parent_path() /
          ("Fit_Data_" + FilesystemPathSanitizer(requestedPhysicalMetric) +
           (plotInfidelity ? "" : "_Fidelity") + ".txt");
      WriteData(plotDataFilename, {channelInfidelities, metricMeans, lowerCIs, upperCIs});
    }

    double xMin = cfg.minPhysicalView;
    double xMax = cfg.maxPhysicalView;
    double yMin = cfg.minLogicalView;
    double yMax = cfg.maxLogicalView;

    PlotCommandConfig plotCommandConfig;
    plotCommandConfig.plotExtension = cfg.plotExtension;
    plotCommandConfig.imageFilename = imageFilename.string();
    plotCommandConfig.dependentVariable = dependentVariable;
    plotCommandConfig.independentVariable = physicalAxisLabel;
    plotCommandConfig.subtitle = AppendPlotTerm(
        MakeMonoSubtitle(true, targetCircuitConfig, true, decoder, true, noise, true, encoding),
        "Simulator: " + simulatorIdentifier);
    plotCommandConfig.xMax = xMax;
    plotCommandConfig.xMin = xMin;
    plotCommandConfig.yMax = yMax;
    plotCommandConfig.yMin = yMin;
    plotCommandConfig.xLogScale = cfg.sweptAxisLogScale;
    plotCommandConfig.yLogScale = cfg.metricAxisLogScale;
    plotCommandConfig.useErrorBarsForUncertainty = !cfg.displayShadedUncertainty;
    plotCommandConfig.displayLinearReference = displayLinearReference;
    plotCommandConfig.dataFileInfo.emplace_back(
        plotDataFilename.string(),
        cfg.displayShadedUncertainty ? "1:3:4" : "1:2:3:4",
        "",
        color,
        -1);
    plotCommandConfig.dataFileInfo.emplace_back(plotDataFilename.string(), "1:2", "", color, dashType);

    ExecuteGnuplotCommand(BuildGnuplotCommand(plotCommandConfig));

    if (appendToCombined) {
      combinedXMax = std::max(combinedXMax, xMax);
      combinedYMax = std::max(combinedYMax, yMax);
      combinedXMin = std::min(combinedXMin, xMin);
      combinedYMin = std::min(combinedYMin, yMin);

      combinedPlotCommandConfig.dataFileInfo.emplace_back(
          plotDataFilename.string(),
          cfg.displayShadedUncertainty ? "1:3:4" : "1:2:3:4",
          "",
          color,
          -1);
      std::string monoPlotLabel = MakeMonoSubtitle(!monoCircuit, targetCircuitConfig, !monoDecoder, decoder, !monoNoise, noise, !monoEncoding, encoding);
      if (!monoSimulator) {
        monoPlotLabel = AppendPlotTerm(monoPlotLabel, "Simulator: " + simulatorIdentifier);
      }
      combinedPlotCommandConfig.dataFileInfo.emplace_back(plotDataFilename.string(), "1:2", monoPlotLabel, color, dashType);
    }

    progressBar.EndTask();
  };

  for (const auto& circuitConfig : cfg.circuitConfigs) {
    const auto componentCircuitConfigs = Circuit::GetComponentCircuitConfigurations(circuitConfig);
    const bool hasCompositeComponents = componentCircuitConfigs.size() > 1;
    for (std::size_t decoderIndex = 0; decoderIndex < cfg.decoders.size(); ++decoderIndex) {
      const auto& decoder = cfg.decoders[decoderIndex];
      colorIndex = 0;

      for (const auto& noise : cfg.noises) {
        std::size_t colorShadeIndex = 0;
        std::vector<std::string> colorShades = GetColorShades(COLORS[colorIndex], cfg.encodings.size());

        for (const auto& encoding : cfg.encodings) {
          for (std::size_t simulatorIndex = 0; simulatorIndex < cfg.simulators.size(); ++simulatorIndex) {
            const auto& simulatorIdentifier = cfg.simulators[simulatorIndex];
            const std::size_t dashLane = cfg.simulators.size() > 1
                ? simulatorIndex * cfg.decoders.size() + decoderIndex
                : decoderIndex;
            const int dashType = DASH_TYPES[dashLane % DASH_TYPES.size()];
            RenderChannelInfidelityPlot(
                circuitConfig,
                decoder,
                noise,
                encoding,
                simulatorIdentifier,
                colorShades[colorShadeIndex],
                dashType,
                true);
            if (hasCompositeComponents) {
              for (const auto& componentCircuitConfig : componentCircuitConfigs) {
                RenderChannelInfidelityPlot(
                    componentCircuitConfig,
                    decoder,
                    noise,
                    encoding,
                    simulatorIdentifier,
                    colorShades[colorShadeIndex],
                    dashType,
                    false);
              }
            }
          }
          colorShadeIndex = (colorShadeIndex + 1) % colorShades.size();
        }
        colorIndex = (colorIndex + 1) % COLORS.size();
      }
    }
  }

  combinedPlotCommandConfig.xMax = combinedXMax;
  combinedPlotCommandConfig.xMin = combinedXMin;
  combinedPlotCommandConfig.yMax = combinedYMax;
  combinedPlotCommandConfig.yMin = combinedYMin;

  auto ReportSkippedPlotData = [&]() {
    const auto skippedTotal = skippedMissingDataTerms + skippedMalformedDataTerms;
    if (!Quiet() && skippedTotal > 0) {
      std::cerr << "Visualization skipped " << skippedTotal
                << " ChannelInfidelity plot terms ("
                << skippedMissingDataTerms << " missing, "
                << skippedMalformedDataTerms << " malformed).\n";
    }
    if (!Quiet() && skippedMetricConversionPoints > 0) {
      std::cerr << "Visualization skipped " << skippedMetricConversionPoints
                << " ChannelInfidelity data points across "
                << affectedMetricConversionTerms
                << " plot terms because active localized AVG/WRST mappings disagreed; "
                << emptyMetricConversionTerms
                << " plot terms had no convertible points.\n";
    }
  };

  if (combinedPlotCommandConfig.dataFileInfo.empty()) {
    progressBar.StartTask();
    progressBar.EndTask(visualizationProgressLabel);
    ReportSkippedPlotData();
    return;
  }

  progressBar.StartTask();
  ExecuteGnuplotCommand(BuildGnuplotCommand(combinedPlotCommandConfig));
  progressBar.EndTask(visualizationProgressLabel);
  ReportSkippedPlotData();
}

void VisualizeChannelStrength(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    std::size_t resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension) {
  const auto noiseRange =
      std::make_tuple(minNoiseParameter, maxNoiseParameter, resolution);
  std::vector<Noise> configuredNoises;
  configuredNoises.reserve(noises.size());
  std::size_t seriesCount = 0;
  for (const std::string& noiseScheme : noises) {
    configuredNoises.emplace_back(noiseScheme, noiseRange, physicalMetric);
    const Noise& noise = configuredNoises.back();
    seriesCount += noise.GetChannelCount() * (noise.UseTwoQubitChannels() ? 2 : 1);
  }

  const std::filesystem::path physicalMetricPath = FilesystemPathSanitizer(physicalMetric);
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
        const std::string seriesLabel =
            channelIdentifier + " | " + std::to_string(arity) + "Q";
        progressBar.StartTask(
            "Channel Strength | " + physicalMetricLabel + " | " + seriesLabel);

        const std::filesystem::path relativeSeriesPath =
            std::filesystem::path(noise.GetNoiseIdentifier(true)) /
            ("Channel_" + std::to_string(channelIndex)) /
            channelIdentifierPath /
            (std::to_string(arity) + "Q");
        const std::filesystem::path channelDataDir = dataDir / relativeSeriesPath;
        const std::filesystem::path channelOutputDir = outputDir / relativeSeriesPath;
        std::filesystem::create_directories(channelDataDir);
        std::filesystem::create_directories(channelOutputDir);

        const std::filesystem::path imageFilename =
            channelOutputDir / ("ChannelStrength." + plotExtension);
        PlotCommandConfig plotConfig;
        plotConfig.plotExtension = plotExtension;
        plotConfig.imageFilename = imageFilename.string();
        plotConfig.independentVariable = "Channel Strength";
        plotConfig.dependentVariable = physicalMetricLabel;
        plotConfig.subtitle = noise.GetNoiseIdentifier() + " | " + seriesLabel;
        plotConfig.yMin = minNoiseParameter;
        plotConfig.yMax = maxNoiseParameter;

        std::vector<double> channelStrengths;
        double channelXMin = std::numeric_limits<double>::max();
        double channelXMax = -std::numeric_limits<double>::max();
        for (const double noiseParameter : noiseParameters) {
          const double channelInfidelity =
              channel().ResolveChannelInfidelity(noiseParameter, arity, physicalMetric);
          const double channelStrength =
              channel().GetStrength(channelInfidelity, arity);
          channelStrengths.push_back(channelStrength);
          channelXMin = std::min(channelXMin, channelStrength);
          channelXMax = std::max(channelXMax, channelStrength);
        }

        plotConfig.xMin = channelXMin * 0.5;
        plotConfig.xMax = channelXMax * 1.5;
        combinedXMin = std::min(combinedXMin, channelXMin);
        combinedXMax = std::max(combinedXMax, channelXMax);

        const std::filesystem::path dataFile =
            channelDataDir / "ChannelStrength_Data.txt";
        WriteData(dataFile, {channelStrengths, noiseParameters});

        const int dashIndex = static_cast<int>((arity - 1) % DASH_TYPES.size());
        plotConfig.dataFileInfo.emplace_back(
            dataFile.string(), "1:2", "", COLORS[colorIndex], DASH_TYPES[dashIndex]);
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

  combinedPlotConfig.xMin = combinedXMin * 0.5;
  combinedPlotConfig.xMax = combinedXMax * 1.5;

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
    const std::string& plotExtension) {
  const auto noiseRange =
      std::make_tuple(minNoiseParameter, maxNoiseParameter, resolution);
  std::vector<Noise> configuredNoises;
  configuredNoises.reserve(noises.size());
  std::size_t seriesCount = 0;
  for (const std::string& noiseScheme : noises) {
    configuredNoises.emplace_back(noiseScheme, noiseRange, physicalMetric);
    const Noise& noise = configuredNoises.back();
    seriesCount += noise.GetChannelCount() * (noise.UseTwoQubitChannels() ? 2 : 1);
  }

  const std::filesystem::path physicalMetricPath = FilesystemPathSanitizer(physicalMetric);
  const std::string physicalMetricLabel = PhysicalMetricDisplayLabel(physicalMetric);
  std::filesystem::path outputDir = RESULTS_PATH / "Visualizations" / "FaultProbability" / physicalMetricPath;
  std::filesystem::path dataDir = RESULTS_PATH / "CollatedData" / "FaultProbability" / physicalMetricPath;
  if (ShouldInvalidateDataCache("Visualization", "")) {
    ClearCachePath(outputDir);
    ClearCachePath(dataDir);
  }
  std::filesystem::create_directories(outputDir);
  std::filesystem::create_directories(dataDir);

  std::filesystem::path combinedImageFilename = outputDir / ("Combined_FaultProbability_" + GetTimestamp() + "." + plotExtension);
  PlotCommandConfig combinedPlotConfig;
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
        const std::string seriesLabel =
            channelIdentifier + " | " + std::to_string(arity) + "Q";
        progressBar.StartTask(
            "Fault Probability | " + physicalMetricLabel + " | " + seriesLabel);

        const std::filesystem::path relativeSeriesPath =
            std::filesystem::path(noise.GetNoiseIdentifier(true)) /
            ("Channel_" + std::to_string(channelIndex)) /
            channelIdentifierPath /
            (std::to_string(arity) + "Q");
        const std::filesystem::path channelDataDir = dataDir / relativeSeriesPath;
        const std::filesystem::path channelOutputDir = outputDir / relativeSeriesPath;
        std::filesystem::create_directories(channelDataDir);
        std::filesystem::create_directories(channelOutputDir);

        const std::filesystem::path imageFilename =
            channelOutputDir / ("FaultProbability." + plotExtension);
        PlotCommandConfig plotConfig;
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
          const double channelInfidelity =
              channel().ResolveChannelInfidelity(noiseParameter, arity, physicalMetric);
          const auto& samplingDistribution =
              channel().GetSamplingDistribution(channelInfidelity, arity);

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

        plotConfig.yMin = 0.9 * channelYMin;
        plotConfig.yMax = 1.1 * channelYMax;
        combinedYMin = std::min(combinedYMin, channelYMin);
        combinedYMax = std::max(combinedYMax, channelYMax);

        const std::filesystem::path dataFile =
            channelDataDir / "FaultProbability_Data.txt";
        WriteData(dataFile, {noiseParameters, faultProbabilities});

        const int dashIndex = static_cast<int>((arity - 1) % DASH_TYPES.size());
        plotConfig.dataFileInfo.emplace_back(
            dataFile.string(), "1:2", "", COLORS[colorIndex], DASH_TYPES[dashIndex]);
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

  combinedPlotConfig.yMin = 0.9 * combinedYMin;
  combinedPlotConfig.yMax = 1.1 * combinedYMax;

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
    const std::string& plotExtension) {
  const auto noiseRange =
      std::make_tuple(minNoiseParameter, maxNoiseParameter, resolution);
  std::vector<Noise> configuredNoises;
  configuredNoises.reserve(noises.size());
  std::size_t seriesCount = 0;
  for (const std::string& noiseScheme : noises) {
    configuredNoises.emplace_back(noiseScheme, noiseRange, physicalMetric);
    const Noise& noise = configuredNoises.back();
    seriesCount += noise.GetChannelCount() * (noise.UseTwoQubitChannels() ? 2 : 1);
  }

  const std::filesystem::path physicalMetricPath = FilesystemPathSanitizer(physicalMetric);
  const std::string physicalMetricLabel = PhysicalMetricDisplayLabel(physicalMetric);
  std::filesystem::path outputDir = RESULTS_PATH / "Visualizations" / "Negativity" / physicalMetricPath;
  std::filesystem::path dataDir = RESULTS_PATH / "CollatedData" / "Negativity" / physicalMetricPath;
  if (ShouldInvalidateDataCache("Visualization", "")) {
    ClearCachePath(outputDir);
    ClearCachePath(dataDir);
  }
  std::filesystem::create_directories(outputDir);
  std::filesystem::create_directories(dataDir);

  std::filesystem::path combinedImageFilename = outputDir / ("Combined_Negativity_" + GetTimestamp() + "." + plotExtension);
  PlotCommandConfig combinedPlotConfig;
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
        const std::string seriesLabel =
            channelIdentifier + " | " + std::to_string(arity) + "Q";
        progressBar.StartTask(
            "Negativity | " + physicalMetricLabel + " | " + seriesLabel);

        const std::filesystem::path relativeSeriesPath =
            std::filesystem::path(noise.GetNoiseIdentifier(true)) /
            ("Channel_" + std::to_string(channelIndex)) /
            channelIdentifierPath /
            (std::to_string(arity) + "Q");
        const std::filesystem::path channelDataDir = dataDir / relativeSeriesPath;
        const std::filesystem::path channelOutputDir = outputDir / relativeSeriesPath;

        std::vector<double> validNoiseParameters;
        std::vector<double> negativities;
        double channelYMin = std::numeric_limits<double>::max();
        double channelYMax = -std::numeric_limits<double>::max();
        for (const double noiseParameter : noiseParameters) {
          std::unordered_map<std::string, double> exactDistribution;
          try {
            const double channelInfidelity =
                channel().ResolveChannelInfidelity(noiseParameter, arity, physicalMetric);
            exactDistribution =
                channel().GetExactDistribution(channelInfidelity, arity);
          } catch (const std::exception&) {
            continue;
          }

          double negativity = 0.0;
          for (const auto& [operation, quasiProbability] : exactDistribution) {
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

        const std::filesystem::path imageFilename =
            channelOutputDir / ("Negativity." + plotExtension);
        PlotCommandConfig plotConfig;
        plotConfig.plotExtension = plotExtension;
        plotConfig.imageFilename = imageFilename.string();
        plotConfig.independentVariable = physicalMetricLabel;
        plotConfig.dependentVariable = "Negativity";
        plotConfig.subtitle = noise.GetNoiseIdentifier() + " | " + seriesLabel;
        plotConfig.xMin = minNoiseParameter;
        plotConfig.xMax = maxNoiseParameter;
        plotConfig.yMin = channelYMin * 0.9;
        plotConfig.yMax = channelYMax * 1.1;

        combinedYMin = std::min(combinedYMin, channelYMin);
        combinedYMax = std::max(combinedYMax, channelYMax);

        const std::filesystem::path dataFile =
            channelDataDir / "Negativity_Data.txt";
        WriteData(dataFile, {validNoiseParameters, negativities});

        const int dashIndex = static_cast<int>((arity - 1) % DASH_TYPES.size());
        plotConfig.dataFileInfo.emplace_back(
            dataFile.string(), "1:2", "", COLORS[colorIndex], DASH_TYPES[dashIndex]);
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

  combinedPlotConfig.yMin = combinedYMin * 0.9;
  combinedPlotConfig.yMax = combinedYMax * 1.1;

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
    bool verbose) {
  const auto noiseRange =
      std::make_tuple(minNoiseParameter, maxNoiseParameter, resolution);
  std::vector<Noise> configuredNoises;
  configuredNoises.reserve(noises.size());
  std::size_t seriesCount = 0;
  for (const std::string& noiseScheme : noises) {
    configuredNoises.emplace_back(noiseScheme, noiseRange, physicalMetric);
    const Noise& noise = configuredNoises.back();
    seriesCount += noise.GetChannelCount() * (noise.UseTwoQubitChannels() ? 2 : 1);
  }

  std::map<std::string, double> maxProxyNegativities;

  const std::filesystem::path physicalMetricPath = FilesystemPathSanitizer(physicalMetric);
  const std::string physicalMetricLabel = PhysicalMetricDisplayLabel(physicalMetric);
  std::filesystem::path outputDir = RESULTS_PATH / "Visualizations" / "ProxyNegativity" / physicalMetricPath;
  std::filesystem::path dataDir = RESULTS_PATH / "CollatedData" / "ProxyNegativity" / physicalMetricPath;
  if (ShouldInvalidateDataCache("Visualization", "")) {
    ClearCachePath(outputDir);
    ClearCachePath(dataDir);
  }
  std::filesystem::create_directories(outputDir);
  std::filesystem::create_directories(dataDir);

  std::filesystem::path combinedImageFilename = outputDir / ("Combined_ProxyNegativity_" + GetTimestamp() + "." + plotExtension);
  PlotCommandConfig combinedPlotConfig;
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
        const std::string seriesLabel =
            channelIdentifier + " | " + std::to_string(arity) + "Q";
        progressBar.StartTask(
            "Proxy Negativity | " + physicalMetricLabel + " | " + seriesLabel);

        const std::filesystem::path relativeSeriesPath =
            std::filesystem::path(noise.GetNoiseIdentifier(true)) /
            ("Channel_" + std::to_string(channelIndex)) /
            channelIdentifierPath /
            (std::to_string(arity) + "Q");
        const std::filesystem::path channelDataDir = dataDir / relativeSeriesPath;
        const std::filesystem::path channelOutputDir = outputDir / relativeSeriesPath;

        std::vector<double> validNoiseParameters;
        std::vector<double> proxyNegativities;
        double channelYMin = std::numeric_limits<double>::max();
        double channelYMax = -std::numeric_limits<double>::max();
        for (const double noiseParameter : noiseParameters) {
          std::unordered_map<std::string, double> exactDistribution;
          try {
            const double channelInfidelity =
                channel().ResolveChannelInfidelity(noiseParameter, arity, physicalMetric);
            exactDistribution =
                channel().GetExactDistribution(channelInfidelity, arity);
          } catch (const std::exception&) {
            continue;
          }

          double identityWeight = 0.0;
          if (exactDistribution.contains("I")) {
            identityWeight = exactDistribution.at("I");
          }
          const double gamma = 1.0 - identityWeight;

          double proxyNegativity = 0.0;
          for (const auto& [operation, quasiProbability] : exactDistribution) {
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

        maxProxyNegativities[noise.GetNoiseIdentifier() + " | " + seriesLabel] =
            channelYMax;
        std::filesystem::create_directories(channelDataDir);
        std::filesystem::create_directories(channelOutputDir);

        combinedYMin = std::min(combinedYMin, channelYMin);
        combinedYMax = std::max(combinedYMax, channelYMax);
        if (std::abs(channelYMin - channelYMax) / channelYMax < 1e-1) {
          channelYMin *= 0.25;
          channelYMax *= 2.0;
        }

        const std::filesystem::path imageFilename =
            channelOutputDir / ("ProxyNegativity." + plotExtension);
        PlotCommandConfig plotConfig;
        plotConfig.plotExtension = plotExtension;
        plotConfig.imageFilename = imageFilename.string();
        plotConfig.independentVariable = physicalMetricLabel;
        plotConfig.dependentVariable = "Proxy Negativity";
        plotConfig.subtitle = noise.GetNoiseIdentifier() + " | " + seriesLabel;
        plotConfig.xMin = minNoiseParameter;
        plotConfig.xMax = maxNoiseParameter;
        plotConfig.yMin = channelYMin * 0.9;
        plotConfig.yMax = channelYMax * 1.1;

        const std::filesystem::path dataFile =
            channelDataDir / "ProxyNegativity_Data.txt";
        WriteData(dataFile, {validNoiseParameters, proxyNegativities});

        const int dashIndex = static_cast<int>((arity - 1) % DASH_TYPES.size());
        plotConfig.dataFileInfo.emplace_back(
            dataFile.string(), "1:2", "", COLORS[colorIndex], DASH_TYPES[dashIndex]);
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

  combinedPlotConfig.yMin = combinedYMin * 0.4;
  combinedPlotConfig.yMax = combinedYMax * 1.1;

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
    const std::string& plotExtension) {
  const auto noiseRange =
      std::make_tuple(minNoiseParameter, maxNoiseParameter, resolution);
  std::vector<Noise> configuredNoises;
  configuredNoises.reserve(noises.size());
  std::size_t seriesCount = 0;
  for (const std::string& noiseScheme : noises) {
    configuredNoises.emplace_back(noiseScheme, noiseRange, physicalMetric);
    const Noise& noise = configuredNoises.back();
    seriesCount += noise.GetChannelCount() * (noise.UseTwoQubitChannels() ? 2 : 1);
  }

  const std::filesystem::path physicalMetricPath = FilesystemPathSanitizer(physicalMetric);
  const std::string physicalMetricLabel = PhysicalMetricDisplayLabel(physicalMetric);
  std::filesystem::path outputDir =
      RESULTS_PATH / "Visualizations" / "StratifiedTrialWeight" / physicalMetricPath;
  std::filesystem::path dataDir =
      RESULTS_PATH / "CollatedData" / "StratifiedTrialWeight" / physicalMetricPath;
  if (ShouldInvalidateDataCache("Visualization", "")) {
    ClearCachePath(outputDir);
    ClearCachePath(dataDir);
  }
  std::filesystem::create_directories(outputDir);
  std::filesystem::create_directories(dataDir);

  // Create combined plot
  std::filesystem::path combinedImageFilename = outputDir / ("Combined_StratifiedTrialWeight_" + GetTimestamp() + "." + plotExtension);
  PlotCommandConfig combinedPlotConfig;
  combinedPlotConfig.plotExtension = plotExtension;
  combinedPlotConfig.imageFilename = combinedImageFilename.string();
  combinedPlotConfig.independentVariable = "Fault Count k";
  combinedPlotConfig.dependentVariable = "Trial Weight w_k";
  combinedPlotConfig.xLogScale = false; // Linear x-axis
  combinedPlotConfig.yLogScale = true;  // Log y-axis
  combinedPlotConfig.xLabelFormat = "%.0f"; // Compact integer format for x-axis

  ProgressBar progressBar(seriesCount + 1);

  const double THRESHOLD = 1000000.0;
  const double REFERENCE_NOISE_PARAMETER = 1e-5;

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
        const std::string seriesLabel =
            channelIdentifier + " | " + std::to_string(arity) + "Q";
        progressBar.StartTask(
            "Stratified Trial Weight | " + physicalMetricLabel + " | " + seriesLabel);

        const std::filesystem::path relativeSeriesPath =
            std::filesystem::path(noise.GetNoiseIdentifier(true)) /
            ("Channel_" + std::to_string(channelIndex)) /
            channelIdentifierPath /
            (std::to_string(arity) + "Q");
        const std::filesystem::path channelDataDir = dataDir / relativeSeriesPath;
        const std::filesystem::path channelOutputDir = outputDir / relativeSeriesPath;

        std::unordered_map<std::string, double> exactDistribution;
        try {
          const double channelInfidelity =
              channel().ResolveChannelInfidelity(
                  REFERENCE_NOISE_PARAMETER, arity, physicalMetric);
          exactDistribution =
              channel().GetExactDistribution(channelInfidelity, arity);
        } catch (const std::exception&) {
          progressBar.EndTask();
          continue;
        }

        double identityWeight = 0.0;
        if (exactDistribution.contains("I")) {
          identityWeight = exactDistribution.at("I");
        }
        const double gamma = 1.0 - identityWeight;

        double proxyNegativity = 0.0;
        for (const auto& [operation, quasiProbability] : exactDistribution) {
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

        for (std::size_t faultIndex = 0; faultIndex < 1000; ++faultIndex) {
          const double trialWeight = std::pow(base, faultIndex);
          faultCounts.push_back(faultIndex);
          trialWeights.push_back(trialWeight);
          if (trialWeight >= THRESHOLD) {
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
        const double channelYMin =
            *std::min_element(trialWeights.begin(), trialWeights.end());
        const double channelYMax =
            *std::max_element(trialWeights.begin(), trialWeights.end());
        combinedYMin = std::min(combinedYMin, channelYMin);
        combinedYMax = std::max(combinedYMax, channelYMax);

        const std::filesystem::path imageFilename =
            channelOutputDir / ("StratifiedTrialWeight." + plotExtension);
        PlotCommandConfig plotConfig;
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
        plotConfig.yMin = channelYMin * 0.9;
        plotConfig.yMax = channelYMax * 1.1;

        const std::filesystem::path dataFile =
            channelDataDir / "StratifiedTrialWeight_Data.txt";
        WriteData(dataFile, {faultCounts, trialWeights});

        const int dashIndex = static_cast<int>((arity - 1) % DASH_TYPES.size());
        plotConfig.dataFileInfo.emplace_back(
            dataFile.string(), "1:2", "", COLORS[colorIndex], DASH_TYPES[dashIndex]);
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
  combinedPlotConfig.yMin = combinedYMin * 0.9;
  combinedPlotConfig.yMax = combinedYMax * 1.1;

  progressBar.StartTask();
  ExecuteGnuplotCommand(BuildGnuplotCommand(combinedPlotConfig));
  progressBar.EndTask("Visualization | Stratified Trial Weight | " + physicalMetricLabel);
}

void VisualizeRejectionRanges(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    std::size_t resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension) {
  // Setup directories
  const std::filesystem::path physicalMetricPath = FilesystemPathSanitizer(physicalMetric);
  const std::string physicalMetricLabel = PhysicalMetricDisplayLabel(physicalMetric);
  std::filesystem::path outputDir = RESULTS_PATH / "Visualizations" / "RejectionRanges" / physicalMetricPath;
  std::filesystem::path dataDir = RESULTS_PATH / "CollatedData" / "RejectionRanges" / physicalMetricPath;
  if (ShouldInvalidateDataCache("Visualization", "")) {
    ClearCachePath(outputDir);
    ClearCachePath(dataDir);
  }
  std::filesystem::create_directories(outputDir);
  std::filesystem::create_directories(dataDir);
 
  std::filesystem::path combinedDataFile = dataDir / "Combined_RejectionRanges_Data.txt";
  std::ofstream outCombined(combinedDataFile);
  if (!outCombined.is_open()) {
    throw std::runtime_error("Failed to open data file for writing: " + combinedDataFile.string());
  }

  // Get noise range from config
  auto noiseRange = std::make_tuple(minNoiseParameter, maxNoiseParameter, resolution);
  
  // Collect data for all noise schemes
  std::unordered_map<int, std::string> schemeLabels;
  
  int yPosition = 1;
  const std::size_t numSchemes = noises.size();
  ProgressBar progressBar(numSchemes + 1);
  
  for (const auto& noiseScheme : noises) {
    progressBar.StartTask("Rejection Ranges | " + physicalMetricLabel + " | " + noiseScheme);
    
    Noise noise(noiseScheme, noiseRange, physicalMetric);
    
    // Get noise parameters
    std::vector<double> noiseParameters;
    try {
      noiseParameters = noise.localization().GetNoiseParameters(noise);
    } catch (const std::exception& e) {
      std::cerr << "Warning: Failed to get noise parameters for " << noiseScheme << ": " << e.what() << std::endl;
      progressBar.EndTask();
      continue;
    }
    
    if (noiseParameters.empty()) {
      std::cerr << "Warning: No noise parameters found for " << noiseScheme << std::endl;
      progressBar.EndTask();
      continue;
    }
    
    // Store scheme label
    schemeLabels[yPosition] = noise.GetNoiseIdentifier();
    
    // Setup per-scheme directories
    std::filesystem::path schemeDataDir = dataDir / noise.GetNoiseIdentifier(true);
    std::filesystem::path schemeOutputDir = outputDir / noise.GetNoiseIdentifier(true);
    std::filesystem::create_directories(schemeDataDir);
    std::filesystem::create_directories(schemeOutputDir);

    std::filesystem::path dataFile = schemeDataDir / "RejectionRanges_Data.txt";
    std::ofstream out(dataFile);
    if (!out.is_open()) {
      throw std::runtime_error("Failed to open data file for writing: " + dataFile.string());
    }

    // Collect covered ranges for this scheme
    for (std::size_t i = 0; i < noiseParameters.size(); ++i) {
      double noiseParam = noiseParameters[i];
      auto [rangeMin, rangeMax] = noise.localization().GetCoveredRange(noiseParam);
      
      if (i == 0) {
        rangeMin = minNoiseParameter;
      } else if (i > 0) {
        auto [prevRangeMin, prevRangeMax] = noise.localization().GetCoveredRange(noiseParameters[i - 1]);
        rangeMin = (rangeMin + prevRangeMax) / 2.0;
      }
      if (i < noiseParameters.size() - 1) {
        auto [nextRangeMin, nextRangeMax] = noise.localization().GetCoveredRange(noiseParameters[i + 1]);
        rangeMax = (rangeMax + nextRangeMin) / 2.0;
      } else if (i == noiseParameters.size() - 1) {
        rangeMax = maxNoiseParameter;
      }

      int colorIndex = i % COLORS.size();
      
      double referenceNoiseParameter = noiseParam;

      out << ToScientificString(referenceNoiseParameter) << "\t"
          << yPosition << "\t"
          << ToScientificString(rangeMin) << "\t"
          << ToScientificString(rangeMax) << "\t"
          << yPosition - 0.4 << "\t"
          << yPosition + 0.4 << "\t"
          << "\"" << COLORS[colorIndex] << "\"\n";

      outCombined << ToScientificString(referenceNoiseParameter) << "\t"
          << yPosition << "\t"
          << ToScientificString(rangeMin) << "\t"
          << ToScientificString(rangeMax) << "\t"
          << yPosition - 0.4 << "\t"
          << yPosition + 0.4 << "\t"
          << "\"" << COLORS[colorIndex] << "\"\n";
    }
    out.close();
    
    // Generate individual plot
    std::filesystem::path plotFile = schemeOutputDir / ("Plot_" + GetTimestamp() + "." + plotExtension);
    std::string gnuplotCmd = BuildRejectionRangesGnuplotCommand(
      plotFile.string(), 
      dataFile.string(),
      ("Rejection Ranges: " + noise.GetNoiseIdentifier()),
      {{yPosition, noise.GetNoiseIdentifier()}},
      plotExtension,
      physicalMetricLabel,
      minNoiseParameter,
      maxNoiseParameter);
    ExecuteGnuplotCommand(gnuplotCmd);

    progressBar.EndTask();
    yPosition++;
  }
  outCombined.close();

  std::filesystem::path combinedPlot = outputDir / ("Combined_Plot_" + GetTimestamp() + "." + plotExtension);
  
  std::string combinedGnuplotCmd = BuildRejectionRangesGnuplotCommand(
    combinedPlot.string(),
    combinedDataFile.string(),
    "Rejection Ranges: All Noise Schemes",
    schemeLabels,
    plotExtension,
    physicalMetricLabel,
    minNoiseParameter,
    maxNoiseParameter);
  
  ExecuteGnuplotCommand(combinedGnuplotCmd);
  
  progressBar.EndTask("Visualization | Rejection Ranges | " + physicalMetricLabel);
}

void VisualizeDistributions(
    const std::vector<std::string>& noises,
    double minNoiseParameter,
    double maxNoiseParameter,
    std::size_t resolution,
    const std::string& physicalMetric,
    const std::string& plotExtension,
    const std::string& distributionType,
    bool normalize) {
  bool isSampling = (distributionType == "SamplingDistribution");
  std::string formattedDistributionType = isSampling ? "Sampling Distribution" : "Exact Distribution";
  std::string yAxisLabel = isSampling ? "Probability" : "Quasi-Probability";
  std::string locDistributionType = distributionType;
  if (normalize) {
    yAxisLabel = "Normalized " + yAxisLabel;
    formattedDistributionType = "Normalized " + formattedDistributionType;
    locDistributionType += "Norm";
  }

  const std::filesystem::path physicalMetricPath = FilesystemPathSanitizer(physicalMetric);
  const std::string physicalMetricLabel = PhysicalMetricDisplayLabel(physicalMetric);
  const std::filesystem::path outputDir =
      RESULTS_PATH / "Visualizations" / locDistributionType / physicalMetricPath;
  const std::filesystem::path dataDir =
      RESULTS_PATH / "CollatedData" / locDistributionType / physicalMetricPath;
  if (ShouldInvalidateDataCache("Visualization", "")) {
    ClearCachePath(outputDir);
    ClearCachePath(dataDir);
  }
  std::filesystem::create_directories(outputDir);
  std::filesystem::create_directories(dataDir);

  std::vector<double> noiseParameters = GenerateRange(minNoiseParameter, maxNoiseParameter, resolution);

  const auto noiseRange =
      std::make_tuple(minNoiseParameter, maxNoiseParameter, resolution);
  std::vector<Noise> configuredNoises;
  configuredNoises.reserve(noises.size());
  std::size_t seriesCount = 0;
  for (const std::string& noiseScheme : noises) {
    configuredNoises.emplace_back(noiseScheme, noiseRange, physicalMetric);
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
        const std::string seriesLabel =
            channelIdentifier + " | " + std::to_string(arity) + "Q";
        progressBar.StartTask(
            formattedDistributionType + " | " + physicalMetricLabel + " | " + seriesLabel);

        const std::filesystem::path relativeSeriesPath =
            std::filesystem::path(noise.GetNoiseIdentifier(true)) /
            ("Channel_" + std::to_string(channelIndex)) /
            channelIdentifierPath /
            (std::to_string(arity) + "Q");
        const std::filesystem::path channelOutputDir = outputDir / relativeSeriesPath;
        const std::filesystem::path channelDataDir = dataDir / relativeSeriesPath;
        std::filesystem::create_directories(channelOutputDir / "Slices");
        std::filesystem::create_directories(channelDataDir);

        auto GetDistribution =
            [&channel, arity, isSampling, normalize, &physicalMetric](
                const double noiseParameter) {
              std::unordered_map<std::string, double> distribution;
              const double channelInfidelity =
                  channel().ResolveChannelInfidelity(
                      noiseParameter, arity, physicalMetric);
              if (isSampling) {
                distribution =
                    channel().GetSamplingDistribution(channelInfidelity, arity);
              } else {
                distribution =
                    channel().GetExactDistribution(channelInfidelity, arity);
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

        const std::vector<std::string> operationLabels(
            operationLabelSet.begin(), operationLabelSet.end());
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
          xTicsCommand +=
              "\"" + operation + "\" " +
              std::to_string(operationLabelIndex.at(operation));
        }
        xTicsCommand += ")";

        std::vector<double> combinedOpIndexData;
        std::vector<double> combinedWeightData;
        std::vector<double> noiseParameterData;

        for (std::size_t parameterIndex = 0;
             parameterIndex < noiseParameters.size();
             ++parameterIndex) {
          const double noiseParameter = noiseParameters[parameterIndex];
          const auto& distribution = distributions[parameterIndex];
          double maxWeight = 0.0;
          double minWeight = std::numeric_limits<double>::max();

          std::vector<double> opIndexData;
          std::vector<double> weightData;
          for (const std::string& operation : operationLabels) {
            const double weight =
                distribution.contains(operation)
                    ? distribution.at(operation)
                    : 0.0;
            const double operationIndex = operationLabelIndex.at(operation);
            opIndexData.push_back(operationIndex);
            weightData.push_back(weight);
            maxWeight = std::max(maxWeight, weight);
            minWeight = std::min(minWeight, weight);
            combinedOpIndexData.push_back(operationIndex);
            combinedWeightData.push_back(weight);
            noiseParameterData.push_back(noiseParameter);
          }

          std::string distDataFilename =
              ToScientificString(noiseParameter) + "_Data";
          if (normalize) {
            distDataFilename += "_Norm";
          }
          distDataFilename += ".txt";
          const std::filesystem::path distDataFilePath =
              channelDataDir / distDataFilename;
          WriteData(distDataFilePath, {opIndexData, weightData});

          std::string distImageFilename =
              ToScientificString(noiseParameter) + "_Plot";
          if (normalize) {
            distImageFilename += "_Norm";
          }
          const std::filesystem::path distImageFilePath =
              channelOutputDir / "Slices" /
              (distImageFilename + "." + plotExtension);

          PlotCommandConfig plotConfig;
          plotConfig.plotExtension = plotExtension;
          plotConfig.imageFilename = distImageFilePath.string();
          plotConfig.independentVariable = "Noise Operation";
          plotConfig.dependentVariable = yAxisLabel;
          plotConfig.subtitle =
              noise.GetNoiseIdentifier() + " | " + seriesLabel + " | " +
              physicalMetricLabel + ": " + ToScientificString(noiseParameter);
          plotConfig.xMin = 0.0;
          plotConfig.xMax = operationLabels.size();
          plotConfig.yMin = std::min(0.0, minWeight);
          plotConfig.yMax = maxWeight;
          plotConfig.xLogScale = false;
          plotConfig.yLogScale = false;
          plotConfig.xTics = xTicsCommand;
          plotConfig.dataFileInfo.emplace_back(
              distDataFilePath.string(), "1:2", "", "#FF0000", -1);
          ExecuteGnuplotCommand(BuildGnuplotCommand(plotConfig, true));
        }

        std::string dist3DDataFilename = "3D_Data";
        if (normalize) {
          dist3DDataFilename += "_Norm";
        }
        dist3DDataFilename += ".txt";
        const std::filesystem::path dist3DDataFilePath =
            channelDataDir / dist3DDataFilename;
        WriteData(
            dist3DDataFilePath,
            {combinedOpIndexData, noiseParameterData, combinedWeightData});

        std::string dist3DImageFilename = "3D_Plot";
        if (normalize) {
          dist3DImageFilename += "_Norm";
        }
        const std::filesystem::path dist3DImageFilePath =
            channelOutputDir / (dist3DImageFilename + "." + plotExtension);

        std::string plot3DCommands =
            "set terminal " + PLOT_EXTENSIONS.at(plotExtension) +
            " enhanced font 'Arial,32' size 3240,1440\n"
            "set output '" + dist3DImageFilePath.string() + "'\n"
            "set title \"3D " + formattedDistributionType + "\\n" +
            noise.GetNoiseIdentifier() + " | " + seriesLabel + "\"\n"
            "set ylabel '" + physicalMetricLabel + "'\n"
            "set xlabel 'Noise Operation'\n"
            "set zlabel '" + yAxisLabel + "'\n"
            "set boxwidth 0.9 relative\n"
            "set view 60,30\n"
            "set style fill solid 1.0\n"
            "set logscale y\n"
            "set format z \"%.1e\"\n"
            "set format y \"%.1e\"\n"
            "set grid\n"
            "set hidden3d\n"
            "set xrange [0:" + std::to_string(operationLabels.size()) + "]\n";
        plot3DCommands += "set xtics " + xTicsCommand + "\n";
        plot3DCommands +=
            "splot '" + dist3DDataFilePath.string() +
            "' using 1:2:3 with boxes lc rgb \"#FF0000\" notitle\n";
        ExecuteGnuplotCommand(plot3DCommands);
        progressBar.EndTask();
      }
    }
  }

  progressBar.StartTask();
  progressBar.EndTask(
      "Visualization | " + formattedDistributionType + " | " + physicalMetricLabel);
}

void VisualizeSweepFactorCurves(
    const Configurator& cfg,
    const std::string& sweepFactorRoot,
    const std::string& sweepFactorAttribute) {
  std::filesystem::path outputDir = RESULTS_PATH / "Visualizations" / (sweepFactorRoot + "(" + sweepFactorAttribute + ")");
  std::filesystem::path inputDir = RESULTS_PATH / "CollatedData";
  if (ShouldInvalidateDataCache("Visualization", "")) {
    ClearCachePath(outputDir);
  }
  std::filesystem::create_directories(outputDir);

  const bool plotInfidelity = (cfg.logicalMetric == "Infidelity");
  const std::string sweepDependentVariable =
      plotInfidelity ? "Logical Infidelity" : "Logical Fidelity";
  const bool sweepYLogScale = cfg.metricAxisLogScale && plotInfidelity;

  std::string formattedSweepFactorAttribute;
  std::unordered_map<std::string, std::unordered_map<std::string, double>> relevantSweepFactorInfo;
  if (sweepFactorRoot == "Circuit") {
    std::tie(formattedSweepFactorAttribute, relevantSweepFactorInfo) = Circuit::GetRelevantCircuitInfo(cfg.circuitConfigs, sweepFactorAttribute);
  } else if (sweepFactorRoot == "Encoding") {
    std::tie(formattedSweepFactorAttribute, relevantSweepFactorInfo) = Encoding::GetRelevantEncodingInfo(cfg.encodings, sweepFactorAttribute);
  }

  const auto channelInfidelities = GenerateRange(cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution);

  std::size_t numConfigs = channelInfidelities.size() * cfg.decoders.size() * cfg.noises.size() * cfg.encodings.size() * cfg.circuitConfigs.size() * relevantSweepFactorInfo.size();
  if (sweepFactorRoot == "Circuit") {
    numConfigs /= cfg.circuitConfigs.size();
  } else if (sweepFactorRoot == "Encoding") {
    numConfigs /= cfg.encodings.size();
  }

  ProgressBar progressBar(numConfigs + channelInfidelities.size());
  for (const auto& channelInfidelity : channelInfidelities) {
    int colorIndex = 0;
    int dashIndex = 0;

    bool monoEncoding = (cfg.encodings.size() == 1);
    bool monoDecoder = (cfg.decoders.size() == 1);
    bool monoNoise = (cfg.noises.size() == 1);
    bool monoCircuit = (cfg.circuitConfigs.size() == 1);

    if (sweepFactorRoot == "Circuit") {
      monoCircuit = (relevantSweepFactorInfo.size() == 1);
    } else if (sweepFactorRoot == "Encoding") {
      monoEncoding = (relevantSweepFactorInfo.size() == 1);
    }

    std::filesystem::path combinedImageFilename = outputDir / ("Combined_Plot_" + ToScientificString(channelInfidelity) + "_" + GetTimestamp() + "." + cfg.plotExtension);

    PlotCommandConfig combinedPlotCommandConfig;
    combinedPlotCommandConfig.plotExtension = cfg.plotExtension;
    combinedPlotCommandConfig.imageFilename = combinedImageFilename.string();
    combinedPlotCommandConfig.dependentVariable = sweepDependentVariable;
    combinedPlotCommandConfig.independentVariable = formattedSweepFactorAttribute;
    combinedPlotCommandConfig.xLogScale = cfg.sweptAxisLogScale;
    combinedPlotCommandConfig.yLogScale = sweepYLogScale;
    combinedPlotCommandConfig.useErrorBarsForUncertainty = !cfg.displayShadedUncertainty;
    combinedPlotCommandConfig.xLabelFormat = "%.0f";

    if (sweepFactorRoot == "Circuit") {
      combinedPlotCommandConfig.subtitle = MakeMonoSubtitle(monoCircuit, relevantSweepFactorInfo.begin()->first, monoDecoder, cfg.decoders[0], monoNoise, cfg.noises[0], monoEncoding, cfg.encodings[0]);
    } else if (sweepFactorRoot == "Encoding") {
      combinedPlotCommandConfig.subtitle = MakeMonoSubtitle(monoCircuit, cfg.circuitConfigs[0], monoDecoder, cfg.decoders[0], monoNoise, cfg.noises[0], monoEncoding, relevantSweepFactorInfo.begin()->first);
    }

    double combinedXMax = 0.0;
    double combinedXMin = std::numeric_limits<double>::max();
    double combinedYMax = -std::numeric_limits<double>::max();
    double combinedYMin = std::numeric_limits<double>::max();

    dashIndex = 0;
    std::string encodingIdentifier, circuitIdentifier;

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

        colorIndex = 0;
        for (const auto& noise : cfg.noises) {
          const auto noiseIdentifier = Noise::ConstructNoiseIdentifier(noise, true);

          for (const auto& [sweepFactorType, componentSweepFactor] : relevantSweepFactorInfo) {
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
            std::filesystem::path imageFilename = outputDir / configStem / ("Plot_" + ToScientificString(channelInfidelity) + "_" + GetTimestamp() + "." + cfg.plotExtension);
            std::filesystem::create_directories(imageFilename.parent_path());

            double xMin = std::numeric_limits<double>::max();
            double xMax = -std::numeric_limits<double>::max();
            double yMin = std::numeric_limits<double>::max();
            double yMax = -std::numeric_limits<double>::max();

            std::vector<double> x, y, yLowerCI, yUpperCI;
            std::map<std::int64_t, std::tuple<double, double, double, int>> aggregatedBySweepValue;
            for (const auto& [sweepFactorSubtype, component] : componentSweepFactor) {
              if (sweepFactorRoot == "Circuit") {
                circuitIdentifier = Circuit::ConstructCircuitIdentifier(sweepFactorSubtype, true);
              } else if (sweepFactorRoot == "Encoding") {
                encodingIdentifier = Encoding::ConstructEncodingIdentifier(sweepFactorSubtype, true);
              }

              xMin = std::min(xMin, component);
              xMax = std::max(xMax, component);

              const std::string& circuitConfig =
                  (sweepFactorRoot == "Circuit") ? sweepFactorSubtype : outermostFactor;
              const std::string& encodingScheme =
                  (sweepFactorRoot == "Encoding") ? sweepFactorSubtype : outermostFactor;

              for (const auto& simulator : cfg.simulators) {
                const std::filesystem::path experimentPath = Experiment::GetExperimentPath(
                    circuitConfig,
                    encodingScheme,
                    noise,
                    cfg.physicalMetric,
                    simulator,
                    decoder);
                const std::filesystem::path dataFilename = inputDir / experimentPath / "Fit_Data.txt";
                if (!std::filesystem::exists(dataFilename)) {
                  continue;
                }
                auto [targetMean, targetLowerCI, targetUpperCI] =
                    InterpolateFromFile(dataFilename, channelInfidelity);
                if (std::isnan(targetMean) ||
                    std::isnan(targetLowerCI) ||
                    std::isnan(targetUpperCI)) {
                  continue;
                }
                auto& [sumMean, sumLowerCI, sumUpperCI, count] =
                    aggregatedBySweepValue[QuantizeDouble(component)];
                sumMean += targetMean;
                sumLowerCI += targetLowerCI;
                sumUpperCI += targetUpperCI;
                count++;
              }
            }
            for (const auto& [sweepLane, stats] : aggregatedBySweepValue) {
              const double component = RepresentativeDouble(sweepLane);
              const auto [sumMean, sumLowerCI, sumUpperCI, count] = stats;
              if (count <= 0) {
                continue;
              }
              const double averagedMean = sumMean / count;
              const double averagedLowerCI = sumLowerCI / count;
              const double averagedUpperCI = sumUpperCI / count;

              double plotMean = averagedMean;
              double plotLower = averagedLowerCI;
              double plotUpper = averagedUpperCI;
              MapCollatedInfidelityToSweepPlotMetric(plotInfidelity, plotMean, plotLower, plotUpper);

              x.push_back(component);
              y.push_back(plotMean);
              yLowerCI.push_back(plotLower);
              yUpperCI.push_back(plotUpper);

              xMin = std::min(xMin, component);
              xMax = std::max(xMax, component);
              const double viewLow =
                  plotInfidelity ? cfg.minLogicalView : (1.0 - cfg.maxLogicalView);
              const double viewHigh =
                  plotInfidelity ? cfg.maxLogicalView : (1.0 - cfg.minLogicalView);
              yMin = std::min(yMin, plotLower);
              yMin = std::max(yMin, viewLow);
              yMax = std::max(yMax, plotUpper);
              yMax = std::min(yMax, viewHigh);
            }
            if (x.empty()) {
              continue;
            }
            if (xMin == xMax) {
              const double xPadding = std::max(1e-6, std::abs(xMin) * 0.01);
              xMin -= xPadding;
              xMax += xPadding;
            }
            if (sweepYLogScale) {
              yMin = std::max(1e-16, yMin);
            }

            combinedXMax = std::max(combinedXMax, xMax);
            combinedYMax = std::max(combinedYMax, yMax);
            combinedXMin = std::min(combinedXMin, xMin);
            combinedYMin = std::min(combinedYMin, yMin);

            std::filesystem::path rootDataFile = outputDir / configStem / ("Composite_Data.txt");
            WriteData(rootDataFile, {x, y, yLowerCI, yUpperCI});

            PlotCommandConfig plotCommandConfig;
            plotCommandConfig.plotExtension = cfg.plotExtension;
            plotCommandConfig.imageFilename = imageFilename.string();
            plotCommandConfig.dependentVariable = sweepDependentVariable;
            plotCommandConfig.independentVariable = formattedSweepFactorAttribute;
            plotCommandConfig.xLogScale = cfg.sweptAxisLogScale;
            plotCommandConfig.yLogScale = sweepYLogScale;
            plotCommandConfig.useErrorBarsForUncertainty = !cfg.displayShadedUncertainty;
            plotCommandConfig.xLabelFormat = "%.0f";
            if (sweepFactorRoot == "Circuit") {
              plotCommandConfig.subtitle = MakeMonoSubtitle(true, sweepFactorType, true, decoder, true, noise, true, outermostFactor);
            } else if (sweepFactorRoot == "Encoding") {
              plotCommandConfig.subtitle = MakeMonoSubtitle(true, outermostFactor, true, decoder, true, noise, true, sweepFactorType);
            }
            plotCommandConfig.xMax = xMax;
            plotCommandConfig.xMin = xMin;
            plotCommandConfig.yMax = yMax;
            plotCommandConfig.yMin = yMin;
            plotCommandConfig.dataFileInfo.emplace_back(
                rootDataFile.string(),
                cfg.displayShadedUncertainty ? "1:3:4" : "1:2:3:4",
                "",
                COLORS[colorIndex],
                -1);
            plotCommandConfig.dataFileInfo.emplace_back(rootDataFile.string(), "1:2", "", COLORS[colorIndex], DASH_TYPES[dashIndex]);

            ExecuteGnuplotCommand(BuildGnuplotCommand(plotCommandConfig));

            combinedPlotCommandConfig.dataFileInfo.emplace_back(
                rootDataFile.string(),
                cfg.displayShadedUncertainty ? "1:3:4" : "1:2:3:4",
                "",
                COLORS[colorIndex],
                -1);
            std::string monoPlotLabel;

            if (sweepFactorRoot == "Circuit") {
              monoPlotLabel = MakeMonoSubtitle(!monoCircuit, sweepFactorType, !monoDecoder, decoder, !monoNoise, noise, !monoEncoding, outermostFactor);
            } else if (sweepFactorRoot == "Encoding") {
              monoPlotLabel = MakeMonoSubtitle(!monoCircuit, outermostFactor, !monoDecoder, decoder, !monoNoise, noise, !monoEncoding, sweepFactorType);
            }
            combinedPlotCommandConfig.dataFileInfo.emplace_back(rootDataFile.string(), "1:2", monoPlotLabel, COLORS[colorIndex], DASH_TYPES[dashIndex]);

            progressBar.EndTask();
            colorIndex = (colorIndex + 1) % COLORS.size();
          }
        }
        dashIndex = (dashIndex + 1) % DASH_TYPES.size();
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
      const double xPadding = std::max(1e-6, std::abs(combinedPlotCommandConfig.xMin) * 0.01);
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
}

std::string BuildGnuplotCommand(
    const PlotCommandConfig& cfg,
    bool withBoxes) {
  std::stringstream gnuplotCommand;
  gnuplotCommand << "set terminal " << PLOT_EXTENSIONS.at(cfg.plotExtension) << " enhanced font '" << cfg.plotFont << "' size " << cfg.plotSize << "\n";
  gnuplotCommand << "set output '" << cfg.imageFilename << "'\n";
  gnuplotCommand << "set title \"" << cfg.dependentVariable << " vs " << cfg.independentVariable;
  if (!cfg.subtitle.empty()) {
    gnuplotCommand << "\\n" 
                   << cfg.subtitle;
  }
  gnuplotCommand << "\"\n"
                 << "set xlabel '" << cfg.independentVariable << "'\n"
                 << "set ylabel '" << cfg.dependentVariable << "'\n"
                 << "set style fill solid 0.2\n";
  const std::string generatedXTics =
      (cfg.xLogScale && cfg.xTics.empty() && cfg.xMinorTics.empty())
          ? BuildLogScaleTics(cfg.xMin, cfg.xMax, cfg.xLabelFormat)
          : "";
  const std::string generatedYTics =
      (cfg.yLogScale && cfg.yTics.empty() && cfg.yMinorTics.empty())
          ? BuildLogScaleTics(cfg.yMin, cfg.yMax, cfg.yLabelFormat)
          : "";
  const std::string generatedY2Tics =
      (cfg.enableY2Axis && cfg.y2LogScale && cfg.y2Tics.empty())
          ? BuildLogScaleTics(cfg.y2Min, cfg.y2Max, cfg.y2LabelFormat)
          : "";
  if (!cfg.yLabelFormat.empty()) {
    gnuplotCommand << "set format y '" << cfg.yLabelFormat << "'\n";
  }
  if (!cfg.xLabelFormat.empty()) {
    gnuplotCommand << "set format x '" << cfg.xLabelFormat << "'\n";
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
    gnuplotCommand << "set y2label '" << cfg.y2Label << "'\n";
    if (!cfg.y2LabelFormat.empty()) {
      gnuplotCommand << "set format y2 '" << cfg.y2LabelFormat << "'\n";
    }
    if (cfg.y2Tics.empty()) {
      if (generatedY2Tics.empty()) {
        gnuplotCommand << "set y2tics auto\n";
      } else {
        gnuplotCommand << "set y2tics " << generatedY2Tics << "\n";
      }
    } else {
      gnuplotCommand << "set y2tics " << cfg.y2Tics << "\n";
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
  gnuplotCommand << "set grid xtics ytics mxtics mytics lt 1 lw 1 lc rgb '#B0B0B0', lt 1 lw 0.5 lc rgb '#C0C0C0' front\n";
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
    gnuplotCommand << "set xrange [" << cfg.xMin << ":" << cfg.xMax << "]\n";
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
    std::string escapedLabelText = labelText;
    for (std::size_t quoteIndex = 0; quoteIndex < escapedLabelText.size(); ++quoteIndex) {
      if (escapedLabelText[quoteIndex] == '\'') {
        escapedLabelText.insert(quoteIndex, "'");
        quoteIndex++;
      }
    }
    gnuplotCommand << "set label " << faultCountLabelIndex << " '" << escapedLabelText << "' at "
                   << faultCount << ", graph 1 offset char 0, 0.6 center font '" << cfg.keyFont << "'\n";
    faultCountLabelIndex++;
  }
  gnuplotCommand << "set key outside right font '" << cfg.keyFont << "' box spacing 1.5 sample 2\n"
                 << "plot \\\n";

  std::size_t dataFileIndex = 0;
  for (const auto& [dataFilename, dataColumns, dataLabel, dataColor, dashIndex] : cfg.dataFileInfo) {
    const std::string seriesStyle = cfg.dataSeriesStyles.contains(dataFileIndex)
        ? cfg.dataSeriesStyles.at(dataFileIndex)
        : "";
    const std::string seriesAxes = cfg.dataSeriesAxes.contains(dataFileIndex)
        ? cfg.dataSeriesAxes.at(dataFileIndex)
        : "";
    std::size_t numColons = std::count(dataColumns.begin(), dataColumns.end(), ':');
    if (seriesStyle == "boxes") {
      gnuplotCommand << "'" << dataFilename << "' using " << dataColumns
                     << " with boxes fs pattern " << cfg.barFillPattern << " border lc rgb '#202020' lw 1 ";
    } else if (seriesStyle == "points") {
      gnuplotCommand << "'" << dataFilename << "' using " << dataColumns
                     << " with points pt 7 ps 1.0 lc rgb '" << dataColor << "' ";
    } else if (seriesStyle == "linespoints") {
      gnuplotCommand << "'" << dataFilename << "' using " << dataColumns
                     << " with linespoints pt 7 ps 0.9 lw 2 lc rgb '" << dataColor << "' ";
      if (dashIndex != -1) {
        gnuplotCommand << "dt " << dashIndex << " ";
      }
    } else if (seriesStyle == "yerrorbars") {
      gnuplotCommand << "'" << dataFilename << "' using " << dataColumns
                     << " with yerrorbars pt 7 ps 0.8 lw 2 lc rgb '" << dataColor << "' ";
    } else if (seriesStyle == "filledcurves") {
      gnuplotCommand << "'" << dataFilename << "' using " << dataColumns
                     << " with filledcurves fs transparent solid 0.2 fc rgb '" << dataColor << "' ";
    } else if (numColons == 1 && !withBoxes) {
      gnuplotCommand << "'" << dataFilename << "' using " << dataColumns << " with lines lw 2 lc rgb '" << dataColor << "' ";
      if (dashIndex != -1) {
        gnuplotCommand << "dt " << dashIndex << " ";
      }
    } else if (numColons == 1 && withBoxes) {
      gnuplotCommand << "'" << dataFilename << "' using " << dataColumns << " with boxes fc rgb '" << dataColor << "' ";
    } else if (numColons == 2) {
      gnuplotCommand << "'" << dataFilename << "' using " << dataColumns << " with filledcurves fs transparent solid 0.2 fc rgb '" << dataColor << "' ";
    } else if (numColons == 3 && cfg.useErrorBarsForUncertainty) {
      gnuplotCommand << "'" << dataFilename << "' using " << dataColumns << " with yerrorbars pt 7 ps 0.8 lw 2 lc rgb '" << dataColor << "' ";
    }
    if (!seriesAxes.empty()) {
      gnuplotCommand << "axes " << seriesAxes << " ";
    }
    if (dataLabel.empty()) {
      gnuplotCommand << "notitle";
    } else {
      gnuplotCommand << "title '" << dataLabel << "'";
    }
    if (dataFileIndex != cfg.dataFileInfo.size() - 1 || cfg.displayLinearReference) {
      gnuplotCommand << ", \\\n";
    }
    dataFileIndex++;
  }
  if (cfg.displayLinearReference) {
    gnuplotCommand << "x with lines lw 2 lc rgb '#000000' dt 2 notitle";
  }
  gnuplotCommand << "\n";
  return gnuplotCommand.str();
}

void ExecuteGnuplotCommand(
    const std::string& gnuplotCommands) {
  // Open a pipe to GNUplot
  FILE* gnuplotPipe = popen("gnuplot", "w");
  if (gnuplotPipe) {
    fwrite(gnuplotCommands.c_str(), sizeof(char), gnuplotCommands.size(), gnuplotPipe);
    pclose(gnuplotPipe);
  } else {
    std::cerr << "Error: Could not open pipe to GNUplot." << std::endl;
  }
}

std::string CanonicalChannelPhysicalMetric(
    const std::string& attribute,
    const std::string& context) {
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
      storedPhysicalMetric == "ChannelInfidelity(AVG)" &&
      requestedPhysicalMetric == "ChannelInfidelity(WRST)";
  const bool worstToAverage =
      storedPhysicalMetric == "ChannelInfidelity(WRST)" &&
      requestedPhysicalMetric == "ChannelInfidelity(AVG)";
  if (!averageToWorst && !worstToAverage) {
    throw std::invalid_argument(
        "ConvertChannelPhysicalMetricValue: unsupported conversion from " +
        storedPhysicalMetric + " to " + requestedPhysicalMetric + ".");
  }

  if (!noise.RelativeChannelInfidelity()) {
    return std::numeric_limits<double>::quiet_NaN();
  }

  const auto& schedule =
      noise.localization().GetEncodedLocalizedSchedule();
  const auto& multipliers =
      noise.localization().GetEncodedLocalizedWeights();
  if (schedule.size() != multipliers.size()) {
    throw std::runtime_error(
        "ConvertChannelPhysicalMetricValue: localized schedule/weight size mismatch.");
  }

  std::set<std::tuple<std::uint8_t, std::size_t, double>> activeSignatures;
  for (std::size_t scheduleIndex = 0; scheduleIndex < schedule.size(); ++scheduleIndex) {
    const auto& [circuitLocation, channelIndex] = schedule[scheduleIndex];
    const double physicalMetricMultiplier = multipliers[scheduleIndex];
    if (!std::isfinite(physicalMetricMultiplier) ||
        physicalMetricMultiplier <= 0.0) {
      throw std::runtime_error(
          "ConvertChannelPhysicalMetricValue: active physical-metric multiplier must be finite and positive.");
    }

    std::size_t channelQubitArity = 1;
    if (noise.UseTwoQubitChannels() &&
        circuitLocation.qubits.size() == 2 &&
        TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
      channelQubitArity = 2;
    }
    activeSignatures.emplace(
        channelIndex,
        channelQubitArity,
        physicalMetricMultiplier);
  }

  bool haveReference = false;
  double referenceValue = 0.0;
  for (const auto& [channelIndex, channelQubitArity, physicalMetricMultiplier] :
       activeSignatures) {
    const auto& channel = noise.GetChannel(channelIndex);
    const double effectiveStoredValue =
        physicalMetricMultiplier * value;
    double effectiveConvertedValue = effectiveStoredValue;
    if (averageToWorst) {
      effectiveConvertedValue =
          channel().ResolveChannelInfidelity(
              effectiveStoredValue,
              channelQubitArity,
              storedPhysicalMetric);
    } else {
      const auto krausOperators =
          channel().GetKrausOperators(
              effectiveStoredValue,
              channelQubitArity);
      effectiveConvertedValue =
          CalculateAverageChannelInfidelity(krausOperators);
    }
    const double candidateValue =
        effectiveConvertedValue / physicalMetricMultiplier;
    if (!std::isfinite(candidateValue)) {
      return std::numeric_limits<double>::quiet_NaN();
    }

    if (!haveReference) {
      referenceValue = candidateValue;
      haveReference = true;
      continue;
    }

    const double allowedDifference =
        std::max(
            1e-10,
            1e-3 * std::max(
                std::abs(referenceValue),
                std::abs(candidateValue)));
    if (std::abs(referenceValue - candidateValue) >
        allowedDifference) {
      return std::numeric_limits<double>::quiet_NaN();
    }
  }

  return haveReference
      ? referenceValue
      : std::numeric_limits<double>::quiet_NaN();
}
