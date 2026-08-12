////////////////////////////////////////////////////////////
/// @file Collation.cpp
/// @brief Statistical analysis and data processing implementation for quantum error correction results.
///
/// This file implements collation functions for statistical analysis and data processing of
/// quantum error correction simulation results.
/// The functions perform importance sampling estimation, confidence interval computation,
/// Hill function fitting, and data aggregation across multiple circuit configurations,
/// providing processed results for visualization and further analysis.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Collation.hpp"

#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Progress/ProgressBar.hpp>
#include <Simulation/Utility/Strings.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

////////////////////////////////////////////////////////////
/// @brief Discovers direct-simulation data below a resolved experiment directory.
////////////////////////////////////////////////////////////
static std::vector<double> DiscoverDirectNoiseParametersAtPath(
    const std::filesystem::path& experimentDir,
    double lowerBound,
    double upperBound) {
  std::map<std::int64_t, double> valuesByLane;
  if (!std::filesystem::exists(experimentDir)) {
    return {};
  }
  for (const auto& entry :
       std::filesystem::directory_iterator(experimentDir)) {
    if (!entry.is_directory()) {
      continue;
    }
    double noiseParameter = 0.0;
    try {
      noiseParameter = ParseFloatingPoint(
          entry.path().filename().string(),
          "Collation direct noise-parameter directory");
    } catch (...) {
      continue;
    }
    if (noiseParameter < lowerBound ||
        noiseParameter > upperBound) {
      continue;
    }
    const auto dataFile = entry.path() / "0_data.bin";
    if (std::filesystem::exists(dataFile) &&
        std::filesystem::file_size(dataFile) > 0) {
      valuesByLane[QuantizeDouble(noiseParameter)] =
          noiseParameter;
    }
  }
  std::vector<double> values;
  values.reserve(valuesByLane.size());
  for (const auto& [lane, value] : valuesByLane) {
    (void)lane;
    values.push_back(value);
  }
  return values;
}

void Collation(
    const std::string& circuitConfig,
    const std::string& encodingScheme,
    const std::string& noiseScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& physicalMetric,
    const std::string& simulatorIdentifier,
    const std::string& decoderName,
    const double& confidenceLevel,
    const bool quickSimulation,
    const std::string& curveFittingMode,
    const std::vector<std::string>& estimators,
    const std::string& plotExtension,
    const std::size_t batchSize,
    const bool useRejectionSampling,
    const double minimumRejectionAcceptance,
    const bool interpolateFaultCounts,
    const bool useFaultCountRange,
    const std::size_t minFaultCount,
    const std::size_t maxFaultCount,
    const bool forceCollation,
    NoisePlacement noisePlacement,
    const double decompositionApproximationTolerance) {
  if (confidenceLevel <= 0.0 || confidenceLevel >= 100.0) {
    throw std::invalid_argument("Collation: confidenceLevel must be in (0, 100).");
  }
  const auto componentCircuitConfigs = Circuit::GetComponentCircuitConfigurations(circuitConfig);
  const auto componentEncodings = Encoding::GetComponentEncodingSchemes(encodingScheme);
  const bool isCompositeCircuit = (componentCircuitConfigs.size() > 1);
  const bool isCompositeEncoding = (componentEncodings.size() > 1);
  const std::string physicalMetricLabel = PhysicalMetricDisplayLabel(physicalMetric);

  std::unordered_map<std::string, std::vector<std::vector<double>>> componentCircuitResults;
  for (const auto& componentCircuitConfig : componentCircuitConfigs) {
    std::unordered_map<std::string, std::vector<std::vector<double>>> componentEncodingResults;
    for (const auto& componentEncoding : componentEncodings) {
      if (!Quiet()) {
        std::cout << "Collating Data with Simulation Parameters:\n"
                  << "\tSimulator: " << simulatorIdentifier << "\n"
                  << "\tCircuit: " << componentCircuitConfig << "\n"
                  << "\tEncoding: " << componentEncoding << "\n"
                  << "\tNoise: " << noiseScheme << "\n"
                  << "\tNoise Placement: " << NoisePlacementToString(noisePlacement) << "\n"
                  << "\tPhysical Metric: " << physicalMetric << "\n"
                  << "\tDecoder: " << decoderName << "\n";
      }

      componentEncodingResults[componentEncoding] = GetCollatedData(
          componentCircuitConfig,
          componentEncoding,
          noiseScheme,
          noiseRange,
          physicalMetric,
          simulatorIdentifier,
          decoderName,
          confidenceLevel,
          quickSimulation,
          curveFittingMode,
          estimators,
          plotExtension,
          batchSize,
          useRejectionSampling,
          minimumRejectionAcceptance,
          interpolateFaultCounts,
          useFaultCountRange,
          minFaultCount,
          maxFaultCount,
          forceCollation,
          noisePlacement,
          decompositionApproximationTolerance);
      
      if (!Quiet()) {
        std::cout << "\n";
      }
    }

    if (isCompositeEncoding) {
      if (!Quiet()) {
        std::cout << "Aggregating Component Encoding Data with Simulation Parameters:\n"
                  << "\tSimulator: " << simulatorIdentifier << "\n"
                  << "\tCircuit: " << componentCircuitConfig << "\n"
                  << "\tEncoding: " << encodingScheme << "\n"
                  << "\tNoise: " << noiseScheme << "\n"
                  << "\tPhysical Metric: " << physicalMetric << "\n"
                  << "\tDecoder: " << decoderName << "\n";
      }
  
      auto encodingResults = Encoding::AggregateData(
          encodingScheme,
          componentEncodingResults,
          std::tuple<int, int, int>{-1, 2, 3},
          confidenceLevel);
  
      std::filesystem::path collatedDataDir = RESULTS_PATH / "CollatedData" / Experiment::GetExperimentPath(
          componentCircuitConfig,
          encodingScheme,
          noiseScheme,
          physicalMetric,
          simulatorIdentifier,
          decoderName,
          noisePlacement,
          decompositionApproximationTolerance);
      if (ShouldInvalidateDataCache("Collation", "")) {
        ClearCachePath(collatedDataDir);
      }
      std::filesystem::create_directories(collatedDataDir);
      std::filesystem::path fitDataFile = collatedDataDir / ("Fit_Data.txt");
      WriteData(fitDataFile, encodingResults);
  
      componentCircuitResults[componentCircuitConfig] = std::move(encodingResults);

      if (!Quiet()) {
        std::cout << "\n";
      }
    } else {
      componentCircuitResults[componentCircuitConfig] = std::move(componentEncodingResults.begin()->second);
    }
  }

  if (isCompositeCircuit) {
    if (!Quiet()) {
      std::cout << "Aggregating Component Circuit Data with Simulation Parameters:\n"
                << "\tSimulator: " << simulatorIdentifier << "\n"
                << "\tCircuit: " << circuitConfig << "\n"
                << "\tEncoding: " << encodingScheme << "\n"
                << "\tNoise: " << noiseScheme << "\n"
                << "\tPhysical Metric: " << physicalMetric << "\n"
                << "\tDecoder: " << decoderName << "\n";
    }

    auto circuitResults = Circuit::AggregateData(
        circuitConfig,
        componentCircuitResults,
        std::tuple<int, int, int>{-1, 2, 3},
        confidenceLevel);

    std::filesystem::path collatedDataDir = RESULTS_PATH / "CollatedData" / Experiment::GetExperimentPath(
        circuitConfig,
        encodingScheme,
        noiseScheme,
        physicalMetric,
        simulatorIdentifier,
        decoderName,
        noisePlacement,
        decompositionApproximationTolerance);
    std::filesystem::path fitDataFile = collatedDataDir / ("Fit_Data.txt");
    if (ShouldInvalidateDataCache("Collation", "")) {
      ClearCachePath(collatedDataDir);
    }
    std::filesystem::create_directories(collatedDataDir);
    WriteData(fitDataFile, circuitResults);

    if (!Quiet()) {
      std::cout << "\n";
    }
  }
}

std::vector<std::vector<double>> GetCollatedData(
    const std::string& circuitConfig,
    const std::string& encodingScheme,
    const std::string& noiseScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& physicalMetric,
    const std::string& simulatorIdentifier,
    const std::string& decoderName,
    const double& confidenceLevel,
    const bool quickSimulation,
    const std::string& curveFittingMode,
    const std::vector<std::string>& estimators,
    const std::string& plotExtension,
    const std::size_t batchSize,
    const bool useRejectionSampling,
    const double minimumRejectionAcceptance,
    const bool interpolateFaultCounts,
    const bool useFaultCountRange,
    const std::size_t minFaultCount,
    const std::size_t maxFaultCount,
    const bool forceCollation,
    NoisePlacement noisePlacement,
    const double decompositionApproximationTolerance) {
  if (confidenceLevel <= 0.0 || confidenceLevel >= 100.0) {
    throw std::invalid_argument("GetCollatedData: confidenceLevel must be in (0, 100).");
  }
  const bool directSimulation = simulatorIdentifier != "StabilizerState";
  const bool effectiveUseRejectionSampling = directSimulation ? false : useRejectionSampling;
  Experiment experiment(
      circuitConfig,
      noiseScheme,
      noiseRange,
      physicalMetric,
      encodingScheme,
      {decoderName},
      simulatorIdentifier,
      quickSimulation,
      effectiveUseRejectionSampling,
      minimumRejectionAcceptance,
      interpolateFaultCounts,
      useFaultCountRange,
      minFaultCount,
      maxFaultCount,
      confidenceLevel,
      noisePlacement,
      decompositionApproximationTolerance);
  const bool collationUpToDate =
      !ShouldInvalidateDataCache("Collation", "") &&
      !forceCollation &&
      experiment.CollationUpToDate(circuitConfig, encodingScheme, noiseScheme, decoderName);

  if (!collationUpToDate) {
    CollateData(
        experiment,
        circuitConfig,
        encodingScheme,
        noiseScheme,
        noiseRange,
        decoderName,
        confidenceLevel,
        curveFittingMode,
        estimators,
        plotExtension,
        batchSize);
  }

  std::filesystem::path collatedDataDir = RESULTS_PATH / "CollatedData" / Experiment::GetExperimentPath(
      circuitConfig,
      encodingScheme,
      noiseScheme,
      physicalMetric,
      simulatorIdentifier,
      decoderName,
      noisePlacement,
      decompositionApproximationTolerance);
  std::filesystem::path fitDataFile = collatedDataDir / ("Fit_Data.txt");
  return ReadData(fitDataFile);
}

std::tuple<double, double, double, double> ComputeDirectEstimator(
    const ExperimentStats& stats,
    const double confidenceLevel) {
  const double totalNumTrials = std::get<5>(stats);
  if (!(totalNumTrials > 0.0)) {
    return {0.0, 0.0, 0.0, 0.0};
  }

  const double totalExpectationSum = std::get<6>(stats);
  const double totalExpectationSqrSum = std::get<4>(stats);
  const double meanExpectation = totalExpectationSum / totalNumTrials;

  double estimatorVariance = 0.0;
  if (totalNumTrials > 1.0) {
    const double sampleVarianceNumerator =
        totalExpectationSqrSum -
        (totalExpectationSum * totalExpectationSum / totalNumTrials);
    const double sampleVariance =
        std::max(0.0, sampleVarianceNumerator / (totalNumTrials - 1.0));
    estimatorVariance = sampleVariance / totalNumTrials;
  }

  const double zScore = NormalDistributionQuantile(confidenceLevel);
  const double halfCI = zScore * std::sqrt(estimatorVariance);
  const double lowerCI = std::clamp(meanExpectation - halfCI, 0.0, 1.0);
  const double upperCI = std::clamp(meanExpectation + halfCI, 0.0, 1.0);
  return {meanExpectation, estimatorVariance, lowerCI, upperCI};
}

void CollateData(
    const Experiment& experiment,
    const std::string& circuitConfig,
    const std::string& encodingScheme,
    const std::string& noiseScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& decoderName,
    const double& confidenceLevel,
    const std::string& curveFittingMode,
    const std::vector<std::string>& estimators,
    const std::string& plotExtension,
    const std::size_t batchSize) {
  (void)noiseScheme;
  (void)plotExtension;
  const bool useIS = std::find(estimators.begin(), estimators.end(), "IS") != estimators.end();
  const bool useNIS = std::find(estimators.begin(), estimators.end(), "NIS") != estimators.end();
  if (!useIS && !useNIS) {
    throw std::invalid_argument("CollateData: at least one estimator must be selected (IS and/or NIS).");
  }

  std::filesystem::path collatedDataDir =
      RESULTS_PATH / "CollatedData" /
      experiment.GetExperimentPaths().at(
          Decoding::ConstructDecoderIdentifier(
              decoderName,
              true));
  if (ShouldInvalidateDataCache("Collation", "")) {
    ClearCachePath(collatedDataDir);
  }
  std::filesystem::create_directories(collatedDataDir);

  std::vector<double> xValues, yValues, yVariances, yLowerCIValues, yUpperCIValues;

  const auto& [lowerBound, upperBound, resolution] = noiseRange;

  const bool directSimulation = experiment.GetSimulatorIdentifier() != "StabilizerState";
  if (directSimulation) {
    const auto availableChannelInfidelities =
        DiscoverDirectNoiseParametersAtPath(
            DATA_PATH /
                experiment.GetExperimentPaths().at(
                    Decoding::ConstructDecoderIdentifier(
                        decoderName,
                        true)),
            lowerBound,
            upperBound);
    if (availableChannelInfidelities.empty()) {
      throw std::runtime_error(
          "CollateData: no direct simulation data files found in requested noise-parameter range.");
    }

    ProgressBar progressBar(availableChannelInfidelities.size());
    for (const auto& channelInfidelity : availableChannelInfidelities) {
      progressBar.StartTask(ToScientificString(channelInfidelity));
      const auto allResults = experiment.Import(
          channelInfidelity,
          {channelInfidelity},
          {0},
          decoderName,
          batchSize,
          confidenceLevel,
          false);
      const auto quantized = QuantizeDouble(channelInfidelity);
      const auto& stats = allResults.at(quantized).at(0);
      const auto [meanExpectation, varianceExpectation, lowerCI, upperCI] =
          ComputeDirectEstimator(stats, confidenceLevel);

      xValues.push_back(channelInfidelity);
      yValues.push_back(1.0 - meanExpectation);
      yVariances.push_back(varianceExpectation);
      yLowerCIValues.push_back(1.0 - upperCI);
      yUpperCIValues.push_back(1.0 - lowerCI);
      progressBar.EndTask("Collation");
    }
  } else {
    const auto noiseParameters = experiment.GetNoiseParameters();
    const auto channelInfidelities = experiment.GetChannelInfidelityList();
    ProgressBar progressBar(resolution);
    const bool encodingSupportsRejection = Encoding::CheckRejectionSupport(encodingScheme);
    std::map<std::int64_t, std::vector<std::pair<std::size_t, double>>>
        faultDistributionsByChannel;
    std::map<std::int64_t, std::map<std::size_t, std::tuple<double, double>>>
        faultDataISByChannel;
    std::map<std::int64_t, std::map<std::size_t, std::tuple<double, double>>>
        faultDataNISByChannel;

    if (!encodingSupportsRejection) {
      for (const double channelInfidelity : channelInfidelities) {
        faultDistributionsByChannel[QuantizeDouble(channelInfidelity)] =
            experiment.GetFaultDistribution(channelInfidelity);
      }
    }

    for (const double noiseParameter : noiseParameters) {
      const auto coveredChannelInfidelities = experiment.GetChannelInfidelityList(noiseParameter);
      const auto relevantFaultCounts = experiment.GetFaultCountsWithDataOnDisk(noiseParameter, decoderName);
      if (relevantFaultCounts.empty()) {
        continue;
      }
      const auto allResults = experiment.Import(
          noiseParameter,
          coveredChannelInfidelities,
          relevantFaultCounts,
          decoderName,
          batchSize,
          confidenceLevel);

      for (const double channelInfidelity : coveredChannelInfidelities) {
        const std::int64_t quantizedChannelInfidelity = QuantizeDouble(channelInfidelity);
        const auto& channelFaultData = allResults.at(quantizedChannelInfidelity);
        auto faultDistribution = experiment.GetFaultDistribution(channelInfidelity);
        if (encodingSupportsRejection) {
          std::vector<std::pair<std::size_t, double>> successesByFaultCount;
          std::vector<std::pair<std::size_t, double>> trialsByFaultCount;
          std::vector<std::size_t> acceptanceFaultCounts;
          std::vector<double> acceptanceFaultCountValues;
          std::vector<double> rawAcceptanceRates;
          std::vector<double> fittedAcceptanceRates;
          for (const auto& [faultCount, stats] : channelFaultData) {
            const double attemptMass = std::get<7>(stats);
            if (!(attemptMass > 0.0)) {
              continue;
            }
            const double numAccepted = std::get<5>(stats);
            successesByFaultCount.emplace_back(faultCount, numAccepted);
            trialsByFaultCount.emplace_back(faultCount, attemptMass);
            acceptanceFaultCounts.push_back(faultCount);
            acceptanceFaultCountValues.push_back(faultCount);
            rawAcceptanceRates.push_back(numAccepted / attemptMass);
          }
          const auto acceptancePredictor =
              FitBinomialIsotonic(successesByFaultCount, trialsByFaultCount);
          for (const std::size_t faultCount : acceptanceFaultCounts) {
            fittedAcceptanceRates.push_back(acceptancePredictor(faultCount));
          }
          const std::filesystem::path acceptanceDataFile =
              collatedDataDir /
              ToScientificString(channelInfidelity) /
              "Acceptance_Data_Real.txt";
          WriteData(
              acceptanceDataFile,
              {acceptanceFaultCountValues, rawAcceptanceRates, fittedAcceptanceRates});
          faultDistribution =
              BuildConditionalFaultDistribution(faultDistribution, acceptancePredictor);
        }

        faultDistributionsByChannel[quantizedChannelInfidelity] = faultDistribution;

        const std::string channelInfidelityString = ToScientificString(channelInfidelity);
        if (useIS) {
          const std::filesystem::path realISDataFile =
              collatedDataDir / channelInfidelityString / "IS_Data_Real.txt";
          auto [faultDataIS, ISValueVectors] =
              ComputeISEstimators(
                  experiment,
                  channelInfidelity,
                  channelFaultData,
                  confidenceLevel);
          faultDataISByChannel[quantizedChannelInfidelity] = std::move(faultDataIS);
          WriteData(realISDataFile, ISValueVectors);
        }

        if (useNIS) {
          const std::filesystem::path realNISDataFile =
              collatedDataDir / channelInfidelityString / "NIS_Data_Real.txt";
          auto [faultDataNIS, NISValueVectors] =
              ComputeNISEstimators(channelFaultData, confidenceLevel);
          WriteData(realNISDataFile, NISValueVectors);

          if (!faultDataNIS.contains(experiment.GetFaultLocationCount())) {
            const std::size_t fitEndpointFaultCount = experiment.GetFaultLocationCount();
            const std::filesystem::path referenceEndpointStatsFile =
                DATA_PATH /
                experiment.GetExperimentPaths().at(
                    Decoding::ConstructDecoderIdentifier(
                        decoderName,
                        true)) /
                ToScientificString(noiseParameter) /
                (std::to_string(fitEndpointFaultCount) + "_cumulative_stats.bin");

            if (std::filesystem::exists(referenceEndpointStatsFile)) {
              const auto referenceStats = ReadExperimentStatsFromFile(referenceEndpointStatsFile);
              const double referenceTrials = std::get<5>(referenceStats);
              const double referenceExpectationSum = std::get<6>(referenceStats);

              if (referenceTrials > 0.0) {
                const double referenceMean =
                    std::clamp(referenceExpectationSum / referenceTrials, 0.0, 1.0);
                const double referenceVariance =
                    referenceMean * (1.0 - referenceMean) / referenceTrials;
                const int endpointKind =
                    ClassifyFaultStratum(referenceMean, referenceVariance, 1.0, true);

                if (endpointKind == 1) {
                  faultDataNIS[fitEndpointFaultCount] = {
                      (referenceMean < 0.5) ? 0.0 : 1.0,
                      0.0};
                } else if (endpointKind == 2) {
                  faultDataNIS[fitEndpointFaultCount] = {0.5, 0.0};
                }
              }
            }
          }
          faultDataNISByChannel[quantizedChannelInfidelity] = std::move(faultDataNIS);
        }
      }
    }

    std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>>
        projectedFaultDistributions;
    projectedFaultDistributions.reserve(channelInfidelities.size());
    for (const double channelInfidelity : channelInfidelities) {
      const std::int64_t quantizedChannelInfidelity = QuantizeDouble(channelInfidelity);
      if (!faultDistributionsByChannel.contains(quantizedChannelInfidelity)) {
        continue;
      }
      projectedFaultDistributions.emplace_back(
          channelInfidelity,
          faultDistributionsByChannel.at(quantizedChannelInfidelity));
    }

    const std::size_t fitEndpointFaultCount = experiment.GetFaultLocationCount();
    std::vector<std::size_t> faultCounts(fitEndpointFaultCount + 1);
    std::iota(faultCounts.begin(), faultCounts.end(), std::size_t{0});

    const double fitChannelInfidelity =
        *std::min_element(channelInfidelities.begin(), channelInfidelities.end());
    const std::int64_t quantizedFitChannelInfidelity = QuantizeDouble(fitChannelInfidelity);
    std::function<std::tuple<double, double>(std::size_t)> strataPredictor;
    std::vector<std::vector<double>> fitSeriesIS;
    std::vector<std::vector<double>> fitSeriesNIS;

    if (useIS) {
      auto [predictorIS, parameterInfoIS, fittedSeriesIS] =
          experiment.ModelData(
              faultDataISByChannel.at(quantizedFitChannelInfidelity),
              confidenceLevel,
              circuitConfig,
              decoderName,
              faultCounts,
              {},
              {fitEndpointFaultCount, true},
              projectedFaultDistributions);
      (void)(parameterInfoIS);
      fitSeriesIS = std::move(fittedSeriesIS);
      if (!useNIS) {
        strataPredictor = std::move(predictorIS);
      }
    }

    if (useNIS) {
      auto [predictorNIS, parameterInfoNIS, fittedSeriesNIS] =
          experiment.ModelData(
              faultDataNISByChannel.at(quantizedFitChannelInfidelity),
              confidenceLevel,
              circuitConfig,
              decoderName,
              faultCounts,
              {},
              {fitEndpointFaultCount, true},
              projectedFaultDistributions);
      (void)(parameterInfoNIS);
      fitSeriesNIS = std::move(fittedSeriesNIS);
      strataPredictor = std::move(predictorNIS);
    }

    for (const double channelInfidelity : channelInfidelities) {
      progressBar.StartTask(ToScientificString(channelInfidelity));
      const std::string channelInfidelityString = ToScientificString(channelInfidelity);
      const std::int64_t quantizedChannelInfidelity = QuantizeDouble(channelInfidelity);

      if (useIS) {
        WriteData(
            collatedDataDir / channelInfidelityString / "IS_Data_Fit.txt",
            fitSeriesIS);
      }

      if (useNIS) {
        WriteData(
            collatedDataDir / channelInfidelityString / "NIS_Data_Fit.txt",
            fitSeriesNIS);
      }

      const auto& faultDistribution =
          faultDistributionsByChannel.at(quantizedChannelInfidelity);
      const auto [stratifiedMean, stratifiedVariance, stratifiedLowerCI, stratifiedUpperCI] =
          ComputeStratifiedEstimator(strataPredictor, faultDistribution, confidenceLevel);
      xValues.push_back(channelInfidelity);
      yValues.push_back(1.0 - stratifiedMean);
      yVariances.push_back(stratifiedVariance);
      yUpperCIValues.push_back(1.0 - stratifiedLowerCI);
      yLowerCIValues.push_back(1.0 - stratifiedUpperCI);
      progressBar.EndTask("Collation");
    }
  }

  std::filesystem::path collatedDataFile = collatedDataDir / ("Collated_Data.txt");
  WriteData(collatedDataFile, {xValues, yValues, yLowerCIValues, yUpperCIValues});

  std::filesystem::path fitDataFile = collatedDataDir / ("Fit_Data.txt");
  if (curveFittingMode == "None") {
    WriteData(fitDataFile, {xValues, yValues, yLowerCIValues, yUpperCIValues});
    return;
  }

  if (curveFittingMode != "Hill") {
    throw std::invalid_argument(
        "CollateData: unsupported curve fitting mode '" + curveFittingMode +
        "'. Supported values are None and Hill.");
  }

  if (xValues.size() < 4) {
    // Hill fitting is underdetermined with fewer than 4 data points.
    // Persist raw collated series as fit data so downstream visualization can proceed.
    WriteData(fitDataFile, {xValues, yValues, yLowerCIValues, yUpperCIValues});
    return;
  }

  auto [predictorHill, paramCIs] = FitHill(xValues, yValues, yVariances);

  std::vector<double> interpX = GenerateRange(lowerBound, upperBound, resolution);
  auto [fitMeanValues, fitVarianceValues, fitLowerCIValues, fitUpperCIValues] = ApplyPredictor(predictorHill, interpX, confidenceLevel);
  WriteData(fitDataFile, {interpX, fitMeanValues, fitLowerCIValues, fitUpperCIValues});
}

std::tuple<std::vector<double>, std::vector<double>, std::vector<double>, std::vector<double>> ApplyPredictor(
    const std::function<std::tuple<double, double>(double)>& predictor,
    const std::vector<double> inputValues,
    const double& confidenceLevel) {
  const double zScore = NormalDistributionQuantile(confidenceLevel);

  std::vector<double> meanValues, varianceValues, lowerCIValues, upperCIValues;
  for (const auto& inputValue : inputValues) {
    auto [mean, variance] = predictor(inputValue);
    double halfCI = zScore * std::sqrt(variance);
    double lowerCI = std::clamp(mean - halfCI, 0.0, 1.0);
    double upperCI = std::clamp(mean + halfCI, 0.0, 1.0);

    meanValues.push_back(mean);
    varianceValues.push_back(variance);
    lowerCIValues.push_back(lowerCI);
    upperCIValues.push_back(upperCI);
  }

  return {meanValues, varianceValues, lowerCIValues, upperCIValues};
}

std::tuple<std::vector<double>, std::vector<double>, std::vector<double>, std::vector<double>> ApplyPredictor(
    const std::function<std::tuple<double, double>(std::size_t)>& predictor,
    const std::vector<std::size_t>& inputFaultCounts,
    const double& confidenceLevel) {
  (void)confidenceLevel;
  std::vector<double> meanValues;
  std::vector<double> varianceValues;
  std::vector<double> lowerCIValues;
  std::vector<double> upperCIValues;
  meanValues.reserve(inputFaultCounts.size());
  varianceValues.reserve(inputFaultCounts.size());
  lowerCIValues.reserve(inputFaultCounts.size());
  upperCIValues.reserve(inputFaultCounts.size());
  for (const std::size_t faultCount : inputFaultCounts) {
    auto [mean, mcHalfWidth] = predictor(faultCount);
    const double halfCI = std::max(0.0, mcHalfWidth);
    meanValues.push_back(mean);
    varianceValues.push_back(halfCI * halfCI);
    lowerCIValues.push_back(std::clamp(mean - halfCI, 0.0, 1.0));
    upperCIValues.push_back(std::clamp(mean + halfCI, 0.0, 1.0));
  }
  return {meanValues, varianceValues, lowerCIValues, upperCIValues};
}

std::tuple<double, double, double, double> ComputeStratifiedEstimator(
    const std::function<std::tuple<double, double>(double)>& strataPredictor,
    const std::vector<std::pair<std::size_t, double>>& faultDistribution,
    const double& confidenceLevel) {
  const double zScore = NormalDistributionQuantile(confidenceLevel);

  auto sortedFaultDistribution = faultDistribution;
  std::sort(sortedFaultDistribution.begin(), sortedFaultDistribution.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
  
  double stratifiedMean = 0.0;
  double stratifiedVariance = 0.0;
  double stratifiedLowerCI = 0.0;
  double stratifiedUpperCI = 0.0;

  for (const auto& [faultCount, faultProbability] : sortedFaultDistribution) {
    auto [faultCountMean, faultCountVariance] = strataPredictor(faultCount);
    double halfCI = zScore * std::sqrt(faultCountVariance);
    double faultCountLowerCI = faultCountMean - halfCI;
    double faultCountUpperCI = faultCountMean + halfCI;

    stratifiedMean += faultCountMean * faultProbability;
    stratifiedVariance += faultCountVariance * faultProbability * faultProbability;
    stratifiedLowerCI += faultCountLowerCI * faultProbability;
    stratifiedUpperCI += faultCountUpperCI * faultProbability;
  }

  return {stratifiedMean, stratifiedVariance, stratifiedLowerCI, stratifiedUpperCI};
}

std::tuple<double, double, double, double> ComputeStratifiedEstimator(
    const std::function<std::tuple<double, double>(std::size_t)>& strataPredictor,
    const std::vector<std::pair<std::size_t, double>>& faultDistribution,
    const double& confidenceLevel) {
  const double zScore = NormalDistributionQuantile(confidenceLevel);

  auto sortedFaultDistribution = faultDistribution;
  std::sort(sortedFaultDistribution.begin(), sortedFaultDistribution.end(), [](const auto& a, const auto& b) { return a.second > b.second; });

  double stratifiedMean = 0.0;
  double stratifiedVariance = 0.0;
  double stratifiedLowerCI = 0.0;
  double stratifiedUpperCI = 0.0;

  for (const auto& [faultCount, faultProbability] : sortedFaultDistribution) {
    auto [faultCountMean, faultCountVariance] = strataPredictor(faultCount);
    double halfCI = zScore * std::sqrt(faultCountVariance);
    double faultCountLowerCI = faultCountMean - halfCI;
    double faultCountUpperCI = faultCountMean + halfCI;

    stratifiedMean += faultCountMean * faultProbability;
    stratifiedVariance += faultCountVariance * faultProbability * faultProbability;
    stratifiedLowerCI += faultCountLowerCI * faultProbability;
    stratifiedUpperCI += faultCountUpperCI * faultProbability;
  }

  return {stratifiedMean, stratifiedVariance, stratifiedLowerCI, stratifiedUpperCI};
}

std::tuple<
    std::map<std::size_t, std::tuple<double, double>>,
    std::vector<std::vector<double>>>
ComputeISEstimators(
    const Experiment& experiment,
    double channelInfidelity,
    const std::map<std::size_t, ExperimentStats>& faultData,
    const double confidenceLevel) {
  (void)(channelInfidelity);
  std::vector<double> faultCounts, meanISValues, varianceISValues, lowerCIISValues, upperCIISValues, trialCountValues;
  std::map<std::size_t, std::tuple<double, double>> faultDataIS;

  for (const auto& [faultCount, stats] : faultData) {
    const auto& [_, __, totalWeightExpectSum, ___, totalSqrWeightSqrExpectSum, totalNumTrials, totalExpectationSum, totalAttemptMass] = stats;
    (void)(totalExpectationSum);
    (void)(totalAttemptMass);

    double meanIS = 0.0;
    double varianceIS = 0.0;
    double lowerCIIS = 0.0;
    double upperCIIS = 0.0;
    if (totalNumTrials > 0) {
      double weightMagnitude = experiment.GetTrialWeightDenormalizationFactor(faultCount);
      std::tie(meanIS, varianceIS, lowerCIIS, upperCIIS) = ComputeISEstimators(
          weightMagnitude,
          totalWeightExpectSum,
          totalSqrWeightSqrExpectSum,
          totalNumTrials,
          confidenceLevel);
    }

    faultCounts.push_back(faultCount);
    meanISValues.push_back(meanIS);
    varianceISValues.push_back(varianceIS);
    lowerCIISValues.push_back(lowerCIIS);
    upperCIISValues.push_back(upperCIIS);
    trialCountValues.push_back(totalNumTrials > 0.0 ? totalNumTrials : 0.0);

    faultDataIS[faultCount] = std::make_tuple(meanIS, varianceIS);
  }

  return {faultDataIS, {faultCounts, meanISValues, varianceISValues, lowerCIISValues, upperCIISValues, trialCountValues}};
}

std::tuple<
    std::map<std::size_t, std::tuple<double, double>>,
    std::vector<std::vector<double>>>
ComputeNISEstimators(
    const std::map<std::size_t, ExperimentStats>& faultData,
    const double confidenceLevel) {
  std::vector<double> faultCounts, meanNISValues, varianceNISValues, lowerCINISValues, upperCINISValues, trialCountValues;
  std::map<std::size_t, std::tuple<double, double>> faultDataNIS;

  for (const auto& [faultCount, stats] : faultData) {
    const auto& [totalWeightSum, totalSqrWeightSum, totalWeightExpectSum, totalSqrWeightExpectSum, totalSqrWeightSqrExpectSum, totalNumTrials, totalExpectationSum, totalAttemptMass] = stats;
    (void)(totalExpectationSum);
    (void)(totalAttemptMass);

    double meanNIS = 0.0;
    double varianceNIS = 0.0;
    double lowerCINIS = 0.0;
    double upperCINIS = 0.0;
    if (totalWeightSum != 0.0) {
      std::tie(meanNIS, varianceNIS, lowerCINIS, upperCINIS) = ComputeNISEstimators(
          totalWeightSum,
          totalWeightExpectSum,
          totalSqrWeightExpectSum,
          totalSqrWeightSqrExpectSum,
          totalSqrWeightSum,
          confidenceLevel);
      const double zScore = NormalDistributionQuantile(confidenceLevel);
      const double halfCI = zScore * std::sqrt(std::fabs(varianceNIS));
      meanNIS = std::clamp(meanNIS, 0.0, 1.0);
      lowerCINIS = std::clamp(meanNIS - halfCI, 0.0, 1.0);
      upperCINIS = std::clamp(meanNIS + halfCI, 0.0, 1.0);
    }

    faultCounts.push_back(faultCount);
    meanNISValues.push_back(meanNIS);
    varianceNISValues.push_back(varianceNIS);
    lowerCINISValues.push_back(lowerCINIS);
    upperCINISValues.push_back(upperCINIS);
    trialCountValues.push_back(totalNumTrials > 0.0 ? totalNumTrials : 0.0);

    if (totalNumTrials > 0.0 && totalWeightSum != 0.0) {
      faultDataNIS[faultCount] = std::make_tuple(meanNIS, varianceNIS);
    }
  }

  return {faultDataNIS, {faultCounts, meanNISValues, varianceNISValues, lowerCINISValues, upperCINISValues, trialCountValues}};
}

void HillFunction(
    const alglib::real_1d_array& coeffs,
    const alglib::real_1d_array& abscissa,
    double& ordinate,
    void* context) {
  (void)context;
  const double a = coeffs[0],
               b = coeffs[1],
               c = coeffs[2],
               d = coeffs[3];
  double x = abscissa[0];

  double u = std::pow(x / b, c);
  double w = std::pow(x / b, 1.0 / d);
  double v = std::pow(1.0 + w, c * d);

  ordinate = a * u / v;
}

std::tuple<
    std::function<std::tuple<double, double>(double)>,
    std::vector<std::tuple<double, double>>>
FitHill(
    const std::vector<double>& xData,
    const std::vector<double>& yData,
    const std::vector<double>& variances) {
  // Input validation
  if (xData.empty() || yData.empty() || variances.empty()) {
    throw std::invalid_argument("FitHill: Input vectors cannot be empty");
  }
  
  if (xData.size() != yData.size() || xData.size() != variances.size()) {
    throw std::invalid_argument("FitHill: All input vectors must have the same size");
  }
  
  if (xData.size() < 4) {
    throw std::invalid_argument("FitHill: Need at least 4 data points to fit 4-parameter Hill curve");
  }
  
  std::size_t n = xData.size();

  // pack into ALGLIB arrays
  alglib::real_2d_array x;
  x.setlength(n, 1);
  alglib::real_1d_array y;
  y.setlength(n);
  alglib::real_1d_array w;
  w.setlength(n);
  for (std::size_t i = 0; i < n; i++) {
    x[i][0] = xData[i];
    y[i] = yData[i];
    w[i] = (variances[i] > 0.0 ? 1.0 / variances[i] : 1.0);
    if (variances[i] > xData[i] / 20) {
      w[i] *= 10;
    }
  }

  // initial guess [A,B,C,D]
  alglib::real_1d_array c = "[0.5,1,1,1]";
  alglib::lsfitstate state;
  alglib::lsfitreport report;

  // weighted fit
  alglib::lsfitcreatewf(x, y, w, c, 1e-4, state);

  alglib::real_1d_array lower = "[0,1e-12,1e-12,1e-12]";
  alglib::real_1d_array upper = "[1,+inf,+inf,+inf]";
  alglib::lsfitsetbc(state, lower, upper);

  alglib::lsfitsetcond(state, 1e-8, 0);
  alglib::lsfitfit(state, HillFunction);

  alglib::real_1d_array coeffs;
  alglib::lsfitresults(state, coeffs, report);

  // per-parameter confidence intervals via covariance matrix
  std::vector<std::tuple<double, double>> parameterCIs(4);
  for (int i = 0; i < 4; ++i) {
    parameterCIs[i] = {coeffs[i], report.covpar[i][i]};
  }

  // Build predictor x -> (y_fit, half_CI) via delta method.
  auto Predictor = [coeffs, report](double x) -> std::tuple<double, double> {
    const double a = coeffs[0],
                 b = coeffs[1],
                 c = coeffs[2],
                 d = coeffs[3];

    // fitted mean
    double u = std::pow(x / b, c);
    double w = std::pow(x / b, 1.0 / d);
    double v = std::pow(1.0 + w, c * d);
    double mean = a * u / v;

    // reuse some common logs
    double l = std::log(x / b);
    double log1pw = std::log1p(w);

    // Partial derivatives of log y with respect to theta.
    double dlogyDA = 1.0 / a;
    double dlogyDB = -(c / (1 + w)) / b;
    double dlogyDC = l - d * log1pw;
    double dlogyDD = -c * log1pw + c * w * l / (d * (1.0 + w));

    // grad y = y * grad log y.
    double grad[4] = {
        mean * dlogyDA,
        mean * dlogyDB,
        mean * dlogyDC,
        mean * dlogyDD};

    // Delta-method variance.
    double varPred = 0.0;
    for (int i = 0; i < 4; ++i) {
      for (int j = 0; j < 4; ++j) {
        varPred += grad[i] * report.covpar[i][j] * grad[j];
      }
    }

    return {mean, std::max(0.0, varPred)};
  };

  return {Predictor, parameterCIs};
}

std::vector<double> DiscoverDirectChannelInfidelitiesWithDataOnDisk(
    const std::string& circuitConfig,
    const std::string& encodingScheme,
    const std::string& noiseScheme,
    const std::string& physicalMetric,
    const std::string& simulatorIdentifier,
    const std::string& decoderName,
    double lowerBound,
    double upperBound,
    NoisePlacement noisePlacement,
    const double decompositionApproximationTolerance) {
  const auto experimentPath = Experiment::GetExperimentPath(
      circuitConfig,
      encodingScheme,
      noiseScheme,
      physicalMetric,
      simulatorIdentifier,
      decoderName,
      noisePlacement,
      decompositionApproximationTolerance);
  const auto experimentDir = DATA_PATH / experimentPath;
  return DiscoverDirectNoiseParametersAtPath(
      experimentDir,
      lowerBound,
      upperBound);
}
