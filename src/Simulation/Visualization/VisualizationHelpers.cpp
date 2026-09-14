////////////////////////////////////////////////////////////
/// @file VisualizationHelpers.cpp
/// @brief Internal plotting helper implementations for visualization.
///
/// This file implements helper routines shared by visualization entry points
/// and focused visualization tests.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Visualization/VisualizationHelpers.hpp>

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Progress/ProgressBar.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <iomanip>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

void ComplementFaultCountExpectationSpace(
    std::vector<std::vector<double>>& series) {
  if (series.size() >= 2) {
    for (double& mean : series[1]) {
      mean = std::clamp(1.0 - mean, 0.0, 1.0);
    }
  }

  if (series.size() >= 5) {
    const std::size_t pointCount = std::min(series[3].size(), series[4].size());
    for (std::size_t index = 0; index < pointCount; ++index) {
      const double lowerCI = series[3][index];
      const double upperCI = series[4][index];
      series[3][index] = std::clamp(1.0 - upperCI, 0.0, 1.0);
      series[4][index] = std::clamp(1.0 - lowerCI, 0.0, 1.0);
    }
  }
}

void ValidateFaultCountExpectationPlotSeries(
    const std::vector<std::vector<double>>& plotSeries,
    const std::string& context) {
  constexpr double tolerance = 1e-12;
  if (plotSeries.size() < 4) {
    throw std::invalid_argument(context + ": expected columns {faultCount, mean, lowerCI, upperCI}.");
  }
  const std::size_t rowCount = plotSeries[0].size();
  for (std::size_t columnIndex = 1; columnIndex < 4; ++columnIndex) {
    if (plotSeries[columnIndex].size() != rowCount) {
      std::ostringstream message;
      message << context << ": mismatched column sizes in fault-count expectation plot data.";
      throw std::invalid_argument(message.str());
    }
  }
  for (std::size_t rowIndex = 0; rowIndex < rowCount; ++rowIndex) {
    const double faultCount = plotSeries[0][rowIndex];
    const double mean = plotSeries[1][rowIndex];
    const double lowerCI = plotSeries[2][rowIndex];
    const double upperCI = plotSeries[3][rowIndex];
    if (!std::isfinite(faultCount) || !std::isfinite(mean) ||
        !std::isfinite(lowerCI) || !std::isfinite(upperCI) ||
        lowerCI > upperCI + tolerance ||
        mean < lowerCI - tolerance ||
        mean > upperCI + tolerance) {
      std::ostringstream message;
      message << std::setprecision(17)
              << context
              << ": invalid confidence band at fault count " << faultCount
              << " (mean=" << mean
              << ", lowerCI=" << lowerCI
              << ", upperCI=" << upperCI << ")";
      throw std::runtime_error(message.str());
    }
  }
}

std::vector<std::size_t> FaultCountGrid(
    const std::vector<std::vector<double>>& collatedSeries) {
  std::vector<std::size_t> grid;
  if (collatedSeries.empty()) {
    return grid;
  }
  grid.reserve(collatedSeries[0].size());
  for (const double faultCountValue : collatedSeries[0]) {
    const auto roundedFaultCount = std::llround(faultCountValue);
    if (roundedFaultCount < 0) {
      return {};
    }
    grid.push_back(roundedFaultCount);
  }
  return grid;
}

bool ComponentFaultCountGridsAlign(
    const std::unordered_map<std::string, std::vector<std::vector<double>>>& seriesByComponent,
    const std::vector<std::string>& componentsWithData) {
  bool hasReferenceGrid = false;
  std::vector<std::size_t> referenceGrid;
  for (const auto& componentCircuit : componentsWithData) {
    const auto componentIt = seriesByComponent.find(componentCircuit);
    if (componentIt == seriesByComponent.end()) {
      continue;
    }
    const auto componentGrid = FaultCountGrid(componentIt->second);
    if (componentGrid.empty()) {
      return false;
    }
    if (!hasReferenceGrid) {
      referenceGrid = componentGrid;
      hasReferenceGrid = true;
    } else if (componentGrid != referenceGrid) {
      return false;
    }
  }
  return hasReferenceGrid;
}

std::string BuildLogScaleTics(
    double axisMin,
    double axisMax,
    const std::string& labelFormat) {
  if (!std::isfinite(axisMin) || !std::isfinite(axisMax) ||
      axisMin <= 0.0 || axisMax <= 0.0 || axisMin >= axisMax) {
    return "";
  }

  std::vector<LogTic> tics;
  const int minDecade = std::floor(std::log10(axisMin));
  const int maxDecade = std::floor(std::log10(axisMax));

  if (minDecade == maxDecade) {
    const double decadeScale = std::pow(10.0, minDecade);
    AddLogTic(tics, axisMin, FormatTicLabel(axisMin, labelFormat), 0, axisMin, axisMax);
    AddLogTic(tics, axisMax, FormatTicLabel(axisMax, labelFormat), 0, axisMin, axisMax);

    const int firstMajorMantissaCandidate = std::ceil(axisMin / decadeScale - 1e-10);
    const int lastMajorMantissaCandidate = std::floor(axisMax / decadeScale + 1e-10);
    const int firstMajorMantissa = std::max(1, firstMajorMantissaCandidate);
    const int lastMajorMantissa = std::min(9, lastMajorMantissaCandidate);
    for (int mantissa = firstMajorMantissa; mantissa <= lastMajorMantissa; ++mantissa) {
      AddLogTic(tics, mantissa * decadeScale, "", 0, axisMin, axisMax);
    }

    const int firstMinorMantissaCandidate = std::ceil(axisMin / decadeScale * 10.0 - 1e-10);
    const int lastMinorMantissaCandidate = std::floor(axisMax / decadeScale * 10.0 + 1e-10);
    const int firstMinorMantissa = std::max(10, firstMinorMantissaCandidate);
    const int lastMinorMantissa = std::min(99, lastMinorMantissaCandidate);
    for (int mantissa = firstMinorMantissa; mantissa <= lastMinorMantissa; ++mantissa) {
      if (mantissa % 10 == 0) {
        continue;
      }
      AddLogTic(tics, (mantissa / 10.0) * decadeScale, "", 1, axisMin, axisMax);
    }
  } else {
    for (int decade = minDecade; decade <= maxDecade; ++decade) {
      const double decadeScale = std::pow(10.0, decade);
      AddLogTic(tics, decadeScale, FormatTicLabel(decadeScale, labelFormat), 0, axisMin, axisMax);
      for (int mantissa = 2; mantissa <= 9; ++mantissa) {
        AddLogTic(tics, mantissa * decadeScale, "", 1, axisMin, axisMax);
      }
    }
  }

  if (tics.empty()) {
    return "";
  }

  std::sort(tics.begin(), tics.end(), [](const LogTic& lhs, const LogTic& rhs) {
    return lhs.value < rhs.value;
  });

  std::ostringstream stream;
  stream << "(";
  for (std::size_t i = 0; i < tics.size(); ++i) {
    if (i != 0) {
      stream << ", ";
    }
    stream << "\"" << tics[i].label << "\" "
           << FormatGnuplotValue(tics[i].value) << " "
           << tics[i].level;
  }
  stream << ")";
  return stream.str();
}

void MapCollatedInfidelityToSweepPlotMetric(
    bool plotInfidelity,
    double& mean,
    double& lowerCi,
    double& upperCi) {
  if (plotInfidelity) {
    return;
  }
  const double fidMean = 1.0 - mean;
  const double fidLower = 1.0 - upperCi;
  const double fidUpper = 1.0 - lowerCi;
  mean = fidMean;
  lowerCi = fidLower;
  upperCi = fidUpper;
}

std::vector<std::vector<double>> FilterNonNegativeXSeries(
    const std::vector<std::vector<double>>& inSeries) {
  if (inSeries.empty()) {
    return {};
  }
  std::vector<std::vector<double>> outSeries(inSeries.size());
  for (std::size_t i = 0; i < inSeries[0].size(); ++i) {
    if (inSeries[0][i] < 0.0) {
      continue;
    }
    for (std::size_t col = 0; col < inSeries.size(); ++col) {
      outSeries[col].push_back(inSeries[col][i]);
    }
  }
  return outSeries;
}

std::pair<double, double> ComputeSignificantFaultCountRange(
    const std::vector<std::vector<double>>& probabilitySeries,
    const std::unordered_map<std::size_t, double>& varianceByFaultCount,
    const std::unordered_map<std::size_t, double>& expectationByFaultCount,
    double coverageTarget,
    const std::string& faultCountRangeAttribute,
    double zeroVarianceTolerance) {
  const auto fullBounds = ProbabilitySeriesFullBounds(probabilitySeries);
  if (probabilitySeries.size() < 2 || probabilitySeries[0].empty()) {
    return fullBounds;
  }

  if (!faultCountRangeAttribute.empty() && faultCountRangeAttribute.find(':') != std::string::npos) {
    const auto colonPos = faultCountRangeAttribute.find(':');
    const std::string minToken = faultCountRangeAttribute.substr(0, colonPos);
    const std::string maxToken = faultCountRangeAttribute.substr(colonPos + 1);
    if (minToken.empty() || maxToken.empty()) {
      throw std::invalid_argument("FaultCount range attribute must be of the form 'a:b'.");
    }
    const std::size_t rangeMin = ParseSize(minToken, "FaultCount fixed range minimum");
    const std::size_t rangeMax = ParseSize(maxToken, "FaultCount fixed range maximum");
    if (rangeMin > rangeMax) {
      throw std::invalid_argument("FaultCount fixed range requires a <= b.");
    }
    return {rangeMin - 0.5, rangeMax + 0.5};
  }

  std::vector<std::pair<std::size_t, double>> massByFaultCount;
  const auto& probabilityX = probabilitySeries[0];
  const auto& probabilityY = probabilitySeries[1];
  for (std::size_t i = 0; i < probabilityX.size() && i < probabilityY.size(); ++i) {
    const auto roundedFaultCount = std::llround(probabilityX[i]);
    if (roundedFaultCount < 0) {
      continue;
    }
    const std::size_t faultCount = roundedFaultCount;
    const double probability = probabilityY[i];
    if (probability > 0.0) {
      massByFaultCount.emplace_back(faultCount, probability);
    }
  }

  std::pair<double, double> minimumLikelyBounds = fullBounds;
  if (!massByFaultCount.empty()) {
    std::sort(massByFaultCount.begin(), massByFaultCount.end(), [](const auto& a, const auto& b) {
      if (a.second == b.second) {
        return a.first < b.first;
      }
      return a.second > b.second;
    });
    constexpr std::size_t minimumLikelyFaultCounts = 3;
    const std::size_t keepCount = std::min(minimumLikelyFaultCounts, massByFaultCount.size());
    std::size_t minFaultCount = massByFaultCount.front().first;
    std::size_t maxFaultCount = massByFaultCount.front().first;
    for (std::size_t index = 0; index < keepCount; ++index) {
      minFaultCount =
          std::min(minFaultCount, massByFaultCount[index].first);
      maxFaultCount =
          std::max(maxFaultCount, massByFaultCount[index].first);
    }
    minimumLikelyBounds = {minFaultCount - 0.5, maxFaultCount + 0.5};
  }

  if (!faultCountRangeAttribute.empty()) {
    if (IsInteger(faultCountRangeAttribute)) {
      const std::size_t topK = ParsePositiveSize(
          faultCountRangeAttribute,
          "FaultCount top-k attribute");
      if (massByFaultCount.empty()) {
        return fullBounds;
      }
      const std::size_t keepCount = std::min(topK, massByFaultCount.size());
      std::size_t minFaultCount = massByFaultCount.front().first;
      std::size_t maxFaultCount = massByFaultCount.front().first;
      for (std::size_t index = 0; index < keepCount; ++index) {
        minFaultCount =
            std::min(minFaultCount, massByFaultCount[index].first);
        maxFaultCount =
            std::max(maxFaultCount, massByFaultCount[index].first);
      }
      return {minFaultCount - 0.5, maxFaultCount + 0.5};
    }

    if (IsFloatingPoint(faultCountRangeAttribute)) {
      const double threshold = ParseFloatingPoint(
          faultCountRangeAttribute,
          "FaultCount probability threshold");
      if (threshold <= 0.0 || threshold > 1.0) {
        throw std::invalid_argument("FaultCount probability threshold must be in (0, 1].");
      }
      std::size_t minFaultCount = 0;
      std::size_t maxFaultCount = 0;
      bool foundFaultCount = false;
      for (const auto& [faultCount, probability] : massByFaultCount) {
        if (probability <= threshold) {
          continue;
        }
        if (!foundFaultCount) {
          minFaultCount = faultCount;
          maxFaultCount = faultCount;
          foundFaultCount = true;
        } else {
          minFaultCount = std::min(minFaultCount, faultCount);
          maxFaultCount = std::max(maxFaultCount, faultCount);
        }
      }
      if (!foundFaultCount) {
        throw std::invalid_argument("FaultCount probability threshold selected no fault counts.");
      }
      return {minFaultCount - 0.5, maxFaultCount + 0.5};
    }

    throw std::invalid_argument(
        "FaultCount attribute must be empty, a:b, positive integer N, or probability threshold.");
  }

  double excludedMass = 0.0;
  auto eligibleMassByFaultCount = CollectNonExcludedProbabilityMass(
      probabilitySeries,
      varianceByFaultCount,
      expectationByFaultCount,
      zeroVarianceTolerance,
      excludedMass);

  if (eligibleMassByFaultCount.empty()) {
    return minimumLikelyBounds;
  }

  const double remainingMass = std::max(0.0, 1.0 - excludedMass);
  if (remainingMass <= 0.0) {
    return minimumLikelyBounds;
  }

  std::sort(eligibleMassByFaultCount.begin(), eligibleMassByFaultCount.end(), [](const auto& a, const auto& b) {
    if (a.second == b.second) {
      return a.first < b.first;
    }
    return a.second > b.second;
  });

  double accumulatedMass = 0.0;
  std::size_t rangeMinK = eligibleMassByFaultCount.front().first;
  std::size_t rangeMaxK = eligibleMassByFaultCount.front().first;
  const double clampedCoverageTarget = std::clamp(coverageTarget, 1e-12, 1.0);
  for (const auto& [faultCount, probability] : eligibleMassByFaultCount) {
    accumulatedMass += probability;
    rangeMinK = std::min(rangeMinK, faultCount);
    rangeMaxK = std::max(rangeMaxK, faultCount);
    if ((accumulatedMass / remainingMass) >= clampedCoverageTarget) {
      break;
    }
  }

  return {
      std::min(rangeMinK - 0.5, minimumLikelyBounds.first),
      std::max(rangeMaxK + 0.5, minimumLikelyBounds.second)};
}

void VisualizeFaultCountInternal(
    const Configurator& cfg,
    const std::string& sweepFactorAttribute) {
  const bool useIS = std::find(cfg.estimators.begin(), cfg.estimators.end(), "IS") != cfg.estimators.end();
  const bool useNIS = std::find(cfg.estimators.begin(), cfg.estimators.end(), "NIS") != cfg.estimators.end();
  const bool useRIS = std::find(cfg.estimators.begin(), cfg.estimators.end(), "RIS") != cfg.estimators.end();
  if (!useIS && !useNIS && !useRIS) {
    throw std::invalid_argument(
        "VisualizeFaultCount: at least one estimator must be selected (IS, NIS, and/or RIS).");
  }
  // Every estimator file carries the same trial-count column. The first requested
  // estimator is used only as a source for that shared metadata.
  const std::string trialCountLookupEstimator = cfg.estimators.front();

  const std::tuple<double, double, std::size_t> noiseRange{cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution};
  constexpr double zeroVarianceTolerance = 1e-12;

  const std::filesystem::path inputDir = RESULTS_PATH / "CollatedData";
  const std::filesystem::path outputDir = RESULTS_PATH / "Visualizations" / "FaultCount";
  std::filesystem::create_directories(outputDir);
  const double coverageTarget = std::clamp(cfg.confidenceLevel / 100.0, 1e-12, 1.0);
  const auto noiseParameters = GenerateRange(cfg.minPhysicalMetric, cfg.maxPhysicalMetric, cfg.resolution);
  const std::size_t numTasks = cfg.circuitConfigs.size() *
      cfg.encodings.size() * noiseParameters.size() * cfg.noises.size() *
      cfg.decoders.size();

  ProgressBar progressBar(std::max<std::size_t>(1, numTasks));
  for (const auto& circuitConfig : cfg.circuitConfigs) {
    const auto componentCircuitConfigs = Circuit::GetComponentCircuitConfigurations(circuitConfig);
    const bool hasComposite = componentCircuitConfigs.size() > 1;
    for (const auto& encoding : cfg.encodings) {
      for (const auto& noise : cfg.noises) {
        for (const auto& decoder : cfg.decoders) {
          const std::filesystem::path comboDir = outputDir / Experiment::GetExperimentPath(
              circuitConfig,
              encoding,
              noise,
              cfg.physicalMetric,
              "StabilizerState",
              decoder,
              cfg.noisePlacement,
              cfg.decompositionApproximationTolerance);
          if (ShouldInvalidateDataCache("Visualization", "")) {
            ClearCachePath(comboDir);
          }

          for (const auto& referenceNoiseParameter : noiseParameters) {
            progressBar.StartTask(ToScientificString(referenceNoiseParameter));
            std::vector<std::string> renderCommands;

            std::unordered_map<std::string, std::vector<std::string>>
                applicableEncodingsByCircuit;
            for (const auto& componentCircuitConfig : componentCircuitConfigs) {
              applicableEncodingsByCircuit.emplace(
                  componentCircuitConfig,
                  Encoding::GetComponentEncodingSchemes(
                      encoding,
                      componentCircuitConfig,
                      {referenceNoiseParameter, referenceNoiseParameter, 1}));
            }

            std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>> exactByEstimator;
            std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>> fitByEstimator;

            for (const auto& componentCircuit : componentCircuitConfigs) {
              const auto& applicableEncodings =
                  applicableEncodingsByCircuit.at(componentCircuit);
              std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>> exactComponentsByEstimator;
              std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>> fitComponentsByEstimator;
              for (const auto& componentEncoding : applicableEncodings) {
                std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>> componentExactByEstimator;
                std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>> componentFitByEstimator;
                LoadFaultCountCollatedMaps(
                    inputDir,
                    {componentCircuit},
                    componentEncoding,
                    noise,
                    cfg.physicalMetric,
                    decoder,
                    cfg.noisePlacement,
                    cfg.decompositionApproximationTolerance,
                    referenceNoiseParameter,
                    cfg.estimators,
                    componentExactByEstimator,
                    componentFitByEstimator);
                AugmentFaultCountCollatedMapsWithTrialCounts(
                    componentCircuit,
                    componentEncoding,
                    noise,
                    cfg.physicalMetric,
                    decoder,
                    cfg.noisePlacement,
                    cfg.decompositionApproximationTolerance,
                    referenceNoiseParameter,
                    componentExactByEstimator);
                for (const auto& estimator : cfg.estimators) {
                  if (componentExactByEstimator.contains(estimator) &&
                      componentExactByEstimator.at(estimator).contains(componentCircuit)) {
                    exactComponentsByEstimator[estimator][componentEncoding] =
                        std::move(componentExactByEstimator[estimator][componentCircuit]);
                  }
                  if (componentFitByEstimator.contains(estimator) &&
                      componentFitByEstimator.at(estimator).contains(componentCircuit)) {
                    fitComponentsByEstimator[estimator][componentEncoding] =
                        std::move(componentFitByEstimator[estimator][componentCircuit]);
                  }
                }
              }
              for (const auto& estimator : cfg.estimators) {
                if (exactComponentsByEstimator.contains(estimator) &&
                    exactComponentsByEstimator.at(estimator).size() ==
                        applicableEncodings.size()) {
                  exactByEstimator[estimator][componentCircuit] =
                      UniformAverageKeyedDataVectors(
                          exactComponentsByEstimator.at(estimator),
                          {2, 3, 4},
                          cfg.confidenceLevel);
                }
                if (fitComponentsByEstimator.contains(estimator) &&
                    fitComponentsByEstimator.at(estimator).size() ==
                        applicableEncodings.size()) {
                  fitByEstimator[estimator][componentCircuit] =
                      UniformAverageKeyedDataVectors(
                          fitComponentsByEstimator.at(estimator),
                          {2, 3, 4},
                          cfg.confidenceLevel);
                }
              }
            }

            std::vector<std::string> componentsWithData;
            for (const auto& componentCircuit : componentCircuitConfigs) {
              for (const auto& estimator : cfg.estimators) {
                if (exactByEstimator.contains(estimator) &&
                    exactByEstimator.at(estimator).contains(componentCircuit) &&
                    !exactByEstimator.at(estimator).at(componentCircuit).empty()) {
                  componentsWithData.push_back(componentCircuit);
                  break;
                }
              }
            }
            if (componentsWithData.empty()) {
              progressBar.EndTask("Visualization | FaultCount");
              continue;
            }

            const bool canAggregateCompositeFaultCounts = hasComposite &&
                CanAggregateFaultCountAcrossComponents(
                    exactByEstimator,
                    fitByEstimator,
                    componentsWithData,
                    cfg.estimators);

            auto BuildProbabilitySeriesForCircuit =
                [&](const std::string& circuitForDistribution,
                    const std::vector<std::string>& componentEncodings) {
              std::map<std::size_t, double> averagedProbabilityByFaultCount;
              bool conditionalDistribution = false;
              for (const auto& componentEncoding : componentEncodings) {
                Experiment distributionExperiment(
                    circuitForDistribution,
                    noise,
                    noiseRange,
                    cfg.physicalMetric,
                    componentEncoding,
                    {decoder},
                    "StabilizerState",
                    cfg.quickSimulation,
                    cfg.useRejectionSampling,
                    cfg.minimumRejectionAcceptance,
                    cfg.interpolateFaultCounts,
                    cfg.useFaultCountRange,
                    cfg.minFaultCount,
                    cfg.maxFaultCount,
                    cfg.confidenceLevel,
                    cfg.noisePlacement,
                    cfg.decompositionApproximationTolerance);
                auto faultDistribution =
                    distributionExperiment.GetFaultDistribution(referenceNoiseParameter);
                const std::filesystem::path collatedComponentPath = inputDir / Experiment::GetExperimentPath(
                    circuitForDistribution,
                    componentEncoding,
                    noise,
                    cfg.physicalMetric,
                    "StabilizerState",
                    decoder,
                    cfg.noisePlacement,
                    cfg.decompositionApproximationTolerance) / ToScientificString(referenceNoiseParameter);
                const std::filesystem::path acceptanceDataFile =
                    collatedComponentPath / "Acceptance_Data_Real.txt";
                if (Encoding::CheckRejectionSupport(componentEncoding) &&
                    std::filesystem::exists(acceptanceDataFile)) {
                  const auto acceptanceData = ReadData(acceptanceDataFile);
                  if (acceptanceData.size() >= 3 &&
                      acceptanceData[0].size() == acceptanceData[2].size()) {
                    const auto AcceptancePredictor =
                        [&acceptanceData](std::size_t faultCount) -> double {
                      double fittedRate = 1.0;
                      for (std::size_t index = 0;
                           index < acceptanceData[0].size();
                           ++index) {
                        if (acceptanceData[0][index] <= faultCount) {
                          fittedRate = acceptanceData[2][index];
                        }
                      }
                      return std::clamp(fittedRate, 0.0, 1.0);
                    };
                    faultDistribution = BuildConditionalFaultDistribution(
                        faultDistribution,
                        AcceptancePredictor);
                    conditionalDistribution = true;
                  }
                }
                for (const auto& [faultCount, probability] :
                     faultDistribution) {
                  averagedProbabilityByFaultCount[faultCount] +=
                      probability / componentEncodings.size();
                }
              }
              std::vector<double> probabilityX;
              std::vector<double> probabilityY;
              for (const auto& [faultCount, probability] :
                   averagedProbabilityByFaultCount) {
                probabilityX.push_back(faultCount);
                probabilityY.push_back(probability);
              }
              return std::make_pair(
                  SortProbabilitySeriesByFaultCount({probabilityX, probabilityY}),
                  conditionalDistribution ? std::string{"P(k|A)"}
                                          : std::string{"P(k)"});
            };

            const std::string referenceNoiseParameterString = ToScientificString(referenceNoiseParameter);
            const std::filesystem::path comboNoiseParameterDir = comboDir / referenceNoiseParameterString;
            if (!hasComposite || canAggregateCompositeFaultCounts) {
              std::filesystem::create_directories(comboNoiseParameterDir);
            }

            const auto [singleCircuitProbabilitySeries, singleCircuitProbabilityLabel] =
                hasComposite
                    ? std::make_pair(
                          std::vector<std::vector<double>>{},
                          std::string{})
                    : BuildProbabilitySeriesForCircuit(
                          circuitConfig,
                          applicableEncodingsByCircuit.at(circuitConfig));

            std::unordered_map<std::string, std::filesystem::path> probabilityFileByCircuit;
            for (const auto& componentCircuit : componentsWithData) {
              const auto [componentProbabilitySeries, componentProbabilityLabel] = hasComposite
                  ? BuildProbabilitySeriesForCircuit(
                        componentCircuit,
                        applicableEncodingsByCircuit.at(componentCircuit))
                  : std::make_pair(
                        singleCircuitProbabilitySeries,
                        singleCircuitProbabilityLabel);
              std::filesystem::path targetOutputDir = comboDir;
              if (hasComposite && componentCircuit != circuitConfig) {
                targetOutputDir = outputDir / Experiment::GetExperimentPath(
                    componentCircuit,
                    encoding,
                    noise,
                    cfg.physicalMetric,
                    "StabilizerState",
                    decoder,
                    cfg.noisePlacement,
                    cfg.decompositionApproximationTolerance);
              }
              const std::filesystem::path targetChannelDir =
                  targetOutputDir / referenceNoiseParameterString;
              std::filesystem::create_directories(targetChannelDir);
              const std::string safeComponent =
                  SanitizeFilenameToken(componentCircuit);
              const std::filesystem::path probabilityDataFile =
                  targetChannelDir /
                  (safeComponent + "_FaultProbability_Data.txt");
              WriteData(probabilityDataFile, componentProbabilitySeries);
              probabilityFileByCircuit[componentCircuit] = probabilityDataFile;

              auto commands = PrepareFaultCountPlotsForTarget(
                  cfg,
                  componentCircuit,
                  encoding,
                  noise,
                  decoder,
                  targetChannelDir,
                  safeComponent + "_FaultCountExpectation",
                  safeComponent + "_FaultCountVariance",
                  componentProbabilitySeries,
                  probabilityFileByCircuit.at(componentCircuit),
                  exactByEstimator,
                  fitByEstimator,
                  {componentCircuit},
                  trialCountLookupEstimator,
                  referenceNoiseParameter,
                  coverageTarget,
                  sweepFactorAttribute,
                  zeroVarianceTolerance,
                  componentProbabilityLabel);
              renderCommands.insert(renderCommands.end(),
                  std::make_move_iterator(commands.begin()), std::make_move_iterator(commands.end()));
            }

            if (canAggregateCompositeFaultCounts) {
              const auto& representativeComponentCircuit =
                  componentsWithData.front();
              const auto [compositeProbabilitySeries,
                          compositeProbabilityLabel] =
                  BuildProbabilitySeriesForCircuit(
                      circuitConfig,
                      applicableEncodingsByCircuit.at(
                          representativeComponentCircuit));
              const std::filesystem::path compositeProbabilityDataFile =
                  comboNoiseParameterDir / "FaultProbability_Data.txt";
              WriteData(
                  compositeProbabilityDataFile,
                  compositeProbabilitySeries);
              AggregateCompositeFaultCountMaps(
                  circuitConfig,
                  cfg.estimators,
                  cfg.confidenceLevel,
                  exactByEstimator,
                  fitByEstimator);
              auto commands = PrepareFaultCountPlotsForTarget(
                  cfg,
                  circuitConfig,
                  encoding,
                  noise,
                  decoder,
                  comboNoiseParameterDir,
                  "Combined_FaultCountExpectation",
                  "Combined_FaultCountVariance",
                  compositeProbabilitySeries,
                  compositeProbabilityDataFile,
                  exactByEstimator,
                  fitByEstimator,
                  componentsWithData,
                  trialCountLookupEstimator,
                  referenceNoiseParameter,
                  coverageTarget,
                  sweepFactorAttribute,
                  zeroVarianceTolerance,
                  compositeProbabilityLabel);
              renderCommands.insert(renderCommands.end(),
                  std::make_move_iterator(commands.begin()), std::make_move_iterator(commands.end()));
            }

            ExecuteGnuplotCommands(renderCommands, cfg.parallel);
            progressBar.EndTask("Visualization | FaultCount");
          }
        }
      }
    }
  }
}

std::string MakeMonoSubtitle(
    bool monoCircuit, const std::string& circuit, bool monoDecoder, const std::string& decoder, bool monoNoise, const std::string& noise, bool monoEncoding, const std::string& encoding) {
  std::string subtitle;

  auto Add = [&](bool active, const std::string& text) {
    if (!active) {
      return;
    }
    if (!subtitle.empty()) {
      subtitle += " | ";
    }
    subtitle += text;
  };

  Add(monoEncoding, "Encoding: " + encoding);
  Add(monoDecoder, "Decoder: " + decoder);
  Add(monoNoise, "Noise: " + noise);
  Add(monoCircuit, "Circuit: " + circuit);

  return subtitle;
}

std::string ThemePlotColor(const std::string& color, bool darkMode) {
  if (!darkMode) {
    return color;
  }
  if (color == "black") {
    return "white";
  }
  if (color == "white") {
    return "black";
  }
  if (color == "gray" || color == "grey") {
    return color;
  }
  if (color.size() == 7 && color.front() == '#' &&
      std::all_of(color.begin() + 1, color.end(), [](unsigned char c) { return std::isxdigit(c); })) {
    const auto red = std::stoi(color.substr(1, 2), nullptr, 16);
    const auto green = std::stoi(color.substr(3, 2), nullptr, 16);
    const auto blue = std::stoi(color.substr(5, 2), nullptr, 16);
    if (red == green && green == blue) {
      std::ostringstream resolved;
      resolved << '#' << std::hex << std::setfill('0');
      for (int component = 0; component < 3; ++component) {
        resolved << std::setw(2) << 255 - red;
      }
      return resolved.str();
    }
  }
  return color;
}

void WriteGnuplotTheme(std::ostream& out, bool darkMode) {
  const auto foreground = ThemePlotColor("black", darkMode);
  out << "set border lc rgb '" << foreground << "'\n"
      << "set tics textcolor rgb '" << foreground << "'\n"
      << "set title textcolor rgb '" << foreground << "'\n";
  for (const auto* axis : {"x", "x2", "y", "y2", "z", "cb"}) {
    out << "set " << axis << "label textcolor rgb '" << foreground << "'\n";
  }
}

void WriteLatexTheme(std::ostream& out, bool darkMode) {
  out << "\\definecolor{fsBackground}{HTML}{" << (darkMode ? "000000" : "FFFFFF") << "}\n"
      << "\\definecolor{fsForeground}{HTML}{" << (darkMode ? "FFFFFF" : "000000") << "}\n"
      << "\\colorlet{fsWire}{fsForeground!40!fsBackground}\n"
      << "\\colorlet{fsMuted}{fsForeground!55!fsBackground}\n"
      << "\\colorlet{fsGrid}{fsForeground!25!fsBackground}\n"
      << "\\colorlet{fsPanel}{fsForeground!5!fsBackground}\n"
      << "\\pagecolor{fsBackground}\n\\color{fsForeground}\n";
}

std::string BuildRejectionRangesGnuplotCommand(
    const std::string& filename,
    const std::string& dataFile,
    const std::string& title,
    std::unordered_map<int, std::string> schemeLabels,
    const std::string& plotExtension,
    const std::string& xAxisLabel,
    double minNoiseParameter,
    double maxNoiseParameter,
    bool darkMode) {
  std::stringstream gnuplotCommand;
  
  // Terminal and output
  std::string terminal = PLOT_EXTENSIONS.at(plotExtension);
  const int plotHeight = std::max(
      720,
      500 + 170 * static_cast<int>(schemeLabels.size()));
  gnuplotCommand << "set terminal " << terminal
                 << " enhanced font 'Arial,22' size 3000,"
                 << plotHeight << " background rgb '" << ThemePlotColor("white", darkMode) << "'\n";
  WriteGnuplotTheme(gnuplotCommand, darkMode);
  gnuplotCommand << "set output '" << filename << "'\n";
  
  // Title
  gnuplotCommand << "set title \"" << title << "\"\n";
  
  // Axes
  gnuplotCommand << "set xlabel '" << xAxisLabel << "'\n";
  gnuplotCommand << "set ylabel ''\n";
  
  // Y-axis ticks
  gnuplotCommand << "set ytics (";
  for (const auto& [yPos, label] : schemeLabels) {
    gnuplotCommand << " \"" << label << "\" " << yPos << ", ";
  }
  gnuplotCommand << ")\n";
  gnuplotCommand << "set ytics font 'Arial,17'\n";
  
  // Format
  gnuplotCommand << "set format x '%1.1e'\n";
  gnuplotCommand << "set logscale x\n";
  const std::string xTics = BuildLogScaleTics(minNoiseParameter, maxNoiseParameter, "%1.1e");
  if (!xTics.empty()) {
    gnuplotCommand << "set xtics " << xTics << "\n";
  }
  
  // X-axis range
  const double logarithmicSpan =
      std::abs(std::log(maxNoiseParameter / minNoiseParameter));
  const double rangePadding = std::exp(std::max(0.02 * logarithmicSpan, 0.02));
  gnuplotCommand << "set xrange [" << minNoiseParameter / rangePadding << ":"
                 << maxNoiseParameter * rangePadding << "]\n";
  int minimumYPosition = std::numeric_limits<int>::max();
  int maximumYPosition = std::numeric_limits<int>::min();
  for (const auto& [yPosition, label] : schemeLabels) {
    (void)label;
    minimumYPosition = std::min(minimumYPosition, yPosition);
    maximumYPosition = std::max(maximumYPosition, yPosition);
  }
  gnuplotCommand << "set yrange [" << minimumYPosition - 0.6 << ":"
                 << maximumYPosition + 1.3 << "]\n";
  
  // Style
  gnuplotCommand << "set style fill transparent solid 0.8 border lc rgb '" << (darkMode ? "#dfdfdf" : "#263238") << "'\n";
  gnuplotCommand << "unset key\n";
  
  // Plot intervals and reference points. Detailed diagnostics remain in the data file.
  gnuplotCommand << "plot "
                 << "'" << dataFile << "' u 1:2:3:4:5:6:(rgbcolor(strcol(7))) w boxxyerror fc rgb variable notitle, \\\n"
                 << "'' u 1:2 w points pt 7 ps 1.6 lc rgb '" << ThemePlotColor("#111111", darkMode) << "' notitle\n";
  
  return gnuplotCommand.str();
}

std::string GetTimestamp() {
  // Get current time as a time_point object
  auto now = std::chrono::system_clock::now();

  // Convert to time_t for easy access to calendar time
  auto inTimeT = std::chrono::system_clock::to_time_t(now);

  // Get microseconds from the time_point
  auto microsec = std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()) % 1000000;

  // Create a string stream to format the output
  std::stringstream ss;
  ss << std::put_time(std::localtime(&inTimeT), "%m-%d-%Y-%H-%M-%S");

  // Append microseconds to the formatted string
  ss << "-" << std::setw(6) << std::setfill('0') << microsec.count();

  return ss.str();
}

std::tuple<int, int, int> HEXtoRGB(
    const std::string& hexColor) {
  int r = 0, g = 0, b = 0;
  if (hexColor[0] == '#') {
    std::stringstream ss;
    ss << std::hex << hexColor.substr(1);
    unsigned hexValue;
    ss >> hexValue;
    r = (hexValue >> 16) & 0xFF;
    g = (hexValue >> 8) & 0xFF;
    b = hexValue & 0xFF;
  }
  return std::make_tuple(r, g, b);
}

std::string RGBtoHEX(
    const std::tuple<int, int, int>& rgb) {
  std::stringstream ss;
  ss << "#" << std::hex << std::setfill('0') << std::setw(2) << std::uppercase
     << std::get<0>(rgb) << std::setw(2) << std::get<1>(rgb) << std::setw(2) << std::get<2>(rgb);
  return ss.str();
}

std::tuple<double, double, double> RGBtoHSV(
    const std::tuple<int, int, int>& rgb) {
  double r = std::get<0>(rgb) / 255.0;
  double g = std::get<1>(rgb) / 255.0;
  double b = std::get<2>(rgb) / 255.0;

  double max = std::max({r, g, b});
  double min = std::min({r, g, b});
  double delta = max - min;
  double h = 0.0, s = 0.0, v = max;

  if (delta > 0.0) {
    s = delta / max;
    if (max == r) {
      h = 60 * std::fmod((g - b) / delta, 6.0);
    } else if (max == g) {
      h = 60 * ((b - r) / delta + 2.0);
    } else {
      h = 60 * ((r - g) / delta + 4.0);
    }
  }

  if (h < 0.0) {
    h += 360.0;
  }

  return std::make_tuple(h, s, v);
}

std::tuple<int, int, int> HSVtoRGB(
    const std::tuple<double, double, double>& hsv) {
  double h = std::get<0>(hsv);
  double s = std::get<1>(hsv);
  double v = std::get<2>(hsv);

  double c = v * s;
  double x = c * (1 - std::fabs(std::fmod(h / 60.0, 2) - 1));
  double m = v - c;

  double rPrime = 0, gPrime = 0, bPrime = 0;

  if (h < 60) {
    rPrime = c;
    gPrime = x;
  } else if (h < 120) {
    rPrime = x;
    gPrime = c;
  } else if (h < 180) {
    gPrime = c;
    bPrime = x;
  } else if (h < 240) {
    gPrime = x;
    bPrime = c;
  } else if (h < 300) {
    rPrime = x;
    bPrime = c;
  } else {
    rPrime = c;
    bPrime = x;
  }

  int r = std::round((rPrime + m) * 255);
  int g = std::round((gPrime + m) * 255);
  int b = std::round((bPrime + m) * 255);

  return std::make_tuple(r, g, b);
}

std::vector<std::string> GetColorShades(
    const std::string& hexColor, 
    std::size_t numShades) {
  if (numShades == 0) {
    throw std::invalid_argument("GetColorShades: numShades must be positive.");
  }

  auto [h, s, v] = RGBtoHSV(HEXtoRGB(hexColor));
  const std::size_t numLightShades = (numShades - 1) / 2;
  const std::size_t numDarkShades = numShades - 1 - numLightShades;
  double minSaturation = 0.5;
  double minValue = 0.5;
  double darkStepV = (1.0 - minValue) / std::max(numDarkShades, std::size_t{1});
  double lightStepS = (1.0 - minSaturation) / std::max(numLightShades, std::size_t{1});
  std::vector<std::string> shades;

  for (std::size_t i = 0; i < numLightShades; i++) {
    double lightS = minSaturation + (i * lightStepS);
    shades.push_back(RGBtoHEX(HSVtoRGB(std::make_tuple(h, lightS, v))));
  }
  shades.push_back(hexColor);
  for (std::size_t i = 1; i <= numDarkShades; i++) {
    double darkV = 1.0 - (i * darkStepV);
    shades.push_back(RGBtoHEX(HSVtoRGB(std::make_tuple(h, s, darkV))));
  }

  return shades;
}

void LoadFaultCountCollatedMaps(
    const std::filesystem::path& inputDir,
    const std::vector<std::string>& componentCircuitConfigs,
    const std::string& encoding,
    const std::string& noise,
    const std::string& physicalMetric,
    const std::string& decoder,
    NoisePlacement noisePlacement,
    double decompositionApproximationTolerance,
    double referenceNoiseParameter,
    const std::vector<std::string>& estimators,
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& exactByEstimator,
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& fitByEstimator) {
  const std::string referenceNoiseParameterString = ToScientificString(referenceNoiseParameter);
  for (const auto& componentCircuit : componentCircuitConfigs) {
    const std::filesystem::path componentPath = inputDir / Experiment::GetExperimentPath(
        componentCircuit,
        encoding,
        noise,
        physicalMetric,
        "StabilizerState",
        decoder,
        noisePlacement,
        decompositionApproximationTolerance) / referenceNoiseParameterString;

    for (const auto& estimator : estimators) {
      const std::filesystem::path exactFile = componentPath / (estimator + "_Data_Real.txt");
      const std::filesystem::path fitFile = componentPath / (estimator + "_Data_Fit.txt");

      if (std::filesystem::exists(exactFile)) {
        auto exactCollated = FilterNonNegativeXSeries(ReadData(exactFile));
        if (exactCollated.size() >= 3 && !exactCollated[0].empty()) {
          exactByEstimator[estimator][componentCircuit] = std::move(exactCollated);
        }
      }
      if (std::filesystem::exists(fitFile)) {
        auto fitCollated = FilterNonNegativeXSeries(ReadData(fitFile));
        if (fitCollated.size() >= 3 && !fitCollated[0].empty()) {
          fitByEstimator[estimator][componentCircuit] = std::move(fitCollated);
        }
      }
    }
  }
}

bool CanAggregateFaultCountAcrossComponents(
    const std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& exactByEstimator,
    const std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& fitByEstimator,
    const std::vector<std::string>& componentsWithData,
    const std::vector<std::string>& estimators) {
  if (componentsWithData.size() <= 1) {
    return false;
  }
  bool hasAggregatableSeries = false;
  for (const auto& estimator : estimators) {
    if (exactByEstimator.contains(estimator) && !exactByEstimator.at(estimator).empty()) {
      if (!ComponentFaultCountGridsAlign(exactByEstimator.at(estimator), componentsWithData)) {
        return false;
      }
      hasAggregatableSeries = true;
    }
    if (fitByEstimator.contains(estimator) && !fitByEstimator.at(estimator).empty()) {
      if (!ComponentFaultCountGridsAlign(fitByEstimator.at(estimator), componentsWithData)) {
        return false;
      }
      hasAggregatableSeries = true;
    }
  }
  return hasAggregatableSeries;
}

void AggregateCompositeFaultCountMaps(
    const std::string& circuitConfig,
    const std::vector<std::string>& estimators,
    double confidenceLevel,
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& exactByEstimator,
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& fitByEstimator) {
  const auto [circuitRoot, circuitArgs] = ParseParameterizedIdentifier(circuitConfig);
  const bool aggregateMemoryWrstInInfidelitySpace =
      circuitRoot == "Memory" && circuitArgs == "WRST";

  if (aggregateMemoryWrstInInfidelitySpace) {
    for (const auto& estimator : estimators) {
      if (exactByEstimator.contains(estimator)) {
        for (auto& [componentConfig, series] : exactByEstimator.at(estimator)) {
          (void)componentConfig;
          ComplementFaultCountExpectationSpace(series);
        }
      }
      if (fitByEstimator.contains(estimator)) {
        for (auto& [componentConfig, series] : fitByEstimator.at(estimator)) {
          (void)componentConfig;
          ComplementFaultCountExpectationSpace(series);
        }
      }
    }
  }

  for (const auto& estimator : estimators) {
    if (exactByEstimator.contains(estimator) && !exactByEstimator.at(estimator).empty()) {
      exactByEstimator[estimator][circuitConfig] =
          Circuit::AggregateData(
              circuitConfig,
              exactByEstimator.at(estimator),
              std::tuple<int, int, int>{2, 3, 4},
              confidenceLevel);
    }
    if (fitByEstimator.contains(estimator) && !fitByEstimator.at(estimator).empty()) {
      fitByEstimator[estimator][circuitConfig] =
          Circuit::AggregateData(
              circuitConfig,
              fitByEstimator.at(estimator),
              std::tuple<int, int, int>{2, 3, 4},
              confidenceLevel);
    }
  }

  if (aggregateMemoryWrstInInfidelitySpace) {
    for (const auto& estimator : estimators) {
      if (exactByEstimator.contains(estimator)) {
        for (auto& [componentConfig, series] : exactByEstimator.at(estimator)) {
          (void)componentConfig;
          ComplementFaultCountExpectationSpace(series);
        }
      }
      if (fitByEstimator.contains(estimator)) {
        for (auto& [componentConfig, series] : fitByEstimator.at(estimator)) {
          (void)componentConfig;
          ComplementFaultCountExpectationSpace(series);
        }
      }
    }
  }
}

void AugmentFaultCountCollatedMapsWithTrialCounts(
    const std::string& componentCircuit,
    const std::string& componentEncoding,
    const std::string& noise,
    const std::string& physicalMetric,
    const std::string& decoder,
    NoisePlacement noisePlacement,
    double decompositionApproximationTolerance,
    double referenceNoiseParameter,
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& exactByEstimator) {
  bool needsTrialCountColumn = false;
  std::set<std::size_t> faultCountsToLoad;
  for (const auto& [estimator, collatedByCircuit] : exactByEstimator) {
    (void)(estimator);
    if (!collatedByCircuit.contains(componentCircuit)) {
      continue;
    }
    const auto& collatedSeries = collatedByCircuit.at(componentCircuit);
    if (collatedSeries.size() == 5 && !collatedSeries[0].empty()) {
      needsTrialCountColumn = true;
      for (const double faultCountValue : collatedSeries[0]) {
        const auto roundedFaultCount = std::llround(faultCountValue);
        if (roundedFaultCount >= 0) {
          faultCountsToLoad.insert(roundedFaultCount);
        }
      }
    }
  }
  if (!needsTrialCountColumn) {
    return;
  }

  const std::filesystem::path experimentDataDir =
      DATA_PATH / Experiment::GetExperimentPath(
          componentCircuit,
          componentEncoding,
          noise,
          physicalMetric,
          "StabilizerState",
          decoder,
          noisePlacement,
          decompositionApproximationTolerance) / ToScientificString(referenceNoiseParameter);
  if (!std::filesystem::exists(experimentDataDir)) {
    return;
  }

  std::unordered_map<std::size_t, double> trialCountByFaultCount;
  for (const std::size_t faultCount : faultCountsToLoad) {
    const std::filesystem::path statsFilePath =
        experimentDataDir / (std::to_string(faultCount) + "_cumulative_stats.bin");
    if (!std::filesystem::exists(statsFilePath)) {
      continue;
    }
    const auto stats = ReadExperimentStatsFromFile(statsFilePath);
    const double totalNumTrials = stats.totalNumTrials;
    if (totalNumTrials > 0.0) {
      trialCountByFaultCount[faultCount] = totalNumTrials;
    }
  }

  for (auto& [estimator, collatedByCircuit] : exactByEstimator) {
    (void)(estimator);
    if (!collatedByCircuit.contains(componentCircuit)) {
      continue;
    }
    auto& collatedSeries = collatedByCircuit[componentCircuit];
    if (collatedSeries.size() != 5) {
      continue;
    }
    std::vector<double> trialCountColumn;
    trialCountColumn.reserve(collatedSeries[0].size());
    for (const double faultCountValue : collatedSeries[0]) {
      const auto roundedFaultCount = std::llround(faultCountValue);
      if (roundedFaultCount < 0) {
        trialCountColumn.push_back(0.0);
        continue;
      }
      const std::size_t faultCount = roundedFaultCount;
      const auto trialCountIt = trialCountByFaultCount.find(faultCount);
      trialCountColumn.push_back(trialCountIt != trialCountByFaultCount.end() ? trialCountIt->second : 0.0);
    }
    collatedSeries.push_back(std::move(trialCountColumn));
  }
}

std::vector<std::pair<std::size_t, std::string>> BuildFaultCountTrialCountLabels(
    const std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& exactByEstimator,
    const std::string& estimator,
    const std::vector<std::string>& sourceCircuits,
    double xMin,
    double xMax) {
  std::map<std::size_t, std::vector<double>> trialCountsByFaultCount;
  if (!exactByEstimator.contains(estimator)) {
    return {};
  }
  for (const auto& sourceCircuit : sourceCircuits) {
    if (!exactByEstimator.at(estimator).contains(sourceCircuit)) {
      continue;
    }
    const auto& collatedSeries = exactByEstimator.at(estimator).at(sourceCircuit);
    if (collatedSeries.size() < 6 || collatedSeries[0].empty()) {
      continue;
    }
    const auto& faultCountColumn = collatedSeries[0];
    const auto& trialCountColumn = collatedSeries[5];
    for (std::size_t rowIndex = 0; rowIndex < faultCountColumn.size() && rowIndex < trialCountColumn.size(); ++rowIndex) {
      const auto roundedFaultCount = std::llround(faultCountColumn[rowIndex]);
      if (roundedFaultCount < 0) {
        continue;
      }
      const std::size_t faultCount = roundedFaultCount;
      if (faultCount + 0.5 < xMin || faultCount - 0.5 > xMax) {
        continue;
      }
      if (trialCountColumn[rowIndex] <= 0.0) {
        continue;
      }
      trialCountsByFaultCount[faultCount].push_back(trialCountColumn[rowIndex]);
    }
  }

  std::vector<std::pair<std::size_t, std::string>> labels;
  labels.reserve(trialCountsByFaultCount.size());
  for (const auto& [faultCount, trialCounts] : trialCountsByFaultCount) {
    if (trialCounts.empty()) {
      continue;
    }
    const double averageTrialCount =
        std::accumulate(trialCounts.begin(), trialCounts.end(), 0.0) /
        trialCounts.size();
    labels.emplace_back(
        faultCount,
        std::to_string(std::llround(averageTrialCount)));
  }
  return labels;
}

std::vector<std::string> PrepareFaultCountPlotsForTarget(
    const Configurator& cfg,
    const std::string& targetCircuit,
    const std::string& encodingScheme,
    const std::string& noiseScheme,
    const std::string& decoderScheme,
    const std::filesystem::path& targetChannelDir,
    const std::string& expectationImageStem,
    const std::string& varianceImageStem,
    const std::vector<std::vector<double>>& probabilitySeries,
    const std::filesystem::path& probabilityDataFile,
    const std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& exactByEstimator,
    const std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::vector<double>>>>& fitByEstimator,
    const std::vector<std::string>& trialCountSourceCircuits,
    const std::string& trialCountLookupEstimator,
    double referenceNoiseParameter,
    double coverageTarget,
    const std::string& sweepFactorAttribute,
    double zeroVarianceTolerance,
    const std::string& probabilitySeriesLabel) {
  (void)probabilityDataFile;
  std::filesystem::create_directories(targetChannelDir);
  const std::string safeTargetCircuit = SanitizeFilenameToken(targetCircuit);
  const std::string subtitle =
      "Circuit: " + targetCircuit + " | Encoding: " + encodingScheme +
      " | Decoder: " + decoderScheme +
      "\\nNoise: " + noiseScheme + " | Simulator: StabilizerState" +
      " | Noise Placement: " + NoisePlacementToString(cfg.noisePlacement) +
      "\\n" + cfg.physicalMetric + ": " +
      ToScientificString(referenceNoiseParameter);

  std::pair<double, double> xRange;
  bool hasEstimatorRange = false;
  for (const auto& estimator : cfg.estimators) {
    if (!exactByEstimator.contains(estimator) ||
        !exactByEstimator.at(estimator).contains(targetCircuit)) {
      continue;
    }
    const auto& collatedSeries =
        exactByEstimator.at(estimator).at(targetCircuit);
    const auto varianceByFaultCount =
        BuildVarianceByFaultCountFromCollatedData(collatedSeries);
    std::unordered_map<std::size_t, double> expectationByFaultCount;
    if (collatedSeries.size() >= 2) {
      const auto pointCount =
          std::min(collatedSeries[0].size(), collatedSeries[1].size());
      for (std::size_t i = 0; i < pointCount; ++i) {
        const auto roundedFaultCount = std::llround(collatedSeries[0][i]);
        if (roundedFaultCount >= 0) {
          expectationByFaultCount[roundedFaultCount] = collatedSeries[1][i];
        }
      }
    }
    const auto estimatorRange = ComputeSignificantFaultCountRange(
        probabilitySeries,
        varianceByFaultCount,
        expectationByFaultCount,
        coverageTarget,
        sweepFactorAttribute,
        zeroVarianceTolerance);
    if (!hasEstimatorRange) {
      xRange = estimatorRange;
      hasEstimatorRange = true;
    } else {
      xRange.first = std::min(xRange.first, estimatorRange.first);
      xRange.second = std::max(xRange.second, estimatorRange.second);
    }
  }
  if (!hasEstimatorRange) {
    xRange = ComputeSignificantFaultCountRange(
        probabilitySeries,
        {},
        {},
        coverageTarget,
        sweepFactorAttribute,
        zeroVarianceTolerance);
  }

  auto MinPositiveProbabilityInRange = [](const std::vector<std::vector<double>>& series, double xMin, double xMax) {
    if (series.size() < 2) {
      return 1.0;
    }
    const auto& x = series[0];
    const auto& y = series[1];
    double minPositive = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < x.size() && i < y.size(); ++i) {
      if (x[i] < xMin || x[i] > xMax || y[i] <= 0.0) {
        continue;
      }
      minPositive = std::min(minPositive, y[i]);
    }
    if (!std::isfinite(minPositive)) {
      for (const auto& value : y) {
        if (value > 0.0) {
          minPositive = std::min(minPositive, value);
        }
      }
    }
    return std::isfinite(minPositive) ? minPositive : 1.0;
  };

  PlotCommandConfig expectationPlot;
  expectationPlot.darkMode = cfg.darkMode;
  expectationPlot.plotExtension = cfg.plotExtension;
  expectationPlot.imageFilename = (targetChannelDir / (expectationImageStem + "." + cfg.plotExtension)).string();
  expectationPlot.independentVariable = "Fault Count";
  expectationPlot.dependentVariable = "Logical Fidelity";
  expectationPlot.subtitle = subtitle;
  expectationPlot.xLogScale = false;
  expectationPlot.yLogScale = false;
  expectationPlot.yMin = 0.0;
  expectationPlot.yMax = 1.0;
  expectationPlot.enableY2Axis = true;
  expectationPlot.y2Label = "Fault Probability";
  expectationPlot.y2LogScale = true;
  expectationPlot.y2Max = 1.0;
  expectationPlot.barFillPattern = 1;
  expectationPlot.barBoxWidth = 0.8;
  expectationPlot.barBoxWidthIsRelative = false;
  expectationPlot.xMin = xRange.first;
  expectationPlot.xMax = xRange.second;
  expectationPlot.xLabelFormat = "%.0f";
  {
    const int minFaultCount = std::ceil(xRange.first + 0.5 - 1e-9);
    const int maxFaultCount = std::floor(xRange.second - 0.5 + 1e-9);
    if (minFaultCount <= maxFaultCount) {
      std::ostringstream xTicStream;
      xTicStream << "(";
      for (int faultCount = minFaultCount; faultCount <= maxFaultCount; ++faultCount) {
        if (faultCount > minFaultCount) {
          xTicStream << ", ";
        }
        xTicStream << '"' << faultCount << "\" " << faultCount;
      }
      xTicStream << ")";
      expectationPlot.xTics = xTicStream.str();
    }
  }
  const auto plotProbabilitySeries =
      FilterProbabilitySeriesToXRange(probabilitySeries, xRange.first, xRange.second);
  const std::filesystem::path plotProbabilityDataFile =
      targetChannelDir / (safeTargetCircuit + "_FaultProbability_PlotData.txt");
  WriteData(plotProbabilityDataFile, plotProbabilitySeries);
  const double minProbability =
      MinPositiveProbabilityInRange(plotProbabilitySeries, xRange.first, xRange.second);
  if (!sweepFactorAttribute.empty() &&
      sweepFactorAttribute.find(':') == std::string::npos &&
      !IsInteger(sweepFactorAttribute) &&
      IsFloatingPoint(sweepFactorAttribute)) {
    expectationPlot.y2Min =
        ParseFloatingPoint(sweepFactorAttribute, "FaultCount probability threshold");
  } else {
    expectationPlot.y2Min = std::max(minProbability * 0.1, std::numeric_limits<double>::min());
  }
  expectationPlot.dataFileInfo.emplace_back(
      plotProbabilityDataFile.string(), "1:2", probabilitySeriesLabel, COLORS[0], -1);
  expectationPlot.dataSeriesStyles[0] = "boxes";
  expectationPlot.dataSeriesAxes[0] = "x1y2";
  expectationPlot.faultCountTrialCountLabels = BuildFaultCountTrialCountLabels(
      exactByEstimator,
      trialCountLookupEstimator,
      trialCountSourceCircuits,
      xRange.first,
      xRange.second);

  PlotCommandConfig variancePlot = expectationPlot;
  variancePlot.imageFilename = (targetChannelDir / (varianceImageStem + "." + cfg.plotExtension)).string();
  variancePlot.dependentVariable = "Variance";
  variancePlot.enableY2Axis = false;
  variancePlot.yLogScale = false;
  variancePlot.dataFileInfo.clear();
  variancePlot.dataSeriesStyles.clear();
  variancePlot.dataSeriesAxes.clear();
  variancePlot.faultCountTrialCountLabels.clear();

  const std::unordered_map<std::string, std::string> estimatorColors{
      {"IS", "#FF0000"},
      {"NIS", "#0000FF"},
      {"RIS", "#008000"}};
  double maxVarianceY = 0.0;
  const auto UpdateMaxVariance = [&](const auto& series) {
    if (series.size() < 3) {
      return;
    }
    const auto pointCount = std::min(series[0].size(), series[2].size());
    for (std::size_t i = 0; i < pointCount; ++i) {
      if (series[0][i] + 0.5 < xRange.first ||
          series[0][i] - 0.5 > xRange.second) {
        continue;
      }
      maxVarianceY = std::max(maxVarianceY, series[2][i]);
    }
  };
  std::size_t expectationSeriesIndex = 1;
  std::size_t varianceSeriesIndex = 0;
  for (const auto& estimator : cfg.estimators) {
    const std::string estimatorColor = estimatorColors.contains(estimator)
        ? estimatorColors.at(estimator)
        : COLORS[expectationSeriesIndex % COLORS.size()];

    if (exactByEstimator.contains(estimator) &&
        exactByEstimator.at(estimator).contains(targetCircuit)) {
      const auto plotExactCollated =
          FilterCollatedSeriesToFaultCountRange(exactByEstimator.at(estimator).at(targetCircuit), xRange.first, xRange.second);
      UpdateMaxVariance(plotExactCollated);
      if (plotExactCollated.size() >= 5 && !plotExactCollated[0].empty()) {
        const std::filesystem::path estimatorExactExpectationFile =
            targetChannelDir / (safeTargetCircuit + "_" + estimator + "_ExactExpectation.txt");
        const auto plotExactExpectationSeries = ExtractColumns(plotExactCollated, {0, 1, 3, 4});
        ValidateFaultCountExpectationPlotSeries(
            plotExactExpectationSeries,
            estimatorExactExpectationFile.string());
        WriteData(estimatorExactExpectationFile, plotExactExpectationSeries);
        expectationPlot.dataFileInfo.emplace_back(
            estimatorExactExpectationFile.string(), "1:2:3:4", "Exact (" + estimator + ")", estimatorColor, -1);
        expectationPlot.dataSeriesStyles[expectationSeriesIndex] = "yerrorbars";
        expectationPlot.dataSeriesAxes[expectationSeriesIndex] = "x1y1";
        expectationSeriesIndex++;
      }
      if (plotExactCollated.size() >= 3 && !plotExactCollated[0].empty()) {
        const std::filesystem::path estimatorExactVarianceFile =
            targetChannelDir / (safeTargetCircuit + "_" + estimator + "_ExactVariance.txt");
        WriteData(estimatorExactVarianceFile, plotExactCollated);
        variancePlot.dataFileInfo.emplace_back(
            estimatorExactVarianceFile.string(), "1:3", "Exact Variance (" + estimator + ")", estimatorColor, -1);
        variancePlot.dataSeriesStyles[varianceSeriesIndex] = "linespoints";
        variancePlot.dataSeriesAxes[varianceSeriesIndex] = "x1y1";
        varianceSeriesIndex++;
      }
    }

    if (fitByEstimator.contains(estimator) &&
        fitByEstimator.at(estimator).contains(targetCircuit)) {
      const auto plotFitCollated =
          FilterNonNegativeXSeries(fitByEstimator.at(estimator).at(targetCircuit));
      UpdateMaxVariance(plotFitCollated);
      if (plotFitCollated.size() >= 5 && !plotFitCollated[0].empty()) {
        const std::filesystem::path estimatorFitExpectationFile =
            targetChannelDir / (safeTargetCircuit + "_" + estimator + "_FitExpectation.txt");
        const auto plotFitExpectationSeries = ExtractColumns(plotFitCollated, {0, 1, 3, 4});
        ValidateFaultCountExpectationPlotSeries(
            plotFitExpectationSeries,
            estimatorFitExpectationFile.string());
        WriteData(estimatorFitExpectationFile, plotFitExpectationSeries);
        expectationPlot.dataFileInfo.emplace_back(
            estimatorFitExpectationFile.string(), "1:3:4", "", estimatorColor, -1);
        expectationPlot.dataSeriesStyles[expectationSeriesIndex] = "filledcurves";
        expectationPlot.dataSeriesAxes[expectationSeriesIndex] = "x1y1";
        expectationSeriesIndex++;
        expectationPlot.dataFileInfo.emplace_back(
            estimatorFitExpectationFile.string(), "1:2", "Fit (" + estimator + ")", estimatorColor, -1);
        expectationPlot.dataSeriesStyles[expectationSeriesIndex] = "lines";
        expectationPlot.dataSeriesAxes[expectationSeriesIndex] = "x1y1";
        expectationSeriesIndex++;
      }
      if (plotFitCollated.size() >= 3 && !plotFitCollated[0].empty()) {
        const std::filesystem::path estimatorFitVarianceFile =
            targetChannelDir / (safeTargetCircuit + "_" + estimator + "_FitVariance.txt");
        WriteData(estimatorFitVarianceFile, plotFitCollated);
        variancePlot.dataFileInfo.emplace_back(
            estimatorFitVarianceFile.string(), "1:3", "Fit Variance (" + estimator + ")", estimatorColor, -1);
        variancePlot.dataSeriesStyles[varianceSeriesIndex] = "lines";
        variancePlot.dataSeriesAxes[varianceSeriesIndex] = "x1y1";
        varianceSeriesIndex++;
      }
    }
  }

  if (!variancePlot.dataFileInfo.empty()) {
    variancePlot.yMin = 0.0;
    variancePlot.yMax = std::max(maxVarianceY * 1.1, 1e-12);
  }

  std::vector<std::string> commands;
  commands.push_back(BuildGnuplotCommand(expectationPlot));
  if (!variancePlot.dataFileInfo.empty()) {
    commands.push_back(BuildGnuplotCommand(variancePlot));
  }
  return commands;
}

std::unordered_map<std::size_t, double> BuildVarianceByFaultCountFromCollatedData(
    const std::vector<std::vector<double>>& collatedSeries) {
  std::unordered_map<std::size_t, double> varianceByFaultCount;
  if (collatedSeries.size() < 3) {
    return varianceByFaultCount;
  }
  const auto pointCount = std::min(collatedSeries[0].size(), collatedSeries[2].size());
  for (std::size_t i = 0; i < pointCount; ++i) {
    const auto roundedFaultCount = std::llround(collatedSeries[0][i]);
    if (roundedFaultCount >= 0) {
      const std::size_t faultCount = roundedFaultCount;
      varianceByFaultCount[faultCount] = collatedSeries[2][i];
    }
  }
  return varianceByFaultCount;
}

bool IsZeroVarianceStratum(
    std::size_t faultCount,
    const std::unordered_map<std::size_t, double>& varianceByFaultCount,
    double zeroVarianceTolerance) {
  const auto varianceIt = varianceByFaultCount.find(faultCount);
  if (varianceIt == varianceByFaultCount.end()) {
    return false;
  }
  return varianceIt->second <= zeroVarianceTolerance;
}

std::vector<std::vector<double>> SortProbabilitySeriesByFaultCount(
    const std::vector<std::vector<double>>& probabilitySeries) {
  if (probabilitySeries.size() < 2 || probabilitySeries[0].empty()) {
    return probabilitySeries;
  }
  const auto& probabilityX = probabilitySeries[0];
  const auto& probabilityY = probabilitySeries[1];
  std::map<std::size_t, double> massByFaultCount;
  for (std::size_t i = 0; i < probabilityX.size() && i < probabilityY.size(); ++i) {
    const auto roundedFaultCount = std::llround(probabilityX[i]);
    if (roundedFaultCount >= 0) {
      const std::size_t faultCount = roundedFaultCount;
      massByFaultCount[faultCount] += probabilityY[i];
    }
  }
  std::vector<double> sortedX;
  std::vector<double> sortedY;
  sortedX.reserve(massByFaultCount.size());
  sortedY.reserve(massByFaultCount.size());
  for (const auto& [faultCount, probability] : massByFaultCount) {
    sortedX.push_back(faultCount);
    sortedY.push_back(probability);
  }
  return {sortedX, sortedY};
}

std::vector<std::vector<double>> FilterProbabilitySeriesToXRange(
    const std::vector<std::vector<double>>& probabilitySeries,
    double xMin,
    double xMax) {
  const auto sortedSeries = SortProbabilitySeriesByFaultCount(probabilitySeries);
  if (sortedSeries.size() < 2 || sortedSeries[0].empty()) {
    return sortedSeries;
  }
  const int minFaultCount = std::ceil(xMin + 0.5 - 1e-9);
  const int maxFaultCount = std::floor(xMax - 0.5 + 1e-9);
  if (minFaultCount > maxFaultCount) {
    return {};
  }
  const auto& probabilityX = sortedSeries[0];
  const auto& probabilityY = sortedSeries[1];
  std::vector<double> filteredX;
  std::vector<double> filteredY;
  for (std::size_t i = 0; i < probabilityX.size() && i < probabilityY.size(); ++i) {
    const int faultCount = std::llround(probabilityX[i]);
    if (faultCount < minFaultCount || faultCount > maxFaultCount || probabilityY[i] <= 0.0) {
      continue;
    }
    filteredX.push_back(faultCount);
    filteredY.push_back(probabilityY[i]);
  }
  return {filteredX, filteredY};
}

std::vector<std::vector<double>> FilterCollatedSeriesToFaultCountRange(
    const std::vector<std::vector<double>>& collatedSeries,
    double xMin,
    double xMax) {
  if (collatedSeries.empty() || collatedSeries[0].empty()) {
    return collatedSeries;
  }
  const int minFaultCount = std::ceil(xMin + 0.5 - 1e-9);
  const int maxFaultCount = std::floor(xMax - 0.5 + 1e-9);
  if (minFaultCount > maxFaultCount) {
    return {};
  }
  const auto& faultCountColumn = collatedSeries[0];
  std::vector<std::size_t> keptRowIndices;
  keptRowIndices.reserve(faultCountColumn.size());
  for (std::size_t rowIndex = 0; rowIndex < faultCountColumn.size(); ++rowIndex) {
    const int faultCount = std::llround(faultCountColumn[rowIndex]);
    if (faultCount >= minFaultCount && faultCount <= maxFaultCount) {
      keptRowIndices.push_back(rowIndex);
    }
  }
  std::vector<std::vector<double>> filteredSeries(collatedSeries.size());
  for (std::size_t columnIndex = 0; columnIndex < collatedSeries.size(); ++columnIndex) {
    filteredSeries[columnIndex].reserve(keptRowIndices.size());
    for (const std::size_t rowIndex : keptRowIndices) {
      if (rowIndex < collatedSeries[columnIndex].size()) {
        filteredSeries[columnIndex].push_back(collatedSeries[columnIndex][rowIndex]);
      }
    }
  }
  return filteredSeries;
}

std::pair<double, double> ProbabilitySeriesFullBounds(
    const std::vector<std::vector<double>>& probabilitySeries) {
  if (probabilitySeries.size() < 2 || probabilitySeries[0].empty()) {
    return {0.0, 0.0};
  }
  const auto& probabilityX = probabilitySeries[0];
  const double fullMin = *std::min_element(probabilityX.begin(), probabilityX.end()) - 0.5;
  const double fullMax = *std::max_element(probabilityX.begin(), probabilityX.end()) + 0.5;
  return {fullMin, fullMax};
}

std::vector<std::pair<std::size_t, double>> CollectNonExcludedProbabilityMass(
    const std::vector<std::vector<double>>& probabilitySeries,
    const std::unordered_map<std::size_t, double>& varianceByFaultCount,
    const std::unordered_map<std::size_t, double>& expectationByFaultCount,
    double zeroVarianceTolerance,
    double& excludedMassOut) {
  excludedMassOut = 0.0;
  std::vector<std::pair<std::size_t, double>> eligibleMassByFaultCount;
  if (probabilitySeries.size() < 2) {
    return eligibleMassByFaultCount;
  }
  const auto anchorExpectationIt = expectationByFaultCount.find(0);
  const bool hasAnchorExpectation = anchorExpectationIt != expectationByFaultCount.end();
  const auto& probabilityX = probabilitySeries[0];
  const auto& probabilityY = probabilitySeries[1];
  for (std::size_t i = 0; i < probabilityX.size() && i < probabilityY.size(); ++i) {
    const auto roundedFaultCount = std::llround(probabilityX[i]);
    if (roundedFaultCount < 0) {
      continue;
    }
    const std::size_t faultCount = roundedFaultCount;
    const double probability = probabilityY[i];
    if (probability <= 0.0) {
      continue;
    }
    bool isIdealStratum = faultCount == 0;
    if (!isIdealStratum && hasAnchorExpectation) {
      const auto expectationIt = expectationByFaultCount.find(faultCount);
      if (expectationIt != expectationByFaultCount.end() &&
          std::abs(expectationIt->second - anchorExpectationIt->second) <= zeroVarianceTolerance) {
        isIdealStratum = true;
      }
    }
    if (!isIdealStratum &&
        IsZeroVarianceStratum(faultCount, varianceByFaultCount, zeroVarianceTolerance)) {
      isIdealStratum = true;
    }
    if (isIdealStratum) {
      excludedMassOut += probability;
    } else {
      eligibleMassByFaultCount.emplace_back(faultCount, probability);
    }
  }
  return eligibleMassByFaultCount;
}

bool ApproximatelyEqual(
    double lhs,
    double rhs) {
  const double scale = std::max({1.0, std::abs(lhs), std::abs(rhs)});
  return std::abs(lhs - rhs) <= scale * 1e-10;
}

bool InRange(
    double value,
    double axisMin,
    double axisMax) {
  const double tolerance = std::max({1.0, std::abs(axisMin), std::abs(axisMax)}) * 1e-10;
  return value >= axisMin - tolerance && value <= axisMax + tolerance;
}

std::string FormatGnuplotValue(
    double value) {
  std::ostringstream stream;
  stream << std::setprecision(12) << value;
  return stream.str();
}

std::string FormatTicLabel(
    double value,
    const std::string& labelFormat) {
  const std::string format = labelFormat.empty() ? "%g" : labelFormat;
  char buffer[128];
  const int written = std::snprintf(buffer, sizeof(buffer), format.c_str(), value);
  if (written < 0) {
    return FormatGnuplotValue(value);
  }
  constexpr int bufferCapacity = sizeof(buffer);
  if (written < bufferCapacity) {
    return std::string(buffer);
  }

  std::vector<char> largeBuffer(written + 1);
  std::snprintf(largeBuffer.data(), largeBuffer.size(), format.c_str(), value);
  return std::string(largeBuffer.data());
}

void AddLogTic(
    std::vector<LogTic>& tics,
    double value,
    const std::string& label,
    int level,
    double axisMin,
    double axisMax) {
  if (!std::isfinite(value) || !InRange(value, axisMin, axisMax)) {
    return;
  }
  for (auto& tic : tics) {
    if (!ApproximatelyEqual(tic.value, value)) {
      continue;
    }
    if (tic.label.empty() && !label.empty()) {
      tic.label = label;
    }
    tic.level = std::min(tic.level, level);
    return;
  }
  tics.push_back({value, label, level});
}
