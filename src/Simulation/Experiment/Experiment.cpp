////////////////////////////////////////////////////////////
/// @file Experiment.cpp
/// @brief Implementation of the Experiment class for configured circuit experiments.
///
/// Implements batch execution, persistence, convergence checks, adaptive fault-count selection,
/// reference-data import, and fitted uncertainty propagation for configured circuits.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <alglib/optimization.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <execution>
#include <filesystem>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>

Experiment::Experiment(
    const std::string& circuitName,
    const std::string& noiseScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& physicalMetric,
    const std::string& encodingScheme,
    const std::vector<std::string>& decoderNames,
    const std::string& simulatorIdentifier,
    const bool quickSimulation,
    const bool useRejectionSampling,
    const double minimumRejectionAcceptance,
    const bool interpolateFaultCounts,
    const bool useFaultCountRange,
    const std::size_t minFaultCount,
    const std::size_t maxFaultCount,
    const double confidenceLevel,
    NoisePlacement noisePlacement,
    const double decompositionApproximationTolerance)
    : circuit(circuitName, noiseScheme, noiseRange, physicalMetric, encodingScheme, decoderNames, simulatorIdentifier, quickSimulation, noisePlacement, decompositionApproximationTolerance),
      simulatorIdentifier(simulatorIdentifier),
      encodingScheme(encodingScheme),
      noiseScheme(noiseScheme),
      physicalMetric(physicalMetric),
      useRejectionSampling(useRejectionSampling),
      minimumRejectionAcceptance(minimumRejectionAcceptance),
      interpolateFaultCounts(interpolateFaultCounts),
      useFaultCountRange(useFaultCountRange),
      minFaultCount(minFaultCount),
      maxFaultCount(maxFaultCount),
      confidenceLevel(confidenceLevel) {}

void Experiment::Run(
    std::size_t batchSize,
    bool parallel) {
  if (batchSize == 0) {
    throw std::invalid_argument("Experiment::Run: batchSize must be positive.");
  }

  std::size_t workerLimit = std::thread::hardware_concurrency();
  if (workerLimit == 0) {
    workerLimit = 1;
  }
  if (workerLimit > 1) {
    --workerLimit;
  }

  std::size_t threadCount = 1;
  if (parallel) {
    threadCount = workerLimit;
    if (threadCount > batchSize) {
      threadCount = batchSize;
    }
  }

  if (workers.size() != threadCount) {
    workers.assign(threadCount, circuit);
  }

  std::vector<std::size_t> taskPerThread(threadCount);
  const std::size_t baseTasks = batchSize / threadCount;
  const std::size_t extraTaskCount = batchSize % threadCount;
  for (std::size_t workerIndex = 0; workerIndex < threadCount; ++workerIndex) {
    taskPerThread[workerIndex] = baseTasks + (workerIndex < extraTaskCount ? 1 : 0);
  }

  std::vector<std::vector<EncodingRunResult>> partialResults(threadCount);
  const std::string& runSimulatorIdentifier = GetSimulatorIdentifier();

  std::vector<std::size_t> workerIndices(threadCount);
  std::iota(workerIndices.begin(), workerIndices.end(), std::size_t{0});

  auto RunTrialsOnWorker = [parallel, &runSimulatorIdentifier](Circuit& worker, std::size_t numTasks) {
    std::vector<EncodingRunResult> threadResults(numTasks);
    for (std::size_t task = 0; task < numTasks; ++task) {
      try {
        const int maxRetries = 100;
        int retryCount = 0;
        while (retryCount < maxRetries) {
          try {
            threadResults[task] = worker().Run(runSimulatorIdentifier);
            break;
          } catch (const std::exception& e) {
            retryCount++;
            if (!parallel) {
              LOGGING = Logging::VERBOSE;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100 * retryCount));
            std::cerr << "Error while running experiment: " << e.what() << " (Attempt " << retryCount << " of " << maxRetries << ")" << std::endl;
            if (retryCount == maxRetries) {
              throw std::runtime_error("Max retries reached while running an experiment.");
            }
          }
        }
      } catch (const std::exception& e) {
        std::cerr << "\nError during execution: " << e.what() << ". Skipping this run." << std::endl;
      }
    }
    return threadResults;
  };

  if (parallel) {
    std::transform(
        std::execution::par_unseq,
        workerIndices.begin(),
        workerIndices.end(),
        partialResults.begin(),
        [&](std::size_t workerIndex) {
          return RunTrialsOnWorker(workers[workerIndex], taskPerThread[workerIndex]);
        });
  } else {
    std::transform(
        std::execution::seq,
        workerIndices.begin(),
        workerIndices.end(),
        partialResults.begin(),
        [&](std::size_t workerIndex) {
          return RunTrialsOnWorker(workers[workerIndex], taskPerThread[workerIndex]);
        });
  }

  batchData.clear();
  batchRejectedConfigurations.clear();
  for (auto& threadResults : partialResults) {
    for (auto& runResult : threadResults) {
      for (auto& [decoder, circuitData] : runResult.acceptedTrials) {
        for (auto& [circuitConfig, trialData] : circuitData) {
          batchData[decoder][circuitConfig].push_back(std::move(trialData));
        }
      }
      for (auto& [decoder, circuitData] : runResult.rejectedConfigurations) {
        for (auto& [circuitConfig, configurations] : circuitData) {
          auto& destination = batchRejectedConfigurations[decoder][circuitConfig];
          if (destination.empty()) {
            destination = std::move(configurations);
          } else {
            destination.insert(
                destination.end(),
                std::make_move_iterator(configurations.begin()),
                std::make_move_iterator(configurations.end()));
          }
        }
      }
    }
  }
}

void Experiment::Export() {
  auto [noiseParameter, faultCount] = circuit().noise.localization().GetNoiseParameter();
  const bool storesRejectedConfigurations =
      Encoding::CheckRejectionSupport(encodingScheme);

  for (auto& [decoder, decoderData] : batchData) {
    for (auto& [circuitConfig, batchTrialData] : decoderData) {
      std::filesystem::path exportPath =
          DATA_PATH / GetExperimentPath(
              circuitConfig,
              encodingScheme,
              noiseScheme,
              physicalMetric,
              GetSimulatorIdentifier(),
              decoder,
              GetNoisePlacement(),
              circuit().noise.GetDecompositionApproximationTolerance()) /
          ToScientificString(noiseParameter);
      if (ShouldInvalidateDataCache("Data", "")) {
        ClearCachePath(exportPath);
      }
      std::filesystem::create_directories(exportPath);
      circuit().encoding().SaveReplaySetup(exportPath.parent_path() / "ReplaySetup");

      std::filesystem::path dataFilePath = exportPath / TrialStorageFile(GetSimulatorIdentifier(), faultCount, "data.bin.zst");
      const std::filesystem::path rejectedDataFilePath =
          exportPath /
          TrialStorageFile(GetSimulatorIdentifier(), faultCount, "rejected_configurations.bin.zst");
      const bool dataFileExisted = std::filesystem::exists(dataFilePath);
      const bool rejectedDataFileExisted = std::filesystem::exists(rejectedDataFilePath);
      const std::uintmax_t originalDataSize = dataFileExisted
          ? std::filesystem::file_size(dataFilePath)
          : 0;
      const std::uintmax_t originalRejectedDataSize = rejectedDataFileExisted
          ? std::filesystem::file_size(rejectedDataFilePath)
          : 0;
      std::filesystem::create_directories(dataFilePath.parent_path());
      std::ofstream fout(dataFilePath, std::ios::binary | std::ios::app);
      if (!fout.is_open()) {
        std::cerr << "Experiment::Export - Error opening file: " << dataFilePath << "\n";
        continue;
      }
      std::ofstream rejectedOut;
      if (storesRejectedConfigurations) {
        rejectedOut.open(rejectedDataFilePath, std::ios::binary | std::ios::app);
        if (!rejectedOut.is_open()) {
          fout.close();
          if (dataFileExisted) {
            std::filesystem::resize_file(dataFilePath, originalDataSize);
          } else {
            std::filesystem::remove(dataFilePath);
          }
          throw std::runtime_error(
              "Experiment::Export - Error opening file: " +
              rejectedDataFilePath.string());
        }
      }

      ExperimentStats statisticsAccumulator;
      try {
        std::erase_if(
            batchTrialData,
            [](const TrialData& trialData) {
              return trialData.trialWeight == 0.0;
            });
        for (const auto& trialData : batchTrialData) {
          AccumulateExperimentStats(
              statisticsAccumulator,
              trialData.trialWeight,
              trialData.trialExpectation,
              trialData.GetNumConfigs(),
              storesRejectedConfigurations ? 1.0 : 0.0);
        }
        if (!batchTrialData.empty()) {
          WriteCompressedTrialDataBatch(fout, batchTrialData);
        }

        if (storesRejectedConfigurations) {
          const auto decoderIt = batchRejectedConfigurations.find(decoder);
          if (decoderIt != batchRejectedConfigurations.end()) {
            const auto circuitIt = decoderIt->second.find(circuitConfig);
            if (circuitIt != decoderIt->second.end()) {
              if (!circuitIt->second.empty()) {
                WriteCompressedRejectedConfigurationBatch(
                    rejectedOut,
                    circuitIt->second);
              }
              statisticsAccumulator.totalConfigurationAttempts += circuitIt->second.size();
            }
          }
        }
        if (!fout || (storesRejectedConfigurations && !rejectedOut)) {
          throw std::runtime_error(
              "Experiment::Export: failed while appending trial data.");
        }
      } catch (...) {
        fout.close();
        rejectedOut.close();
        if (dataFileExisted) {
          std::filesystem::resize_file(dataFilePath, originalDataSize);
        } else {
          std::filesystem::remove(dataFilePath);
        }
        if (storesRejectedConfigurations) {
          if (rejectedDataFileExisted) {
            std::filesystem::resize_file(
                rejectedDataFilePath,
                originalRejectedDataSize);
          } else {
            std::filesystem::remove(rejectedDataFilePath);
          }
        }
        throw;
      }
      fout.close();
      rejectedOut.close();

      batchStatistics[decoder][circuitConfig].push_back(statisticsAccumulator);

      std::filesystem::path statsFilePath = exportPath / TrialStorageFile(GetSimulatorIdentifier(), faultCount, "cumulative_stats.bin");
      WriteExperimentStatsToFile(statsFilePath, SumExperimentStats(batchStatistics.at(decoder).at(circuitConfig)));
    }
  }
  batchRejectedConfigurations.clear();
}

std::pair<bool, ProgressStats> Experiment::Converged(
    double convergenceThreshold,
    double confidenceLevel,
    const std::vector<std::string>& estimators) {
  ProgressStats progressStats;
  constexpr double pendingStatus = 0.0;
  constexpr double convergedStatus = 1.0;
  constexpr double stableStatus = 2.0;
  constexpr double stalledStatus = 3.0;
  bool allStrataConverged = true;
  const bool commitProbeBatch = (convergenceThreshold == 0.0);

  const bool useIS = std::find(estimators.begin(), estimators.end(), "IS") != estimators.end();
  const bool useNIS = std::find(estimators.begin(), estimators.end(), "NIS") != estimators.end();
  const bool useRIS = std::find(estimators.begin(), estimators.end(), "RIS") != estimators.end();
  if (!useIS && !useNIS && !useRIS) {
    throw std::invalid_argument("Experiment::Converged - No estimators enabled.");
  }

  const auto RelativeCiAgainstMeanAndComplement = [](double mean, double lowerCI, double upperCI) {
    const double CiHalfWidth = std::max(std::fabs(mean - lowerCI), std::fabs(upperCI - mean));
    const double denominator = std::max(
        std::min(std::fabs(mean), std::fabs(1.0 - mean)),
        CONVERGENCE_RELATIVE_FLOOR);
    return CiHalfWidth / denominator;
  };
  const auto CiHalfWidth = [](double mean, double lowerCI, double upperCI) {
    return std::max(std::fabs(mean - lowerCI), std::fabs(upperCI - mean));
  };

  const auto CombineStatus = [pendingStatus, convergedStatus, stableStatus, stalledStatus](
      double currentStatus,
      double nextStatus) {
    if (currentStatus == pendingStatus || nextStatus == pendingStatus) {
      return pendingStatus;
    }
    if (currentStatus == stalledStatus || nextStatus == stalledStatus) {
      return stalledStatus;
    }
    if (currentStatus == stableStatus || nextStatus == stableStatus) {
      return stableStatus;
    }
    return convergedStatus;
  };

  const auto EstimatorStratumStatus = [convergenceThreshold,
                                          RelativeCiAgainstMeanAndComplement,
                                          CiHalfWidth,
                                          pendingStatus,
                                          convergedStatus,
                                          stableStatus,
                                          stalledStatus](
      double mean,
      double variance,
      double lowerCI,
      double upperCI,
      bool hasPreviousBatch,
      double previousMean,
      double previousVariance) {
    const bool relativeCIConverged =
        RelativeCiAgainstMeanAndComplement(mean, lowerCI, upperCI) <= convergenceThreshold;
    const bool absoluteCIConverged =
        CiHalfWidth(mean, lowerCI, upperCI) <= ABSOLUTE_CI_NEAR_ZERO_CEILING;

    const bool unphysicalMean = mean < 0.0 || mean > 1.0;
    const bool highVariance = variance > VARIANCE_GIVE_UP_CEILING;
    const bool preferBatchFallbackOnly = unphysicalMean && highVariance;
    if (!preferBatchFallbackOnly && (relativeCIConverged || absoluteCIConverged)) {
      return convergedStatus;
    }

    if (!hasPreviousBatch) {
      return pendingStatus;
    }

    const bool previousHighVariance = previousVariance > VARIANCE_GIVE_UP_CEILING;
    const bool varianceIncreasing = variance > previousVariance;
    if (preferBatchFallbackOnly && previousHighVariance && varianceIncreasing) {
      return stalledStatus;
    }

    const double meanReference = std::max(std::fabs(previousMean), CONVERGENCE_RELATIVE_FLOOR);
    const double varianceReference = std::max(std::fabs(previousVariance), CONVERGENCE_RELATIVE_FLOOR);
    const double batchMeanChange = std::fabs(mean - previousMean) / meanReference;
    const double batchVarianceChange = std::fabs(variance - previousVariance) / varianceReference;
    if (batchMeanChange <= convergenceThreshold && batchVarianceChange <= convergenceThreshold) {
      return stableStatus;
    }
    return pendingStatus;
  };

  auto [noiseParameter, faultCount] = circuit().noise.localization().GetNoiseParameter();
  (void)(noiseParameter);
  const double trialWeightDenormalization = GetTrialWeightDenormalizationFactor(faultCount);

  std::unordered_map<std::string, std::unordered_map<std::string, std::unordered_map<std::string, std::tuple<double, double>>>> estimatorDecoderCircuitStats;
  bool evaluatedStratum = false;
  for (const auto& decoder : circuit().decoding.GetDecoderIdentifiers(true)) {
    if (!batchStatistics.contains(decoder)) {
      continue;
    }

    for (auto& [circuitConfig, statistics] : batchStatistics.at(decoder)) {
      evaluatedStratum = true;
      auto& stratumProgressStats = progressStats[decoder][circuitConfig];
      if (statistics.empty()) {
        stratumProgressStats["Status"] = pendingStatus;
        allStrataConverged = false;
        continue;
      }

      const auto packedStatTotals = SumExperimentStats(statistics);
      const double totalWeightSum = packedStatTotals.totalWeightSum;
      const double totalSqrWeightSum = packedStatTotals.totalSqrWeightSum;
      const double totalWeightExpectSum = packedStatTotals.totalWeightExpectSum;
      const double totalSqrWeightExpectSum = packedStatTotals.totalSqrWeightExpectSum;
      const double totalSqrWeightSqrExpectSum = packedStatTotals.totalSqrWeightSqrExpectSum;
      const double totalNumTrials = packedStatTotals.totalNumTrials;
      const double totalExpectationSum = packedStatTotals.totalExpectationSum;
      const bool hasPreviousBatch = (statistics.size() >= 2);
      if (totalNumTrials > 0.0) {
        const double meanExpectation = totalExpectationSum / totalNumTrials;
        stratumProgressStats["Unweighted Expectation"] = meanExpectation;
      }

      double previousMeanNIS = 0.0;
      double previousVarianceNIS = 0.0;
      double previousMeanIS = 0.0;
      double previousVarianceIS = 0.0;
      double previousMeanRIS = 0.0;
      double previousVarianceRIS = 0.0;
      if (hasPreviousBatch) {
        const ExperimentStats& previousTotals = statistics.front();
        const double prevWeightSum = previousTotals.totalWeightSum;
        const double prevSqrWeightSum = previousTotals.totalSqrWeightSum;
        const double prevWeightExpectSum = previousTotals.totalWeightExpectSum;
        const double prevSqrWeightExpectSum = previousTotals.totalSqrWeightExpectSum;
        const double prevSqrWeightSqrExpectSum = previousTotals.totalSqrWeightSqrExpectSum;
        const double prevNumTrials = previousTotals.totalNumTrials;
        if (useNIS && prevWeightSum != 0.0) {
          std::tie(previousMeanNIS, previousVarianceNIS, std::ignore, std::ignore) = ComputeNISEstimators(
              prevWeightSum,
              prevWeightExpectSum,
              prevSqrWeightExpectSum,
              prevSqrWeightSqrExpectSum,
              prevSqrWeightSum,
              confidenceLevel);
        }
        if (useIS && prevNumTrials > 0.0) {
          std::tie(previousMeanIS, previousVarianceIS, std::ignore, std::ignore) = ComputeMinimumVarianceISEstimators(
              trialWeightDenormalization,
              prevWeightSum,
              prevSqrWeightSum,
              prevWeightExpectSum,
              prevSqrWeightExpectSum,
              prevSqrWeightSqrExpectSum,
              prevNumTrials,
              confidenceLevel);
        }
        if (useRIS && prevNumTrials > 0.0) {
          std::tie(previousMeanRIS, previousVarianceRIS, std::ignore, std::ignore) = ComputeRegressionISEstimators(
              trialWeightDenormalization,
              prevWeightSum,
              prevSqrWeightSum,
              prevWeightExpectSum,
              prevSqrWeightExpectSum,
              prevSqrWeightSqrExpectSum,
              prevNumTrials,
              confidenceLevel);
        }
      }

      bool stratumConverged = true;
      double stratumStatus = convergedStatus;
      bool hasEstimatorStatus = false;

      if (useNIS) {
        if (totalWeightSum == 0.0) {
          stratumStatus = hasEstimatorStatus
              ? CombineStatus(stratumStatus, pendingStatus)
              : pendingStatus;
          hasEstimatorStatus = true;
          if (!commitProbeBatch) {
            stratumConverged = false;
          }
        } else {
          const auto [meanNIS, varianceNIS, lowerCINIS, upperCINIS] = ComputeNISEstimators(
              totalWeightSum,
              totalWeightExpectSum,
              totalSqrWeightExpectSum,
              totalSqrWeightSqrExpectSum,
              totalSqrWeightSum,
              confidenceLevel);
          const double relativeCiNIS = RelativeCiAgainstMeanAndComplement(meanNIS, lowerCINIS, upperCINIS);
          stratumProgressStats["Mean NIS"] = meanNIS;
          stratumProgressStats["1 - Mean NIS"] = 1.0 - meanNIS;
          stratumProgressStats["CI NIS"] = CiHalfWidth(meanNIS, lowerCINIS, upperCINIS);
          stratumProgressStats["Relative CI NIS"] = relativeCiNIS;
          const double nisStatus = EstimatorStratumStatus(
              meanNIS,
              varianceNIS,
              lowerCINIS,
              upperCINIS,
              hasPreviousBatch,
              previousMeanNIS,
              previousVarianceNIS);
          stratumStatus = hasEstimatorStatus ? CombineStatus(stratumStatus, nisStatus) : nisStatus;
          hasEstimatorStatus = true;
          if (!commitProbeBatch && nisStatus == pendingStatus) {
            stratumConverged = false;
          }
          estimatorDecoderCircuitStats["NIS"][decoder][circuitConfig] =
              std::make_tuple(meanNIS, varianceNIS);
        }
      }

      if (useIS) {
        if (totalNumTrials <= 0.0) {
          stratumStatus = hasEstimatorStatus
              ? CombineStatus(stratumStatus, pendingStatus)
              : pendingStatus;
          hasEstimatorStatus = true;
          if (!commitProbeBatch) {
            stratumConverged = false;
          }
        } else {
          const auto [meanIS, varianceIS, lowerCIIS, upperCIIS] = ComputeMinimumVarianceISEstimators(
              trialWeightDenormalization,
              totalWeightSum,
              totalSqrWeightSum,
              totalWeightExpectSum,
              totalSqrWeightExpectSum,
              totalSqrWeightSqrExpectSum,
              totalNumTrials,
              confidenceLevel);
          const double relativeCiIS = RelativeCiAgainstMeanAndComplement(meanIS, lowerCIIS, upperCIIS);
          stratumProgressStats["Mean IS"] = meanIS;
          stratumProgressStats["1 - Mean IS"] = 1.0 - meanIS;
          stratumProgressStats["CI IS"] = CiHalfWidth(meanIS, lowerCIIS, upperCIIS);
          stratumProgressStats["Relative CI IS"] = relativeCiIS;
          const double isStatus = EstimatorStratumStatus(
              meanIS,
              varianceIS,
              lowerCIIS,
              upperCIIS,
              hasPreviousBatch,
              previousMeanIS,
              previousVarianceIS);
          stratumStatus = hasEstimatorStatus ? CombineStatus(stratumStatus, isStatus) : isStatus;
          hasEstimatorStatus = true;
          if (!commitProbeBatch && isStatus == pendingStatus) {
            stratumConverged = false;
          }
          estimatorDecoderCircuitStats["IS"][decoder][circuitConfig] =
              std::make_tuple(meanIS, varianceIS);
        }
      }

      if (useRIS) {
        if (totalNumTrials <= 0.0) {
          stratumStatus = hasEstimatorStatus
              ? CombineStatus(stratumStatus, pendingStatus)
              : pendingStatus;
          hasEstimatorStatus = true;
          if (!commitProbeBatch) {
            stratumConverged = false;
          }
        } else {
          const auto [meanRIS, varianceRIS, lowerCIRIS, upperCIRIS] = ComputeRegressionISEstimators(
              trialWeightDenormalization,
              totalWeightSum,
              totalSqrWeightSum,
              totalWeightExpectSum,
              totalSqrWeightExpectSum,
              totalSqrWeightSqrExpectSum,
              totalNumTrials,
              confidenceLevel);
          const double relativeCiRIS = RelativeCiAgainstMeanAndComplement(
              meanRIS, lowerCIRIS, upperCIRIS);
          stratumProgressStats["Mean RIS"] = meanRIS;
          stratumProgressStats["1 - Mean RIS"] = 1.0 - meanRIS;
          stratumProgressStats["CI RIS"] = CiHalfWidth(meanRIS, lowerCIRIS, upperCIRIS);
          stratumProgressStats["Relative CI RIS"] = relativeCiRIS;
          const double risStatus = EstimatorStratumStatus(
              meanRIS,
              varianceRIS,
              lowerCIRIS,
              upperCIRIS,
              hasPreviousBatch,
              previousMeanRIS,
              previousVarianceRIS);
          stratumStatus = hasEstimatorStatus ? CombineStatus(stratumStatus, risStatus) : risStatus;
          hasEstimatorStatus = true;
          if (!commitProbeBatch && risStatus == pendingStatus) {
            stratumConverged = false;
          }
          estimatorDecoderCircuitStats["RIS"][decoder][circuitConfig] =
              std::make_tuple(meanRIS, varianceRIS);
        }
      }

      if (commitProbeBatch && stratumStatus == pendingStatus) {
        stratumStatus = convergedStatus;
      }
      stratumProgressStats["Status"] = stratumStatus;

      if (!stratumConverged) {
        allStrataConverged = false;
      }

      batchStatistics.at(decoder).at(circuitConfig).clear();
      batchStatistics.at(decoder).at(circuitConfig).push_back(packedStatTotals);
    }
  }

  if (!evaluatedStratum) {
    allStrataConverged = false;
  }

  if (allStrataConverged || commitProbeBatch) {
    for (const auto& [estimator, decoderStats] : estimatorDecoderCircuitStats) {
      for (const auto& [decoderName, circuitStats] : decoderStats) {
        for (const auto& [circuitConfig, statistics] : circuitStats) {
          convergedFaultCountResults[estimator][decoderName][circuitConfig][faultCount] =
              statistics;
        }
      }
    }

    if (interpolateFaultCounts && faultCount == adaptiveHighK &&
        !maxEndpointProbeCompleted) {
      RecordMaxFaultEndpointStratum(faultCount, estimators, confidenceLevel, convergenceThreshold);
    }
  }

  return {allStrataConverged || commitProbeBatch, progressStats};
}

double Experiment::ComputeFaultProbabilityScalingExponent(
    const std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>>&
        projectedFaultDistributions) const {
  std::vector<double> logChannelInfidelities;
  std::vector<double> logExpectedFaultCounts;
  std::vector<double> laneWeights;
  logChannelInfidelities.reserve(projectedFaultDistributions.size());
  logExpectedFaultCounts.reserve(projectedFaultDistributions.size());
  laneWeights.reserve(projectedFaultDistributions.size());

  for (const auto& [channelInfidelity, faultDistribution] : projectedFaultDistributions) {
    if (!(channelInfidelity > 0.0)) {
      continue;
    }

    double expectedFaultCount = 0.0;
    for (const auto& [faultCount, probability] : faultDistribution) {
      expectedFaultCount += faultCount * probability;
    }
    if (!(expectedFaultCount > 0.0)) {
      continue;
    }

    const double laneWeight = std::exp(-expectedFaultCount);
    logChannelInfidelities.push_back(std::log(channelInfidelity));
    logExpectedFaultCounts.push_back(std::log(expectedFaultCount));
    laneWeights.push_back(laneWeight);
  }

  if (logChannelInfidelities.size() < 2) {
    return 0.0;
  }

  const double maximumLaneWeight =
      *std::max_element(laneWeights.begin(), laneWeights.end());
  if (!(maximumLaneWeight > 0.0)) {
    return 0.0;
  }
  for (double& laneWeight : laneWeights) {
    laneWeight /= maximumLaneWeight;
  }

  const double laneWeightSum = std::accumulate(laneWeights.begin(), laneWeights.end(), 0.0);
  if (!(laneWeightSum > 0.0)) {
    return 0.0;
  }

  double weightedLogChannelMean = 0.0;
  double weightedLogFaultMean = 0.0;
  for (std::size_t laneIndex = 0; laneIndex < laneWeights.size(); ++laneIndex) {
    weightedLogChannelMean += laneWeights[laneIndex] * logChannelInfidelities[laneIndex];
    weightedLogFaultMean += laneWeights[laneIndex] * logExpectedFaultCounts[laneIndex];
  }
  weightedLogChannelMean /= laneWeightSum;
  weightedLogFaultMean /= laneWeightSum;

  double weightedCovariance = 0.0;
  double weightedChannelVariance = 0.0;
  for (std::size_t laneIndex = 0; laneIndex < laneWeights.size(); ++laneIndex) {
    const double centeredChannel = logChannelInfidelities[laneIndex] - weightedLogChannelMean;
    const double centeredFaultCount = logExpectedFaultCounts[laneIndex] - weightedLogFaultMean;
    weightedCovariance += laneWeights[laneIndex] * centeredChannel * centeredFaultCount;
    weightedChannelVariance += laneWeights[laneIndex] * centeredChannel * centeredChannel;
  }

  if (!(weightedChannelVariance > std::numeric_limits<double>::epsilon())) {
    return 0.0;
  }

  const double scalingExponent = weightedCovariance / weightedChannelVariance;
  return (std::isfinite(scalingExponent) && (scalingExponent > 0.0)) ? scalingExponent : 0.0;
}

std::size_t Experiment::LogicalSuppressionOrder(
    const std::string& decoderIdentifier) const {
  const std::string canonicalDecoderIdentifier =
      Decoding::ConstructDecoderIdentifier(decoderIdentifier);
  if (!circuit().encoding().DecoderPreservesCodeDistance(canonicalDecoderIdentifier)) {
    return 0;
  }

  std::size_t logicalOrder = std::numeric_limits<std::size_t>::max();
  bool hasCorrectionCapacity = false;
  for (const auto& [errorType, distance] : circuit().encoding().GetCorrectionCapacities()) {
    (void)(errorType);
    if (distance == 0) {
      continue;
    }

    const std::size_t decoderLogicalOrder = (distance - 1U) / 2U + 1U;
    logicalOrder = std::min(logicalOrder, decoderLogicalOrder);
    hasCorrectionCapacity = true;
  }

  return hasCorrectionCapacity ? logicalOrder : 0;
}

std::size_t Experiment::IdealFaultCountUpperBound() const {
  if (!circuit().CheckQuickSimulation()) {
    return 0;
  }

  for (const auto& decoderIdentifier : circuit().decoding.GetDecoderIdentifiers()) {
    if (!circuit().encoding().DecoderPreservesCodeDistance(decoderIdentifier)) {
      return 0;
    }
  }

  const auto& correctionCapacities = circuit().encoding().GetCorrectionCapacities();
  std::size_t idealUpperBound = std::numeric_limits<std::size_t>::max();
  bool hasCorrectionCapacity = false;
  for (const auto& [errorType, distance] : correctionCapacities) {
    (void)(errorType);
    if (distance == 0) {
      continue;
    }
    const std::size_t correctableFaults = (distance - 1U) / 2U;
    idealUpperBound = std::min(idealUpperBound, correctableFaults);
    hasCorrectionCapacity = true;
  }

  return hasCorrectionCapacity ? idealUpperBound : 0;
}

std::size_t Experiment::MinimumNonIdealFaultCount() const {
  return IdealFaultCountUpperBound() + 1;
}

std::set<std::size_t> Experiment::GetRelevantFaultCounts(
    double noiseParameter) const {
  std::set<std::size_t> faultCounts;
  const std::size_t numFaultLocations = circuit().noise.localization().GetFaultLocationCount();
  if (numFaultLocations == 0) {
    return faultCounts;
  }

  if (useFaultCountRange && !interpolateFaultCounts) {
    const std::size_t rangeMin = circuit().CheckQuickSimulation()
        ? std::max(minFaultCount, MinimumNonIdealFaultCount())
        : minFaultCount;
    const std::size_t rangeMax = std::min(maxFaultCount, numFaultLocations);
    if (rangeMin > rangeMax) {
      throw std::invalid_argument(
          "Experiment::GetRelevantFaultCounts: MinFaultCount must be <= MaxFaultCount and within fault locations.");
    }
    for (std::size_t faultCount = rangeMin; faultCount <= rangeMax; ++faultCount) {
      faultCounts.insert(faultCount);
    }
  } else if (!interpolateFaultCounts) {
    const auto faultDistribution = GetFaultDistribution(noiseParameter);
    std::vector<std::pair<std::size_t, double>> sortedByMass = faultDistribution;
    std::sort(sortedByMass.begin(), sortedByMass.end(), [](const auto& left, const auto& right) {
      if (left.second == right.second) {
        return left.first < right.first;
      }
      return left.second > right.second;
    });
    double massCoverage = 0.0;
    const double massThreshold = std::clamp(confidenceLevel / 100.0, 0.0, 1.0);
    const std::size_t minimumNonIdealFaultCount = MinimumNonIdealFaultCount();
    double nonIdealMass = 0.0;
    for (const auto& [faultCount, probability] : sortedByMass) {
      if (faultCount >= minimumNonIdealFaultCount) {
        nonIdealMass += probability;
      }
    }
    if (!(nonIdealMass > 0.0)) {
      return faultCounts;
    }
    for (const auto& [faultCount, probability] : sortedByMass) {
      if (faultCount < minimumNonIdealFaultCount) {
        continue;
      }
      faultCounts.insert(faultCount);
      massCoverage += probability / nonIdealMass;
      if (massCoverage >= massThreshold) {
        break;
      }
    }
  } else {
    const std::size_t kHigh = useFaultCountRange
        ? std::min(maxFaultCount, numFaultLocations)
        : numFaultLocations;
    std::size_t kLow = useFaultCountRange
        ? std::max(std::max(std::size_t{1}, minFaultCount), MinimumNonIdealFaultCount())
        : MinimumNonIdealFaultCount();
    if (useFaultCountRange) {
      kLow = std::clamp(kLow, std::max(std::size_t{1}, minFaultCount), kHigh);
    } else {
      kLow = std::clamp(kLow, std::size_t{1}, kHigh);
    }
    adaptiveLowK = kLow;
    adaptiveHighK = kHigh;
    faultCounts.insert(kLow);
    faultCounts.insert(kHigh);
  }

  return faultCounts;
}

std::set<std::size_t> Experiment::GetFaultCountsWithDataOnDisk(
    const double referenceNoiseParameter,
    const std::string& decoderIdentifier) const {
  std::set<std::size_t> faultCounts;
  const std::string normalizedDecoderIdentifier = Decoding::ConstructDecoderIdentifier(decoderIdentifier);
  const auto experimentPaths = GetExperimentPaths();
  if (!experimentPaths.contains(normalizedDecoderIdentifier)) {
    return faultCounts;
  }

  const std::filesystem::path channelDir =
      DATA_PATH / experimentPaths.at(normalizedDecoderIdentifier) /
      ToScientificString(referenceNoiseParameter);
  if (!std::filesystem::exists(channelDir)) {
    return faultCounts;
  }

  if (GetSimulatorIdentifier() != "StabilizerState") {
    const auto file = channelDir / TrialStorageFile(GetSimulatorIdentifier(), 0, "data.bin.zst");
    if (std::filesystem::exists(file) && std::filesystem::file_size(file) > 0) faultCounts.insert(0);
    return faultCounts;
  }
  const std::size_t numFaultLocations = GetFaultLocationCount();
  constexpr const char kDataBinSuffix[] = "_data.bin.zst";
  constexpr std::size_t kDataBinSuffixLength = 13;

  for (const auto& entry : std::filesystem::directory_iterator(channelDir)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    const std::string filename = entry.path().filename().string();
    if (filename.size() <= kDataBinSuffixLength ||
        filename.compare(
            filename.size() - kDataBinSuffixLength,
            kDataBinSuffixLength,
            kDataBinSuffix) != 0) {
      continue;
    }
    const std::string prefix = filename.substr(0, filename.size() - kDataBinSuffixLength);
    if (prefix.empty()) {
      continue;
    }
    bool allDigits = true;
    for (const char character : prefix) {
      if (!std::isdigit(static_cast<unsigned char>(character))) {
        allDigits = false;
        break;
      }
    }
    if (!allDigits) {
      continue;
    }
    std::size_t faultCount = 0;
    try {
      faultCount = ParseSize(prefix, "Experiment fault-count data filename");
    } catch (...) {
      continue;
    }
    if (std::filesystem::file_size(entry.path()) == 0) {
      continue;
    }
    if (useFaultCountRange) {
      const std::size_t rangeMin = minFaultCount;
      const std::size_t rangeMax = std::min(maxFaultCount, numFaultLocations);
      if (faultCount < rangeMin || faultCount > rangeMax) {
        continue;
      }
    } else if (faultCount > numFaultLocations) {
      continue;
    }
    faultCounts.insert(faultCount);
  }

  return faultCounts;
}

std::tuple<
    std::map<std::int64_t, EstimatorStats>,
    std::vector<std::tuple<double, double>>,
    std::vector<std::vector<double>>>
Experiment::ModelData(
    const std::map<std::size_t, std::tuple<double, double>>& faultData,
    const double confidenceLevel,
    const std::string& circuitConfig,
    const std::string& decoderIdentifier,
    const std::vector<std::size_t>& faultCounts,
    std::vector<std::pair<std::size_t, double>> faultCountFitWeights,
    const std::pair<std::size_t, bool> explicitEndpointFaultCount,
    const std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>>&
        projectedFaultDistributions,
    const std::map<
        std::int64_t,
        std::vector<std::vector<std::pair<std::size_t, double>>>>&
        conditionalFaultDistributionSamplesByPhysicalMetric,
    const double convergenceThreshold,
    const std::optional<double> unweightedEndpointFidelity) const {
  const std::size_t shiftFaultCountLeft = IdealFaultCountUpperBound();
  const auto& circuitIdeals = circuit().GetIdealCircuitObservableExpectation();
  const auto idealIt = circuitIdeals.find(circuitConfig);
  const double asymptoteTop = idealIt != circuitIdeals.end()
      ? std::clamp(idealIt->second, 0.0, 1.0)
      : 1.0;
  std::unordered_map<std::size_t, double> rawFitWeightByFaultCount;
  for (const auto& [faultCount, weight] : faultCountFitWeights) {
    if (std::isfinite(weight) && weight > 0.0) {
      rawFitWeightByFaultCount[faultCount] += weight;
    }
  }

  const auto NormalizedFitWeight = [&](const std::map<std::size_t, std::tuple<double, double>>& sourceFaultData) {
    std::unordered_map<std::size_t, double> normalizedWeights;
    if (rawFitWeightByFaultCount.empty()) {
      return normalizedWeights;
    }

    double weightSum = 0.0;
    std::size_t positiveWeightRows = 0;
    for (const auto& [faultCount, stats] : sourceFaultData) {
      if (faultCount <= shiftFaultCountLeft) {
        continue;
      }
      const auto [mean, variance] = stats;
      if (mean < 0.0 || mean > 1.0 || variance < 0.0) {
        continue;
      }
      const auto weightIt = rawFitWeightByFaultCount.find(faultCount);
      if (weightIt == rawFitWeightByFaultCount.end() || !(weightIt->second > 0.0)) {
        continue;
      }
      weightSum += weightIt->second;
      positiveWeightRows++;
    }
    if (!(weightSum > 0.0) || positiveWeightRows == 0) {
      normalizedWeights.clear();
      return normalizedWeights;
    }

    const double normalization = positiveWeightRows / weightSum;
    for (const auto& [faultCount, rawWeight] : rawFitWeightByFaultCount) {
      normalizedWeights[faultCount] = rawWeight * normalization;
    }
    return normalizedWeights;
  };

  ////////////////////////////////////////////////////////////
  /// @brief Fitted shape, endpoint statistics, and weighted observations for one logistic curve.
  ////////////////////////////////////////////////////////////
  struct LogisticFitResult {
    ////////////////////////////////////////////////////////////
    /// @brief Right fidelity asymptote, set from the resolved or assumed endpoint.
    ////////////////////////////////////////////////////////////
    double asymptoteBottom = 1.0;
    ////////////////////////////////////////////////////////////
    /// @brief Fitted shift parameter of the logistic curve.
    ////////////////////////////////////////////////////////////
    double shiftB = 0.0;
    ////////////////////////////////////////////////////////////
    /// @brief Fitted positive scale parameter.
    ////////////////////////////////////////////////////////////
    double scaleC = 1.0;
    ////////////////////////////////////////////////////////////
    /// @brief Fitted positive steepness parameter.
    ////////////////////////////////////////////////////////////
    double steepnessG = 1.0;
    ////////////////////////////////////////////////////////////
    /// @brief Whether a right-endpoint fault count is available.
    ////////////////////////////////////////////////////////////
    bool hasEndpointAnchor = false;
    ////////////////////////////////////////////////////////////
    /// @brief Fault count identifying the right-endpoint observation.
    ////////////////////////////////////////////////////////////
    std::size_t endpointFaultCount = 0;
    ////////////////////////////////////////////////////////////
    /// @brief Resolved estimator fidelity or the assumed unweighted accepted-trial average.
    ////////////////////////////////////////////////////////////
    double endpointMean = 1.0;
    ////////////////////////////////////////////////////////////
    /// @brief Estimator variance retained for a resolved right-asymptote observation.
    ////////////////////////////////////////////////////////////
    double endpointVariance = 0.0;
    ////////////////////////////////////////////////////////////
    /// @brief Whether the endpoint is a fixed unweighted fallback rather than a resolved estimator.
    ////////////////////////////////////////////////////////////
    bool endpointAnchorAssumed = false;
    ////////////////////////////////////////////////////////////
    /// @brief Number of source rows above the correctable-fault shift, excluding the extra left anchor.
    ////////////////////////////////////////////////////////////
    std::size_t rowCount = 0;
    ////////////////////////////////////////////////////////////
    /// @brief Whether fitting was performed and ALGLIB returned coefficients.
    ////////////////////////////////////////////////////////////
    bool succeeded = false;
    ////////////////////////////////////////////////////////////
    /// @brief Whether a usable shape-parameter covariance was obtained.
    ////////////////////////////////////////////////////////////
    bool covarianceAvailable = false;
    ////////////////////////////////////////////////////////////
    /// @brief Covariance for shape parameters (shiftB, scaleC, steepnessG).
    ////////////////////////////////////////////////////////////
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    ////////////////////////////////////////////////////////////
    /// @brief ALGLIB fit diagnostics.
    ////////////////////////////////////////////////////////////
    alglib::lsfitreport report;
    ////////////////////////////////////////////////////////////
    /// @brief Fault counts of fitted source rows, in row order.
    ////////////////////////////////////////////////////////////
    std::vector<std::size_t> fittedFaultCounts;
    ////////////////////////////////////////////////////////////
    /// @brief Response values in fittedFaultCounts order; out-of-range means become zero-weight rows.
    ////////////////////////////////////////////////////////////
    std::vector<double> observedFidelities;
    ////////////////////////////////////////////////////////////
    /// @brief Squared least-squares weights for each fitted source row.
    ////////////////////////////////////////////////////////////
    std::vector<double> squaredResidualWeights;
    ////////////////////////////////////////////////////////////
    /// @brief Objective weight divided by positive estimator variance, otherwise zero.
    ////////////////////////////////////////////////////////////
    std::vector<double> informationWeights;
  };

  const auto FitLogisticModel =
      [&](std::map<std::size_t, std::tuple<double, double>> fitSourceFaultData,
          std::optional<bool> resolvedEndpoint = std::nullopt) {
        LogisticFitResult fit;
        fit.asymptoteBottom = asymptoteTop;
        const bool hasMaxSampledFaultCount = !fitSourceFaultData.empty();
        const std::size_t maxSampledFaultCount =
            hasMaxSampledFaultCount ? fitSourceFaultData.rbegin()->first : 0;
        const bool hasExplicitEndpoint = explicitEndpointFaultCount.second;
        const bool hasFitEndpointFaultCount = hasExplicitEndpoint || hasMaxSampledFaultCount;
        const std::size_t fitEndpointFaultCount =
            hasExplicitEndpoint ? explicitEndpointFaultCount.first : maxSampledFaultCount;
        if (hasFitEndpointFaultCount) {
          const auto endpointIt = fitSourceFaultData.find(fitEndpointFaultCount);
          const bool endpointWasObserved = endpointIt != fitSourceFaultData.end();
          const bool resolved = endpointWasObserved && resolvedEndpoint.value_or(
              IsResolvedFidelityEndpoint(
                  std::get<0>(endpointIt->second),
                  std::get<1>(endpointIt->second),
                  confidenceLevel,
                  convergenceThreshold));
          fit.endpointAnchorAssumed = !resolved;
          if (!resolved && (!unweightedEndpointFidelity.has_value() ||
              !IsResolvedFidelityEndpoint(*unweightedEndpointFidelity, 0.0, confidenceLevel, 0.0))) {
            throw std::runtime_error(
                "Experiment::ModelData: unresolved endpoint at k=" + std::to_string(fitEndpointFaultCount) +
                " has no valid unweighted accepted-trial fidelity.");
          }
          fit.endpointMean = resolved ? std::get<0>(endpointIt->second) : *unweightedEndpointFidelity;
          fit.endpointVariance = resolved ? std::get<1>(endpointIt->second) : 0.0;
          fit.asymptoteBottom = fit.endpointMean;
          fit.hasEndpointAnchor = true;
          fit.endpointFaultCount = fitEndpointFaultCount;
          if (!resolved) {
            fitSourceFaultData[fitEndpointFaultCount] = {fit.endpointMean, 0.0};
          }
        }

        const auto normalizedFitWeightByFaultCount = NormalizedFitWeight(fitSourceFaultData);
        const auto FitWeightFactor = [&](const std::size_t faultCount) {
          if (normalizedFitWeightByFaultCount.empty()) {
            return 1.0;
          }
          const auto weightIt = normalizedFitWeightByFaultCount.find(faultCount);
          return weightIt != normalizedFitWeightByFaultCount.end()
              ? std::max(0.0, weightIt->second)
              : 0.0;
        };

        for (const auto& [faultCount, stats] : fitSourceFaultData) {
          (void)(stats);
          if (faultCount > shiftFaultCountLeft) {
            fit.rowCount++;
          }
        }
        if (fit.rowCount == 0) {
          return fit;
        }

        alglib::real_2d_array predictors;
        predictors.setlength(fit.rowCount + 1, 1);
        alglib::real_1d_array responses;
        responses.setlength(fit.rowCount + 1);
        alglib::real_1d_array weights;
        weights.setlength(fit.rowCount + 1);

        predictors[0][0] = 0.0;
        responses[0] = asymptoteTop;
        weights[0] = 1.0;

        double maxObservedFiniteWeight = 1.0;
        for (const auto& [faultCount, stats] : fitSourceFaultData) {
          if (faultCount <= shiftFaultCountLeft ||
              (fit.hasEndpointAnchor && faultCount == fit.endpointFaultCount)) {
            continue;
          }
          const auto [mean, variance] = stats;
          const double objectiveWeight = FitWeightFactor(faultCount);
          if (mean >= 0.0 && mean <= 1.0 && variance > 0.0 && objectiveWeight > 0.0) {
            maxObservedFiniteWeight = std::max(
                maxObservedFiniteWeight,
                std::sqrt(objectiveWeight / variance));
          }
        }

        std::size_t rowIndex = 1;
        for (const auto& [faultCount, stats] : fitSourceFaultData) {
          if (faultCount <= shiftFaultCountLeft) {
            continue;
          }
          const auto [mean, variance] = stats;
          predictors[rowIndex][0] =
              (faultCount > shiftFaultCountLeft) ? faultCount - shiftFaultCountLeft : 0;
          responses[rowIndex] = 0.0;
          weights[rowIndex] = 0.0;
          double objectiveWeight = 0.0;
          if (mean >= 0.0 && mean <= 1.0) {
            responses[rowIndex] = mean;
            objectiveWeight = FitWeightFactor(faultCount);
            const bool assumedEndpointRow =
                fit.hasEndpointAnchor &&
                fit.endpointAnchorAssumed &&
                faultCount == fit.endpointFaultCount;
            if (assumedEndpointRow) {
              weights[rowIndex] = maxObservedFiniteWeight;
            } else {
              weights[rowIndex] = variance > 0.0
                  ? std::sqrt(objectiveWeight / variance)
                  : std::sqrt(objectiveWeight);
            }
          }
          fit.fittedFaultCounts.push_back(faultCount);
          fit.observedFidelities.push_back(responses[rowIndex]);
          fit.squaredResidualWeights.push_back(weights[rowIndex] * weights[rowIndex]);
          fit.informationWeights.push_back(
              (variance > 0.0) ? objectiveWeight / variance : 0.0);
          rowIndex++;
        }

        alglib::real_1d_array initialCoeffs = "[0.0, 1.0, 1.0]";
        alglib::real_1d_array coeffs = initialCoeffs;
        double asymptotePair[2] = {asymptoteTop, fit.asymptoteBottom};
        alglib::lsfitstate state;
        alglib::lsfitcreatewf(predictors, responses, weights, initialCoeffs, 1e-4, state);
        alglib::real_1d_array lower = "[0.0, 1e-6, 1.0]";
        alglib::real_1d_array upper = "[+inf, +inf, +inf]";
        alglib::lsfitsetbc(state, lower, upper);
        alglib::lsfitsetcond(state, 1e-8, 0);
        alglib::lsfitfit(state, LogisticFixedAsymptotes, nullptr, asymptotePair);
        alglib::lsfitresults(state, coeffs, fit.report);
        fit.shiftB = std::max(coeffs[0], 0.0);
        fit.scaleC = std::max(coeffs[1], 1e-6);
        fit.steepnessG = coeffs[2];
        fit.succeeded = true;
        return fit;
      };

  LogisticFitResult predictorFit = FitLogisticModel(faultData);

  const std::size_t targetOrder = LogicalSuppressionOrder(decoderIdentifier);
  const double scalingExponent =
      ComputeFaultProbabilityScalingExponent(projectedFaultDistributions);
  const double firstUncorrectableFaultCount = shiftFaultCountLeft + 1.0;
  const double availableSuppressionOrder = scalingExponent * firstUncorrectableFaultCount;
  const double projectedOrderDeficit = std::max(0.0, targetOrder - availableSuppressionOrder);
  constexpr double projectedOrderDeficitTolerance = 1e-3;
  const bool applyProjectedOrderFit =
      predictorFit.succeeded &&
      (targetOrder > 0) &&
      (scalingExponent > 0.0) &&
      (projectedFaultDistributions.size() >= 2) &&
      (std::abs(asymptoteTop - predictorFit.asymptoteBottom) >
       std::numeric_limits<double>::epsilon()) &&
      (projectedOrderDeficit > projectedOrderDeficitTolerance);

  ProjectedOrderFitContext projectedOrderContext;
  if (applyProjectedOrderFit) {
    projectedOrderContext.SetProjectedFaultDistributions(projectedFaultDistributions);
  }
  double minimumShiftB = 0.0;
  double maximumShiftB = std::numeric_limits<double>::infinity();
  constexpr double minimumScaleC = 1e-6;
  double minimumSteepnessG = 1.0;
  double maximumSteepnessG = std::numeric_limits<double>::infinity();
  const bool projectedOrderFitApplied = applyProjectedOrderFit;
  const double expectedDamagingFaultCount = applyProjectedOrderFit ? targetOrder / scalingExponent : 0.0;
  if (applyProjectedOrderFit) {
    maximumShiftB = std::max(
        0.0,
        expectedDamagingFaultCount - firstUncorrectableFaultCount);
    minimumShiftB = std::max(0.0, maximumShiftB - 1.0);
    minimumSteepnessG = targetOrder;
    maximumSteepnessG = targetOrder + 1.0;
  }
  constexpr double normalizedConstraintTarget = 1.0;
  constexpr double normalizedConstraintTolerance = 1e-4;

  const auto ApplyProjectedOrderFit = [&](LogisticFitResult& fit, ProjectedOrderFitContext& projectedOrderContext) {
    if (!applyProjectedOrderFit) {
      return;
    }
    projectedOrderContext.faultCounts = fit.fittedFaultCounts;
    projectedOrderContext.observedFidelities = fit.observedFidelities;
    projectedOrderContext.squaredResidualWeights = fit.squaredResidualWeights;
    projectedOrderContext.shiftFaultCountLeft = shiftFaultCountLeft;
    projectedOrderContext.endpointFaultCount = fit.endpointFaultCount;
    projectedOrderContext.asymptoteTop = asymptoteTop;
    projectedOrderContext.asymptoteBottom = fit.asymptoteBottom;
    projectedOrderContext.targetOrder = targetOrder;
    projectedOrderContext.projectedOrderTolerance = 0.01;
    projectedOrderContext.enforceEndpoint = fit.hasEndpointAnchor;

    alglib::real_1d_array parameters;
    parameters.setlength(3);

    parameters[0] = std::clamp(fit.shiftB, minimumShiftB, maximumShiftB);
    parameters[1] = std::max(minimumScaleC, fit.scaleC);
    parameters[2] = std::clamp(fit.steepnessG, minimumSteepnessG, maximumSteepnessG);

    alglib::real_1d_array lowerBounds = "[0.0, 1e-6, 1.0]";
    alglib::real_1d_array upperBounds = "[+inf, +inf, +inf]";
    lowerBounds[0] = minimumShiftB;
    lowerBounds[1] = minimumScaleC;
    lowerBounds[2] = minimumSteepnessG;
    upperBounds[0] = maximumShiftB;
    upperBounds[2] = maximumSteepnessG;

    alglib::real_1d_array parameterScales;
    parameterScales.setlength(3);
    parameterScales[0] = std::max(1.0, maximumShiftB);
    parameterScales[1] = std::max(1.0, fit.scaleC);
    parameterScales[2] = std::max(1.0, projectedOrderContext.targetOrder);

    alglib::real_1d_array nonlinearLowerBounds = "[-1.0, -inf]";
    alglib::real_1d_array nonlinearUpperBounds = "[1.0, +inf]";
    nonlinearUpperBounds[1] = normalizedConstraintTarget;
    alglib::minnlcstate state;
    alglib::minnlcreport report;
    try {
      alglib::minnlccreate(parameters, state);
      alglib::minnlcsetbc(state, lowerBounds, upperBounds);
      alglib::minnlcsetscale(state, parameterScales);
      alglib::minnlcsetnlc2(state, nonlinearLowerBounds, nonlinearUpperBounds);
      alglib::minnlcsetalgosqp(state);
      alglib::minnlcsetcond(state, 1e-8, 0);
      alglib::minnlcoptimize(
          state,
          ProjectedOrderLogisticJacobian,
          nullptr,
          &projectedOrderContext);
      alglib::minnlcresults(state, parameters, report);
    } catch (const alglib::ap_error& error) {
      throw std::runtime_error(
          "Experiment::ModelData: projected-order optimization failed: " + error.msg);
    }

    if (report.terminationtype <= 0) {
      throw std::runtime_error("Experiment::ModelData: projected-order optimization failed");
    }

    alglib::real_1d_array objectiveValues;
    objectiveValues.setlength(3);
    ProjectedOrderLogisticObjective(parameters, objectiveValues, &projectedOrderContext);
    if (!std::isfinite(objectiveValues[0]) || !std::isfinite(objectiveValues[1]) ||
        !std::isfinite(objectiveValues[2]) ||
        (std::abs(objectiveValues[1]) > 1.0 + normalizedConstraintTolerance) ||
        (objectiveValues[2] > 1.0 + normalizedConstraintTolerance)) {
      std::ostringstream message;
      message << "Experiment::ModelData: projected-order fit violates its constraints"
              << " (normalized order error=" << objectiveValues[1]
              << ", allowed=[-1,1]; normalized endpoint excess=" << objectiveValues[2]
              << ", allowed<=1; target order=" << targetOrder
              << ", endpoint k=" << fit.endpointFaultCount
              << ", B=" << parameters[0] << ", bounds=[" << minimumShiftB << ',' << maximumShiftB
              << "]; C=" << parameters[1] << ", minimum=" << minimumScaleC
              << "; G=" << parameters[2] << ", bounds=[" << minimumSteepnessG << ',' << maximumSteepnessG
              << "]; termination=" << report.terminationtype << ')';
      throw std::runtime_error(message.str());
    }

    fit.shiftB = parameters[0];
    fit.scaleC = parameters[1];
    fit.steepnessG = parameters[2];
  };
  ApplyProjectedOrderFit(predictorFit, projectedOrderContext);

  if (predictorFit.succeeded) {
    Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
    for (std::size_t rowIndex = 0; rowIndex < predictorFit.fittedFaultCounts.size(); ++rowIndex) {
      const double informationWeight = predictorFit.informationWeights[rowIndex];
      if (!(informationWeight > 0.0)) {
        continue;
      }

      const std::size_t faultCount = predictorFit.fittedFaultCounts[rowIndex];
      const double shiftedFaultCount =
          (faultCount > shiftFaultCountLeft) ? faultCount - shiftFaultCountLeft : 0.0;
      const double transitionedFaultCount =
          std::max(0.0, shiftedFaultCount - predictorFit.shiftB);
      const double ratio = transitionedFaultCount / predictorFit.scaleC;
      if (!(ratio > 0.0)) {
        continue;
      }

      const double transitionPower = std::pow(ratio, predictorFit.steepnessG);
      const double denominator = 1.0 + transitionPower;
      if (!std::isfinite(transitionPower) ||
          !std::isfinite(denominator) ||
          !(denominator > 0.0)) {
        continue;
      }

      const double amplitude = asymptoteTop - predictorFit.asymptoteBottom;
      const double common =
          amplitude * predictorFit.steepnessG * transitionPower /
          (denominator * denominator);
      const std::array<double, 3> gradient = {
          common / transitionedFaultCount,
          common / predictorFit.scaleC,
          -amplitude * transitionPower * std::log(ratio) /
              (denominator * denominator)};
      for (Eigen::Index i = 0; i < 3; ++i) {
        for (Eigen::Index j = 0; j < 3; ++j) {
          information(i, j) += informationWeight * gradient[i] * gradient[j];
        }
      }
    }
    predictorFit.covarianceAvailable =
        InvertInformationMatrix(information, predictorFit.covariance);
  }

  std::vector<std::tuple<double, double>> parameterCIs(3);
  if (predictorFit.succeeded && predictorFit.covarianceAvailable) {
    const double zScore = NormalDistributionQuantile(confidenceLevel);
    parameterCIs[0] = {
        predictorFit.shiftB,
        zScore * std::sqrt(std::max(0.0, predictorFit.covariance(0, 0)))};
    parameterCIs[1] = {
        predictorFit.scaleC,
        zScore * std::sqrt(std::max(0.0, predictorFit.covariance(1, 1)))};
    parameterCIs[2] = {
        predictorFit.steepnessG,
        zScore * std::sqrt(std::max(0.0, predictorFit.covariance(2, 2)))};
  }

  const auto EvaluateLogistic = [asymptoteTop, shiftFaultCountLeft](
      const std::size_t faultCount,
      const double asymptoteBottom,
      const double sampledB,
      const double sampledC,
      const double sampledG) {
    if (faultCount <= shiftFaultCountLeft) {
      return std::clamp(asymptoteTop, 0.0, 1.0);
    }
    return EvaluateFixedAsymptoteLogistic(
        faultCount - shiftFaultCountLeft,
        asymptoteTop,
        asymptoteBottom,
        sampledB,
        sampledC,
        sampledG);
  };

  const double predictorAsymptoteBottom = predictorFit.asymptoteBottom;
  const double predictorShiftB = predictorFit.shiftB;
  const double predictorScaleC = predictorFit.scaleC;
  const double predictorSteepnessG = predictorFit.steepnessG;
  const auto EvaluateNominalFit =
      [EvaluateLogistic,
       asymptoteTop,
       shiftFaultCountLeft,
       predictorAsymptoteBottom,
       predictorShiftB,
       predictorScaleC,
       predictorSteepnessG](const std::size_t faultCount) {
        if (faultCount <= shiftFaultCountLeft) {
          return std::clamp(asymptoteTop, 0.0, 1.0);
        }
        return std::clamp(
            EvaluateLogistic(
                faultCount,
                predictorAsymptoteBottom,
                predictorShiftB,
                predictorScaleC,
                predictorSteepnessG),
            0.0,
            1.0);
      };

  constexpr std::size_t sampleCount = ESTIMATOR_UNCERTAINTY_SAMPLE_COUNT;
  const double tailFraction =
      std::clamp((100.0 - confidenceLevel) / 200.0, 0.0, 0.5);
  const std::size_t faultCountSize = faultCounts.size();
  std::vector<std::vector<double>> fitSamplesByFaultIndex(faultCountSize);
  bool fitSamplesAvailable = false;
  std::vector<std::vector<double>> fitSeries;
  if (!faultCounts.empty()) {
    const LogisticFitResult& fitForSeries = predictorFit;
    const double zScore = NormalDistributionQuantile(confidenceLevel);
    const auto CovarianceDiagonalIsValid = [&fitForSeries]() {
      if (!fitForSeries.succeeded || !fitForSeries.covarianceAvailable ||
          fitForSeries.rowCount < 3 ||
          !std::isfinite(fitForSeries.shiftB) ||
          !std::isfinite(fitForSeries.scaleC) ||
          !std::isfinite(fitForSeries.steepnessG)) {
        return false;
      }
      for (Eigen::Index i = 0; i < 3; ++i) {
        if (!std::isfinite(fitForSeries.covariance(i, i)) ||
            fitForSeries.covariance(i, i) < 0.0) {
          return false;
        }
      }
      return true;
    }();

    std::vector<double> xValues;
    std::vector<double> meanValues;
    std::vector<double> varianceValues;
    std::vector<double> lowerCIValues;
    std::vector<double> upperCIValues;
    xValues.reserve(faultCountSize);
    meanValues.reserve(faultCountSize);
    varianceValues.reserve(faultCountSize);
    lowerCIValues.reserve(faultCountSize);
    upperCIValues.reserve(faultCountSize);

    const bool bootstrapEndpoint = fitForSeries.succeeded &&
        !fitForSeries.endpointAnchorAssumed && fitForSeries.endpointVariance > 0.0;
    if (bootstrapEndpoint) {
      std::random_device randomDevice;
      std::mt19937 rng(randomDevice());
      std::normal_distribution<double> normalDist(0.0, 1.0);
      std::array<std::vector<double>, 3> parameterSamples;
      constexpr std::size_t maxSampleAttempts = sampleCount * 100;
      ////////////////////////////////////////////////////////////
      /// @brief Draw one bootstrap dataset from the serial random stream.
      ////////////////////////////////////////////////////////////
      const auto PrepareSample = [&]() {
        auto sampledFaultData = faultData;
        for (auto& [faultCount, stats] : sampledFaultData) {
          auto& [mean, variance] = stats;
          if (faultCount > shiftFaultCountLeft && std::isfinite(mean) &&
              mean >= 0.0 && mean <= 1.0 && std::isfinite(variance) && variance > 0.0) {
            mean = std::clamp(mean + std::sqrt(variance) * normalDist(rng), 0.0, 1.0);
          }
        }
        return sampledFaultData;
      };
      ////////////////////////////////////////////////////////////
      /// @brief Fits one owned dataset with private solver state and copied prepared distributions.
      ////////////////////////////////////////////////////////////
      const auto FitSample = [&](std::map<std::size_t, std::tuple<double, double>> sampledFaultData)
          -> std::optional<LogisticFitResult> {
        LogisticFitResult sampledFit;
        try {
          sampledFit = FitLogisticModel(std::move(sampledFaultData), true);
          ProjectedOrderFitContext sampledContext = projectedOrderContext;
          ApplyProjectedOrderFit(sampledFit, sampledContext);
        } catch (const alglib::ap_error&) {
          return std::nullopt;
        } catch (const std::runtime_error&) {
          return std::nullopt;
        }
        if (!sampledFit.succeeded || sampledFit.report.terminationtype <= 0 ||
            !std::isfinite(sampledFit.shiftB) ||
            !std::isfinite(sampledFit.scaleC) || !std::isfinite(sampledFit.steepnessG)) {
          return std::nullopt;
        }
        return sampledFit;
      };
      ////////////////////////////////////////////////////////////
      /// @brief Append a successful fit in attempt order, preserving cross-grid sample pairing.
      ////////////////////////////////////////////////////////////
      const auto AcceptSample = [&](LogisticFitResult sampledFit) {
        for (std::size_t faultIndex = 0; faultIndex < faultCountSize; ++faultIndex) {
          fitSamplesByFaultIndex[faultIndex].push_back(EvaluateLogistic(
              faultCounts[faultIndex], sampledFit.asymptoteBottom,
              sampledFit.shiftB, sampledFit.scaleC, sampledFit.steepnessG));
        }
        parameterSamples[0].push_back(sampledFit.shiftB);
        parameterSamples[1].push_back(sampledFit.scaleC);
        parameterSamples[2].push_back(sampledFit.steepnessG);
      };
      const std::size_t acceptedSampleCount =
          CollectBootstrapSamples(sampleCount, maxSampleAttempts, PrepareSample, FitSample, AcceptSample);
      if (acceptedSampleCount != sampleCount) {
        throw std::runtime_error("Experiment::ModelData: insufficient valid endpoint bootstrap refits.");
      }
      const std::array<double, 3> nominalParameters = {
          fitForSeries.shiftB, fitForSeries.scaleC, fitForSeries.steepnessG};
      for (std::size_t index = 0; index < parameterSamples.size(); ++index) {
        const double mean = std::accumulate(
            parameterSamples[index].begin(), parameterSamples[index].end(), 0.0) / sampleCount;
        double variance = 0.0;
        for (const double value : parameterSamples[index]) {
          variance += (value - mean) * (value - mean);
        }
        parameterCIs[index] = {nominalParameters[index], zScore * std::sqrt(variance / (sampleCount - 1))};
      }
      fitSamplesAvailable = true;
    } else if (CovarianceDiagonalIsValid) {
      for (auto& samples : fitSamplesByFaultIndex) {
        samples.reserve(sampleCount);
      }

      const Eigen::Matrix3d covariance =
          0.5 * (fitForSeries.covariance + fitForSeries.covariance.transpose());
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> covarianceSolver(covariance);
      if (covarianceSolver.info() == Eigen::Success) {
        Eigen::Vector3d eigenvalues = covarianceSolver.eigenvalues();
        const double maxAbsEigenvalue = eigenvalues.cwiseAbs().maxCoeff();
        const double negativeTolerance = std::max(1e-14, maxAbsEigenvalue * 1e-10);
        bool covarianceUsable = true;
        for (Eigen::Index i = 0; i < 3; ++i) {
          if (eigenvalues[i] < -negativeTolerance) {
            covarianceUsable = false;
            break;
          }
          eigenvalues[i] = std::max(0.0, eigenvalues[i]);
        }
        if (covarianceUsable) {
          const Eigen::Matrix3d covarianceFactor =
              covarianceSolver.eigenvectors() * eigenvalues.cwiseSqrt().asDiagonal();
          const Eigen::Vector3d nominalParameters(
              fitForSeries.shiftB,
              fitForSeries.scaleC,
              fitForSeries.steepnessG);
          std::random_device randomDevice;
          std::mt19937 rng(randomDevice());
          std::normal_distribution<double> normalDist(0.0, 1.0);
          std::size_t acceptedSampleCount = 0;
          std::vector<std::array<double, 3>> acceptedParameters;
          acceptedParameters.reserve(sampleCount);
          constexpr std::size_t maxSampleAttempts = sampleCount * 100;
          for (std::size_t attempt = 0;
               attempt < maxSampleAttempts && acceptedSampleCount < sampleCount;
               ++attempt) {
            const Eigen::Vector3d standardNormalSample(
                normalDist(rng),
                normalDist(rng),
                normalDist(rng));
            const Eigen::Vector3d sampledParameters =
                nominalParameters + covarianceFactor * standardNormalSample;
            if (!sampledParameters.allFinite() ||
                (sampledParameters[0] < minimumShiftB) ||
                (projectedOrderFitApplied && (sampledParameters[0] > maximumShiftB)) ||
                (sampledParameters[1] < minimumScaleC) ||
                (sampledParameters[2] < minimumSteepnessG) ||
                (sampledParameters[2] > maximumSteepnessG)) {
              continue;
            }

            const double sampledB = sampledParameters[0];
            const double sampledC = sampledParameters[1];
            const double sampledG = sampledParameters[2];
            if (projectedOrderFitApplied) {
              alglib::real_1d_array sampledCoefficients;
              sampledCoefficients.setlength(3);
              sampledCoefficients[0] = sampledB;
              sampledCoefficients[1] = sampledC;
              sampledCoefficients[2] = sampledG;

              alglib::real_1d_array sampledObjectiveValues;
              sampledObjectiveValues.setlength(3);
              ProjectedOrderLogisticObjective(
                  sampledCoefficients,
                  sampledObjectiveValues,
                  &projectedOrderContext);
              if ((std::abs(sampledObjectiveValues[1]) > 1.0 + normalizedConstraintTolerance) ||
                  (sampledObjectiveValues[2] > 1.0 + normalizedConstraintTolerance)) {
                continue;
              }
            }

            acceptedParameters.push_back({sampledB, sampledC, sampledG});
            acceptedSampleCount++;
          }
          fitSamplesAvailable = acceptedSampleCount == sampleCount;
          if (fitSamplesAvailable) {
            for (auto& samples : fitSamplesByFaultIndex) {
              samples.resize(sampleCount);
            }
            std::vector<std::size_t> faultIndices(faultCountSize);
            std::iota(faultIndices.begin(), faultIndices.end(), std::size_t{0});
            std::for_each(std::execution::par_unseq, faultIndices.begin(), faultIndices.end(), [&](std::size_t faultIndex) {
              auto& samples = fitSamplesByFaultIndex[faultIndex];
              for (std::size_t sampleIndex = 0; sampleIndex < sampleCount; ++sampleIndex) {
                const auto& [sampledB, sampledC, sampledG] = acceptedParameters[sampleIndex];
                samples[sampleIndex] = EvaluateLogistic(
                    faultCounts[faultIndex], fitForSeries.asymptoteBottom, sampledB, sampledC, sampledG);
              }
            });
          }
        }
      }

      if (!fitSamplesAvailable) {
        for (std::size_t faultIndex = 0; faultIndex < faultCountSize; ++faultIndex) {
          fitSamplesByFaultIndex[faultIndex].clear();
        }
      }
    }

    for (std::size_t faultIndex = 0; faultIndex < faultCountSize; ++faultIndex) {
      const std::size_t faultCount = faultCounts[faultIndex];
      xValues.push_back(faultCount);
      if (faultCount <= shiftFaultCountLeft) {
        meanValues.push_back(std::clamp(asymptoteTop, 0.0, 1.0));
        varianceValues.push_back(0.0);
        lowerCIValues.push_back(std::clamp(asymptoteTop, 0.0, 1.0));
        upperCIValues.push_back(std::clamp(asymptoteTop, 0.0, 1.0));
        continue;
      }
      double mean = std::clamp(
          EvaluateLogistic(
              faultCount,
              fitForSeries.asymptoteBottom,
              fitForSeries.shiftB,
              fitForSeries.scaleC,
              fitForSeries.steepnessG),
          0.0,
          1.0);
      double lowerCI = mean;
      double upperCI = mean;
      if (fitSamplesAvailable) {
        // Preserve sample alignment across fault counts for the physical projection below.
        auto faultSamples = fitSamplesByFaultIndex[faultIndex];
        const std::size_t lowerIndex =
            std::floor(tailFraction * (faultSamples.size() - 1));
        const std::size_t upperIndex =
            std::ceil((1.0 - tailFraction) * (faultSamples.size() - 1));
        std::nth_element(faultSamples.begin(), faultSamples.begin() + lowerIndex, faultSamples.end());
        lowerCI = std::clamp(faultSamples[lowerIndex], 0.0, 1.0);
        std::nth_element(faultSamples.begin(), faultSamples.begin() + upperIndex, faultSamples.end());
        upperCI = std::clamp(faultSamples[upperIndex], 0.0, 1.0);
      }

      lowerCI = std::min(std::clamp(lowerCI, 0.0, 1.0), mean);
      upperCI = std::max(std::clamp(upperCI, 0.0, 1.0), mean);
      ValidateConfidenceBandContainsMean(
          "Experiment::ModelData",
          faultCount,
          mean,
          lowerCI,
          upperCI);
      const double ciHalf = 0.5 * (upperCI - lowerCI);
      meanValues.push_back(mean);
      varianceValues.push_back(zScore > 0.0 ? (ciHalf / zScore) * (ciHalf / zScore) : 0.0);
      lowerCIValues.push_back(lowerCI);
      upperCIValues.push_back(upperCI);
    }

    fitSeries = {xValues, meanValues, varianceValues, lowerCIValues, upperCIValues};
  }

  std::unordered_map<std::size_t, std::size_t> faultIndexByCount;
  faultIndexByCount.reserve(faultCounts.size());
  bool faultCountsAreContiguous = true;
  for (std::size_t faultIndex = 0; faultIndex < faultCounts.size(); ++faultIndex) {
    faultIndexByCount.emplace(faultCounts[faultIndex], faultIndex);
    faultCountsAreContiguous = faultCountsAreContiguous && faultCounts[faultIndex] == faultIndex;
  }

  std::unordered_map<std::size_t, double> nominalFidelityByFaultCount;
  nominalFidelityByFaultCount.reserve(faultCounts.size());
  std::map<std::int64_t, EstimatorStats> logicalEstimatorStatsByPhysicalMetric;
  for (const auto& [physicalMetricValue, faultDistribution] : projectedFaultDistributions) {
    const std::int64_t physicalMetricKey = QuantizeDouble(physicalMetricValue);
    EstimatorStats logicalStats;
    for (const auto& [faultCount, faultProbability] : faultDistribution) {
      logicalStats.mean += faultProbability * EvaluateNominalFit(faultCount);
    }
    logicalStats.lowerCI = logicalStats.mean;
    logicalStats.upperCI = logicalStats.mean;

    const auto conditionalSamplesIt =
        conditionalFaultDistributionSamplesByPhysicalMetric.find(physicalMetricKey);
    const bool conditionalSamplesAvailable =
        conditionalSamplesIt != conditionalFaultDistributionSamplesByPhysicalMetric.end() &&
        !conditionalSamplesIt->second.empty();
    std::size_t logicalSampleCount = fitSamplesAvailable ? sampleCount : 0;
    if (conditionalSamplesAvailable) {
      const std::size_t conditionalSampleCount = conditionalSamplesIt->second.size();
      if (logicalSampleCount != 0 && logicalSampleCount != conditionalSampleCount) {
        throw std::runtime_error(
            "Experiment::ModelData: fitted-curve and conditional-distribution sample counts differ");
      }
      logicalSampleCount = conditionalSampleCount;
    }

    std::vector<double> logicalEstimateSamples(logicalSampleCount, 0.0);
    for (std::size_t sampleIndex = 0; sampleIndex < logicalSampleCount; ++sampleIndex) {
      const auto& sampledFaultDistribution = conditionalSamplesAvailable
          ? conditionalSamplesIt->second[sampleIndex]
          : faultDistribution;
      for (const auto& [faultCount, faultProbability] : sampledFaultDistribution) {
        double sampledFidelity;
        if (fitSamplesAvailable) {
          if (faultCountsAreContiguous && faultCount < faultCounts.size()) {
            sampledFidelity = fitSamplesByFaultIndex[faultCount][sampleIndex];
          } else {
            const auto faultIndexIt = faultIndexByCount.find(faultCount);
            if (faultIndexIt == faultIndexByCount.end()) {
              throw std::runtime_error(
                  "Experiment::ModelData: projected fault count is outside the fitted grid");
            }
            sampledFidelity = fitSamplesByFaultIndex[faultIndexIt->second][sampleIndex];
          }
        } else {
          auto [fidelityIt, inserted] = nominalFidelityByFaultCount.try_emplace(faultCount, 0.0);
          if (inserted) {
            fidelityIt->second = EvaluateNominalFit(faultCount);
          }
          sampledFidelity = fidelityIt->second;
        }
        logicalEstimateSamples[sampleIndex] += faultProbability * sampledFidelity;
      }
    }

    if (logicalEstimateSamples.size() > 1) {
      const double sampleMean =
          std::accumulate(logicalEstimateSamples.begin(), logicalEstimateSamples.end(), 0.0) /
          logicalEstimateSamples.size();
      double squaredDeviationSum = 0.0;
      for (const double sample : logicalEstimateSamples) {
        const double deviation = sample - sampleMean;
        squaredDeviationSum += deviation * deviation;
      }
      logicalStats.variance =
          squaredDeviationSum / static_cast<double>(logicalEstimateSamples.size() - 1);

      std::sort(logicalEstimateSamples.begin(), logicalEstimateSamples.end());
      const std::size_t lowerIndex =
          std::floor(tailFraction * (logicalEstimateSamples.size() - 1));
      const std::size_t upperIndex =
          std::ceil((1.0 - tailFraction) * (logicalEstimateSamples.size() - 1));
      logicalStats.lowerCI = std::min(
          std::clamp(logicalEstimateSamples[lowerIndex], 0.0, 1.0),
          logicalStats.mean);
      logicalStats.upperCI = std::max(
          std::clamp(logicalEstimateSamples[upperIndex], 0.0, 1.0),
          logicalStats.mean);
    }

    logicalEstimatorStatsByPhysicalMetric.emplace(physicalMetricKey, logicalStats);
  }

  return {logicalEstimatorStatsByPhysicalMetric, parameterCIs, fitSeries};
}

std::optional<double> Experiment::GetUnweightedEndpointFidelity(
    const std::size_t faultCount,
    const std::string& decoderName,
    const std::string& circuitConfig) const {
  const auto [noiseParameter, activeFaultCount] = circuit().noise.localization().GetNoiseParameter();
  if (faultCount == activeFaultCount && batchStatistics.contains(decoderName) &&
      batchStatistics.at(decoderName).contains(circuitConfig)) {
    return ComputeUnweightedFidelity(SumExperimentStats(batchStatistics.at(decoderName).at(circuitConfig)));
  }
  const auto statsPath = DATA_PATH / GetExperimentPath(
      circuitConfig, encodingScheme, noiseScheme, physicalMetric, GetSimulatorIdentifier(),
      decoderName, GetNoisePlacement(), circuit().noise.GetDecompositionApproximationTolerance()) /
      ToScientificString(noiseParameter) / TrialStorageFile(GetSimulatorIdentifier(), faultCount, "cumulative_stats.bin");
  if (!std::filesystem::exists(statsPath)) {
    return std::nullopt;
  }
  return ComputeUnweightedFidelity(ReadExperimentStatsFromFile(statsPath));
}

bool Experiment::RecordAdaptiveCurveEndpoint(
    const std::map<std::size_t, std::tuple<double, double>>& faultData,
    AdaptiveCurveState& curveState,
    double confidenceLevel,
    double convergenceThreshold,
    std::optional<double> unweightedEndpointFidelity) const {
  const auto highEndpointIt = faultData.find(adaptiveHighK);
  if (highEndpointIt == faultData.end()) {
    return false;
  }

  const auto [mean, variance] = highEndpointIt->second;
  const bool resolved = IsResolvedFidelityEndpoint(mean, variance, confidenceLevel, convergenceThreshold);
  if (!resolved && (!unweightedEndpointFidelity.has_value() ||
      !IsResolvedFidelityEndpoint(*unweightedEndpointFidelity, 0.0, confidenceLevel, 0.0))) {
    throw std::runtime_error(
        "Experiment::RecordAdaptiveCurveEndpoint: unresolved endpoint at k=" + std::to_string(adaptiveHighK) +
        " has no valid unweighted accepted-trial fidelity.");
  }
  curveState.anchorMean = resolved ? mean : *unweightedEndpointFidelity;
  curveState.anchorVariance = resolved ? variance : 0.0;
  curveState.assumedEndpoint = !resolved;
  curveState.constantPlateauEndpoint = resolved;
  curveState.endpointRecorded = true;
  return true;
}

std::set<std::size_t> Experiment::AdaptiveSamples(
    double confidenceLevel,
    double convergenceThreshold) {
  std::set<std::size_t> newFaultCounts;
  if (useFaultCountRange && !interpolateFaultCounts) {
    return newFaultCounts;
  }

  const auto [noiseParameter, currentFaultCount] = circuit().noise.localization().GetNoiseParameter();
  (void)(currentFaultCount);

  if (!interpolateFaultCounts) {
    const auto faultDistribution = GetFaultDistribution(noiseParameter);
    std::vector<std::pair<std::size_t, double>> sortedByMass = faultDistribution;
    std::sort(sortedByMass.begin(), sortedByMass.end(), [](const auto& left, const auto& right) {
      if (left.second == right.second) {
        return left.first < right.first;
      }
      return left.second > right.second;
    });
    const std::size_t minimumNonIdealFaultCount = MinimumNonIdealFaultCount();
    double nonIdealMass = 0.0;
    for (const auto& [faultCount, probability] : sortedByMass) {
      if (faultCount >= minimumNonIdealFaultCount) {
        nonIdealMass += probability;
      }
    }
    if (!(nonIdealMass > 0.0)) {
      return newFaultCounts;
    }

    std::vector<std::pair<std::size_t, double>> conditionalNonIdealFaultDistribution;
    conditionalNonIdealFaultDistribution.reserve(sortedByMass.size());
    for (const auto& [faultCount, probability] : sortedByMass) {
      if (faultCount >= minimumNonIdealFaultCount) {
        conditionalNonIdealFaultDistribution.emplace_back(faultCount, probability / nonIdealMass);
      }
    }

    std::set<std::size_t> sampledFaultCounts;
    for (const auto& [estimator, decoderFaultData] : convergedFaultCountResults) {
      (void)(estimator);
      for (const auto& [decoderName, circuitFaultData] : decoderFaultData) {
        (void)(decoderName);
        for (const auto& [circuitConfig, faultData] : circuitFaultData) {
          (void)(circuitConfig);
          for (const auto& [faultCount, stats] : faultData) {
            (void)(stats);
            sampledFaultCounts.insert(faultCount);
          }
        }
      }
    }

    const auto ScheduleNextMissingFaultCount = [&]() {
      for (const auto& [faultCount, probability] : sortedByMass) {
        (void)(probability);
        if (faultCount >= minimumNonIdealFaultCount &&
            !sampledFaultCounts.contains(faultCount)) {
          newFaultCounts.insert(faultCount);
          return;
        }
      }
    };

    if (sampledFaultCounts.empty() ||
        currentFaultCount < minimumNonIdealFaultCount ||
        !sampledFaultCounts.contains(currentFaultCount)) {
      ScheduleNextMissingFaultCount();
      return newFaultCounts;
    }

    bool inspectedAnyCircuit = false;
    bool needsMoreSamplesForComparison = false;
    bool meaningfulChangeDetected = false;
    const std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>>
        adaptiveFaultDistribution = {{0.0, conditionalNonIdealFaultDistribution}};
    for (const auto& [estimator, decoderFaultData] : convergedFaultCountResults) {
      (void)(estimator);
      for (const auto& [decoderName, circuitFaultData] : decoderFaultData) {
        for (const auto& [circuitConfig, faultData] : circuitFaultData) {
          inspectedAnyCircuit = true;
          if (!faultData.contains(currentFaultCount)) {
            needsMoreSamplesForComparison = true;
            continue;
          }

          std::map<std::size_t, std::tuple<double, double>> baselineFaultData;
          std::map<std::size_t, std::tuple<double, double>> fullFaultData;
          for (const auto& [faultCount, stats] : faultData) {
            if (faultCount < minimumNonIdealFaultCount) {
              continue;
            }
            fullFaultData[faultCount] = stats;
            if (faultCount != currentFaultCount) {
              baselineFaultData[faultCount] = stats;
            }
          }

          if (baselineFaultData.empty() || fullFaultData.size() <= baselineFaultData.size()) {
            needsMoreSamplesForComparison = true;
            continue;
          }

          auto [baselineLogicalStats, baselineParameterCIs, baselineFitSeries] =
              ModelData(
                  baselineFaultData,
                  confidenceLevel,
                  circuitConfig,
                  decoderName,
                  {},
                  {},
                  {0, false},
                  adaptiveFaultDistribution,
                  {},
                  convergenceThreshold,
                  GetUnweightedEndpointFidelity(baselineFaultData.rbegin()->first, decoderName, circuitConfig));
          (void)(baselineParameterCIs);
          (void)(baselineFitSeries);
          auto [fullLogicalStats, fullParameterCIs, fullFitSeries] =
              ModelData(
                  fullFaultData,
                  confidenceLevel,
                  circuitConfig,
                  decoderName,
                  {},
                  {},
                  {0, false},
                  adaptiveFaultDistribution,
                  {},
                  convergenceThreshold,
                  GetUnweightedEndpointFidelity(fullFaultData.rbegin()->first, decoderName, circuitConfig));
          (void)(fullParameterCIs);
          (void)(fullFitSeries);

          const std::int64_t adaptivePhysicalMetricKey = QuantizeDouble(0.0);
          const double meanBefore = baselineLogicalStats.at(adaptivePhysicalMetricKey).mean;
          const double meanAfter = fullLogicalStats.at(adaptivePhysicalMetricKey).mean;
          const double relativeChange =
              std::abs(meanAfter - meanBefore) /
              std::max(std::abs(meanBefore), CONVERGENCE_RELATIVE_FLOOR);
          if (relativeChange >= convergenceThreshold) {
            meaningfulChangeDetected = true;
          }
        }
      }
    }

    if (!inspectedAnyCircuit || needsMoreSamplesForComparison || meaningfulChangeDetected) {
      ScheduleNextMissingFaultCount();
    }
    return newFaultCounts;
  }

  const auto& circuitIdeals = circuit().GetIdealCircuitObservableExpectation();

  for (const auto& [estimator, decoderFaultData] : convergedFaultCountResults) {
    for (const auto& [decoderName, circuitFaultData] : decoderFaultData) {
      for (const auto& [circuitConfig, faultData] : circuitFaultData) {
        AdaptiveCurveState& curveState =
            adaptiveCurveStates[estimator][decoderName][circuitConfig];
        if (curveState.stopped) {
          continue;
        }

        std::set<std::size_t> sampledFaultCounts;
        for (const auto& [faultCount, stats] : faultData) {
          (void)(stats);
          sampledFaultCounts.insert(faultCount);
        }

        if (curveState.hasPendingK) {
          if (!sampledFaultCounts.contains(curveState.pendingK)) {
            newFaultCounts.insert(curveState.pendingK);
            continue;
          }
          curveState.hasPendingK = false;
          curveState.pendingK = 0;
        }

        if (!sampledFaultCounts.contains(adaptiveLowK) ||
            !sampledFaultCounts.contains(adaptiveHighK) ||
            faultData.empty()) {
          continue;
        }

        if (!curveState.endpointRecorded &&
            !RecordAdaptiveCurveEndpoint(faultData, curveState, confidenceLevel, convergenceThreshold,
                GetUnweightedEndpointFidelity(adaptiveHighK, decoderName, circuitConfig))) {
          continue;
        }

        const auto idealIt = circuitIdeals.find(circuitConfig);
        const double referenceIdeal = idealIt != circuitIdeals.end()
            ? std::clamp(idealIt->second, 0.0, 1.0)
            : 1.0;
        const double endpointAnchorMean = curveState.anchorMean;
        constexpr double maximumUnresolvedPlateauAmplitude = 1e-2;

        auto plateauCandidateIt = faultData.lower_bound(adaptiveHighK);
        if (curveState.constantPlateauEndpoint && plateauCandidateIt != faultData.begin()) {
          --plateauCandidateIt;
          const auto [plateauMean, plateauVariance] = plateauCandidateIt->second;
          const double plateauHalfCI =
              NormalDistributionQuantile(confidenceLevel) *
              std::sqrt(std::max(0.0, plateauVariance));
          const double unresolvedPlateauAmplitude =
              std::abs(plateauMean - endpointAnchorMean) + plateauHalfCI +
              NormalDistributionQuantile(confidenceLevel) * std::sqrt(curveState.anchorVariance);
          if (unresolvedPlateauAmplitude <= maximumUnresolvedPlateauAmplitude) {
            curveState.stopped = true;
            curveState.hasBisectBracket = false;
            curveState.bisectLow = 0;
            curveState.bisectHigh = 0;
            continue;
          }
        }

        if (curveState.hasBisectBracket && curveState.bisectHigh > curveState.bisectLow) {
          if (curveState.bisectHigh - curveState.bisectLow <= 1) {
            curveState.stopped = true;
            curveState.hasBisectBracket = false;
            curveState.bisectLow = 0;
            curveState.bisectHigh = 0;
            continue;
          }
          const std::size_t midFaultCount = (curveState.bisectLow + curveState.bisectHigh) / 2;
          if (!sampledFaultCounts.contains(midFaultCount)) {
            newFaultCounts.insert(midFaultCount);
            continue;
          }
          const auto midIt = faultData.find(midFaultCount);
          if (midIt != faultData.end()) {
            const auto [midMean, midVariance] = midIt->second;
            if (MeanMatchesAnchor(
                    midMean,
                    midVariance,
                    endpointAnchorMean,
                    curveState.anchorVariance,
                    confidenceLevel,
                    convergenceThreshold,
                    curveState.assumedEndpoint)) {
              curveState.bisectHigh = midFaultCount;
            } else {
              curveState.bisectLow = midFaultCount;
            }
          }
          if (curveState.bisectHigh - curveState.bisectLow <= 1) {
            curveState.stopped = true;
            curveState.hasBisectBracket = false;
            curveState.bisectLow = 0;
            curveState.bisectHigh = 0;
            continue;
          }
          const std::size_t nextMidFaultCount = (curveState.bisectLow + curveState.bisectHigh) / 2;
          if (nextMidFaultCount > curveState.bisectLow &&
              nextMidFaultCount < curveState.bisectHigh &&
              !sampledFaultCounts.contains(nextMidFaultCount)) {
            newFaultCounts.insert(nextMidFaultCount);
            continue;
          }
        }

        const auto [hasSmallestMatchingBelowHigh, smallestMatchingBelowHigh] = SmallestMatchingFaultCountBelowHigh(
            faultData,
            sampledFaultCounts,
            adaptiveHighK,
            endpointAnchorMean,
            curveState.anchorVariance,
            confidenceLevel,
            convergenceThreshold,
            curveState.assumedEndpoint);
        const auto [hasLargestNonMatchingBelowHigh, largestNonMatchingBelowHigh] = LargestNonMatchingFaultCountBelowHigh(
            faultData,
            sampledFaultCounts,
            adaptiveHighK,
            endpointAnchorMean,
            curveState.anchorVariance,
            confidenceLevel,
            convergenceThreshold,
            curveState.assumedEndpoint);

        if (hasSmallestMatchingBelowHigh && hasLargestNonMatchingBelowHigh &&
            smallestMatchingBelowHigh > largestNonMatchingBelowHigh) {
          curveState.hasBisectBracket = true;
          curveState.bisectLow = largestNonMatchingBelowHigh;
          curveState.bisectHigh = smallestMatchingBelowHigh;
          const std::size_t bracketMidFaultCount = (curveState.bisectLow + curveState.bisectHigh) / 2;
          if (bracketMidFaultCount > curveState.bisectLow &&
              bracketMidFaultCount < curveState.bisectHigh &&
              !sampledFaultCounts.contains(bracketMidFaultCount)) {
            newFaultCounts.insert(bracketMidFaultCount);
            continue;
          }
          if (curveState.bisectHigh - curveState.bisectLow <= 1) {
            curveState.stopped = true;
            curveState.hasBisectBracket = false;
            curveState.bisectLow = 0;
            curveState.bisectHigh = 0;
            continue;
          }
        }

        const std::size_t searchFromFaultCount =
            (hasLargestNonMatchingBelowHigh && largestNonMatchingBelowHigh >= adaptiveLowK)
                ? largestNonMatchingBelowHigh
                : adaptiveLowK;
        const auto searchFromIt = faultData.find(searchFromFaultCount);
        if (searchFromIt != faultData.end()) {
          const auto [searchMean, searchVariance] = searchFromIt->second;
          if (MeanMatchesAnchor(
                  searchMean,
                  searchVariance,
                  endpointAnchorMean,
                  curveState.anchorVariance,
                  confidenceLevel,
                  convergenceThreshold,
                  curveState.assumedEndpoint)) {
            curveState.stopped = true;
            continue;
          }
          if (ClassifyFaultStratum(searchMean, searchVariance, referenceIdeal) == 3) {
            curveState.stopped = true;
            continue;
          }
        }

        if (!hasSmallestMatchingBelowHigh) {
          const std::size_t doubledFaultCount =
              std::min(adaptiveHighK - 1, std::max(searchFromFaultCount + 1, searchFromFaultCount * 2));
          if (doubledFaultCount > searchFromFaultCount && doubledFaultCount < adaptiveHighK &&
              !sampledFaultCounts.contains(doubledFaultCount)) {
            curveState.hasPendingK = true;
            curveState.pendingK = doubledFaultCount;
            newFaultCounts.insert(doubledFaultCount);
            continue;
          }
          curveState.stopped = true;
          continue;
        }

        curveState.stopped = true;
      }
    }
  }

  return newFaultCounts;
}

std::map<std::int64_t, std::map<std::size_t, ExperimentStats>> Experiment::Import(
    const double& referanceNoiseParameter,
    const std::vector<double>& targetNoiseParameters,
    const std::set<std::size_t>& relevantFaultCounts,
    const std::string& decoderIdentifier,
    const std::size_t trialBatchSize,
    const double confidenceLevel,
    const bool showProgress) const {
  std::map<std::int64_t, std::map<std::size_t, ExperimentStats>> allResults;
  const bool tracksConfigurationAcceptance = Encoding::CheckRejectionSupport(encodingScheme);

  const std::string normalizedDecoderIdentifier = Decoding::ConstructDecoderIdentifier(decoderIdentifier);
  auto experimentPaths = GetExperimentPaths();
  if (!experimentPaths.contains(normalizedDecoderIdentifier)) {
    throw std::runtime_error(
        "Experiment::Import: decoder identifier not found in experiment paths: " + normalizedDecoderIdentifier);
  }
  if (relevantFaultCounts.empty()) {
    throw std::runtime_error("Experiment::Import: relevantFaultCounts must not be empty.");
  }
  const std::set<double> uniqueTargets(targetNoiseParameters.begin(), targetNoiseParameters.end());
  std::set<double> alwaysAcceptTargetNoiseParameters;
  constexpr double distributionEqualityTolerance = 1e-12;
  for (const auto targetNoiseParameter : uniqueTargets) {
    if (circuit().noise.localization().CheckLocalizedSamplingDistributionEquality(
            circuit().noise,
            referanceNoiseParameter,
            targetNoiseParameter,
            distributionEqualityTolerance)) {
      alwaysAcceptTargetNoiseParameters.insert(targetNoiseParameter);
    }
  }
  std::vector<double> rejectTargets;
  rejectTargets.reserve(uniqueTargets.size());
  for (const auto targetNoiseParameter : uniqueTargets) {
    if (!alwaysAcceptTargetNoiseParameters.contains(targetNoiseParameter)) {
      rejectTargets.push_back(targetNoiseParameter);
    }
  }
  const bool hasRejectTargets = !rejectTargets.empty();
  const std::filesystem::path referenceDataDirectory =
      DATA_PATH / experimentPaths.at(normalizedDecoderIdentifier) /
      ToScientificString(referanceNoiseParameter);
  const std::string firstFaultCount =
      std::to_string(*relevantFaultCounts.begin());
  const std::filesystem::path cumulativeTimestampReference =
      referenceDataDirectory / TrialStorageFile(GetSimulatorIdentifier(), *relevantFaultCounts.begin(), "cumulative_stats.bin");
  const std::filesystem::path rawTimestampReference =
      referenceDataDirectory / TrialStorageFile(GetSimulatorIdentifier(), *relevantFaultCounts.begin(), "data.bin.zst");
  const std::filesystem::path rejectedTimestampReference =
      referenceDataDirectory /
      TrialStorageFile(GetSimulatorIdentifier(), *relevantFaultCounts.begin(), "rejected_configurations.bin.zst");
  std::filesystem::path timestampReferenceDataFile =
      !hasRejectTargets && std::filesystem::exists(cumulativeTimestampReference)
          ? cumulativeTimestampReference
          : rawTimestampReference;
  if (tracksConfigurationAcceptance) {
    if (!std::filesystem::exists(rejectedTimestampReference)) {
      throw std::runtime_error(
          "Experiment::Import: missing rejected-configuration data: " +
          rejectedTimestampReference.string());
    }
    if (std::filesystem::last_write_time(rejectedTimestampReference) >
        std::filesystem::last_write_time(timestampReferenceDataFile)) {
      timestampReferenceDataFile = rejectedTimestampReference;
    }
  }
  const std::filesystem::path timeStampFile =
      RESULTS_PATH / "CollatedData" / experimentPaths.at(normalizedDecoderIdentifier) /
      (ToScientificString(referanceNoiseParameter) + "_timestamp.bin");
  const std::filesystem::path collatedFaultDataFile =
      RESULTS_PATH / "CollatedData" / experimentPaths.at(normalizedDecoderIdentifier) /
      (ToScientificString(referanceNoiseParameter) + "_data.bin");

  if (hasRejectTargets &&
      FileTimestampMatches(timestampReferenceDataFile, timeStampFile) &&
      std::filesystem::exists(collatedFaultDataFile)) {
    return ReadStratifiedRejectionResults(collatedFaultDataFile);
  }

  const double massCoverage = std::clamp(confidenceLevel / 100.0, 0.0, 1.0);
  std::size_t readBatchSize = trialBatchSize;
  if (readBatchSize == 0) {
    readBatchSize = 1;
  }
  for (const auto targetNoiseParameter : targetNoiseParameters) {
    for (const auto faultCount : relevantFaultCounts) {
      allResults[QuantizeDouble(targetNoiseParameter)][faultCount] = ExperimentStats{};
    }
  }
  const std::size_t rejectCount = rejectTargets.size();
  const auto& localization = circuit().noise.localization();
  const auto& noise = circuit().noise;

  if (hasRejectTargets) {
    std::vector<double> noiseParametersForWarmup;
    noiseParametersForWarmup.reserve(rejectCount + 1);
    noiseParametersForWarmup.push_back(referanceNoiseParameter);
    noiseParametersForWarmup.insert(noiseParametersForWarmup.end(), rejectTargets.begin(), rejectTargets.end());
    localization.WarmSamplingDistributionsForNoiseParameters(noise, noiseParametersForWarmup);
  }

  ProgressBar progressBar(relevantFaultCounts.size());
  for (const auto faultCount : relevantFaultCounts) {
    if (showProgress) {
      progressBar.StartTask(ToScientificString(referanceNoiseParameter) + " | " + std::to_string(faultCount));
    }

    const std::filesystem::path faultCountDataFile =
        DATA_PATH / experimentPaths.at(normalizedDecoderIdentifier) / ToScientificString(referanceNoiseParameter) /
        TrialStorageFile(GetSimulatorIdentifier(), faultCount, "data.bin.zst");
    const std::filesystem::path rejectedConfigurationDataFile =
        DATA_PATH / experimentPaths.at(normalizedDecoderIdentifier) /
        ToScientificString(referanceNoiseParameter) /
        TrialStorageFile(GetSimulatorIdentifier(), faultCount, "rejected_configurations.bin.zst");
    ExperimentStats alwaysAcceptStats;
    bool loadedAlwaysAcceptStats = false;
    if (!alwaysAcceptTargetNoiseParameters.empty()) {
      const std::filesystem::path cumulativeStatsFile =
          DATA_PATH / experimentPaths.at(normalizedDecoderIdentifier) /
          ToScientificString(referanceNoiseParameter) /
          TrialStorageFile(GetSimulatorIdentifier(), faultCount, "cumulative_stats.bin");
      if (std::filesystem::exists(cumulativeStatsFile)) {
        // Equal conditional distributions require no per-trial rejection reweighting. Import the
        // accumulated sufficient statistics directly so previously compacted raw trials remain
        // usable and their exact sample count is preserved.
        alwaysAcceptStats = ReadExperimentStatsFromFile(cumulativeStatsFile);
        loadedAlwaysAcceptStats = true;
      }
    }

    const bool needsRawTrialData = hasRejectTargets ||
        (!alwaysAcceptTargetNoiseParameters.empty() && !loadedAlwaysAcceptStats);
    std::ifstream fin;
    if (needsRawTrialData) {
      fin.open(faultCountDataFile, std::ios::binary);
      if (!fin.is_open()) {
        throw std::runtime_error("Experiment::Import: failed to open data file: " + faultCountDataFile.string());
      }
    }

    std::vector<double> referenceEventLogProbabilities;
    std::vector<double> targetEventLogProbabilitiesFlat;
    std::vector<double> trialWeight;
    std::vector<double> trialExpectation;
    std::vector<std::uint8_t> configurationAccepted;
    std::vector<TrialData> trialBatch;
    trialBatch.reserve(readBatchSize);

    std::vector<TrialData> compressedTrialBatch;
    while (needsRawTrialData && ReadCompressedTrialDataBatch(fin, compressedTrialBatch)) {
      for (auto& trialData : compressedTrialBatch) {
        if (!alwaysAcceptTargetNoiseParameters.empty() && !loadedAlwaysAcceptStats) {
          AccumulateExperimentStats(
              alwaysAcceptStats,
              trialData.trialWeight,
              trialData.trialExpectation,
              1.0,
              tracksConfigurationAcceptance ? 1.0 : 0.0);
        }
        if (hasRejectTargets) {
          trialBatch.push_back(std::move(trialData));
          if (trialBatch.size() >= readBatchSize) {
            AppendImportTrialBatch(
                trialBatch,
                hasRejectTargets,
                rejectCount,
                rejectTargets,
                referanceNoiseParameter,
                localization,
                noise,
                trialWeight,
                trialExpectation,
                configurationAccepted,
                referenceEventLogProbabilities,
                targetEventLogProbabilitiesFlat);
          }
        }
      }
    }
    if (hasRejectTargets) {
      AppendImportTrialBatch(
          trialBatch,
          hasRejectTargets,
          rejectCount,
          rejectTargets,
          referanceNoiseParameter,
          localization,
          noise,
          trialWeight,
          trialExpectation,
          configurationAccepted,
          referenceEventLogProbabilities,
          targetEventLogProbabilitiesFlat);
    }
    if (fin.is_open()) {
      fin.close();
    }

    if (tracksConfigurationAcceptance &&
        (hasRejectTargets ||
         (!alwaysAcceptTargetNoiseParameters.empty() && !loadedAlwaysAcceptStats))) {
      std::ifstream rejectedIn(rejectedConfigurationDataFile, std::ios::binary);
      if (!rejectedIn.is_open()) {
        throw std::runtime_error(
            "Experiment::Import: failed to open rejected-configuration file: " +
            rejectedConfigurationDataFile.string());
      }
      std::vector<RejectedTrialData> configurations;
      while (ReadCompressedRejectedConfigurationBatch(rejectedIn, configurations)) {
        if (!alwaysAcceptTargetNoiseParameters.empty() && !loadedAlwaysAcceptStats) {
          alwaysAcceptStats.totalConfigurationAttempts += configurations.size();
        }
        if (hasRejectTargets) {
          AppendImportRejectedConfigurationBatch(
              configurations,
              rejectCount,
              rejectTargets,
              referanceNoiseParameter,
              localization,
              noise,
              trialWeight,
              trialExpectation,
              configurationAccepted,
              referenceEventLogProbabilities,
              targetEventLogProbabilitiesFlat);
        }
      }
    }

    for (const auto targetNoiseParameter : alwaysAcceptTargetNoiseParameters) {
      allResults[QuantizeDouble(targetNoiseParameter)][faultCount] = alwaysAcceptStats;
    }

    if (hasRejectTargets) {
      const std::size_t rowCount = trialWeight.size();
      const auto logImportRejectionCutoffs = ComputeImportRejectionCutoffs(
          rowCount,
          rejectCount,
          massCoverage,
          referenceEventLogProbabilities,
          targetEventLogProbabilitiesFlat);
      const auto rejectStats = AccumulateImportRejectionStats(rowCount,
          rejectCount,
          logImportRejectionCutoffs,
          referenceEventLogProbabilities,
          targetEventLogProbabilitiesFlat,
          trialWeight,
          trialExpectation,
          configurationAccepted,
          tracksConfigurationAcceptance);

      for (std::size_t j = 0; j < rejectCount; ++j) {
        allResults[QuantizeDouble(rejectTargets[j])][faultCount] = rejectStats[j];
      }
    }
    if (showProgress) {
      progressBar.EndTask("Rejection Sampling | " + ToScientificString(referanceNoiseParameter));
    }
  }

  WriteStratifiedRejectionResults(collatedFaultDataFile, allResults);
  WriteFileTimestamp(timestampReferenceDataFile, timeStampFile);

  return allResults;
}

std::unordered_map<std::string, std::filesystem::path> Experiment::GetExperimentPaths() const {
  std::unordered_map<std::string, std::filesystem::path> experimentPaths;

  std::filesystem::path experimentPath = circuit().GetCircuitIdentifier(true);
  experimentPath /= circuit().encoding().GetEncodingIdentifier(true);
  experimentPath /= circuit().noise.GetNoiseCacheIdentifier(true);
  experimentPath /= circuit().noise.GetPhysicalMetric(true);
  experimentPath /= "NoisePlacement";
  experimentPath /= circuit().noise.GetNoisePlacementIdentifier();
  experimentPath /= Simulator::ConstructSimulatorIdentifier(GetSimulatorIdentifier(), true);
  for (const auto& decoderName : circuit().decoding.GetDecoderIdentifiers(true)) {
    experimentPaths[decoderName] = experimentPath;
    experimentPaths[decoderName] /= Decoding::ConstructDecoderIdentifier(decoderName, true);
  }
  return experimentPaths;
}

std::filesystem::path Experiment::GetExperimentPath(
    const std::string& circuitConfig,
    const std::string& encodingScheme,
    const std::string& noiseScheme,
    const std::string& physicalMetric,
    const std::string& simulatorIdentifier,
    const std::string& decoderName,
    NoisePlacement noisePlacement,
    const double decompositionApproximationTolerance) {
  std::filesystem::path experimentPath = Circuit::ConstructCircuitIdentifier(circuitConfig, true);
  experimentPath /= Encoding::ConstructEncodingIdentifier(encodingScheme, true);
  experimentPath /= Noise::ConstructNoiseCacheIdentifier(
      noiseScheme,
      decompositionApproximationTolerance,
      true);
  experimentPath /= FilesystemPathSanitizer(physicalMetric);
  experimentPath /= "NoisePlacement";
  experimentPath /= Noise::ConstructNoisePlacementIdentifier(noisePlacement);
  experimentPath /= Simulator::ConstructSimulatorIdentifier(simulatorIdentifier, true);
  experimentPath /= Decoding::ConstructDecoderIdentifier(decoderName, true);
  return experimentPath;
}

bool Experiment::CollationUpToDate(
    const std::string& circuitConfig,
    const std::string& encodingScheme,
    const std::string& noiseScheme,
    const std::string& decoderName) const {
  std::filesystem::path collatedDataDir = RESULTS_PATH / "CollatedData";
  std::filesystem::path experimentPath = Experiment::GetExperimentPath(
      circuitConfig,
      encodingScheme,
      noiseScheme,
      physicalMetric,
      GetSimulatorIdentifier(),
      decoderName,
      GetNoisePlacement(),
      circuit().noise.GetDecompositionApproximationTolerance());
  std::vector<double> noiseParameters;
  try {
    noiseParameters = GetNoiseParameters(decoderName);
  } catch (const std::runtime_error&) {
    return false;
  }
  for (const auto& referenceChannelInfidelity : noiseParameters) {
    const auto relevantFaultCounts = GetFaultCountsWithDataOnDisk(referenceChannelInfidelity, decoderName);
    if (relevantFaultCounts.empty()) {
      return false;
    }

    std::filesystem::path dataFile = DATA_PATH / experimentPath / ToScientificString(referenceChannelInfidelity) / TrialStorageFile(GetSimulatorIdentifier(), *relevantFaultCounts.begin(), "data.bin.zst");
    if (Encoding::CheckRejectionSupport(encodingScheme)) {
      const std::filesystem::path rejectedDataFile =
          DATA_PATH / experimentPath /
          ToScientificString(referenceChannelInfidelity) /
          TrialStorageFile(GetSimulatorIdentifier(), *relevantFaultCounts.begin(), "rejected_configurations.bin.zst");
      if (!std::filesystem::exists(rejectedDataFile)) {
        return false;
      }
      if (std::filesystem::last_write_time(rejectedDataFile) >
          std::filesystem::last_write_time(dataFile)) {
        dataFile = rejectedDataFile;
      }
    }
    std::filesystem::path timestampFile = collatedDataDir / experimentPath / (ToScientificString(referenceChannelInfidelity) + "_timestamp.bin");
    if (!FileTimestampMatches(dataFile, timestampFile)) {
      return false;
    }
  }

  return true;
}

std::vector<double> Experiment::GetChannelInfidelityList(
    double noiseParameter) const {
  const auto [lowerBound, upperBound, resolution] = circuit().noise.GetChannelInfidelityRange();
  const auto channelInfidelities = GenerateRange(lowerBound, upperBound, resolution);
  if (noiseParameter == -1) {
    return channelInfidelities;
  }
  if (!useRejectionSampling) {
    return {noiseParameter};
  }

  std::vector<double> coveredInfidelities;
  for (const double channelInfidelity : channelInfidelities) {
    if (QuantizeDouble(circuit().noise.localization().GetReferenceNoiseParameter(channelInfidelity)) ==
        QuantizeDouble(noiseParameter)) {
      coveredInfidelities.push_back(channelInfidelity);
    }
  }
  return coveredInfidelities;
}

void Experiment::UpdateNoiseParameter(
    double noiseParameter,
    std::size_t faultCount) {
  batchData.clear();
  batchStatistics.clear();
  auto [currentNoiseParameter, currentFaultCount] = circuit().noise.localization().GetNoiseParameter();
  if (noiseParameter != currentNoiseParameter) {
    convergedFaultCountResults.clear();
    adaptiveCurveStates.clear();
    std::size_t locationCount = GetFaultLocationCount();
    if (locationCount == 0) {
      locationCount = 1;
    }
    adaptiveHighK = locationCount;
    adaptiveLowK = MinimumNonIdealFaultCount();
    if (useFaultCountRange) {
      adaptiveHighK = std::min(maxFaultCount, locationCount);
      adaptiveLowK = std::max(std::max(std::size_t{1}, minFaultCount), adaptiveLowK);
    }
    if (useFaultCountRange) {
      adaptiveLowK = std::clamp(adaptiveLowK, std::max(std::size_t{1}, minFaultCount), adaptiveHighK);
    } else {
      adaptiveLowK = std::clamp(adaptiveLowK, std::size_t{1}, adaptiveHighK);
    }
    maxEndpointProbeCompleted = false;
  }

  circuit().noise.localization().UpdateNoiseParameter(noiseParameter, faultCount);
  if (currentNoiseParameter != noiseParameter) {
    circuit().noise.localization().ConstructNoiseMap(circuit().encoding, circuit().noise);
    circuit().decoding.RefreshDecoderWeights(
        circuit().encoding,
        circuit().noise,
        circuit().GetCircuitIdentifier());
  }

  for (std::size_t workerIndex = 0; workerIndex < workers.size(); ++workerIndex) {
    Circuit& worker = workers[workerIndex];
    worker().noise.localization().UpdateNoiseParameter(noiseParameter, faultCount);
    if (currentNoiseParameter != noiseParameter) {
      worker().noise.localization().ConstructNoiseMap(worker().encoding, worker().noise);
      worker().decoding.RefreshDecoderWeights(
          worker().encoding,
          worker().noise,
          worker().GetCircuitIdentifier());
    }
  }

  LoadCumulativeStatsForActiveStratum();
}

std::uint64_t Experiment::GetCumulativeTrialCount() const {
  std::uint64_t cumulativeTrialCount = 0;
  for (const auto& [decoder, circuitStatistics] : batchStatistics) {
    (void)(decoder);
    for (const auto& [circuitConfig, statistics] : circuitStatistics) {
      (void)(circuitConfig);
      const auto packedStatTotals = SumExperimentStats(statistics);
      const double totalNumTrials = packedStatTotals.totalNumTrials;
      if (totalNumTrials > 0.0) {
        cumulativeTrialCount = std::max(
            cumulativeTrialCount,
            static_cast<std::uint64_t>(totalNumTrials));
      }
    }
  }
  return cumulativeTrialCount;
}

void Experiment::LoadCumulativeStatsForActiveStratum() {
  batchStatistics.clear();
  if (ShouldInvalidateDataCache("Data", "")) {
    return;
  }

  const auto [noiseParameter, faultCount] = circuit().noise.localization().GetNoiseParameter();
  const auto& circuitIdeals = circuit().GetIdealCircuitObservableExpectation();
  const auto decoderIdentifiers = circuit().decoding.GetDecoderIdentifiers(false);
  if (circuitIdeals.empty() || decoderIdentifiers.empty()) {
    return;
  }

  std::unordered_map<std::string, std::unordered_map<std::string, std::vector<ExperimentStats>>> loadedStatistics;
  for (const auto& decoder : decoderIdentifiers) {
    for (const auto& [circuitConfig, idealExpectation] : circuitIdeals) {
      (void)(idealExpectation);
      const std::filesystem::path statsFilePath =
          DATA_PATH / GetExperimentPath(
              circuitConfig,
              encodingScheme,
              noiseScheme,
              physicalMetric,
              GetSimulatorIdentifier(),
              decoder,
              GetNoisePlacement(),
              circuit().noise.GetDecompositionApproximationTolerance()) /
          ToScientificString(noiseParameter) / TrialStorageFile(GetSimulatorIdentifier(), faultCount, "cumulative_stats.bin");

      if (!std::filesystem::exists(statsFilePath)) {
        batchStatistics.clear();
        return;
      }

      ExperimentStats stats;
      try {
        stats = ReadExperimentStatsFromFile(statsFilePath);
      } catch (const std::exception&) {
        batchStatistics.clear();
        return;
      }

      if (stats.totalNumTrials <= 0.0) {
        batchStatistics.clear();
        return;
      }
      loadedStatistics[decoder][circuitConfig].push_back(stats);
    }
  }

  batchStatistics = std::move(loadedStatistics);
}

std::vector<double> Experiment::GetNoiseParameters(const std::string& decoderName) const {
  if (!useRejectionSampling) {
    const auto [lowerBound, upperBound, resolution] =
        circuit().noise.GetChannelInfidelityRange();
    return GenerateRange(lowerBound, upperBound, resolution);
  }

  std::optional<std::vector<double>> availableReferences;
  if (!decoderName.empty()) {
    availableReferences.emplace();
    const auto paths = GetExperimentPaths();
    const auto decoder = Decoding::ConstructDecoderIdentifier(decoderName);
    if (paths.contains(decoder)) {
      const auto directory = DATA_PATH / paths.at(decoder);
      if (std::filesystem::exists(directory)) {
        for (const auto& entry : std::filesystem::directory_iterator(directory)) {
          if (!entry.is_directory()) {
            continue;
          }
          const auto name = entry.path().filename().string();
          std::size_t consumed = 0;
          double reference;
          try {
            reference = std::stod(name, &consumed);
          } catch (const std::exception&) {
            continue;
          }
          if (consumed == name.size() && std::isfinite(reference) && reference >= 0.0 &&
              !GetFaultCountsWithDataOnDisk(reference, decoder).empty()) {
            availableReferences->push_back(reference);
          }
        }
      }
    }
    std::sort(availableReferences->begin(), availableReferences->end());
  }

  std::vector<std::string> componentCircuitIdentifiers;
  if (decoderName.empty()) {
    const auto circuitIdentifier = circuit().GetCircuitIdentifier();
    const auto components = Circuit::GetComponentCircuitConfigurations(circuitIdentifier);
    if (components.size() > 1) {
      auto noise = circuit().noise;
      const auto simulationCircuits = Circuit::ResolveCompositeCircuitConfigurations(circuitIdentifier, noise);
      if (simulationCircuits.size() == 1 && simulationCircuits.front() == circuitIdentifier) {
        componentCircuitIdentifiers = components;
      }
    }
  }

  return circuit().noise.localization().GetNoiseParameters(
      circuit().GetCircuitIdentifier(true),
      circuit().noise,
      circuit().encoding,
      minimumRejectionAcceptance,
      availableReferences,
      componentCircuitIdentifiers);
}

std::vector<std::pair<std::size_t, double>> Experiment::GetFaultDistribution(double noiseParameter) const {
  return circuit().noise.localization().GetFaultDistribution(circuit().GetCircuitIdentifier(true), circuit().noise, circuit().encoding, noiseParameter);
}

const std::string& Experiment::GetSimulatorIdentifier() const {
  return simulatorIdentifier;
}

const std::string& Experiment::GetPhysicalMetric() const {
  return physicalMetric;
}

NoisePlacement Experiment::GetNoisePlacement() const {
  return circuit().noise.GetConfiguredNoisePlacement();
}

bool Experiment::HasSharedConditionalFaultDistribution(
    const std::vector<double>& noiseParameters) const {
  if (noiseParameters.size() < 2) {
    return true;
  }
  constexpr double distributionEqualityTolerance = 1e-12;
  const double referenceNoiseParameter = noiseParameters.front();
  for (std::size_t index = 1; index < noiseParameters.size(); ++index) {
    if (!circuit().noise.localization().CheckLocalizedSamplingDistributionEquality(
            circuit().noise,
            referenceNoiseParameter,
            noiseParameters[index],
            distributionEqualityTolerance)) {
      return false;
    }
  }
  return true;
}

std::size_t Experiment::GetFaultLocationCount() const {
  return circuit().noise.localization().GetFaultLocationCount();
}

double Experiment::GetTrialWeightDenormalizationFactor(std::size_t faultCount) const {
  return circuit().noise.localization().GetTrialWeightDenormalizationFactor(faultCount);
}

void Experiment::StageActiveStratumFromBatchStatistics(
    const double confidenceLevel,
    const std::vector<std::string>& estimators) {
  const auto [noiseParameter, faultCount] = circuit().noise.localization().GetNoiseParameter();
  (void)(noiseParameter);
  const double trialWeightDenormalization = GetTrialWeightDenormalizationFactor(faultCount);
  const bool useIS =
      std::find(estimators.begin(), estimators.end(), "IS") != estimators.end();
  const bool useNIS =
      std::find(estimators.begin(), estimators.end(), "NIS") != estimators.end();
  const bool useRIS =
      std::find(estimators.begin(), estimators.end(), "RIS") != estimators.end();

  for (const auto& decoder : circuit().decoding.GetDecoderIdentifiers(true)) {
    if (!batchStatistics.contains(decoder)) {
      continue;
    }
    for (const auto& [circuitConfig, statistics] : batchStatistics.at(decoder)) {
      if (statistics.empty()) {
        continue;
      }
      const auto packedStatTotals = SumExperimentStats(statistics);
      const double totalWeightSum = packedStatTotals.totalWeightSum;
      const double totalSqrWeightSum = packedStatTotals.totalSqrWeightSum;
      const double totalWeightExpectSum = packedStatTotals.totalWeightExpectSum;
      const double totalSqrWeightExpectSum = packedStatTotals.totalSqrWeightExpectSum;
      const double totalSqrWeightSqrExpectSum = packedStatTotals.totalSqrWeightSqrExpectSum;
      const double totalNumTrials = packedStatTotals.totalNumTrials;

      if (useNIS && totalWeightSum > 0.0) {
        auto [mean, variance, lowerCI, upperCI] = ComputeNISEstimators(
            totalWeightSum,
            totalWeightExpectSum,
            totalSqrWeightExpectSum,
            totalSqrWeightSqrExpectSum,
            totalSqrWeightSum,
            confidenceLevel);
        (void)(lowerCI);
        (void)(upperCI);
        convergedFaultCountResults["NIS"][decoder][circuitConfig][faultCount] =
            {mean, variance};
      }
      if (useIS && totalNumTrials > 0.0) {
        auto [mean, variance, lowerCI, upperCI] = ComputeMinimumVarianceISEstimators(
            trialWeightDenormalization,
            totalWeightSum,
            totalSqrWeightSum,
            totalWeightExpectSum,
            totalSqrWeightExpectSum,
            totalSqrWeightSqrExpectSum,
            totalNumTrials,
            confidenceLevel);
        (void)(lowerCI);
        (void)(upperCI);
        convergedFaultCountResults["IS"][decoder][circuitConfig][faultCount] =
            {mean, variance};
      }
      if (useRIS && totalNumTrials > 0.0) {
        auto [mean, variance, lowerCI, upperCI] = ComputeRegressionISEstimators(
            trialWeightDenormalization,
            totalWeightSum,
            totalSqrWeightSum,
            totalWeightExpectSum,
            totalSqrWeightExpectSum,
            totalSqrWeightSqrExpectSum,
            totalNumTrials,
            confidenceLevel);
        (void)(lowerCI);
        (void)(upperCI);
        convergedFaultCountResults["RIS"][decoder][circuitConfig][faultCount] =
            {mean, variance};
      }
    }
  }
}

void Experiment::RecordMaxFaultEndpointStratum(
    const std::size_t faultCount,
    const std::vector<std::string>& estimators,
    double confidenceLevel,
    double convergenceThreshold) {
  maxEndpointProbeCompleted = true;
  bool hasAllEstimatorEndpoints = true;
  for (const auto& estimator : estimators) {
    bool estimatorHasEndpoint = false;
    if (convergedFaultCountResults.contains(estimator)) {
      for (const auto& [decoderName, circuitFaultData] :
           convergedFaultCountResults.at(estimator)) {
        (void)(decoderName);
        for (const auto& [circuitConfig, faultData] : circuitFaultData) {
          (void)(circuitConfig);
          if (faultData.contains(faultCount)) {
            estimatorHasEndpoint = true;
            break;
          }
        }
        if (estimatorHasEndpoint) {
          break;
        }
      }
    }
    hasAllEstimatorEndpoints = hasAllEstimatorEndpoints && estimatorHasEndpoint;
  }
  if (!hasAllEstimatorEndpoints) {
    StageActiveStratumFromBatchStatistics(confidenceLevel, estimators);
  }
  for (const auto& [estimator, decoderFaultData] : convergedFaultCountResults) {
    for (const auto& [decoderName, circuitFaultData] : decoderFaultData) {
      for (const auto& [circuitConfig, faultData] : circuitFaultData) {
        const auto faultIt = faultData.find(faultCount);
        if (faultIt == faultData.end()) {
          continue;
        }
        AdaptiveCurveState& curveState =
            adaptiveCurveStates[estimator][decoderName][circuitConfig];
        RecordAdaptiveCurveEndpoint(faultData, curveState, confidenceLevel, convergenceThreshold,
            GetUnweightedEndpointFidelity(faultCount, decoderName, circuitConfig));
      }
    }
  }
}
