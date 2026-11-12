////////////////////////////////////////////////////////////
/// @file Experiment.cpp
/// @brief Implementation of the Experiment class for configured circuit experiments.
///
/// Implements batch execution, persistence, convergence checks, adaptive fault-count selection,
/// reference-data import, and fitted uncertainty propagation for configured circuits.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Experiment.hpp"

#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Utility/Process.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Simulation/Visualization/CircuitTrace.hpp>

#include <alglib/optimization.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <execution>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <syncstream>

////////////////////////////////////////////////////////////
/// @brief Milliseconds Run() waits after a failed encoding run, multiplied by the number of failures so far.
////////////////////////////////////////////////////////////
static constexpr int RUN_RETRY_BACKOFF_MILLISECONDS = 100;

////////////////////////////////////////////////////////////
/// @brief Weak-noise strengths whose fault distributions give the structural fault-probability scaling exponent.
////////////////////////////////////////////////////////////
static constexpr std::array<double, 3> WEAK_NOISE_SCALING_STRENGTHS = {1e-7, 1e-6, 1e-5};

////////////////////////////////////////////////////////////
/// @brief Multiples of the reference strength whose fault distributions give the fault-probability scaling exponent
///        during collation; the reference itself (1) must succeed, and a neighbor that fails is left out.
////////////////////////////////////////////////////////////
static constexpr std::array<double, 3> COLLATION_SCALING_STRENGTH_MULTIPLIERS = {0.5, 1.0, 2.0};

////////////////////////////////////////////////////////////
/// @brief Ratio of the lower to the upper strength of the pair that estimates one point's fault-probability scaling
///        exponent.
////////////////////////////////////////////////////////////
static constexpr double SCALING_EXPONENT_PROBE_RATIO = 0.1;

////////////////////////////////////////////////////////////
/// @brief Tolerance within which two strengths' localized sampling distributions count as equal.
////////////////////////////////////////////////////////////
static constexpr double DISTRIBUTION_EQUALITY_TOLERANCE = 1e-12;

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
    : circuit(
          circuitName,
          noiseScheme,
          noiseRange,
          physicalMetric,
          encodingScheme,
          decoderNames,
          simulatorIdentifier,
          quickSimulation,
          noisePlacement,
          decompositionApproximationTolerance),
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
      confidenceLevel(confidenceLevel) {
}

std::string Experiment::GetCollationContext(const std::vector<double>& noiseParameters) const {
  std::ostringstream context;
  context << circuit().CheckQuickSimulation() << ':' << useRejectionSampling << ':' << interpolateFaultCounts << ':'
          << useFaultCountRange << ':' << minFaultCount << ':' << maxFaultCount << ':'
          << circuit().noise.localization().GetImportContextIdentity(circuit().noise, noiseParameters);
  return context.str();
}

void Experiment::Run(std::size_t batchSize, bool parallel, std::size_t maxWorkers) {
  if (batchSize == 0) {
    throw std::invalid_argument("Experiment::Run: batchSize must be positive.");
  }

  std::size_t workerLimit = UsableCoreCount();
  if (workerLimit == 0) {
    workerLimit = 1;
  }
  if (workerLimit > 1) {
    --workerLimit;
  }
  if (maxWorkers > 0) {
    workerLimit = std::min(workerLimit, maxWorkers);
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
    taskPerThread[workerIndex] = baseTasks + ((workerIndex < extraTaskCount) ? 1 : 0);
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
            std::this_thread::sleep_for(std::chrono::milliseconds(RUN_RETRY_BACKOFF_MILLISECONDS * retryCount));
            if (Verbose()) {
              std::osyncstream(std::cerr) << "Warning: error while running experiment: " << e.what() << " (Attempt "
                                          << retryCount << " of " << maxRetries << ")\n";
            }
            if (retryCount == maxRetries) {
              throw std::runtime_error("Max retries reached while running an experiment.");
            }
          }
        }
      } catch (const std::exception& e) {
        std::osyncstream(std::cerr) << "\nError during execution: " << e.what() << ". Skipping this run.\n";
      }
    }
    return threadResults;
  };

  if (parallel) {
    // par, not par_unseq: workers sleep between retries, catch exceptions and print, which unsequenced execution does
    // not permit.
    std::transform(
        std::execution::par,
        workerIndices.begin(),
        workerIndices.end(),
        partialResults.begin(),
        [&](std::size_t workerIndex) { return RunTrialsOnWorker(workers[workerIndex], taskPerThread[workerIndex]); });
  } else {
    std::transform(
        std::execution::seq,
        workerIndices.begin(),
        workerIndices.end(),
        partialResults.begin(),
        [&](std::size_t workerIndex) { return RunTrialsOnWorker(workers[workerIndex], taskPerThread[workerIndex]); });
  }

  batchData.clear();
  batchRejectedConfigurations.clear();
  batchProposalSeeds.clear();
  for (auto& threadResults : partialResults) {
    for (auto& runResult : threadResults) {
      if (!runResult.proposalSeeds.empty()) {
        batchProposalSeeds.push_back(std::move(runResult.proposalSeeds));
      }
      for (auto& [decoder, circuitData] : runResult.acceptedTrials) {
        for (auto& [circuitConfig, trials] : circuitData) {
          auto& destination = batchData[decoder][circuitConfig];
          destination.insert(
              destination.end(), std::make_move_iterator(trials.begin()), std::make_move_iterator(trials.end()));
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
  const bool storesRejectedConfigurations = Encoding::CheckRejectionSupport(encodingScheme);
  const auto activePaths = GetExperimentPaths();

  for (const auto& [decoder, contexts] : batchRejectedConfigurations) {
    for (const auto& [context, attempts] : contexts) {
      batchData[decoder].try_emplace(context);
    }
  }
  for (auto& [decoder, decoderData] : batchData) {
    for (auto& [circuitConfig, batchTrialData] : decoderData) {
      std::filesystem::path exportPath = DATA_PATH /
          ((circuitConfig == circuit().GetCircuitIdentifier())
               ? activePaths.at(Decoding::ConstructDecoderIdentifier(decoder))
               : GetExperimentPath(
                     circuitConfig,
                     encodingScheme,
                     noiseScheme,
                     physicalMetric,
                     GetSimulatorIdentifier(),
                     decoder,
                     GetNoisePlacement(),
                     circuit().noise.GetDecompositionApproximationTolerance(),
                     circuit().noise.GetNoiseCacheIdentifier())) /
          ToScientificString(noiseParameter);
      const std::filesystem::path experimentFolder = exportPath.parent_path();
      const std::filesystem::path replaySetupDirectory = experimentFolder / "ReplaySetup";
      const std::filesystem::path dataFilePath =
          exportPath / TrialStorageFile(GetSimulatorIdentifier(), faultCount, "data.bin.zst");
      if (!experimentFolderWriteLocks.contains(experimentFolder)) {
        auto writeLock = AcquireExperimentFolderWriteLock(experimentFolder);
        if (!circuit().encoding().ReplaySetupMatches(replaySetupDirectory, circuitConfig)) {
          ClearStoredExperimentRecords(experimentFolder);
        }
        // Loading ran without the lock, so another run may have committed batches here since then.
        for (auto& [trialFile, loaded] : loadedStrata) {
          if (loaded.experimentFolder != experimentFolder) {
            continue;
          }
          auto current = LoadStoredStratum(
              loaded.stratumDirectory, GetSimulatorIdentifier(), loaded.faultCount, storesRejectedConfigurations);
          if (current == loaded.stored) {
            continue;
          }
          if (trialFile == dataFilePath) {
            // The loaded totals are the first record of the context; records of this run's batches follow and stay.
            auto& contextStatistics = batchStatistics[decoder][circuitConfig];
            if (loaded.stored.CountsRecords() && !contextStatistics.empty()) {
              contextStatistics.erase(contextStatistics.begin());
            }
            if (current.CountsRecords()) {
              contextStatistics.insert(contextStatistics.begin(), current.stats);
            }
          }
          loaded.stored = std::move(current);
        }
        experimentFolderWriteLocks.emplace(experimentFolder, std::move(writeLock));
      }
      if (ShouldInvalidateDataCache("Data", "")) {
        ClearCachePath(exportPath);
      }
      std::filesystem::create_directories(exportPath);
      if (!savedReplaySetupDirectories.contains(replaySetupDirectory) ||
          !std::filesystem::exists(replaySetupDirectory / "setup.json")) {
        circuit().encoding().SaveReplaySetup(replaySetupDirectory, circuitConfig);
        savedReplaySetupDirectories.insert(replaySetupDirectory);
      }

      const std::filesystem::path rejectedDataFilePath =
          exportPath / TrialStorageFile(GetSimulatorIdentifier(), faultCount, "rejected_configurations.bin.zst");
      const auto proposalPath =
          exportPath / TrialStorageFile(GetSimulatorIdentifier(), faultCount, "proposal_groups.jsonl");
      const auto loaded = loadedStrata.find(dataFilePath);
      const bool loadedDamaged = (loaded != loadedStrata.end() && loaded->second.stored.damaged);
      if (!repairedTrialFiles.contains(dataFilePath) || loadedDamaged) {
        StoredStratum stored;
        if (loaded != loadedStrata.end()) {
          stored = loaded->second.stored;
        } else {
          // Loading did not cover this stratum, so its stored totals are taken here, under the write lock.
          stored = LoadStoredStratum(exportPath, GetSimulatorIdentifier(), faultCount, storesRejectedConfigurations);
          if (stored.CountsRecords()) {
            auto& contextStatistics = batchStatistics[decoder][circuitConfig];
            contextStatistics.insert(contextStatistics.begin(), stored.stats);
          }
        }
        if (stored.damaged ||
            !TrimStoredStratum(exportPath, GetSimulatorIdentifier(), faultCount, stored.committedLengths)) {
          RemoveStoredStratum(exportPath, GetSimulatorIdentifier(), faultCount);
          batchStatistics[decoder][circuitConfig].clear();
        }
        repairedTrialFiles.insert(dataFilePath);
      }
      if (loaded != loadedStrata.end()) {
        loadedStrata.erase(loaded);
      }
      const bool proposalFileExisted = std::filesystem::exists(proposalPath);
      const std::uintmax_t originalProposalSize = (proposalFileExisted ? std::filesystem::file_size(proposalPath) : 0);
      const bool dataFileExisted = std::filesystem::exists(dataFilePath);
      const bool rejectedDataFileExisted = std::filesystem::exists(rejectedDataFilePath);
      const auto originalDataTime =
          (dataFileExisted ? std::filesystem::last_write_time(dataFilePath) : std::filesystem::file_time_type{});
      const auto originalRejectedTime =
          (rejectedDataFileExisted ? std::filesystem::last_write_time(rejectedDataFilePath)
                                   : std::filesystem::file_time_type{});
      const std::uintmax_t originalDataSize = (dataFileExisted ? std::filesystem::file_size(dataFilePath) : 0);
      const std::uintmax_t originalRejectedDataSize =
          (rejectedDataFileExisted ? std::filesystem::file_size(rejectedDataFilePath) : 0);
      std::filesystem::create_directories(dataFilePath.parent_path());
      std::ofstream fout(dataFilePath, std::ios::binary | std::ios::app);
      if (!fout.is_open()) {
        throw std::runtime_error("Experiment::Export: cannot open trial data file: " + dataFilePath.string());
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
          throw std::runtime_error("Experiment::Export - Error opening file: " + rejectedDataFilePath.string());
        }
      }

      ExperimentStats statisticsAccumulator;
      std::size_t rejectedRecords = 0;
      try {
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
                WriteCompressedRejectedConfigurationBatch(rejectedOut, circuitIt->second);
                rejectedRecords = circuitIt->second.size();
              }
              statisticsAccumulator.totalConfigurationAttempts += circuitIt->second.size();
            }
          }
        }
        fout.close();
        if (storesRejectedConfigurations) {
          rejectedOut.close();
        }
        if (!fout || (storesRejectedConfigurations && !rejectedOut)) {
          throw std::runtime_error("Experiment::Export: failed while appending trial data.");
        }
        if (!batchProposalSeeds.empty()) {
          std::ofstream proposals(proposalPath, std::ios::app);
          for (const auto& group : batchProposalSeeds) {
            if (std::any_of(group.begin(), group.end(), [&](const auto& proposal) {
                  return proposal.contains(circuitConfig);
                })) {
              proposals << nlohmann::json(group).dump() << '\n';
            }
          }
          proposals.close();
          if (!proposals) {
            throw std::runtime_error("Experiment::Export: failed while appending proposal groups.");
          }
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
            std::filesystem::resize_file(rejectedDataFilePath, originalRejectedDataSize);
          } else {
            std::filesystem::remove(rejectedDataFilePath);
          }
        }
        if (proposalFileExisted) {
          std::filesystem::resize_file(proposalPath, originalProposalSize);
        } else {
          std::filesystem::remove(proposalPath);
        }
        throw;
      }

      AppendDiagramRecordIndex(dataFilePath, false, originalDataSize, originalDataTime, batchTrialData.size());
      if (storesRejectedConfigurations) {
        AppendDiagramRecordIndex(
            rejectedDataFilePath, true, originalRejectedDataSize, originalRejectedTime, rejectedRecords);
      }

      batchStatistics[decoder][circuitConfig].push_back(statisticsAccumulator);

      std::filesystem::path statsFilePath =
          exportPath / TrialStorageFile(GetSimulatorIdentifier(), faultCount, "cumulative_stats.bin");
      WriteExperimentStatsToFile(statsFilePath, SumExperimentStats(batchStatistics.at(decoder).at(circuitConfig)));
    }
  }
  batchRejectedConfigurations.clear();
  batchProposalSeeds.clear();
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

  const bool useIS = (std::find(estimators.begin(), estimators.end(), "IS") != estimators.end());
  const bool useNIS = (std::find(estimators.begin(), estimators.end(), "NIS") != estimators.end());
  const bool useRIS = (std::find(estimators.begin(), estimators.end(), "RIS") != estimators.end());
  if (!useIS && !useNIS && !useRIS) {
    throw std::invalid_argument("Experiment::Converged - No estimators enabled.");
  }

  const bool faultCountEstimate = (simulatorIdentifier == "StabilizerState");
  const auto RelativeCiAgainstMeanAndComplement = [faultCountEstimate](double mean, double lowerCI, double upperCI) {
    const double CiHalfWidth = std::max(std::fabs(mean - lowerCI), std::fabs(upperCI - mean));
    const double scale =
        (faultCountEstimate ? std::max(std::fabs(mean), std::fabs(1.0 - mean))
                            : std::min(std::fabs(mean), std::fabs(1.0 - mean)));
    const double denominator = std::max(scale, CONVERGENCE_RELATIVE_FLOOR);
    return CiHalfWidth / denominator;
  };
  const auto CiHalfWidth = [](double mean, double lowerCI, double upperCI) {
    return std::max(std::fabs(mean - lowerCI), std::fabs(upperCI - mean));
  };

  const auto CombineStatus = [pendingStatus, convergedStatus, stableStatus, stalledStatus](
                                 double currentStatus, double nextStatus) {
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
                                       confidenceLevel,
                                       faultCountEstimate,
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
        (RelativeCiAgainstMeanAndComplement(mean, lowerCI, upperCI) <= convergenceThreshold);
    const bool absoluteCIConverged = (CiHalfWidth(mean, lowerCI, upperCI) <= ABSOLUTE_CI_NEAR_ZERO_CEILING);

    if (!std::isfinite(mean) || !std::isfinite(variance) || variance < 0.0 || !std::isfinite(lowerCI) ||
        !std::isfinite(upperCI)) {
      return stalledStatus;
    }
    const bool unphysicalMean = (mean < 0.0 || mean > 1.0);
    const bool highVariance = (variance > VARIANCE_GIVE_UP_CEILING);
    const bool preferBatchFallbackOnly = (unphysicalMean && highVariance);
    if (!preferBatchFallbackOnly && (relativeCIConverged || absoluteCIConverged)) {
      return convergedStatus;
    }

    if (!hasPreviousBatch) {
      return pendingStatus;
    }

    const bool previousHighVariance = (previousVariance > VARIANCE_GIVE_UP_CEILING);
    const bool varianceIncreasing = (variance > previousVariance);
    const bool persistentlyNoiseLimited =
        (ClassifyFaultStratum(
             mean, variance, 1.0, false, confidenceLevel, faultCountEstimate ? convergenceThreshold : 0.0) ==
             FaultStratumClassification::HIGH_VARIANCE &&
         ClassifyFaultStratum(
             previousMean,
             previousVariance,
             1.0,
             false,
             confidenceLevel,
             faultCountEstimate ? convergenceThreshold : 0.0) == FaultStratumClassification::HIGH_VARIANCE);
    if (varianceIncreasing && ((preferBatchFallbackOnly && previousHighVariance) || persistentlyNoiseLimited)) {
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

  std::unordered_map<
      std::string,
      std::unordered_map<std::string, std::unordered_map<std::string, std::tuple<double, double>>>>
      estimatorDecoderCircuitStats;
  bool evaluatedStratum = false;
  const bool tracksAcceptance = Encoding::CheckRejectionSupport(encodingScheme);
  std::vector<std::pair<std::string, std::string>> acceptanceOnlyStrata;
  for (const auto& decoder : circuit().decoding.GetDecoderIdentifiers()) {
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
      if (tracksAcceptance) {
        stratumAcceptanceCounts[decoder][circuitConfig][faultCount] = {
            totalNumTrials, packedStatTotals.totalConfigurationAttempts};
      }
      if (tracksAcceptance && !(totalNumTrials > 0.0) && packedStatTotals.totalConfigurationAttempts > 0.0) {
        const bool negligible =
            (commitProbeBatch ||
             AcceptanceOnlyStratumIsNegligible(
                 decoder,
                 circuitConfig,
                 faultCount,
                 packedStatTotals.totalConfigurationAttempts,
                 confidenceLevel,
                 convergenceThreshold));
        stratumProgressStats["Status"] = (negligible ? convergedStatus : pendingStatus);
        if (negligible) {
          acceptanceOnlyStrata.emplace_back(decoder, circuitConfig);
        } else {
          allStrataConverged = false;
        }
        batchStatistics.at(decoder).at(circuitConfig).clear();
        batchStatistics.at(decoder).at(circuitConfig).push_back(packedStatTotals);
        continue;
      }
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
        if (useNIS && (prevWeightSum != 0.0 || GetConstantTrialExpectation(previousTotals))) {
          std::tie(previousMeanNIS, previousVarianceNIS, std::ignore, std::ignore) =
              ComputeNISEstimators(previousTotals, confidenceLevel);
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
        if (totalWeightSum == 0.0 && !GetConstantTrialExpectation(packedStatTotals)) {
          stratumStatus = (hasEstimatorStatus ? CombineStatus(stratumStatus, pendingStatus) : pendingStatus);
          hasEstimatorStatus = true;
          if (!commitProbeBatch) {
            stratumConverged = false;
          }
        } else {
          const auto [meanNIS, varianceNIS, lowerCINIS, upperCINIS] =
              ComputeNISEstimators(packedStatTotals, confidenceLevel);
          const double relativeCiNIS = RelativeCiAgainstMeanAndComplement(meanNIS, lowerCINIS, upperCINIS);
          stratumProgressStats["Mean NIS"] = meanNIS;
          stratumProgressStats["1 - Mean NIS"] = 1.0 - meanNIS;
          stratumProgressStats["CI NIS"] = CiHalfWidth(meanNIS, lowerCINIS, upperCINIS);
          stratumProgressStats["Relative CI NIS"] = relativeCiNIS;
          const double nisStatus = EstimatorStratumStatus(
              meanNIS, varianceNIS, lowerCINIS, upperCINIS, hasPreviousBatch, previousMeanNIS, previousVarianceNIS);
          stratumStatus = (hasEstimatorStatus ? CombineStatus(stratumStatus, nisStatus) : nisStatus);
          hasEstimatorStatus = true;
          if (!commitProbeBatch && nisStatus == pendingStatus) {
            stratumConverged = false;
          }
          estimatorDecoderCircuitStats["NIS"][decoder][circuitConfig] = std::make_tuple(meanNIS, varianceNIS);
        }
      }

      if (useIS) {
        if (totalNumTrials <= 0.0) {
          stratumStatus = (hasEstimatorStatus ? CombineStatus(stratumStatus, pendingStatus) : pendingStatus);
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
              meanIS, varianceIS, lowerCIIS, upperCIIS, hasPreviousBatch, previousMeanIS, previousVarianceIS);
          stratumStatus = (hasEstimatorStatus ? CombineStatus(stratumStatus, isStatus) : isStatus);
          hasEstimatorStatus = true;
          if (!commitProbeBatch && isStatus == pendingStatus) {
            stratumConverged = false;
          }
          estimatorDecoderCircuitStats["IS"][decoder][circuitConfig] = std::make_tuple(meanIS, varianceIS);
        }
      }

      if (useRIS) {
        if (totalNumTrials <= 0.0) {
          stratumStatus = (hasEstimatorStatus ? CombineStatus(stratumStatus, pendingStatus) : pendingStatus);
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
          const double relativeCiRIS = RelativeCiAgainstMeanAndComplement(meanRIS, lowerCIRIS, upperCIRIS);
          stratumProgressStats["Mean RIS"] = meanRIS;
          stratumProgressStats["1 - Mean RIS"] = 1.0 - meanRIS;
          stratumProgressStats["CI RIS"] = CiHalfWidth(meanRIS, lowerCIRIS, upperCIRIS);
          stratumProgressStats["Relative CI RIS"] = relativeCiRIS;
          const double risStatus = EstimatorStratumStatus(
              meanRIS, varianceRIS, lowerCIRIS, upperCIRIS, hasPreviousBatch, previousMeanRIS, previousVarianceRIS);
          stratumStatus = (hasEstimatorStatus ? CombineStatus(stratumStatus, risStatus) : risStatus);
          hasEstimatorStatus = true;
          if (!commitProbeBatch && risStatus == pendingStatus) {
            stratumConverged = false;
          }
          estimatorDecoderCircuitStats["RIS"][decoder][circuitConfig] = std::make_tuple(meanRIS, varianceRIS);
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
          convergedFaultCountResults[estimator][decoderName][circuitConfig][faultCount] = statistics;
          acceptanceOnlyFaultCounts[decoderName][circuitConfig].erase(faultCount);
        }
      }
    }
    for (const auto& [decoderName, circuitConfig] : acceptanceOnlyStrata) {
      acceptanceOnlyFaultCounts[decoderName][circuitConfig].insert(faultCount);
    }

    if (interpolateFaultCounts && faultCount == adaptiveHighK && !maxEndpointProbeCompleted) {
      RecordMaxFaultEndpointStratum(faultCount, estimators, confidenceLevel, convergenceThreshold);
    }
  }

  return {allStrataConverged || commitProbeBatch, progressStats};
}

std::optional<std::size_t> Experiment::GetCorrectableFaultCount(
    const std::string& decoderIdentifier,
    const std::string& circuitIdentifier) const {
  if (!circuit().encoding().DecoderPreservesCodeDistance(Decoding::ConstructDecoderIdentifier(decoderIdentifier))) {
    return std::nullopt;
  }
  const auto types = circuit().encoding().GetRelevantErrorTypes(circuit().noise, circuitIdentifier);
  const auto& distances = circuit().encoding().GetCodeDistances();
  std::optional<std::size_t> count;
  for (const char type : types) {
    const auto found = distances.find(type);
    if (found == distances.end() || found->second == 0) {
      return std::nullopt;
    }
    const std::size_t correctable = (found->second - 1U) / 2U;
    count = (count ? std::min(*count, correctable) : correctable);
  }
  return count;
}

bool Experiment::HasFixedFaultTypeRatios() const {
  return circuit().noise.localization().HasFixedFaultTypeRatios(circuit().noise);
}

bool Experiment::UsesStrengthDependentModel(
    const std::string& decoderIdentifier,
    const std::string& circuitIdentifier) const {
  if (!Encoding::UsesBoundedStretchedModel(encodingScheme) || circuit().noise.ContainsNonunitaryEffects()) {
    return false;
  }
  const auto correctable = GetCorrectableFaultCount(decoderIdentifier, circuitIdentifier);
  return (circuit().encoding().GetCodeDistances().empty() || (correctable && *correctable == 0));
}

std::size_t Experiment::GetMinimumSampledFaultCount() const {
  return 1;
}

std::set<std::size_t> Experiment::GetRelevantFaultCounts(double noiseParameter, double convergenceThreshold) const {
  std::set<std::size_t> faultCounts;
  adaptiveTailTolerance = convergenceThreshold;
  const std::size_t numFaultLocations = circuit().noise.localization().GetFaultLocationCount();
  if (numFaultLocations == 0) {
    return faultCounts;
  }

  if (useFaultCountRange && !interpolateFaultCounts) {
    const std::size_t rangeMin =
        (circuit().CheckQuickSimulation() ? std::max(minFaultCount, GetMinimumSampledFaultCount()) : minFaultCount);
    const std::size_t rangeMax = std::min(maxFaultCount, numFaultLocations);
    RequireNonEmptyFaultCountRange(rangeMin, rangeMax, numFaultLocations);
    for (std::size_t faultCount = rangeMin; faultCount <= rangeMax; ++faultCount) {
      faultCounts.insert(faultCount);
    }
  } else if (!interpolateFaultCounts) {
    std::vector<double> targets{noiseParameter};
    if (useRejectionSampling) {
      try {
        const auto assigned = GetChannelInfidelityList(noiseParameter);
        if (!assigned.empty()) {
          targets = assigned;
        }
      } catch (const std::out_of_range&) {
      }
    }
    for (const double target : targets) {
      const auto faultDistribution = GetFaultDistribution(target);
      std::vector<std::pair<std::size_t, double>> sortedByMass = faultDistribution;
      std::sort(sortedByMass.begin(), sortedByMass.end(), [](const auto& left, const auto& right) {
        if (left.second == right.second) {
          return left.first < right.first;
        }
        return left.second > right.second;
      });
      double massCoverage = 0.0;
      const double massThreshold = std::clamp(confidenceLevel / 100.0, 0.0, 1.0);
      const std::size_t minimumNonIdealFaultCount = GetMinimumSampledFaultCount();
      double nonIdealMass = 0.0;
      for (const auto& [faultCount, probability] : sortedByMass) {
        if (faultCount >= minimumNonIdealFaultCount) {
          nonIdealMass += probability;
        }
      }
      if (!(nonIdealMass > 0.0)) {
        continue;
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
    }
  } else {
    const std::size_t kHigh = (useFaultCountRange ? std::min(maxFaultCount, numFaultLocations) : numFaultLocations);
    std::size_t kLow =
        (useFaultCountRange ? std::max(std::max(std::size_t{1}, minFaultCount), GetMinimumSampledFaultCount())
                            : GetMinimumSampledFaultCount());
    if (useFaultCountRange) {
      RequireNonEmptyFaultCountRange(std::max(std::size_t{1}, minFaultCount), kHigh, numFaultLocations);
      kLow = std::clamp(kLow, std::max(std::size_t{1}, minFaultCount), kHigh);
    } else {
      kLow = std::clamp(kLow, std::size_t{1}, kHigh);
    }
    adaptiveLowK = kLow;
    adaptiveHighK = std::max(GetAdaptiveHighFaultCount(noiseParameter), kLow);
    faultCounts.insert(kLow);
    faultCounts.insert(adaptiveHighK);
  }

  return faultCounts;
}

void Experiment::RequireNonEmptyFaultCountRange(
    const std::size_t lowestFaultCount,
    const std::size_t highestFaultCount,
    const std::size_t faultLocationCount) const {
  if (lowestFaultCount <= highestFaultCount) {
    return;
  }
  throw std::invalid_argument(
      "Experiment: MinFaultCount = " + std::to_string(minFaultCount) +
      " and MaxFaultCount = " + std::to_string(maxFaultCount) + " leave no fault count to sample (from " +
      std::to_string(lowestFaultCount) + " to " + std::to_string(highestFaultCount) + ") in a circuit with " +
      std::to_string(faultLocationCount) + " fault locations.");
}

std::vector<double> Experiment::GetCoveredTargets(double noiseParameter) const {
  std::vector<double> targets{noiseParameter};
  if (useRejectionSampling) {
    try {
      const auto assigned = GetChannelInfidelityList(noiseParameter);
      if (!assigned.empty()) {
        targets = assigned;
      }
    } catch (const std::out_of_range&) {
    }
  }
  return targets;
}

std::size_t Experiment::GetAdaptiveHighFaultCount(double noiseParameter) const {
  const std::size_t locationCount = std::max<std::size_t>(GetFaultLocationCount(), 1);
  const std::size_t fullHigh = (useFaultCountRange ? std::min(maxFaultCount, locationCount) : locationCount);
  if (!(adaptiveTailTolerance > 0.0) || !Encoding::CheckRejectionSupport(encodingScheme)) {
    return fullHigh;
  }
  std::size_t high = adaptiveLowK;
  for (const double target : GetCoveredTargets(noiseParameter)) {
    auto distribution = GetFaultDistribution(target);
    double zeroFaultMass = 0.0;
    for (const auto& [faultCount, probability] : distribution) {
      if (faultCount == 0) {
        zeroFaultMass = probability;
      }
    }
    if (!(zeroFaultMass > 0.0)) {
      return fullHigh;
    }
    std::sort(distribution.begin(), distribution.end(), [](const auto& left, const auto& right) {
      return left.first > right.first;
    });
    double tail = 0.0;
    std::size_t targetHigh = 0;
    for (const auto& [faultCount, probability] : distribution) {
      if (faultCount > fullHigh) {
        continue;
      }
      tail += probability * GetTrialWeightDenormalizationFactor(target, faultCount);
      if (tail > adaptiveTailTolerance * zeroFaultMass) {
        targetHigh = faultCount;
        break;
      }
    }
    high = std::max(high, targetHigh);
  }
  return std::min(high, fullHigh);
}

bool Experiment::AcceptanceOnlyStratumIsNegligible(
    const std::string& decoder,
    const std::string& circuitConfig,
    const std::size_t faultCount,
    const double attempts,
    const double confidenceLevel,
    const double convergenceThreshold) const {
  const double alpha = 1.0 - confidenceLevel / 100.0;
  const double upper = 1.0 - std::pow(alpha / 2.0, 1.0 / attempts);
  static const std::map<std::size_t, std::pair<double, double>> noCounts;
  const auto decoderIt = stratumAcceptanceCounts.find(decoder);
  const auto* counts = &noCounts;
  if (decoderIt != stratumAcceptanceCounts.end() && decoderIt->second.contains(circuitConfig)) {
    counts = &decoderIt->second.at(circuitConfig);
  }
  const auto [noiseParameter, activeFaultCount] = circuit().noise.localization().GetNoiseParameter();
  (void)activeFaultCount;
  for (const double target : GetCoveredTargets(noiseParameter)) {
    std::map<std::size_t, double> faultProbabilities;
    for (const auto& [k, probability] : GetFaultDistribution(target)) {
      faultProbabilities[k] = probability;
    }
    const auto Probability = [&](std::size_t k) {
      const auto found = faultProbabilities.find(k);
      return ((found == faultProbabilities.end()) ? 0.0 : found->second);
    };
    double acceptedMass = Probability(0);
    for (const auto& [k, observed] : *counts) {
      const auto [accepted, attempted] = observed;
      if (k != 0 && k != faultCount && attempted > 0.0) {
        acceptedMass += Probability(k) * accepted / attempted;
      }
    }
    if (!(acceptedMass > 0.0)) {
      if (upper > convergenceThreshold) {
        return false;
      }
      continue;
    }
    if (Probability(faultCount) * upper > convergenceThreshold * acceptedMass) {
      return false;
    }
  }
  return true;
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
      DATA_PATH / experimentPaths.at(normalizedDecoderIdentifier) / ToScientificString(referenceNoiseParameter);
  if (!std::filesystem::exists(channelDir)) {
    return faultCounts;
  }

  if (GetSimulatorIdentifier() != "StabilizerState") {
    const auto file = channelDir / TrialStorageFile(GetSimulatorIdentifier(), 0, "data.bin.zst");
    if (std::filesystem::exists(file) && std::filesystem::file_size(file) > 0) {
      faultCounts.insert(0);
    }
    return faultCounts;
  }
  const std::size_t numFaultLocations = GetFaultLocationCount();
  constexpr std::string_view dataBinSuffix = "_data.bin.zst";

  for (const auto& entry : std::filesystem::directory_iterator(channelDir)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    const std::string filename = entry.path().filename().string();
    if (filename.size() <= dataBinSuffix.size() || !filename.ends_with(dataBinSuffix)) {
      continue;
    }
    const std::string prefix = filename.substr(0, filename.size() - dataBinSuffix.size());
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

double Experiment::GetWeakNoiseFaultProbabilityScalingExponent() const {
  std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>> distributions;
  for (const double strength : WEAK_NOISE_SCALING_STRENGTHS) {
    distributions.emplace_back(strength, GetFaultDistribution(strength));
  }
  return GetFaultProbabilityScalingExponent(distributions);
}

double Experiment::GetCollationFaultProbabilityScalingExponent(double referenceNoiseParameter) const {
  if (Encoding::UsesBoundedStretchedModel(encodingScheme)) {
    return GetWeakNoiseFaultProbabilityScalingExponent();
  }
  std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>> distributions;
  for (const double multiplier : COLLATION_SCALING_STRENGTH_MULTIPLIERS) {
    const double strength = referenceNoiseParameter * multiplier;
    try {
      distributions.emplace_back(strength, GetFaultDistribution(strength));
    } catch (const std::exception&) {
      if (multiplier == 1.0) {
        throw;
      }
    }
  }
  return GetFaultProbabilityScalingExponent(distributions);
}

ModelDataResult Experiment::ModelData(
    const std::map<std::size_t, std::tuple<double, double>>& faultData,
    const double confidenceLevel,
    const std::string& circuitConfig,
    const std::string& decoderIdentifier,
    const std::vector<std::size_t>& faultCounts,
    std::vector<std::pair<std::size_t, double>> faultCountFitWeights,
    const std::pair<std::size_t, bool> explicitEndpointFaultCount,
    const std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>>& projectedFaultDistributions,
    const double convergenceThreshold,
    const std::optional<double> faultScalingExponent,
    const bool assumeEndpoint,
    const std::optional<double> meanFaultProbability,
    const std::map<std::size_t, std::pair<double, std::optional<double>>>& stratumSamples,
    std::map<std::int64_t, std::vector<double>>* logicalDraws,
    std::set<std::int64_t>* measuredStrataPoints) const {
  FidelityFitRequest request;
  request.faultData = faultData;
  request.faultCountFitWeights = std::move(faultCountFitWeights);
  request.faultCounts = faultCounts;
  for (const auto& [parameter, distribution] : projectedFaultDistributions) {
    if (faultCounts.empty()) {
      break;
    }
    (void)parameter;
    for (const auto& [k, probability] : distribution) {
      (void)probability;
      request.faultCounts.push_back(k);
    }
  }
  std::sort(request.faultCounts.begin(), request.faultCounts.end());
  request.faultCounts.erase(
      std::unique(request.faultCounts.begin(), request.faultCounts.end()), request.faultCounts.end());
  request.confidenceLevel = confidenceLevel;
  request.convergenceThreshold = convergenceThreshold;
  request.faultScalingExponent =
      (faultScalingExponent ? *faultScalingExponent : GetFaultProbabilityScalingExponent(projectedFaultDistributions));
  if (ParseParameterizedIdentifier(encodingScheme).first == "FourTwoTwoCode") {
    if (projectedFaultDistributions.size() > 1 && !HasFixedFaultTypeRatios()) {
      throw std::invalid_argument(
          "FourTwoTwo ModelData fits several physical strengths together only when every location keeps fixed "
          "fault-type ratios");
    }
    const double parameter =
        ((!projectedFaultDistributions.empty() && projectedFaultDistributions.front().first > 0.0)
             ? projectedFaultDistributions.front().first
             : std::get<0>(circuit().noise.localization().GetNoiseParameter()));
    request.meanFaultProbability = meanFaultProbability;
    if (!request.meanFaultProbability) {
      double expected = 0.0;
      for (const auto& [k, probability] : GetFaultDistribution(parameter)) {
        expected += k * probability;
      }
      request.meanFaultProbability = ((GetFaultLocationCount() == 0) ? 0.0 : expected / GetFaultLocationCount());
    }
    if (*request.meanFaultProbability > 0.0 && !(request.faultScalingExponent > 0.0)) {
      request.faultScalingExponent = GetFaultProbabilityScalingExponent(
          {{parameter * SCALING_EXPONENT_PROBE_RATIO, GetFaultDistribution(parameter * SCALING_EXPONENT_PROBE_RATIO)},
           {parameter, GetFaultDistribution(parameter)}});
    }
  }
  if (!std::isfinite(request.faultScalingExponent) || request.faultScalingExponent < 0.0) {
    throw std::runtime_error("Experiment::ModelData: invalid fault-probability scaling exponent");
  }
  request.correctableFaultCount = GetCorrectableFaultCount(decoderIdentifier, circuitConfig);
  request.explicitEndpointFaultCount = explicitEndpointFaultCount;
  request.assumeEndpoint = assumeEndpoint;
  request.description = circuitConfig + " / " + decoderIdentifier;
  const auto& ideals = circuit().GetIdealCircuitObservableExpectation();
  const auto ideal = ideals.find(circuitConfig);
  request.idealFidelity = ((ideal == ideals.end()) ? 1.0 : std::clamp(ideal->second, 0.0, 1.0));
  request.faultLocationCount = GetFaultLocationCount();
  request.faultMapDiagonal =
      circuit().noise.FaultMapIsDiagonal(std::get<0>(circuit().noise.localization().GetNoiseParameter()));
  const auto onsetConstant =
      Encoding::GetCoherentOnsetConstant(encodingScheme, circuit().noise.localization().GetLocalizationIdentifier());
  const std::size_t stated = request.correctableFaultCount.value_or(0);
  if (onsetConstant && stated >= 1 && *request.faultLocationCount > 0 &&
      GetBoundedProtectedRange(stated, request.faultScalingExponent) == 2 * stated + 1) {
    double expected = 0.0;
    for (const auto& [k, probability] : GetFaultDistribution(COHERENT_ONSET_REFERENCE_STRENGTH)) {
      expected += static_cast<double>(k) * probability;
    }
    const double faultProbability = expected / static_cast<double>(*request.faultLocationCount);
    if (faultProbability > 0.0) {
      request.coherentOnsetScale = {
          {onsetConstant->first * COHERENT_ONSET_REFERENCE_STRENGTH / (faultProbability * faultProbability),
           onsetConstant->second}};
    }
  }
  for (const auto& [faultCount, sample] : stratumSamples) {
    const auto& [runs, constant] = sample;
    request.strata[faultCount] = {runs, (constant.has_value() && *constant == request.idealFidelity)};
  }
  if (Encoding::UsesBoundedStretchedModel(encodingScheme) && request.faultCountFitWeights.empty()) {
    std::map<std::size_t, double> projectedMass;
    for (const auto& [parameter, distribution] : projectedFaultDistributions) {
      (void)parameter;
      for (const auto& [k, probability] : distribution) {
        projectedMass[k] += probability;
      }
    }
    request.faultCountFitWeights.assign(projectedMass.begin(), projectedMass.end());
  }
  const auto predictor = Encoding::GetFidelityPredictor(encodingScheme, request);
  if (measuredStrataPoints && predictor.measuredStrataFallback) {
    for (const auto& [physicalMetricValue, distribution] : projectedFaultDistributions) {
      measuredStrataPoints->insert(QuantizeDouble(physicalMetricValue));
    }
  }
  auto parameterCIs = predictor.parameterCIs;
  const auto& EvaluateNominalFit = predictor.mean;
  const std::size_t sampleCount = predictor.sampleCount;
  const double tailFraction = std::clamp((100.0 - confidenceLevel) / 200.0, 0.0, 0.5);
  const std::size_t faultCountSize = faultCounts.size();
  std::vector<std::vector<double>> fitSamplesByFaultIndex(faultCountSize);
  const bool fitSamplesAvailable = (sampleCount > 0);
  const bool reportsDrawMedian = (predictor.reportsDrawMedian && sampleCount > 1);
  for (std::size_t i = 0; i < faultCountSize; ++i) {
    auto& samples = fitSamplesByFaultIndex[i];
    samples.reserve(sampleCount);
    for (std::size_t draw = 0; draw < sampleCount; ++draw) {
      samples.push_back(predictor.sample(faultCounts[i], draw));
    }
  }
  std::vector<std::vector<double>> fitSeries;
  if (!faultCounts.empty()) {
    const double zScore = NormalDistributionQuantile(confidenceLevel);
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

    for (std::size_t faultIndex = 0; faultIndex < faultCountSize; ++faultIndex) {
      const std::size_t faultCount = faultCounts[faultIndex];
      xValues.push_back(faultCount);
      double mean = std::clamp(
          (reportsDrawMedian ? Median(fitSamplesByFaultIndex[faultIndex]) : predictor.mean(faultCount)), 0.0, 1.0);
      double lowerCI = mean;
      double upperCI = mean;
      if (fitSamplesAvailable) {
        auto faultSamples = fitSamplesByFaultIndex[faultIndex];
        const std::size_t lowerIndex = std::floor(tailFraction * (faultSamples.size() - 1));
        const std::size_t upperIndex = std::ceil((1.0 - tailFraction) * (faultSamples.size() - 1));
        std::nth_element(faultSamples.begin(), faultSamples.begin() + lowerIndex, faultSamples.end());
        lowerCI = std::clamp(faultSamples[lowerIndex], 0.0, 1.0);
        std::nth_element(faultSamples.begin(), faultSamples.begin() + upperIndex, faultSamples.end());
        upperCI = std::clamp(faultSamples[upperIndex], 0.0, 1.0);
      }

      lowerCI = std::min(std::clamp(lowerCI, 0.0, 1.0), mean);
      upperCI = std::max(std::clamp(upperCI, 0.0, 1.0), mean);
      ValidateConfidenceBandContainsMean("Experiment::ModelData", faultCount, mean, lowerCI, upperCI);
      const double ciHalf = 0.5 * (upperCI - lowerCI);
      meanValues.push_back(mean);
      varianceValues.push_back((zScore > 0.0) ? (ciHalf / zScore) * (ciHalf / zScore) : 0.0);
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
    faultCountsAreContiguous = (faultCountsAreContiguous && faultCounts[faultIndex] == faultIndex);
  }

  std::map<std::int64_t, EstimatorStats> logicalEstimatorStatsByPhysicalMetric;
  for (const auto& [physicalMetricValue, faultDistribution] : projectedFaultDistributions) {
    const std::int64_t physicalMetricKey = QuantizeDouble(physicalMetricValue);
    EstimatorStats logicalStats;
    for (const auto& [faultCount, faultProbability] : faultDistribution) {
      logicalStats.mean += faultProbability * EvaluateNominalFit(faultCount);
    }
    logicalStats.lowerCI = logicalStats.mean;
    logicalStats.upperCI = logicalStats.mean;

    const std::size_t logicalSampleCount = (fitSamplesAvailable ? sampleCount : 0);
    std::vector<double> logicalEstimateSamples(logicalSampleCount, 0.0);
    for (std::size_t sampleIndex = 0; sampleIndex < logicalSampleCount; ++sampleIndex) {
      for (const auto& [faultCount, faultProbability] : faultDistribution) {
        double sampledFidelity;
        if (faultCountsAreContiguous && faultCount < faultCounts.size()) {
          sampledFidelity = fitSamplesByFaultIndex[faultCount][sampleIndex];
        } else {
          const auto faultIndexIt = faultIndexByCount.find(faultCount);
          if (faultIndexIt == faultIndexByCount.end()) {
            sampledFidelity = predictor.sample(faultCount, sampleIndex);
          } else {
            sampledFidelity = fitSamplesByFaultIndex[faultIndexIt->second][sampleIndex];
          }
        }
        logicalEstimateSamples[sampleIndex] += faultProbability * sampledFidelity;
      }
    }

    if (logicalEstimateSamples.size() > 1) {
      if (logicalDraws) {
        (*logicalDraws)[physicalMetricKey] = logicalEstimateSamples;
      }
      const double sampleMean = std::accumulate(logicalEstimateSamples.begin(), logicalEstimateSamples.end(), 0.0) /
          logicalEstimateSamples.size();
      double squaredDeviationSum = 0.0;
      for (const double sample : logicalEstimateSamples) {
        const double deviation = sample - sampleMean;
        squaredDeviationSum += deviation * deviation;
      }
      logicalStats.variance = squaredDeviationSum / static_cast<double>(logicalEstimateSamples.size() - 1);
      if (reportsDrawMedian) {
        logicalStats.mean = Median(logicalEstimateSamples);
      }

      std::sort(logicalEstimateSamples.begin(), logicalEstimateSamples.end());
      const std::size_t lowerIndex = std::floor(tailFraction * (logicalEstimateSamples.size() - 1));
      const std::size_t upperIndex = std::ceil((1.0 - tailFraction) * (logicalEstimateSamples.size() - 1));
      logicalStats.lowerCI = std::min(std::clamp(logicalEstimateSamples[lowerIndex], 0.0, 1.0), logicalStats.mean);
      logicalStats.upperCI = std::max(std::clamp(logicalEstimateSamples[upperIndex], 0.0, 1.0), logicalStats.mean);
    }

    logicalEstimatorStatsByPhysicalMetric.emplace(physicalMetricKey, logicalStats);
  }

  return {logicalEstimatorStatsByPhysicalMetric, parameterCIs, fitSeries};
}

bool Experiment::RecordAdaptiveCurveEndpoint(
    const std::map<std::size_t, std::tuple<double, double>>& faultData,
    AdaptiveCurveState& curveState,
    double confidenceLevel,
    double convergenceThreshold) const {
  if (Encoding::CheckRejectionSupport(encodingScheme) && adaptiveHighK < GetFaultLocationCount()) {
    curveState.anchorMean = Encoding::GetLargeFaultFidelity(encodingScheme);
    curveState.anchorVariance = 0.0;
    curveState.assumedEndpoint = true;
    curveState.constantPlateauEndpoint = false;
    curveState.endpointRecorded = true;
    return true;
  }
  const auto highEndpointIt = faultData.find(adaptiveHighK);
  if (highEndpointIt == faultData.end()) {
    return false;
  }

  const auto [mean, variance] = highEndpointIt->second;
  const bool resolved = IsResolvedFidelityEndpoint(mean, variance, confidenceLevel, convergenceThreshold);
  curveState.anchorMean = (resolved ? mean : 0.5);
  curveState.anchorVariance = (resolved ? variance : 0.0);
  curveState.assumedEndpoint = (!resolved);
  curveState.constantPlateauEndpoint = resolved;
  curveState.endpointRecorded = true;
  return true;
}

std::set<std::size_t> Experiment::AdaptiveSamples(double confidenceLevel, double convergenceThreshold) {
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
    const std::size_t minimumNonIdealFaultCount = GetMinimumSampledFaultCount();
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
        if (faultCount >= minimumNonIdealFaultCount && !sampledFaultCounts.contains(faultCount)) {
          newFaultCounts.insert(faultCount);
          return;
        }
      }
    };

    if (sampledFaultCounts.empty() || currentFaultCount < minimumNonIdealFaultCount ||
        !sampledFaultCounts.contains(currentFaultCount)) {
      ScheduleNextMissingFaultCount();
      return newFaultCounts;
    }

    bool inspectedAnyCircuit = false;
    bool needsMoreSamplesForComparison = false;
    bool meaningfulChangeDetected = false;
    const std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>> adaptiveFaultDistribution = {
        {0.0, conditionalNonIdealFaultDistribution}};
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

          auto [baselineLogicalStats, baselineParameterCIs, baselineFitSeries] = ModelData(
              baselineFaultData,
              confidenceLevel,
              circuitConfig,
              decoderName,
              {},
              {},
              {0, false},
              adaptiveFaultDistribution,
              convergenceThreshold);
          (void)(baselineParameterCIs);
          (void)(baselineFitSeries);
          auto [fullLogicalStats, fullParameterCIs, fullFitSeries] = ModelData(
              fullFaultData,
              confidenceLevel,
              circuitConfig,
              decoderName,
              {},
              {},
              {0, false},
              adaptiveFaultDistribution,
              convergenceThreshold);
          (void)(fullParameterCIs);
          (void)(fullFitSeries);

          const std::int64_t adaptivePhysicalMetricKey = QuantizeDouble(0.0);
          const double meanBefore = baselineLogicalStats.at(adaptivePhysicalMetricKey).mean;
          const double meanAfter = fullLogicalStats.at(adaptivePhysicalMetricKey).mean;
          const double relativeChange =
              std::abs(meanAfter - meanBefore) / std::max(std::abs(meanBefore), CONVERGENCE_RELATIVE_FLOOR);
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

  if (!adaptiveFaultScalingExponent) {
    std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>> targetDistributions;
    for (const double target : GetChannelInfidelityList()) {
      targetDistributions.emplace_back(target, GetFaultDistribution(target));
    }
    adaptiveFaultScalingExponent = GetFaultProbabilityScalingExponent(targetDistributions);
  }
  const double scalingExponent = *adaptiveFaultScalingExponent;

  for (const auto& [estimator, decoderFaultData] : convergedFaultCountResults) {
    for (const auto& [decoderName, circuitFaultData] : decoderFaultData) {
      for (const auto& [circuitConfig, faultData] : circuitFaultData) {
        AdaptiveCurveState& curveState = adaptiveCurveStates[estimator][decoderName][circuitConfig];
        if (curveState.stopped) {
          continue;
        }

        std::set<std::size_t> sampledFaultCounts;
        for (const auto& [faultCount, stats] : faultData) {
          (void)(stats);
          sampledFaultCounts.insert(faultCount);
        }
        if (const auto decoderIt = acceptanceOnlyFaultCounts.find(decoderName);
            decoderIt != acceptanceOnlyFaultCounts.end() && decoderIt->second.contains(circuitConfig)) {
          const auto& acceptanceOnly = decoderIt->second.at(circuitConfig);
          sampledFaultCounts.insert(acceptanceOnly.begin(), acceptanceOnly.end());
        }

        if (curveState.hasPendingK) {
          if (!sampledFaultCounts.contains(curveState.pendingK)) {
            newFaultCounts.insert(curveState.pendingK);
            continue;
          }
          curveState.hasPendingK = false;
          curveState.pendingK = 0;
        }

        if (!sampledFaultCounts.contains(adaptiveLowK) || !sampledFaultCounts.contains(adaptiveHighK) ||
            faultData.empty()) {
          continue;
        }

        if (!curveState.endpointRecorded &&
            !RecordAdaptiveCurveEndpoint(faultData, curveState, confidenceLevel, convergenceThreshold)) {
          continue;
        }

        const auto idealIt = circuitIdeals.find(circuitConfig);
        const double referenceIdeal = ((idealIt != circuitIdeals.end()) ? std::clamp(idealIt->second, 0.0, 1.0) : 1.0);
        const double endpointAnchorMean = curveState.anchorMean;
        constexpr double maximumUnresolvedPlateauAmplitude = 1e-2;

        const auto TryStopCurve = [&]() {
          const auto correctable = GetCorrectableFaultCount(decoderName, circuitConfig);
          const double onset = correctable.value_or(0) + GetMinimumFitShift(correctable, scalingExponent);
          constexpr std::size_t minimumObservedStrata = 4;
          std::size_t observed = 0;
          for (const auto& observation : faultData) {
            const std::size_t k = observation.first;
            if (k >= adaptiveLowK && k <= adaptiveHighK && static_cast<double>(k) > onset) {
              ++observed;
            }
          }
          if (observed < minimumObservedStrata) {
            for (std::size_t k = adaptiveLowK; k <= adaptiveHighK; ++k) {
              if (static_cast<double>(k) > onset && !sampledFaultCounts.contains(k)) {
                curveState.hasPendingK = true;
                curveState.pendingK = k;
                newFaultCounts.insert(k);
                return;
              }
              if (k == adaptiveHighK) {
                break;
              }
            }
            if (Verbose()) {
              std::osyncstream(std::cerr)
                  << "Note: AdaptiveSamples: observed strata=" << observed << " for " << circuitConfig << " / "
                  << decoderName << "; configured stratum range exhausted before the four-point minimum.\n";
            }
          }
          curveState.stopped = true;
        };

        // Only the two highest interior observations can confirm an unresolved tail.
        std::size_t unresolvedInterior = 0;
        for (auto observation = faultData.rbegin(); observation != faultData.rend(); ++observation) {
          const auto& [k, stats] = *observation;
          if (k >= adaptiveHighK) {
            continue;
          }
          if (k < adaptiveLowK ||
              ClassifyFaultStratum(
                  std::get<0>(stats),
                  std::get<1>(stats),
                  referenceIdeal,
                  false,
                  confidenceLevel,
                  convergenceThreshold) != FaultStratumClassification::HIGH_VARIANCE) {
            break;
          }
          if (++unresolvedInterior == 2) {
            break;
          }
        }
        if (unresolvedInterior == 2) {
          TryStopCurve();
          if (curveState.stopped && Verbose()) {
            std::osyncstream(std::cerr) << "Note: AdaptiveSamples: noise-limited stop for " << circuitConfig << " / "
                                        << decoderName
                                        << "; minimum observed strata checked; precision not established.\n";
          }
          continue;
        }

        auto plateauCandidateIt = faultData.lower_bound(adaptiveHighK);
        if (curveState.constantPlateauEndpoint && plateauCandidateIt != faultData.begin()) {
          --plateauCandidateIt;
          const auto [plateauMean, plateauVariance] = plateauCandidateIt->second;
          const double plateauHalfCI =
              NormalDistributionQuantile(confidenceLevel) * std::sqrt(std::max(0.0, plateauVariance));
          const double unresolvedPlateauAmplitude = std::abs(plateauMean - endpointAnchorMean) + plateauHalfCI +
              NormalDistributionQuantile(confidenceLevel) * std::sqrt(curveState.anchorVariance);
          if (unresolvedPlateauAmplitude <= maximumUnresolvedPlateauAmplitude) {
            TryStopCurve();
            curveState.hasBisectBracket = false;
            curveState.bisectLow = 0;
            curveState.bisectHigh = 0;
            continue;
          }
        }

        if (curveState.hasBisectBracket && curveState.bisectHigh > curveState.bisectLow) {
          if (curveState.bisectHigh - curveState.bisectLow <= 1) {
            TryStopCurve();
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
            TryStopCurve();
            curveState.hasBisectBracket = false;
            curveState.bisectLow = 0;
            curveState.bisectHigh = 0;
            continue;
          }
          const std::size_t nextMidFaultCount = (curveState.bisectLow + curveState.bisectHigh) / 2;
          if (nextMidFaultCount > curveState.bisectLow && nextMidFaultCount < curveState.bisectHigh &&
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
        const auto [hasLargestNonMatchingBelowHigh, largestNonMatchingBelowHigh] =
            LargestNonMatchingFaultCountBelowHigh(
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
          if (bracketMidFaultCount > curveState.bisectLow && bracketMidFaultCount < curveState.bisectHigh &&
              !sampledFaultCounts.contains(bracketMidFaultCount)) {
            newFaultCounts.insert(bracketMidFaultCount);
            continue;
          }
          if (curveState.bisectHigh - curveState.bisectLow <= 1) {
            TryStopCurve();
            curveState.hasBisectBracket = false;
            curveState.bisectLow = 0;
            curveState.bisectHigh = 0;
            continue;
          }
        }

        const std::size_t searchFromFaultCount =
            ((hasLargestNonMatchingBelowHigh && largestNonMatchingBelowHigh >= adaptiveLowK)
                 ? largestNonMatchingBelowHigh
                 : adaptiveLowK);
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
            TryStopCurve();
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
          TryStopCurve();
          continue;
        }

        TryStopCurve();
      }
    }
  }

  return newFaultCounts;
}

std::map<std::size_t, std::string> Experiment::BuildImportCacheIdentities(
    double referenceNoiseParameter,
    double targetNoiseParameter,
    const std::string& decoderIdentifier,
    const std::map<std::size_t, std::string>& sourceStates) const {
  const auto experimentPath = GetExperimentPaths().at(decoderIdentifier);
  const auto sourceRoot = std::filesystem::weakly_canonical(DATA_PATH);
  nlohmann::json identity = {
      {"sourceRoot", sourceRoot.string()},
      {"experiment", experimentPath.string()},
      {"decoder", decoderIdentifier},
      {"referenceBits", std::bit_cast<std::uint64_t>(referenceNoiseParameter)},
      {"referenceLane", QuantizeDouble(referenceNoiseParameter)},
      {"tracksAcceptance", Encoding::CheckRejectionSupport(encodingScheme)}};
  const auto targetBits = std::bit_cast<std::uint64_t>(targetNoiseParameter);
  identity["targets"] = nlohmann::json::array();
  identity["targets"].push_back({targetBits, QuantizeDouble(std::bit_cast<double>(targetBits))});
  identity["localization"] = circuit().noise.localization().GetImportContextIdentity(
      circuit().noise, {targetNoiseParameter, referenceNoiseParameter});
  std::map<std::size_t, std::string> identities;
  for (const auto& [faultCount, sourceState] : sourceStates) {
    identity["strata"] = std::set<std::size_t>{faultCount};
    identity["sourceState"] = sourceState;
    identities[faultCount] = identity.dump();
  }
  return identities;
}

std::map<std::int64_t, std::map<std::size_t, ExperimentStats>> Experiment::Import(
    const double& referanceNoiseParameter,
    const std::vector<double>& targetNoiseParameters,
    const std::set<std::size_t>& relevantFaultCounts,
    const std::string& decoderIdentifier,
    const std::size_t trialBatchSize,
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
  for (const auto targetNoiseParameter : uniqueTargets) {
    if (circuit().noise.localization().CheckLocalizedSamplingDistributionEquality(
            circuit().noise, referanceNoiseParameter, targetNoiseParameter, DISTRIBUTION_EQUALITY_TOLERANCE) &&
        circuit().noise.localization().CheckLocalizedNormalizedWeightEquality(
            circuit().noise, referanceNoiseParameter, targetNoiseParameter, DISTRIBUTION_EQUALITY_TOLERANCE)) {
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
  const bool hasRejectTargets = (!rejectTargets.empty());
  const std::filesystem::path referenceDataDirectory =
      DATA_PATH / experimentPaths.at(normalizedDecoderIdentifier) / ToScientificString(referanceNoiseParameter);
  const std::filesystem::path collatedFaultDataFile = RESULTS_PATH / "CollatedData" /
      experimentPaths.at(normalizedDecoderIdentifier) / (ToScientificString(referanceNoiseParameter) + "_data.bin");

  const std::filesystem::path sourceStateFile = collatedFaultDataFile.string() + ".sources";
  std::map<std::size_t, std::string> sourceStates;
  for (const auto faultCount : relevantFaultCounts) {
    sourceStates[faultCount] = GetTrialDataSourceState(referenceDataDirectory, GetSimulatorIdentifier(), faultCount);
  }
  std::map<std::pair<std::int64_t, std::size_t>, std::pair<std::string, std::filesystem::path>> pendingCacheEntries;
  // Independent target/stratum entries preserve incremental reuse as grids and source files change.
  // Each entry retains the exact request, effective localization and source-content checks.
  bool changed = false;
  for (const double target : uniqueTargets) {
    const auto lane = QuantizeDouble(target);
    for (auto& [faultCount, identity] :
         BuildImportCacheIdentities(referanceNoiseParameter, target, normalizedDecoderIdentifier, sourceStates)) {
      std::istringstream identityStream(identity);
      const auto directory = collatedFaultDataFile.parent_path() / "ImportCache" /
          std::to_string(CalculateImportCacheChecksum(identityStream));
      if (auto cached = ReadMatchingImportCache(directory, identity, {lane}, {faultCount})) {
        allResults[lane][faultCount] = cached->at(lane).at(faultCount);
      } else {
        pendingCacheEntries[{lane, faultCount}] = {std::move(identity), directory};
      }
    }
  }

  std::size_t readBatchSize = trialBatchSize;
  if (readBatchSize == 0) {
    readBatchSize = 1;
  }
  const auto& localization = circuit().noise.localization();
  const auto& noise = circuit().noise;

  if (hasRejectTargets) {
    std::vector<double> noiseParametersForWarmup;
    noiseParametersForWarmup.reserve(rejectTargets.size() + 1);
    noiseParametersForWarmup.push_back(referanceNoiseParameter);
    noiseParametersForWarmup.insert(noiseParametersForWarmup.end(), rejectTargets.begin(), rejectTargets.end());
    localization.WarmSamplingDistributionsForNoiseParameters(noise, noiseParametersForWarmup);
  }

  std::set<std::size_t> readFaultCounts;
  std::set<std::size_t> damagedFaultCounts;
  ProgressBar progressBar(relevantFaultCounts.size());
  for (const auto faultCount : relevantFaultCounts) {
    std::vector<double> rejectTargets;
    std::set<double> pendingAlwaysAcceptTargets;
    for (const double target : uniqueTargets) {
      const auto lane = QuantizeDouble(target);
      if (allResults.contains(lane) && allResults.at(lane).contains(faultCount)) {
        continue;
      }
      if (alwaysAcceptTargetNoiseParameters.contains(target)) {
        pendingAlwaysAcceptTargets.insert(target);
      } else {
        rejectTargets.push_back(target);
      }
    }
    if (rejectTargets.empty() && pendingAlwaysAcceptTargets.empty()) {
      continue;
    }
    changed = true;
    readFaultCounts.insert(faultCount);
    const bool hasRejectTargets = !rejectTargets.empty();
    const std::size_t rejectCount = rejectTargets.size();
    if (showProgress) {
      progressBar.StartTask(ToScientificString(referanceNoiseParameter) + " | " + std::to_string(faultCount));
    }

    const std::filesystem::path faultCountDataFile =
        referenceDataDirectory / TrialStorageFile(GetSimulatorIdentifier(), faultCount, "data.bin.zst");
    const std::filesystem::path rejectedConfigurationDataFile = referenceDataDirectory /
        TrialStorageFile(GetSimulatorIdentifier(), faultCount, "rejected_configurations.bin.zst");
    const std::filesystem::path cumulativeStatsFile =
        referenceDataDirectory / TrialStorageFile(GetSimulatorIdentifier(), faultCount, "cumulative_stats.bin");
    // Records past the committed lengths belong to an uncommitted batch and are never read. Stored records that cannot
    // be read or decoded count as no data in this call and are not cached; a committed frame that fails to decode
    // also discards the statistics file, so the next load finds the damage and the next export restarts the stratum.
    bool storedRecordsDamaged = false;
    StoredTrialLengths committedLengths;
    std::optional<ExperimentStats> storedStats;
    try {
      if (std::filesystem::exists(cumulativeStatsFile)) {
        storedStats = ReadExperimentStatsFromFile(cumulativeStatsFile, &committedLengths);
      }
    } catch (const std::runtime_error&) {
      // An unreadable statistics file commits nothing beyond the complete records, measured below.
    }
    if (!storedStats) {
      try {
        committedLengths = GetCompleteStoredTrialLengths(referenceDataDirectory, GetSimulatorIdentifier(), faultCount);
      } catch (const std::runtime_error&) {
        storedRecordsDamaged = true;
      }
    }
    ExperimentStats alwaysAcceptStats;
    bool loadedAlwaysAcceptStats = false;
    if (!pendingAlwaysAcceptTargets.empty() && storedStats) {
      alwaysAcceptStats = *storedStats;
      loadedAlwaysAcceptStats =
          (!tracksConfigurationAcceptance || !(alwaysAcceptStats.totalNumTrials > 0.0) ||
           (alwaysAcceptStats.totalConfigurationAttempts > 0.0));
      if (!loadedAlwaysAcceptStats) {
        alwaysAcceptStats = ExperimentStats{};
      }
    }

    const bool needsRawTrialData =
        (hasRejectTargets || (!pendingAlwaysAcceptTargets.empty() && !loadedAlwaysAcceptStats));
    std::vector<double> referenceEventLogProbabilities;
    std::vector<double> targetEventLogProbabilitiesFlat;
    std::vector<double> targetTrialWeightsFlat;
    std::vector<double> trialExpectation;
    std::vector<std::uint8_t> configurationAccepted;
    std::vector<TrialData> trialBatch;
    trialBatch.reserve(readBatchSize);

    const auto ConsumeTrials = [&](std::vector<TrialData>& storedTrials) {
      for (auto& trialData : storedTrials) {
        if (!pendingAlwaysAcceptTargets.empty() && !loadedAlwaysAcceptStats) {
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
                rejectCount,
                rejectTargets,
                referanceNoiseParameter,
                localization,
                noise,
                trialExpectation,
                configurationAccepted,
                referenceEventLogProbabilities,
                targetEventLogProbabilitiesFlat,
                targetTrialWeightsFlat);
          }
        }
      }
    };
    const auto ConsumeRejectedConfigurations = [&](std::vector<RejectedTrialData>& configurations) {
      if (!pendingAlwaysAcceptTargets.empty() && !loadedAlwaysAcceptStats) {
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
            trialExpectation,
            configurationAccepted,
            referenceEventLogProbabilities,
            targetEventLogProbabilitiesFlat,
            targetTrialWeightsFlat);
      }
    };
    if (needsRawTrialData && !storedRecordsDamaged) {
      try {
        ReadCommittedFrames<TrialData>(faultCountDataFile, committedLengths.trialBytes, ConsumeTrials);
        if (hasRejectTargets) {
          AppendImportTrialBatch(
              trialBatch,
              rejectCount,
              rejectTargets,
              referanceNoiseParameter,
              localization,
              noise,
              trialExpectation,
              configurationAccepted,
              referenceEventLogProbabilities,
              targetEventLogProbabilitiesFlat,
              targetTrialWeightsFlat);
        }
        if (tracksConfigurationAcceptance) {
          ReadCommittedFrames<RejectedTrialData>(
              rejectedConfigurationDataFile, committedLengths.rejectedBytes, ConsumeRejectedConfigurations);
        }
      } catch (const std::runtime_error&) {
        storedRecordsDamaged = true;
        DiscardDamagedStratumStatistics(cumulativeStatsFile);
      }
    }

    if (storedRecordsDamaged) {
      damagedFaultCounts.insert(faultCount);
      for (const double target : pendingAlwaysAcceptTargets) {
        allResults[QuantizeDouble(target)][faultCount] =
            (loadedAlwaysAcceptStats ? alwaysAcceptStats : ExperimentStats{});
      }
      for (const double target : rejectTargets) {
        allResults[QuantizeDouble(target)][faultCount] = ExperimentStats{};
      }
    } else {
      for (const auto targetNoiseParameter : pendingAlwaysAcceptTargets) {
        allResults[QuantizeDouble(targetNoiseParameter)][faultCount] = alwaysAcceptStats;
      }
    }

    if (hasRejectTargets && !storedRecordsDamaged) {
      const std::size_t rowCount = trialExpectation.size();
      std::vector<double> logImportRejectionCutoffs(rejectCount);
      for (std::size_t j = 0; j < rejectCount; ++j) {
        logImportRejectionCutoffs[j] =
            localization.GetImportLogEnvelope(noise, referanceNoiseParameter, rejectTargets[j], faultCount);
      }
      const auto rejectStats = AccumulateImportRejectionStats(
          rowCount,
          rejectCount,
          logImportRejectionCutoffs,
          referenceEventLogProbabilities,
          targetEventLogProbabilitiesFlat,
          targetTrialWeightsFlat,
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

  for (const auto faultCount : readFaultCounts) {
    if (!damagedFaultCounts.contains(faultCount) &&
        sourceStates.at(faultCount) !=
            GetTrialDataSourceState(referenceDataDirectory, GetSimulatorIdentifier(), faultCount)) {
      throw std::runtime_error("Experiment::Import: source inputs changed during import.");
    }
  }
  for (const auto& [key, entry] : pendingCacheEntries) {
    const auto& [lane, faultCount] = key;
    const auto& [identity, directory] = entry;
    if (!damagedFaultCounts.contains(faultCount)) {
      WriteImportCache(directory, identity, {{lane, {{faultCount, allResults.at(lane).at(faultCount)}}}});
    }
  }
  if (changed || !std::filesystem::exists(collatedFaultDataFile)) {
    WriteStratifiedRejectionResults(collatedFaultDataFile, allResults);
    WriteFileAtomically(sourceStateFile, [&](std::ostream& sourceOut) {
      for (const auto& [faultCount, state] : sourceStates) {
        if (!damagedFaultCounts.contains(faultCount)) {
          sourceOut << faultCount << ' ' << std::quoted(state) << '\n';
        }
      }
    });
  }
  decltype(allResults) requestedResults;
  for (const double target : uniqueTargets) {
    const auto lane = QuantizeDouble(target);
    for (const auto faultCount : relevantFaultCounts) {
      requestedResults[lane][faultCount] = allResults.at(lane).at(faultCount);
    }
  }
  return requestedResults;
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
  for (const auto& decoderName : circuit().decoding.GetDecoderIdentifiers()) {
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
    const double decompositionApproximationTolerance,
    const std::string& loadedNoiseIdentity) {
  std::filesystem::path experimentPath = Circuit::ConstructCircuitIdentifier(circuitConfig, true);
  experimentPath /= Encoding::ConstructEncodingIdentifier(encodingScheme, true);
  experimentPath /=
      (loadedNoiseIdentity.empty()
           ? Noise::ConstructNoiseCacheIdentifier(noiseScheme, decompositionApproximationTolerance, true)
           : SanitizeFilenameToken(loadedNoiseIdentity));
  experimentPath /= SanitizeFilenameToken(physicalMetric);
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
  // Final stratified outputs have no complete request/content receipt. Validate import instead.
  if (GetSimulatorIdentifier() == "StabilizerState") {
    return false;
  }
  std::filesystem::path collatedDataDir = RESULTS_PATH / "CollatedData";
  std::filesystem::path experimentPath = Experiment::GetExperimentPath(
      circuitConfig,
      encodingScheme,
      noiseScheme,
      physicalMetric,
      GetSimulatorIdentifier(),
      decoderName,
      GetNoisePlacement(),
      circuit().noise.GetDecompositionApproximationTolerance(),
      (noiseScheme == this->noiseScheme) ? circuit().noise.GetNoiseCacheIdentifier() : "");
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

    const auto referenceDirectory = DATA_PATH / experimentPath / ToScientificString(referenceChannelInfidelity);
    const auto sourceFile =
        collatedDataDir / experimentPath / (ToScientificString(referenceChannelInfidelity) + "_data.bin.sources");
    std::ifstream sourceIn(sourceFile);
    std::map<std::size_t, std::string> sources;
    std::size_t count;
    std::string state;
    while (sourceIn >> count >> std::quoted(state)) {
      sources[count] = state;
    }
    if (!sourceIn.eof()) {
      return false;
    }
    for (const auto faultCount : relevantFaultCounts) {
      if (!sources.contains(faultCount) ||
          sources.at(faultCount) != GetTrialDataSourceState(referenceDirectory, GetSimulatorIdentifier(), faultCount)) {
        return false;
      }
    }
  }

  return true;
}

std::vector<double> Experiment::GetChannelInfidelityList(double noiseParameter) const {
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

void Experiment::UpdateNoiseParameter(double noiseParameter, std::size_t faultCount) {
  batchData.clear();
  batchStatistics.clear();
  auto [currentNoiseParameter, currentFaultCount] = circuit().noise.localization().GetNoiseParameter();
  if (noiseParameter != currentNoiseParameter) {
    convergedFaultCountResults.clear();
    adaptiveCurveStates.clear();
    stratumAcceptanceCounts.clear();
    acceptanceOnlyFaultCounts.clear();
    const std::size_t faultLocationCount = GetFaultLocationCount();
    const std::size_t locationCount = std::max<std::size_t>(faultLocationCount, 1);
    adaptiveHighK = locationCount;
    adaptiveLowK = GetMinimumSampledFaultCount();
    if (useFaultCountRange) {
      adaptiveHighK = std::min(maxFaultCount, locationCount);
      const std::size_t lowestFaultCount = std::max(std::size_t{1}, minFaultCount);
      if (interpolateFaultCounts && faultLocationCount > 0) {
        RequireNonEmptyFaultCountRange(lowestFaultCount, adaptiveHighK, faultLocationCount);
      }
      // Outside interpolate mode, or without fault locations, the window can be empty, where std::clamp is undefined;
      // the search state is unused there.
      adaptiveLowK = std::min(std::max(adaptiveLowK, lowestFaultCount), adaptiveHighK);
    } else {
      adaptiveLowK = std::clamp(adaptiveLowK, std::size_t{1}, adaptiveHighK);
    }
    adaptiveHighK = GetAdaptiveHighFaultCount(noiseParameter);
    maxEndpointProbeCompleted = false;
  }

  circuit().noise.localization().UpdateNoiseParameter(noiseParameter, faultCount);
  if (currentNoiseParameter != noiseParameter) {
    circuit().noise.localization().ConstructNoiseMap(circuit().encoding, circuit().noise);
    circuit().decoding.RefreshDecoderWeights(circuit().encoding, circuit().noise, circuit().GetCircuitIdentifier());
  }

  for (std::size_t workerIndex = 0; workerIndex < workers.size(); ++workerIndex) {
    Circuit& worker = workers[workerIndex];
    worker().noise.localization().UpdateNoiseParameter(noiseParameter, faultCount);
    if (currentNoiseParameter != noiseParameter) {
      worker().noise.localization().ConstructNoiseMap(worker().encoding, worker().noise);
      worker().decoding.RefreshDecoderWeights(worker().encoding, worker().noise, worker().GetCircuitIdentifier());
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
        cumulativeTrialCount = std::max(cumulativeTrialCount, static_cast<std::uint64_t>(totalNumTrials));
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
  const auto decoderIdentifiers = circuit().decoding.GetDecoderIdentifiers();
  const auto activePaths = GetExperimentPaths();
  if (circuitIdeals.empty() || decoderIdentifiers.empty()) {
    return;
  }

  const bool tracksConfigurationAcceptance = Encoding::CheckRejectionSupport(encodingScheme);
  std::unordered_map<std::string, std::unordered_map<std::string, std::vector<ExperimentStats>>> loadedStatistics;
  for (const auto& decoder : decoderIdentifiers) {
    for (const auto& [circuitConfig, idealExpectation] : circuitIdeals) {
      (void)(idealExpectation);
      const std::filesystem::path stratumDirectory = DATA_PATH /
          ((circuitConfig == circuit().GetCircuitIdentifier())
               ? activePaths.at(Decoding::ConstructDecoderIdentifier(decoder))
               : GetExperimentPath(
                     circuitConfig,
                     encodingScheme,
                     noiseScheme,
                     physicalMetric,
                     GetSimulatorIdentifier(),
                     decoder,
                     GetNoisePlacement(),
                     circuit().noise.GetDecompositionApproximationTolerance(),
                     circuit().noise.GetNoiseCacheIdentifier())) /
          ToScientificString(noiseParameter);
      const std::filesystem::path dataFilePath =
          stratumDirectory / TrialStorageFile(GetSimulatorIdentifier(), faultCount, "data.bin.zst");
      const auto stored =
          LoadStoredStratum(stratumDirectory, GetSimulatorIdentifier(), faultCount, tracksConfigurationAcceptance);
      loadedStrata[dataFilePath] = {stratumDirectory.parent_path(), stratumDirectory, faultCount, stored};
      if (stored.CountsRecords()) {
        loadedStatistics[decoder][circuitConfig].push_back(stored.stats);
      }
    }
  }

  batchStatistics = std::move(loadedStatistics);
}

std::vector<double> Experiment::GetNoiseParameters(const std::string& decoderName) const {
  if (!useRejectionSampling) {
    const auto [lowerBound, upperBound, resolution] = circuit().noise.GetChannelInfidelityRange();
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
          double reference;
          try {
            reference = ParseFloatingPoint(name, "Experiment::GetNoiseParameters reference folder");
          } catch (const std::invalid_argument&) {
            continue;
          }
          if (reference >= 0.0 && !GetFaultCountsWithDataOnDisk(reference, decoder).empty()) {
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
  return circuit().noise.localization().GetFaultDistribution(
      circuit().GetCircuitIdentifier(true), circuit().noise, circuit().encoding, noiseParameter);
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

bool Experiment::HasSharedConditionalFaultDistribution(const std::vector<double>& noiseParameters) const {
  if (noiseParameters.size() < 2) {
    return true;
  }
  const double referenceNoiseParameter = noiseParameters.front();
  for (std::size_t index = 1; index < noiseParameters.size(); ++index) {
    if (!circuit().noise.localization().CheckLocalizedSamplingDistributionEquality(
            circuit().noise, referenceNoiseParameter, noiseParameters[index], DISTRIBUTION_EQUALITY_TOLERANCE)) {
      return false;
    }
  }
  return true;
}

std::size_t Experiment::GetFaultLocationCount() const {
  return circuit().noise.localization().GetFaultLocationCount();
}

double Experiment::GetTrialWeightDenormalizationFactor(double targetParameter, std::size_t faultCount) const {
  return circuit().noise.localization().GetTrialWeightDenormalizationFactor(
      circuit().noise, targetParameter, faultCount);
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
  const bool useIS = (std::find(estimators.begin(), estimators.end(), "IS") != estimators.end());
  const bool useNIS = (std::find(estimators.begin(), estimators.end(), "NIS") != estimators.end());
  const bool useRIS = (std::find(estimators.begin(), estimators.end(), "RIS") != estimators.end());

  for (const auto& decoder : circuit().decoding.GetDecoderIdentifiers()) {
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

      if (useNIS && (totalWeightSum != 0.0 || GetConstantTrialExpectation(packedStatTotals))) {
        auto [mean, variance, lowerCI, upperCI] = ComputeNISEstimators(packedStatTotals, confidenceLevel);
        (void)(lowerCI);
        (void)(upperCI);
        convergedFaultCountResults["NIS"][decoder][circuitConfig][faultCount] = {mean, variance};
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
        convergedFaultCountResults["IS"][decoder][circuitConfig][faultCount] = {mean, variance};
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
        convergedFaultCountResults["RIS"][decoder][circuitConfig][faultCount] = {mean, variance};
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
      for (const auto& [decoderName, circuitFaultData] : convergedFaultCountResults.at(estimator)) {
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
    hasAllEstimatorEndpoints = (hasAllEstimatorEndpoints && estimatorHasEndpoint);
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
        AdaptiveCurveState& curveState = adaptiveCurveStates[estimator][decoderName][circuitConfig];
        RecordAdaptiveCurveEndpoint(faultData, curveState, confidenceLevel, convergenceThreshold);
      }
    }
  }
}
