////////////////////////////////////////////////////////////
/// @file Simulation.cpp
/// @brief Fault-count and direct physical-noise-parameter simulation drivers.
///
/// Creates experiments for fault-count sampling or direct channel evolution
/// and forwards the configured convergence, estimator and execution settings.
/// The experiment layer owns sampling and persistence; these functions coordinate it.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Simulation.hpp"

#include <Simulation/Utility/Utility.hpp>

#include <algorithm>

////////////////////////////////////////////////////////////
/// @brief Minimum rejection acceptance given to direct-simulation experiments, which do not use rejection sampling.
////////////////////////////////////////////////////////////
static constexpr double DIRECT_SIMULATION_MINIMUM_REJECTION_ACCEPTANCE = 0.85;

////////////////////////////////////////////////////////////
/// @brief Lower fault-count bound given to direct-simulation experiments, which do not stratify by fault count.
////////////////////////////////////////////////////////////
static constexpr std::size_t DIRECT_SIMULATION_MINIMUM_FAULT_COUNT = 1;

////////////////////////////////////////////////////////////
/// @brief Upper fault-count bound given to direct-simulation experiments, which do not stratify by fault count.
////////////////////////////////////////////////////////////
static constexpr std::size_t DIRECT_SIMULATION_MAXIMUM_FAULT_COUNT = 100;

void FaultSimulation(
    const std::string& circuitName,
    const std::string& encodingScheme,
    const std::string& noiseScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& physicalMetric,
    const std::vector<std::string>& decoderNames,
    const std::string& simulatorIdentifier,
    const std::size_t batchSize,
    const double convergenceThreshold,
    const double confidenceLevel,
    const std::vector<std::string>& estimators,
    const bool parallel,
    const bool quickSimulation,
    const bool useRejectionSampling,
    const double minimumRejectionAcceptance,
    const bool interpolateFaultCounts,
    const bool useFaultCountRange,
    const std::size_t minFaultCount,
    const std::size_t maxFaultCount,
    NoisePlacement noisePlacement,
    const double decompositionApproximationTolerance,
    const std::size_t maxWorkers) {
  Experiment experiment(
      circuitName,
      noiseScheme,
      noiseRange,
      physicalMetric,
      encodingScheme,
      decoderNames,
      simulatorIdentifier,
      quickSimulation,
      useRejectionSampling,
      minimumRejectionAcceptance,
      interpolateFaultCounts,
      useFaultCountRange,
      minFaultCount,
      maxFaultCount,
      confidenceLevel,
      noisePlacement,
      decompositionApproximationTolerance);

  auto noiseParameters = experiment.GetNoiseParameters();
  for (const auto& noiseParameter : noiseParameters) {
    auto faultCounts = experiment.GetRelevantFaultCounts(noiseParameter, convergenceThreshold);

    ProgressBar progressBar(faultCounts.size(), batchSize);
    do {
      const auto currentFaultCounts = faultCounts;
      for (const auto& faultCount : currentFaultCounts) {
        progressBar.StartTask(ToScientificString(noiseParameter) + " | " + std::to_string(faultCount));

        experiment.UpdateNoiseParameter(noiseParameter, faultCount);

        bool converged = false;
        ProgressStats convergenceStats;
        const auto cumulativeTrials = experiment.GetCumulativeTrialCount();
        if (cumulativeTrials > 0) {
          std::tie(converged, convergenceStats) =
              experiment.Converged(convergenceThreshold, confidenceLevel, estimators);
          progressBar.StartBatch(convergenceStats);
          progressBar.UpdateBatch(convergenceStats, cumulativeTrials);
        }
        do {
          progressBar.StartBatch(convergenceStats);

          experiment.Run(batchSize, parallel, maxWorkers);
          experiment.Export();
          std::tie(converged, convergenceStats) =
              experiment.Converged(convergenceThreshold, confidenceLevel, estimators);

          progressBar.UpdateBatch(convergenceStats, batchSize);
        } while (!converged);

        faultCounts.erase(faultCount);

        progressBar.EndTask(ToScientificString(noiseParameter));
      }

      faultCounts = experiment.AdaptiveSamples(confidenceLevel, convergenceThreshold);
      progressBar.AddTasks(faultCounts.size());
    } while (!faultCounts.empty());

    progressBar.EndTask(ToScientificString(noiseParameter), true);
  }
}

void DirectSimulation(
    const std::string& circuitName,
    const std::string& encodingScheme,
    const std::string& noiseScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& physicalMetric,
    const std::vector<std::string>& decoderNames,
    const std::string& simulatorIdentifier,
    const std::size_t batchSize,
    const double convergenceThreshold,
    const double confidenceLevel,
    const std::vector<std::string>& estimators,
    const bool parallel,
    NoisePlacement noisePlacement,
    const double decompositionApproximationTolerance,
    const std::size_t maxWorkers) {
  Experiment experiment(
      circuitName,
      noiseScheme,
      noiseRange,
      physicalMetric,
      encodingScheme,
      decoderNames,
      simulatorIdentifier,
      false,
      false,
      DIRECT_SIMULATION_MINIMUM_REJECTION_ACCEPTANCE,
      false,
      false,
      DIRECT_SIMULATION_MINIMUM_FAULT_COUNT,
      DIRECT_SIMULATION_MAXIMUM_FAULT_COUNT,
      confidenceLevel,
      noisePlacement,
      decompositionApproximationTolerance);

  const auto noiseParameters = experiment.GetNoiseParameters();
  ProgressBar progressBar(noiseParameters.size(), batchSize);
  for (const auto& noiseParameter : noiseParameters) {
    experiment.UpdateNoiseParameter(noiseParameter, 0);
    const auto cumulativeTrials = experiment.GetCumulativeTrialCount();

    progressBar.StartTask(ToScientificString(noiseParameter));

    bool converged = false;
    ProgressStats convergenceStats;
    if (cumulativeTrials > 0) {
      std::tie(converged, convergenceStats) = experiment.Converged(convergenceThreshold, confidenceLevel, estimators);
      progressBar.StartBatch(convergenceStats);
      progressBar.UpdateBatch(convergenceStats, cumulativeTrials);
    }
    do {
      progressBar.StartBatch(convergenceStats);

      experiment.Run(batchSize, parallel, maxWorkers);
      experiment.Export();
      std::tie(converged, convergenceStats) = experiment.Converged(convergenceThreshold, confidenceLevel, estimators);

      progressBar.UpdateBatch(convergenceStats, batchSize);
    } while (!converged);

    progressBar.EndTask("Direct Simulation");
  }
}
