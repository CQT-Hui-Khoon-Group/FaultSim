////////////////////////////////////////////////////////////
/// @file Simulation.hpp
/// @brief Fault-count and direct physical-noise-parameter simulation drivers.
///
/// Top-level entry points that construct an @c Experiment, drive batched trial
/// collection with convergence monitoring, and export per-stratum data under
/// @c DATA_PATH. @c FaultSimulation targets the stabilizer fault-count workflow
/// (importance sampling over @c k with optional adaptive fault-count search).
/// @c DirectSimulation targets state-vector or density-matrix backends that
/// sweep the configured physical noise parameter directly at each grid point.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef SIMULATION_HPP
#define SIMULATION_HPP

#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Progress/ProgressBar.hpp>

#include <cstddef>
#include <string>
#include <tuple>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Runs fault-count importance-sampling simulation (stabilizer workflow).
///
/// For each reference noise parameter returned by @c Experiment::GetNoiseParameters,
/// seeds fault counts via @c Experiment::GetRelevantFaultCounts using a dense range,
/// conditional nonideal probability mass, or interpolation endpoints. It then runs
/// batched trials until @c Experiment::Converged reports success for each stratum.
/// Every scheduled stratum receives at least one new batch, even when stored cumulative statistics
/// already satisfy convergence. A zero convergence threshold commits one batch.
/// Additional fault counts requested by @c Experiment::AdaptiveSamples are processed
/// until none remain; a dense explicit range disables these additions.
///
/// @param circuitName Circuit configuration string passed to @c Experiment.
/// @param encodingScheme Encoding scheme identifier.
/// @param noiseScheme Noise model identifier.
/// @param noiseRange `(min physical metric, max physical metric, resolution)` tuple.
/// @param physicalMetric Physical metric represented by values in @p noiseRange.
/// @param decoderNames Decoder backends to run.
/// @param simulatorIdentifier Backend id (must be @c StabilizerState for this entry point).
/// @param batchSize Trials per batch in @c Experiment::Run.
/// @param convergenceThreshold Relative confidence-interval (CI) threshold for @c Experiment::Converged.
/// @param confidenceLevel Statistical confidence level for convergence, mass thresholds,
///        and @c ModelData Monte Carlo intervals (also stored on the experiment).
/// @param estimators Enabled fault-count estimators: `IS` (importance sampling), `NIS` (normalized importance
///        sampling), `RIS` (regression importance sampling), or a combination.
/// @param parallel If true, trial batches run in parallel.
/// @param quickSimulation Enables encoding and decoding quick-simulation heuristics.
/// @param useRejectionSampling If true, sparse reference noise parameters and @c Import
///        rejection; if false, every grid point in @p noiseRange is simulated directly.
/// @param minimumRejectionAcceptance Minimum acceptable rejection-sampling probability.
/// @param interpolateFaultCounts If true, seeds @c {kLow, kHigh} and searches adaptively between them;
///        otherwise uses a dense explicit range or conditional nonideal @c P(k) mass coverage.
/// @param useFaultCountRange If true, fault counts are limited to
///        @c [minFaultCount, maxFaultCount]: dense grid when interpolate is false; clamped
///        endpoint search when interpolate is true.
/// @param minFaultCount Inclusive lower fault-count bound when @p useFaultCountRange is true.
///        Interpolation starts at a positive fault count; quick simulation may raise the lower bound.
/// @param maxFaultCount Inclusive upper fault-count bound when @p useFaultCountRange is true
///        (clamped to the circuit fault-location count).
/// @param noisePlacement Configured placement for noise around ordinary operations.
/// @param decompositionApproximationTolerance Relative Pauli transfer matrix (PTM) allowance for
///        stabilizer-channel quasi-distribution approximation.
/// @param maxWorkers Upper bound on parallel trial workers; 0 uses one fewer than the cores this process may use.
////////////////////////////////////////////////////////////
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
    NoisePlacement noisePlacement = NoisePlacement::AFTER,
    double decompositionApproximationTolerance = 0.0,
    std::size_t maxWorkers = 0);

////////////////////////////////////////////////////////////
/// @brief Runs direct per-location channel simulation at each configured noise parameter.
///
/// Constructs an @c Experiment with rejection sampling and fault-count interpolation
/// disabled, sweeps the full configured physical-metric grid returned by
/// @c GetNoiseParameters, and runs batches at @c k = 0 until convergence at each
/// noise parameter, with at least one new batch even when stored statistics already converge.
/// Intended for @c StateVector, @c FrameFactoredStateVector, and @c DensityMatrix backends
/// where fault-count stratification is not used.
///
/// @param circuitName Circuit configuration string passed to @c Experiment.
/// @param encodingScheme Encoding scheme identifier.
/// @param noiseScheme Noise model identifier.
/// @param noiseRange `(min physical metric, max physical metric, resolution)` tuple.
/// @param physicalMetric Physical metric represented by values in @p noiseRange.
/// @param decoderNames Decoder backends to run.
/// @param simulatorIdentifier Direct-channel simulator backend identifier.
/// @param batchSize Trials per batch in @c Experiment::Run.
/// @param convergenceThreshold Relative CI threshold for @c Experiment::Converged.
/// @param confidenceLevel Statistical confidence level for convergence and collation.
/// @param estimators Enabled fault-count estimators (`IS`, `NIS`, `RIS`, or a combination).
/// @param parallel If true, trial batches run in parallel.
/// @param noisePlacement Configured placement for noise around ordinary operations.
/// @param decompositionApproximationTolerance Relative PTM allowance for
///        stabilizer-channel quasi-distribution approximation.
/// @param maxWorkers Upper bound on parallel trial workers; 0 uses one fewer than the cores this process may use.
////////////////////////////////////////////////////////////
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
    NoisePlacement noisePlacement = NoisePlacement::AFTER,
    double decompositionApproximationTolerance = 0.0,
    std::size_t maxWorkers = 0);

#endif  // SIMULATION_HPP
