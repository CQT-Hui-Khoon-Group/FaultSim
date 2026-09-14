////////////////////////////////////////////////////////////
/// @file Experiment.hpp
/// @brief Defines the Experiment class for configured Clifford-circuit simulation workflows.
///
/// This file contains the definition of the Experiment class, which manages quantum
/// circuit-simulation workflows including execution, statistical analysis,
/// convergence monitoring, and data management from parameter setup through result collection
/// and adaptive sampling strategies.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef EXPERIMENT_HPP
#define EXPERIMENT_HPP

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Localization/LocalizationBase.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Progress/ProgressBar.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <alglib/ap.h>
#include <alglib/interpolation.h>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Floor used when computing relative convergence against near-zero means.
////////////////////////////////////////////////////////////
inline constexpr double CONVERGENCE_RELATIVE_FLOOR = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute CI half-width accepted regardless of the relative-precision criterion.
////////////////////////////////////////////////////////////
inline constexpr double ABSOLUTE_CI_NEAR_ZERO_CEILING = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Variance threshold used by stratum classification and stalled-batch checks.
////////////////////////////////////////////////////////////
inline constexpr double VARIANCE_GIVE_UP_CEILING = 1e-4;

////////////////////////////////////////////////////////////
/// @brief Tolerance for matching adaptive-anchor means across fault counts.
////////////////////////////////////////////////////////////
inline constexpr double ANCHOR_MEAN_MATCH_TOLERANCE = 1e-3;

////////////////////////////////////////////////////////////
/// @class Experiment
/// @brief Represents a configured fault-simulation experiment.
///
/// The Experiment class represents a configured circuit experiment
/// that can be used for simulation in the FaultSim program.
/// It handles encoding the quantum state, running the simulation with a given number of faults,
/// and provides methods to get a range of faults from minimum to maximum noise strengths.
////////////////////////////////////////////////////////////
class Experiment {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs an Experiment object.
    ///
    /// This constructor initializes an Experiment object with the provided configuration.
    ///
    /// @param circuitName The name of the quantum circuit.
    /// @param noiseScheme The noise to be applied in the simulation.
    /// @param noiseRange A tuple containing the min, max, and resolution of the configured physical noise parameter.
    /// @param physicalMetric Physical metric represented by values in @p noiseRange.
    /// @param encodingScheme The encoding scheme for the logical qubits.
    /// @param decoderNames The list of decoderNames to be used in the simulation.
    /// @param simulatorIdentifier Quantum simulator backend identifier.
    /// @param quickSimulation Whether to use decoding/encoding shortcuts that preserve the expected results.
    /// @param useRejectionSampling If true, sparse reference noise parameters and @c Import;
    ///        if false, @c GetNoiseParameters returns the full @p noiseRange grid.
    /// @param minimumRejectionAcceptance Minimum full-envelope acceptance for reference reuse.
    /// @param interpolateFaultCounts If true, endpoint/bisection adaptive fault-count search;
    ///        if false, seed non-ideal fault counts until conditional mass reaches
    ///        @p confidenceLevel / 100.
    /// @param useFaultCountRange If true, bounds fault-count work to
    ///        @c [minFaultCount, maxFaultCount]: full grid when @p interpolateFaultCounts is false;
    ///        endpoint/bisection search clamped to that window when interpolate is true.
    /// @param minFaultCount Inclusive minimum fault count when @p useFaultCountRange is true.
    /// @param maxFaultCount Inclusive maximum fault count when @p useFaultCountRange is true.
    /// @param confidenceLevel Two-sided confidence level (0-100) for mass thresholds and MC CIs.
    /// @param noisePlacement Configured placement for noise around ordinary operations.
    /// @param decompositionApproximationTolerance Relative PTM allowance for
    ///        stabilizer-channel quasi-distribution approximation.
    ////////////////////////////////////////////////////////////
    Experiment(
        const std::string& circuitName,
        const std::string& noiseScheme,
        const std::tuple<double, double, std::size_t>& noiseRange,
        const std::string& physicalMetric,
        const std::string& encodingScheme,
        const std::vector<std::string>& decoderNames,
        const std::string& simulatorIdentifier = "StabilizerState",
        const bool quickSimulation = false,
        const bool useRejectionSampling = false,
        const double minimumRejectionAcceptance = 0.85,
        const bool interpolateFaultCounts = false,
        const bool useFaultCountRange = false,
        const std::size_t minFaultCount = 1,
        const std::size_t maxFaultCount = 100,
        const double confidenceLevel = 95.0,
        NoisePlacement noisePlacement = NoisePlacement::after,
        double decompositionApproximationTolerance = 0.0);

    ////////////////////////////////////////////////////////////
    /// @brief Runs a batch of simulations with the given noise parameter.
    ///
    /// The requested count is the number of encoding runs to attempt. Exceptions are retried
    /// up to 100 times per run; exhausted runs are reported and skipped, so fewer results may
    /// be collected. Rejection-capable encodings may internally attempt additional fault configurations;
    /// those attempts and their seeds are retained separately in @c batchRejectedConfigurations.
    /// Both batch containers are replaced when worker results are gathered. Completed worker
    /// records transfer ownership to the batch, preserving decoder/circuit grouping and merge order.
    ///
    /// @param batchSize Number of encoding runs to execute.
    /// @param parallel Indicator for parallel execution (if true) or serial execution (if false).
    /// @throws std::invalid_argument If @p batchSize is zero.
    ////////////////////////////////////////////////////////////
    void Run(
        std::size_t batchSize,
        bool parallel);

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves reference noise parameters for this experiment.
    ///
    /// When @c useRejectionSampling is true, returns sparse references from localization;
    /// otherwise returns @c GenerateRange(min, max, resolution) from the circuit noise range.
    /// Simulation preparation also saves reference coverage under the component identifiers
    /// of jointly simulated circuits, allowing independent component collation.
    ///
    /// @param decoderName When nonempty, selects only references with nonempty raw strata for
    ///        this decoder; uncovered targets throw rather than creating unsampled references.
    /// @return Noise parameters at which reference trials are simulated or collated.
    ////////////////////////////////////////////////////////////
    std::vector<double> GetNoiseParameters(const std::string& decoderName = "") const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the fault distribution for a given noise parameter.
    ///
    /// This function generates a fault count probability distribution P(k) for the given noise parameter.
    /// The distribution is based on the noise model and localization settings.
    ///
    /// @param noiseParameter The configured physical noise-parameter value.
    /// @return A vector of pairs where each pair consists of a fault count and its associated probability.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<std::size_t, double>> GetFaultDistribution(
        double noiseParameter) const;

    ////////////////////////////////////////////////////////////
    /// @brief Updates the noise parameter and fault count for the experiment.
    ///
    /// This function updates both the noise parameter and fault count in the circuit object,
    /// setting it and all existing worker copies for the next batch. Clears active batch
    /// statistics and loads cumulative statistics for the selected stratum. A changed noise
    /// parameter also resets adaptive search state and refreshes noise maps and decoder weights.
    ///
    /// @param noiseParameter The configured physical noise-parameter value.
    /// @param faultCount The number of faults being simulated.
    ////////////////////////////////////////////////////////////
    void UpdateNoiseParameter(
        double noiseParameter,
        std::size_t faultCount);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the active cumulative trial count loaded from disk.
    ///
    /// Uses the maximum total trial count across active decoder/circuit statistics so
    /// composite circuits are not multiplied in progress reporting.
    ///
    /// @return Maximum loaded cumulative trial count, or zero when no cumulative stats are loaded.
    ////////////////////////////////////////////////////////////
    std::uint64_t GetCumulativeTrialCount() const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns fault counts to simulate for a reference noise parameter.
    ///
    /// Used for simulation scheduling only (not collation). Seeds from configuration:
    /// - Range mode (@c useFaultCountRange, no interpolation): every integer in
    ///   @c [minFaultCount, maxFaultCount] (clamped to fault locations), with quick
    ///   simulation starting at the first non-ideal fault count.
    /// - Mass mode: highest-mass non-ideal @c k until conditional non-ideal mass reaches
    ///   @c confidenceLevel / 100.
    /// - Interpolate mode: @c {kLow, kHigh}; @c kLow starts at the first non-ideal
    ///   fault count and is clamped by @c UseFaultCountRange when enabled.
    ///
    /// @param noiseParameter Reference noise parameter for localization / @c P(k).
    /// @return Sorted set of fault counts to run.
    ////////////////////////////////////////////////////////////
    std::set<std::size_t> GetRelevantFaultCounts(double noiseParameter) const;

    ////////////////////////////////////////////////////////////
    /// @brief Finds stored trial strata under this experiment's data directory.
    ///
    /// Filters to the configured fault-count window, or to the number of fault locations
    /// when no explicit window is set. Used by collation and @c CollationUpToDate; see
    /// @c GetRelevantFaultCounts for simulation scheduling.
    /// Direct backends return the internal key zero when Direct/trials_data.bin.zst is nonempty.
    ///
    /// @param referenceNoiseParameter Reference noise-parameter folder name (same as @c Import).
    /// @param decoderIdentifier Decoder used for the path segment (e.g. @c Native).
    /// @return Sorted set of fault counts with trial data on disk.
    ////////////////////////////////////////////////////////////
    std::set<std::size_t> GetFaultCountsWithDataOnDisk(
        double referenceNoiseParameter,
        const std::string& decoderIdentifier) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the list of noise parameters within the configured range.
    ///
    /// This function returns a vector of doubles representing the physical noise-parameter
    /// values that the experiment will consider for simulation. If a specific noise
    /// parameter is provided with rejection sampling enabled, it returns only targets assigned
    /// to that reference by the most recent GetNoiseParameters call. Each target belongs to
    /// exactly one reference, including shared boundaries and overlapping cached partitions.
    ///
    /// @param noiseParameter (Optional) A specific noise parameter to filter the list.
    ///                       Default value is -1, which means the full range will be returned.
    /// @return A vector of doubles representing the noise parameters within the specified range.
    ////////////////////////////////////////////////////////////
    std::vector<double> GetChannelInfidelityList(double noiseParameter = -1) const;

    ////////////////////////////////////////////////////////////
    /// @brief Persists the most recently collected simulation batch.
    ///
    /// Saves ReplaySetup once per experiment, then appends seeded accepted and rejected
    /// records using TrialStorageFile(): fault-count files for sampled faults, Direct/ for
    /// direct channels. One compressed frame is written per non-empty in-memory batch.
    /// Zero-weight accepted records are removed before writing. The method also appends
    /// sufficient statistics to @c batchStatistics and clears the rejected
    /// configuration batch after persistence. Accepted @c batchData remains available until the
    /// next Run() call replaces it.
    ////////////////////////////////////////////////////////////
    void Export();

    ////////////////////////////////////////////////////////////
    /// @brief Checks whether batch statistics have converged for the active fault stratum.
    ///
    /// For each enabled estimator in @p estimators (`IS`, `NIS`, `RIS`), compares the relative
    /// confidence-interval half-width, scaled by the smaller absolute mean/complement, to
    /// @p convergenceThreshold. An absolute-width exception, stable cumulative moments, or
    /// increasing high variance with an unphysical mean can also stop sampling. Statistics
    /// are collapsed to one cumulative record. A zero threshold commits a probe without
    /// requiring precision; this is not evidence of statistical convergence.
    ///
    /// @param convergenceThreshold Maximum relative CI width (0 skips checking).
    /// @param confidenceLevel Two-sided confidence level for estimator CIs.
    /// @param estimators Enabled estimators (`IS`, `NIS`, `RIS`, or a combination).
    /// @return Whether all evaluated strata may stop (or a zero-threshold probe is committed),
    ///         plus progress statistics. Missing decoder statistics are skipped.
    ////////////////////////////////////////////////////////////
    std::pair<bool, ProgressStats> Converged(
        double convergenceThreshold,
        double confidenceLevel,
        const std::vector<std::string>& estimators);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Fits a weighted logistic model to fault-count data with fixed asymptotes.
    ///
    /// The left asymptote is the circuit ideal for @p circuitConfig. The right asymptote is
    /// selected from endpoint precision. Projected-order constraints are applied only when
    /// the decoder advertises distance preservation and the estimated fault-probability
    /// scaling leaves a suppression-order deficit. This requires at least two projected
    /// distributions and distinct asymptotes; otherwise the ordinary logistic fit is used.
    /// Constrained optimization starts from the ordinary fitted parameters clipped to its
    /// bounds. The scale has a positive numerical lower bound, independent of the physical
    /// range's expected fault counts. Both projected-order and endpoint constraints are
    /// checked after optimization; infeasible results are rejected with constraint details.
    /// The constrained optimizer uses analytic shape derivatives of the objective and constraints,
    /// with the inactive-side derivative at the logistic transition boundary.
    /// Curve samples retain their common sample index across fault counts during projection.
    /// Fitted-grid percentile selection operates on copies so it does not reorder those samples.
    /// Without fitted-curve samples, conditional-distribution samples reuse nominal fidelities
    /// cached by fault count within this call, including counts absent from the nominal distribution.
    ///
    /// @param faultData        faultCount -> {mean , variance}.
    /// @param confidenceLevel  two-sided confidence level (0 < level < 100).
    /// @param circuitConfig    component id selecting the ideal left asymptote.
    /// @param decoderIdentifier Decoder name or canonical identifier used for the fitted fault-count data.
    /// @param faultCounts      @c k grid for fit export and curve uncertainty samples. Empty
    ///                         disables curve sampling and leaves the fit series empty.
    /// @param faultCountFitWeights Optional @c {k, weight} pairs for the fit objective.
    /// @param explicitEndpointFaultCount Optional inclusive right endpoint for the fitted
    ///        fault-count domain as @c {k, enabled}. When disabled, the largest observed
    ///        @p faultData key is used.
    /// @param projectedFaultDistributions Physical-metric values paired with complete fault-count
    ///        distributions used to construct logical estimates and enforce a decoder-supported
    ///        logical order.
    /// @param conditionalFaultDistributionSamplesByPhysicalMetric Optional bootstrap samples of
    ///        the conditional fault distribution, keyed by quantized physical-metric value.
    ///        When fitted-curve samples are available, sample counts must match and every sampled fault
    ///        count must appear in @p faultCounts. Samples are combined by their common index.
    /// @param convergenceThreshold Absolute and relative endpoint CI half-width threshold.
    ///        Zero accepts only zero-width intervals. Defaults to 0.01.
    /// @param unweightedEndpointFidelity Optional accepted-trial average at the selected endpoint.
    ///        Used as a fixed assumed anchor only when the estimator endpoint is unresolved.
    ///
    /// @return
    ///     - Logical estimator statistics keyed by quantized physical-metric value. Each value
    ///       contains the nominal fidelity, sample variance, and potentially asymmetric bounds
    ///       from available fitted-curve and conditional-distribution samples. With neither
    ///       source available, variance is zero and bounds equal the nominal mean.
    ///     - Parameter CIs: @c {B,C,G} each as @c {value, half-width} from the fit covariance
    ///       or the empirical parameter variances of endpoint bootstrap refits.
    ///     - Fit series: @c {k, mean, variance, lower, upper} for @c *_Data_Fit.txt (empty if
    ///       @p faultCounts is empty). Bands come from constrained samples of fitted curves;
    ///       the variance column is reconstructed from the
    ///       exported CI half-width so downstream component aggregation can combine bands.
    ///       Resolved physical endpoints retain their measured means and variances. Their
    ///       uncertainty is propagated by parametric bootstrap refits of the observed rows,
    ///       with sampled fidelities restricted to [0,1] and nominal reliability held fixed.
    ///       Bootstrap inputs are generated serially and fitted in bounded batches with the
    ///       parallel execution policy. Solver contexts are private; successes are retained in attempt
    ///       order, with the same sample count and stopping rule as serial execution.
    ///       Missing or unresolved estimator endpoints require the unweighted accepted-trial
    ///       average at that same fault count. This assumed anchor is fixed; its sampling
    ///       uncertainty and signed-estimator bias are not included in the fitted bands.
    ///       A missing explicit endpoint never borrows a smaller-k observation. The input data
    ///       are not modified.
    ///       If covariance-based curve sampling cannot produce the required sample count,
    ///       its uncertainty contribution is omitted; endpoint-bootstrap exhaustion throws.
    ///       Accepted covariance parameters are generated serially; independent fault-count rows
    ///       are evaluated with par_unseq into preallocated storage, preserving sample alignment.
    /// @throws std::runtime_error If projected optimization fails or insufficient valid
    ///        endpoint bootstrap refits are available for uncertainty propagation, or an
    ///        unresolved endpoint has no valid unweighted fallback. Also thrown when conditional
    ///        samples cannot be paired with fitted samples by sample count or fault-count grid.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    std::tuple<
        std::map<std::int64_t, EstimatorStats>,
        std::vector<std::tuple<double, double>>,
        std::vector<std::vector<double>>>
    ModelData(
        const std::map<std::size_t, std::tuple<double, double>>& faultData,
        double confidenceLevel,
        const std::string& circuitConfig,
        const std::string& decoderIdentifier,
        const std::vector<std::size_t>& faultCounts = {},
        std::vector<std::pair<std::size_t, double>> faultCountFitWeights = {},
        std::pair<std::size_t, bool> explicitEndpointFaultCount = {0, false},
        const std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>>&
            projectedFaultDistributions = {},
        const std::map<
            std::int64_t,
            std::vector<std::vector<std::pair<std::size_t, double>>>>&
            conditionalFaultDistributionSamplesByPhysicalMetric = {},
        double convergenceThreshold = 0.01,
        std::optional<double> unweightedEndpointFidelity = std::nullopt) const;

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Returns fault counts that still need simulation for the active noise parameter.
    ///
    /// Behavior depends on construction flags:
    /// - Range without interpolate: returns an empty set (dense @c k grid simulated up front).
    /// - Range with interpolate: same bisection/doubling as interpolate mode within bounds.
    /// - Mass mode (@c interpolateFaultCounts @c == @c false): adds the next unsampled
    ///   non-ideal @c k from conditional @c P(k) ordering while the newest sampled
    ///   stratum changes the conditional non-ideal stratified mean by at least
    ///   @p convergenceThreshold.
    /// - Interpolate mode: compares low @c k means to the converged @c k_max anchor, doubles
    ///   until a match or variance ceiling, and bisects unresolved transition brackets. Sampling
    ///   stops early when a confidence-bounded tail lies within one percentage point of an
    ///   established constant endpoint plateau.
    ///   Max-@c k endpoints that fail the configured precision criterion are matched as
    ///   assumed unweighted endpoints; resolved anchors retain their measured variances.
    ///
    /// @param confidenceLevel Confidence level for fits and estimator comparisons.
    /// @param convergenceThreshold Relative change threshold for mass-mode mean changes and
    ///        interpolate-mode anchor checks.
    /// @return Fault counts to simulate next (never includes already-converged strata).
    //////////////////////////////////////////////////////////////////////////////////////////////////
    std::set<std::size_t> AdaptiveSamples(
        double confidenceLevel,
        double convergenceThreshold);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Returns experiment data paths keyed by decoder name.
    ///
    /// Uses the experiment's circuit, encoding, noise, simulator, and configured decoders.
    ///
    /// @return Map from decoder identifier to relative path under @c DATA_PATH / @c RESULTS_PATH.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::filesystem::path> GetExperimentPaths() const;

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Constructs the filesystem path to a specific experiment's data.
    ///
    /// Assembles a path under @c DATA_PATH or @c RESULTS_PATH from circuit, encoding, noise,
    /// simulator backend, and decoder identifiers.
    ///
    /// @param circuitConfig Circuit configuration string.
    /// @param encodingScheme Encoding scheme identifier.
    /// @param noiseScheme Noise model identifier.
    /// @param physicalMetric Physical metric path segment represented by stored x-values.
    /// @param simulatorIdentifier Quantum simulator backend identifier.
    /// @param decoderName Decoder identifier.
    /// @param noisePlacement Configured placement for noise around ordinary operations.
    /// @param decompositionApproximationTolerance Relative PTM allowance used
    ///        to isolate decomposition-dependent result paths.
    /// @return Relative filesystem path to the experiment folder.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::filesystem::path GetExperimentPath(
        const std::string& circuitConfig,
        const std::string& encodingScheme,
        const std::string& noiseScheme,
        const std::string& physicalMetric,
        const std::string& simulatorIdentifier,
        const std::string& decoderName,
        NoisePlacement noisePlacement = NoisePlacement::after,
        double decompositionApproximationTolerance = 0.0);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Checks whether the collated experiment data is up-to-date.
    ///
    /// For each reference, compares a saved timestamp against the lowest available fault-count
    /// file, using the later accepted/rejected-file timestamp when rejection is supported.
    /// Missing coverage, strata, rejection files, or mismatched timestamps return false.
    /// This is a representative-file check, not a check of every stratum or output file.
    ///
    /// @param circuitConfig The circuit configuration string (e.g., "Memory(AVG)").
    /// @param encodingScheme The quantum encoding scheme used in the experiment.
    /// @param noiseScheme The noise model applied during simulation.
    /// @param decoderName The decoder applied to simulation outputs.
    /// @return Whether all representative-file timestamps match.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    bool CollationUpToDate(
        const std::string& circuitConfig,
        const std::string& encodingScheme,
        const std::string& noiseScheme,
        const std::string& decoderName) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the number of fault locations in the circuit.
    ///
    /// This function retrieves the number of possible fault locations in the circuit
    ///
    /// @return Integer number of fault locations in the circuit.
    ////////////////////////////////////////////////////////////
    std::size_t GetFaultLocationCount() const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the simulator backend identifier for this experiment.
    ///
    /// @return Simulator backend identifier.
    ////////////////////////////////////////////////////////////
    const std::string& GetSimulatorIdentifier() const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the configured physical metric identifier for this experiment.
    ///
    /// @return Physical metric identifier used for this experiment.
    ////////////////////////////////////////////////////////////
    const std::string& GetPhysicalMetric() const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the configured placement for noise around ordinary operations.
    ///
    /// @return Configured noise placement.
    ////////////////////////////////////////////////////////////
    NoisePlacement GetNoisePlacement() const;

    ////////////////////////////////////////////////////////////
    /// @brief Checks whether conditional fault distributions are shared across parameters.
    ///
    /// @param noiseParameters Physical noise parameters to compare.
    /// @return True when localized conditional sampling distributions agree within 1e-12;
    ///         also true for fewer than two parameters. This does not compare P(k) itself.
    ////////////////////////////////////////////////////////////
    bool HasSharedConditionalFaultDistribution(
        const std::vector<double>& noiseParameters) const;

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Importance-sampling denormalization factor for the active fault-count stratum.
    ///
    /// @param faultCount Number of faults in the current stratum.
    /// @return @c pow(maxImportanceWeight, faultCount) from the localization noise map.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    double GetTrialWeightDenormalizationFactor(std::size_t faultCount) const;

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Bulk-imports and importance-resamples trial data for multiple target noise parameters.
    ///
    /// Reuses cumulative statistics when localized conditional distributions agree. Otherwise
    /// reads accepted and, when supported, rejected configurations and applies empirical
    /// probability-ratio rejection for each target. Results are cached per reference, with a
    /// representative timestamp from the first requested stratum. Cache reuse does not separately
    /// validate the requested target set, fault-count set, or confidence level.
    ///
    /// @param referanceNoiseParameter  Reference noise parameter at which the original trials were simulated.
    /// @param targetNoiseParameters    A list of noise parameters for which to reweight the reference data.
    /// @param relevantFaultCounts      A set of fault-count values whose trial data should be processed.
    /// @param decoder                  Identifier of the decoder backend used to locate the raw data files.
    /// @param trialBatchSize           Accepted-row processing batch size; zero becomes one.
    ///                                Compressed frames are decoded whole; no trials are generated.
    /// @param confidenceLevel          Percentage of empirical importance-ratio mass used for the cutoff.
    /// @param showProgress             Whether to display progress while importing and resampling trials.
    /// @return Statistics keyed first by quantized target noise parameter and then by fault count.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    std::map<std::int64_t, std::map<std::size_t, ExperimentStats>> Import(
        const double& referanceNoiseParameter,
        const std::vector<double>& targetNoiseParameters,
        const std::set<std::size_t>& relevantFaultCounts,
        const std::string& decoder,
        std::size_t trialBatchSize,
        double confidenceLevel,
        bool showProgress = true) const;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Per-estimator/decoder/circuit interpolate-mode search state.
    ///
    /// Stores the endpoint classification, outstanding doubling probe, and transition
    /// bracket used by `AdaptiveSamples` for one fitted fault-count curve.
    ////////////////////////////////////////////////////////////
    struct AdaptiveCurveState {
      ////////////////////////////////////////////////////////////
      /// @brief Mean of the observed or assumed high-fault-count anchor.
      ////////////////////////////////////////////////////////////
      double anchorMean = -1.0;

      ////////////////////////////////////////////////////////////
      /// @brief Variance of the current anchor estimate.
      ////////////////////////////////////////////////////////////
      double anchorVariance = 0.0;

      ////////////////////////////////////////////////////////////
      /// @brief Whether the high-fault anchor uses a fixed unweighted mean instead of a resolved estimator.
      ////////////////////////////////////////////////////////////
      bool assumedEndpoint = false;

      ////////////////////////////////////////////////////////////
      /// @brief Whether the endpoint is sufficiently precise for plateau-stop checks.
      ////////////////////////////////////////////////////////////
      bool constantPlateauEndpoint = false;

      ////////////////////////////////////////////////////////////
      /// @brief Whether adaptive sampling for this curve has stopped.
      ////////////////////////////////////////////////////////////
      bool stopped = false;

      ////////////////////////////////////////////////////////////
      /// @brief Whether the high-fault endpoint has been recorded.
      ////////////////////////////////////////////////////////////
      bool endpointRecorded = false;

      ////////////////////////////////////////////////////////////
      /// @brief Whether a doubled-search fault count must be observed before advancing.
      ////////////////////////////////////////////////////////////
      bool hasPendingK = false;
      ////////////////////////////////////////////////////////////
      /// @brief Doubled-search fault count requested but not yet committed.
      ////////////////////////////////////////////////////////////
      std::size_t pendingK = 0;

      ////////////////////////////////////////////////////////////
      /// @brief Whether the curve has a classified transition bracket.
      ////////////////////////////////////////////////////////////
      bool hasBisectBracket = false;
      ////////////////////////////////////////////////////////////
      /// @brief Greatest sampled fault count classified as not matching the endpoint.
      ////////////////////////////////////////////////////////////
      std::size_t bisectLow = 0;

      ////////////////////////////////////////////////////////////
      /// @brief Smallest sampled fault count classified as matching the endpoint.
      ////////////////////////////////////////////////////////////
      std::size_t bisectHigh = 0;
    };

    ////////////////////////////////////////////////////////////
    /// @brief Estimates how expected fault count scales with channel infidelity.
    ///
    /// Uses all valid projected distributions and lane weights `exp(-E[K])`.
    ///
    /// @param projectedFaultDistributions Channel infidelities paired with complete
    ///        @c P(k) distributions.
    /// @return Weighted log-log scaling exponent, or @c 0 when it cannot be identified.
    ////////////////////////////////////////////////////////////
    double ComputeFaultProbabilityScalingExponent(
        const std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>>&
            projectedFaultDistributions) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the weak-noise logical suppression order guaranteed by a decoder.
    ///
    /// For odd code distance @c d, the order is @c floor((d - 1) / 2) + 1.
    /// Returns @c 0 when the decoder does not preserve code distance or no nonzero
    /// correction capacity is available.
    ///
    /// @param decoderIdentifier Decoder name or canonical identifier used for the fitted data.
    /// @return Guaranteed logical suppression order, or @c 0 when unavailable.
    ////////////////////////////////////////////////////////////
    std::size_t LogicalSuppressionOrder(
        const std::string& decoderIdentifier) const;

    ////////////////////////////////////////////////////////////
    /// @brief Highest fault count whose expectation is deterministic/ideal.
    ///
    /// Returns @c 0 by default. In quick simulation for error-correction codes, returns
    /// @c floor((d - 1) / 2) for the smallest nonzero correction capacity only when every
    /// configured decoder is explicitly registered as preserving code distance.
    ///
    /// @return Largest fault count that can use ideal deterministic handling.
    ////////////////////////////////////////////////////////////
    std::size_t IdealFaultCountUpperBound() const;

    ////////////////////////////////////////////////////////////
    /// @brief First fault count that needs stochastic simulation.
    ///
    /// @return Minimum fault count that must be simulated non-ideally.
    ////////////////////////////////////////////////////////////
    std::size_t MinimumNonIdealFaultCount() const;

    ////////////////////////////////////////////////////////////
    /// @brief Records interpolate-mode endpoint shape after a max-@c k probe commits.
    ///
    /// Invoked from @c Converged on a stopping decision or zero-threshold probe commit when
    /// interpolation is enabled and the high endpoint has not been recorded. If an enabled
    /// estimator has no endpoint entry, stages available batch statistics, then records
    /// endpoint state for every estimator/decoder/circuit entry present.
    ///
    /// @param faultCount Active fault count (expected to be @c adaptiveHighK).
    /// @param estimators Enabled estimators whose endpoint strata must be retained.
    /// @param confidenceLevel Confidence level for endpoint precision.
    /// @param convergenceThreshold Absolute and relative endpoint CI half-width threshold.
    ////////////////////////////////////////////////////////////
    void RecordMaxFaultEndpointStratum(
        std::size_t faultCount,
        const std::vector<std::string>& estimators,
        double confidenceLevel,
        double convergenceThreshold);

    ////////////////////////////////////////////////////////////
    /// @brief Records the adaptive curve endpoint state for one decoder/circuit curve.
    ///
    /// Looks up @c adaptiveHighK in @p faultData and retains its measured mean and variance
    /// when the precision criterion passes; otherwise records the supplied unweighted average
    /// as a fixed assumed endpoint. The selected anchor is retained in @p curveState.
    ///
    /// @param faultData Converged mean/variance values keyed by fault count.
    /// @param curveState Adaptive curve state to update.
    /// @param confidenceLevel Confidence level for endpoint precision.
    /// @param convergenceThreshold Absolute and relative endpoint CI half-width threshold.
    /// @param unweightedEndpointFidelity Accepted-trial average specifically at @c adaptiveHighK.
    /// @return Whether the max-@c k endpoint was available and recorded.
    /// @throws std::runtime_error If an unresolved endpoint has no valid unweighted fallback.
    ////////////////////////////////////////////////////////////
    bool RecordAdaptiveCurveEndpoint(
        const std::map<std::size_t, std::tuple<double, double>>& faultData,
        AdaptiveCurveState& curveState,
        double confidenceLevel,
        double convergenceThreshold,
        std::optional<double> unweightedEndpointFidelity = std::nullopt) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the accepted-trial average for one simulation endpoint.
    ///
    /// Uses active batch totals at the requested fault count, otherwise its saved cumulative
    /// statistics. No other fault count is substituted and no per-stratum mean cache is built.
    /// @param faultCount Endpoint fault count whose average is requested.
    /// @param decoderName Decoder associated with the accepted trials.
    /// @param circuitConfig Circuit associated with the accepted trials.
    /// @return Valid unweighted average, or no value when the totals are unavailable or invalid.
    /// @throws std::runtime_error If an existing statistics file cannot be read or has an invalid layout.
    ////////////////////////////////////////////////////////////
    std::optional<double> GetUnweightedEndpointFidelity(
        std::size_t faultCount,
        const std::string& decoderName,
        const std::string& circuitConfig) const;

    ////////////////////////////////////////////////////////////
    /// @brief Writes current @c batchStatistics into @c convergedFaultCountResults.
    ///
    /// For each enabled estimator, decoder, and circuit configuration, reduces the latest
    /// batch accumulators to a @c (mean, variance) pair at the active @c faultCount and stores
    /// it in @c convergedFaultCountResults. Used when a probe batch is committed before the
    /// stratum map already contains that fault count.
    ///
    /// @param confidenceLevel Two-sided confidence level (0-100) passed to the estimator helpers.
    /// @param estimators Enabled estimators to stage.
    ////////////////////////////////////////////////////////////
    void StageActiveStratumFromBatchStatistics(
        double confidenceLevel,
        const std::vector<std::string>& estimators);

    ////////////////////////////////////////////////////////////
    /// @brief Loads existing cumulative stats for the active noise/fault stratum.
    ///
    /// All expected decoder/circuit stats files must exist and contain positive trial
    /// totals. If any expected file is missing, unreadable, or empty, active batch
    /// statistics are cleared and the run proceeds as a fresh convergence state.
    ////////////////////////////////////////////////////////////
    void LoadCumulativeStatsForActiveStratum();

    ////////////////////////////////////////////////////////////
    /// @brief The experiment's circuit instance (configuration and state).
    ///
    /// Owns the current encoding, noise model, decoder set, and the active
    /// noise parameter/fault count. Per-thread copies used in Run() live in workers.
    ////////////////////////////////////////////////////////////
    Circuit circuit;

    ////////////////////////////////////////////////////////////
    /// @brief Per-thread circuit copies for parallel Run() batches.
    ///
    /// Sized to the active thread count; each slot is cloned from circuit when the
    /// thread count changes. Trials run on these workers without per-batch cloning.
    ////////////////////////////////////////////////////////////
    std::vector<Circuit> workers;

    ////////////////////////////////////////////////////////////
    /// @brief Quantum simulator backend identifier for this experiment run.
    ////////////////////////////////////////////////////////////
    std::string simulatorIdentifier;

    ////////////////////////////////////////////////////////////
    /// @brief Encoding scheme string passed at construction (for data path layout).
    ////////////////////////////////////////////////////////////
    std::string encodingScheme;

    ////////////////////////////////////////////////////////////
    /// @brief Noise scheme string passed at construction (for data path layout).
    ////////////////////////////////////////////////////////////
    std::string noiseScheme;

    ////////////////////////////////////////////////////////////
    /// @brief Physical metric string passed at construction (for data/cache path layout and x-value meaning).
    ////////////////////////////////////////////////////////////
    std::string physicalMetric;

    ////////////////////////////////////////////////////////////
    /// @brief Converged per-fault-count results for the current noise parameter.
    ///
    /// Keyed as [estimator][decoderName][circuitConfig] ->
    /// map{ faultCount -> (mean , variance) }.
    /// Populated in Converged() when convergence is achieved; consumed by
    /// AdaptiveSamples(). Cleared when the
    /// noise parameter changes in UpdateNoiseParameter().
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<std::string, std::unordered_map<std::string, std::map<std::size_t, std::tuple<double, double>>>>> convergedFaultCountResults;

    ////////////////////////////////////////////////////////////
    /// @brief Raw trial data collected in the most recent Run() batch.
    ///
    /// Keyed as [decoderName][circuitConfig] -> vector<TrialData>.
    /// Filled by Run(); consumed by Export() to write backend-specific trial data
    /// and to accumulate batch-level statistics.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<TrialData>>> batchData;

    ////////////////////////////////////////////////////////////
    /// @brief Rejected attempts and their seeds collected in the most recent Run() batch.
    ///
    /// Keyed as [resultIdentifier][circuitConfig] -> attempts. The outer key identifies the
    /// result stream to which each rejection applies and may represent shared native behavior or a
    /// decoder-specific result. Run() fills this alongside @c batchData, and Export() persists and
    /// clears it.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<RejectedTrialData>>> batchRejectedConfigurations;

    ////////////////////////////////////////////////////////////
    /// @brief Per-batch statistics accumulators for convergence checks.
    ///
    /// Keyed as [decoderName][circuitConfig]. Export() appends one @c ExperimentStats record per
    /// completed batch, and Converged() reduces and evaluates those records.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<ExperimentStats>>> batchStatistics;

    ////////////////////////////////////////////////////////////
    /// @brief Mirrors @c [CodeSim] @c UseRejectionSampling (sparse references vs full grid).
    ////////////////////////////////////////////////////////////
    bool useRejectionSampling = true;

    ////////////////////////////////////////////////////////////
    /// @brief Minimum full-envelope acceptance required for rejection-reference coverage.
    ////////////////////////////////////////////////////////////
    double minimumRejectionAcceptance = 0.85;

    ////////////////////////////////////////////////////////////
    /// @brief Mirrors @c [CodeSim] @c InterpolateFaultCounts (endpoint search vs @c P(k) mass).
    ////////////////////////////////////////////////////////////
    bool interpolateFaultCounts = true;

    ////////////////////////////////////////////////////////////
    /// @brief Mirrors @c [CodeSim] @c UseFaultCountRange (@c k window; dense grid or clamped search).
    ////////////////////////////////////////////////////////////
    bool useFaultCountRange = false;

    ////////////////////////////////////////////////////////////
    /// @brief Mirrors @c [CodeSim] @c MinFaultCount when @c useFaultCountRange is true.
    ////////////////////////////////////////////////////////////
    std::size_t minFaultCount = 1;

    ////////////////////////////////////////////////////////////
    /// @brief Mirrors @c [CodeSim] @c MaxFaultCount when @c useFaultCountRange is true.
    ////////////////////////////////////////////////////////////
    std::size_t maxFaultCount = 100;

    ////////////////////////////////////////////////////////////
    /// @brief Two-sided confidence level (0-100) for mass thresholds and @c ModelData MC CIs.
    ///
    /// Also forwarded from @c [DataProcessing] @c ConfidenceLevel at construction.
    ////////////////////////////////////////////////////////////
    double confidenceLevel = 95.0;

    ////////////////////////////////////////////////////////////
    /// @brief Per-curve interpolate-mode search state keyed as [estimator][decoder][circuitConfig].
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<std::string, std::unordered_map<std::string, AdaptiveCurveState>>> adaptiveCurveStates;

    ////////////////////////////////////////////////////////////
    /// @brief Interpolate-mode low search endpoint (initially @c 1).
    ////////////////////////////////////////////////////////////
    mutable std::size_t adaptiveLowK = 1;

    ////////////////////////////////////////////////////////////
    /// @brief Interpolate-mode high search endpoint (typically @c GetFaultLocationCount()).
    ////////////////////////////////////////////////////////////
    mutable std::size_t adaptiveHighK = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Whether the one-batch max-@c k endpoint probe has completed.
    ////////////////////////////////////////////////////////////
    mutable bool maxEndpointProbeCompleted = false;

    ////////////////////////////////////////////////////////////
    /// @brief Grants the experiment test fixture access to private sampling state.
    ////////////////////////////////////////////////////////////
    friend class ExperimentTest;
};

#endif  // EXPERIMENT_HPP
