////////////////////////////////////////////////////////////
/// @file Experiment.hpp
/// @brief Defines the Experiment class for configured Clifford-circuit simulation workflows.
///
/// This file contains the definition of the Experiment class, which manages quantum
/// circuit-simulation workflows including execution, statistical analysis,
/// convergence monitoring, and data management from parameter setup through result collection
/// and adaptive sampling strategies.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef EXPERIMENT_HPP
#define EXPERIMENT_HPP

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Localization/LocalizationBase.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Progress/ProgressBar.hpp>
#include <Simulation/Simulator/Simulator.hpp>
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
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Absolute confidence-interval (CI) half-width accepted regardless of the relative-precision criterion.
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
/// @brief Experiment::ModelData() results: logical estimator statistics, parameter CIs and fit series.
////////////////////////////////////////////////////////////
using ModelDataResult = std::tuple<
    std::map<std::int64_t, EstimatorStats>,
    std::vector<std::tuple<double, double>>,
    std::vector<std::vector<double>>>;

////////////////////////////////////////////////////////////
/// @class Experiment
/// @brief Represents a configured fault-simulation experiment.
///
/// Runs trial batches for one circuit, encoding, noise model and simulator; checks convergence, chooses
/// fault counts, stores and imports trials, and fits fault-count models.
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
    /// @param confidenceLevel Two-sided confidence level (0-100) for the mass-mode fault-count threshold.
    /// @param noisePlacement Configured placement for noise around ordinary operations.
    /// @param decompositionApproximationTolerance Relative Pauli transfer matrix (PTM) allowance for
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
        NoisePlacement noisePlacement = NoisePlacement::AFTER,
        double decompositionApproximationTolerance = 0.0);

    ////////////////////////////////////////////////////////////
    /// @brief Runs a batch of simulations with the given noise parameter.
    ///
    /// The requested count is the number of encoding runs to attempt. Exceptions are retried
    /// up to 100 times per run; exhausted runs are reported and skipped, so fewer results may
    /// be collected. Rejection-capable encodings may internally attempt additional fault configurations;
    /// all acceptances and rejections are retained, including extra acceptances from shared proposals.
    /// Ordered proposal/context seeds preserve paired run membership in the exported sidecar.
    /// The accepted, rejected and proposal-seed batches are replaced when worker results are gathered.
    ///
    /// @param batchSize Number of encoding runs to execute.
    /// @param parallel Indicator for parallel execution (if true) or serial execution (if false).
    /// @param maxWorkers Upper bound on parallel workers, each holding its own circuit and decoder copy;
    ///        0 uses one fewer than the cores this process may use.
    /// @throws std::invalid_argument If @p batchSize is zero.
    ////////////////////////////////////////////////////////////
    void Run(std::size_t batchSize, bool parallel, std::size_t maxWorkers = 0);

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves reference noise parameters for this experiment.
    ///
    /// When @c useRejectionSampling is true, returns sparse references from localization;
    /// otherwise returns @c GenerateRange(min, max, resolution) from the circuit noise range.
    /// Simulation preparation also saves reference coverage under the component identifiers
    /// of jointly simulated circuits, allowing independent component collation.
    ///
    /// @param decoderName When nonempty, selects only references with nonempty raw strata for
    ///        this decoder; uncovered targets throw; every selected reference must have samples.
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
    std::vector<std::pair<std::size_t, double>> GetFaultDistribution(double noiseParameter) const;

    ////////////////////////////////////////////////////////////
    /// @brief Structural fault-probability scaling exponent alpha, with E[K] proportional to p^alpha at weak noise.
    ///
    /// The log-log slope of the expected fault count against the physical metric, from fault distributions at
    /// 1e-7, 1e-6 and 1e-5. Unitary rotations give about 1/2 and stochastic channels about 1.
    ///
    /// @return Weak-noise scaling exponent.
    ////////////////////////////////////////////////////////////
    double GetWeakNoiseFaultProbabilityScalingExponent() const;

    ////////////////////////////////////////////////////////////
    /// @brief Fault-probability scaling exponent alpha used to collate one reference noise parameter.
    ///
    /// Bounded-model encodings use the weak-noise exponent (GetWeakNoiseFaultProbabilityScalingExponent()); other
    /// encodings use the local slope from fault distributions at 0.5, 1 and 2 times the reference, skipping a
    /// multiplier whose strength is unavailable.
    ///
    /// @param referenceNoiseParameter Reference noise parameter being collated.
    /// @return Scaling exponent alpha.
    /// @throws std::exception If the fault distribution at the reference itself cannot be built.
    ////////////////////////////////////////////////////////////
    double GetCollationFaultProbabilityScalingExponent(double referenceNoiseParameter) const;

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
    /// @throws std::invalid_argument If interpolation with @c useFaultCountRange leaves no fault count to search
    ///         in a circuit with fault locations (RequireNonEmptyFaultCountRange()).
    ////////////////////////////////////////////////////////////
    void UpdateNoiseParameter(double noiseParameter, std::size_t faultCount);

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
    ///   @c confidenceLevel / 100, taking the union required by assigned output targets
    ///   when rejection sampling is enabled.
    /// - Interpolate mode: @c {kLow, kHigh}; @c kLow starts at the first non-ideal
    ///   fault count and is clamped by @c UseFaultCountRange when enabled. @c kHigh is
    ///   GetAdaptiveHighFaultCount().
    ///
    /// @param noiseParameter Reference noise parameter for localization / @c P(k).
    /// @param convergenceThreshold Tail tolerance for a rejecting encoding's @c kHigh; zero keeps
    ///        the fully faulted endpoint.
    /// @return Sorted set of fault counts to run.
    /// @throws std::invalid_argument If @c useFaultCountRange is set and no fault count lies between the lowest
    ///         sampled count and @c min(MaxFaultCount, fault locations) (RequireNonEmptyFaultCountRange()).
    ////////////////////////////////////////////////////////////
    std::set<std::size_t> GetRelevantFaultCounts(double noiseParameter, double convergenceThreshold = 0.0) const;

    ////////////////////////////////////////////////////////////
    /// @brief Interpolate-mode upper fault count for a reference noise parameter.
    ///
    /// All fault locations (or @c MaxFaultCount), except for a rejecting encoding with a positive
    /// tail tolerance @c tau: its fully faulted end almost never accepts and carries negligible mass, so
    /// the search stops at the smallest @c K with
    /// @c sum_{k>K} P(k) max|W|_k <= tau P(0) at every target the reference covers. Because
    /// @c P(A|0) = 1 and @c P(A|k) <= 1, this bounds the accepted share of the unsampled strata by
    /// @c tau; the fits model those strata. Without zero-fault mass the fully faulted end is kept.
    ///
    /// @param noiseParameter Reference noise parameter.
    /// @return Upper search fault count, at least @c adaptiveLowK.
    ////////////////////////////////////////////////////////////
    std::size_t GetAdaptiveHighFaultCount(double noiseParameter) const;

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
    /// Before its first write to an experiment folder, takes that folder's write lock
    /// (AcquireExperimentFolderWriteLock()), kept until this experiment is destroyed. When the folder's saved replay
    /// setup does not match what that folder's trials depend on (EncodingBase::ReplaySetupMatches() for the folder's
    /// circuit context), or cannot be read, the folder's stored trials are deleted (ClearStoredExperimentRecords())
    /// before anything is appended. Loading ran without the lock, so the strata loaded in that folder are then read
    /// again; where another run committed a batch meanwhile, its totals replace the loaded ones in @c batchStatistics
    /// and its committed lengths replace the loaded lengths, while the batch being exported is still added on top.
    /// Saves ReplaySetup once per directory, and again only if its @c setup.json is missing; a compatible saved setup
    /// is kept. The first append to a stratum cuts its files back to the committed lengths of the counted statistics
    /// (TrimStoredStratum()), loading them here when loading did not cover the stratum; a stratum found damaged, then
    /// or by a later load, is deleted instead (RemoveStoredStratum()) and starts fresh. Then appends seeded accepted
    /// and rejected records using TrialStorageFile(): fault-count files for sampled faults, Direct/ for direct
    /// channels. One compressed frame is written per non-empty in-memory batch;
    /// when an append or closing a file fails, the files are cut back to their previous sizes. The method also appends
    /// sufficient statistics to @c batchStatistics and, last, replaces the stratum's statistics file atomically with
    /// their sum and the files' new lengths (WriteExperimentStatsToFile()), which commits the batch. It clears the
    /// rejected configuration batch after persistence. Accepted @c batchData remains available until the next Run()
    /// call replaces it.
    ///
    /// @throws std::runtime_error If another process is writing an experiment folder, or the trial data cannot be
    ///         written.
    ////////////////////////////////////////////////////////////
    void Export();

    ////////////////////////////////////////////////////////////
    /// @brief Checks whether batch statistics have converged for the active fault stratum.
    ///
    /// For each enabled estimator in @p estimators (`IS` importance sampling, `NIS` normalized importance sampling,
    /// `RIS` regression importance sampling), compares the relative
    /// confidence-interval half-width, scaled by the larger absolute mean/complement
    /// for conditional fault-count observations (the smaller for direct backends), to
    /// @p convergenceThreshold. An absolute-width exception, stable cumulative moments, or
    /// increasing high variance with an unphysical mean can also stop sampling. Consecutive
    /// strongly noise-limited estimates with worsening variance also stop, even for physical
    /// means; they retain a stalled status without precision convergence. Improving uncertainty does
    /// not trigger this rule. Statistics are collapsed to one cumulative record. A zero
    /// threshold commits a probe without requiring precision; this is not evidence of
    /// statistical convergence.
    ///
    /// For rejecting encodings, a stratum with attempts but no accepted trial is an acceptance-only stratum: it
    /// stops when AcceptanceOnlyStratumIsNegligible() holds (or a probe is committed), is recorded as an
    /// acceptance-only fault count rather than an estimator result, and otherwise keeps sampling.
    ///
    /// @param convergenceThreshold Maximum relative CI half-width (0 skips checking).
    /// @param confidenceLevel Two-sided confidence level for estimator CIs.
    /// @param estimators Enabled estimators (`IS`, `NIS`, `RIS`, or a combination).
    /// @return Whether all evaluated strata may stop (or a zero-threshold probe is committed),
    ///         plus progress statistics. Missing decoder statistics are skipped.
    /// @throws std::invalid_argument If @p estimators enables none of IS (importance sampling), NIS (normalized
    ///         importance sampling) and RIS (regression importance sampling).
    ////////////////////////////////////////////////////////////
    std::pair<bool, ProgressStats> Converged(
        double convergenceThreshold,
        double confidenceLevel,
        const std::vector<std::string>& estimators);

    ////////////////////////////////////////////////////////////
    /// @brief Fits the encoding-selected model to configured-estimator fault-count observations.
    ///
    /// None, CliNR, repetition, Steane and surface codes use the bounded stretched model
    /// (GetBoundedStretchedFidelityPredictor()); FourTwoTwo uses its protected robust decay, fitted to several
    /// strengths together only when every location keeps fixed fault-type ratios (HasFixedFaultTypeRatios()). The left
    /// asymptote is the circuit ideal for @p circuitConfig. Reported values are the nominal fit, or the draws' median
    /// when the predictor reports it (coherent bounded fits); bands are the draws' quantiles, widened only to contain
    /// the reported value. Only fit uncertainty is propagated; acceptance-conditioned probabilities stay fixed.
    ///
    /// @param faultData        faultCount -> {mean , variance}.
    /// @param confidenceLevel  two-sided confidence level (0 < level < 100).
    /// @param circuitConfig    component id selecting the ideal left asymptote.
    /// @param decoderIdentifier Decoder name or canonical identifier used for the fitted fault-count data.
    /// @param faultCounts      @c k grid for fit export and curve uncertainty samples. Empty
    ///                         disables curve sampling and leaves the fit series empty.
    /// @param faultCountFitWeights Optional @c {k, P(k) mass} pairs with which the bounded stretched model judges
    ///        which strata are represented; when empty it sums P(k) over @p projectedFaultDistributions.
    /// @param explicitEndpointFaultCount Optional inclusive right endpoint for the fitted
    ///        fault-count domain as @c {k, enabled}. When disabled, the largest observed
    ///        @p faultData key is used.
    /// @param projectedFaultDistributions Physical-metric values paired with complete fault-count
    ///        distributions used to construct logical estimates. Their scaling also supplies
    ///        metadata for shared shape bounds when no explicit exponent is provided; only then
    ///        must they be nonnegative and normalized. Rejecting collation supplies the exponent
    ///        and projects with signed-accepted-mass weights, which may be negative.
    /// @param convergenceThreshold Absolute and relative endpoint CI half-width threshold.
    ///        Zero accepts only zero-width intervals. Defaults to 0.01.
    /// @param faultScalingExponent Optional shared exponent alpha in E[K] ~ r^alpha.
    ///        When omitted, estimated from projectedFaultDistributions; zero means unknown.
    ///        This metadata never shares observations across constituents or physical strengths.
    /// @param assumeEndpoint Indication that collation verified endpoint trials whose signed
    ///        weights sum to zero. Requires an explicit endpoint; the assumed value is never
    ///        treated as a measured observation.
    /// @param meanFaultProbability Optional unconditional E[K]/Kmax for protected fitting.
    ///        If absent, FourTwoTwo derives it from the first target's raw distribution
    ///        (or the active reference in adaptive checks), never from P(k|A).
    /// @param stratumSamples Accepted trials and constant trial expectation (if every accepted
    ///        trial agreed) per fault count. The bounded stretched model uses them for its exact
    ///        prefix, guarantee check and 1/n^2 variance floor. Other models ignore them.
    /// @param logicalDraws When non-null, receives the projected logical fidelity of every draw, in draw
    ///        order, per physical-metric key (only for keys with more than one draw).
    /// @param measuredStrataPoints When non-null, receives the physical-metric keys whose curve came from the measured
    ///        strata because they contradicted the fault-count model (FidelityPredictor::measuredStrataFallback).
    /// @return
    ///     - Logical estimator statistics keyed by quantized physical-metric value: the reported fidelity, the
    ///       draws' sample variance and quantile bounds; without draws, variance is zero and bounds equal the mean.
    ///     - Parameter CIs as @c {value, half-width} from the draws' quantiles, ordered @c {log(lambda), log(beta)}
    ///       for the bounded stretched model and @c {log(lambda), beta} for FourTwoTwo.
    ///     - Fit series: @c {k, mean, variance, lower, upper} for @c *_Data_Fit.txt (empty if @p faultCounts is
    ///       empty); the variance column is reconstructed from the CI half-width.
    /// @throws std::invalid_argument If FourTwoTwo receives several strengths without fixed fault-type ratios, or
    ///         its protected fit receives assumeEndpoint without an explicit endpoint.
    /// @throws std::runtime_error If optimization fails or scaling metadata are invalid, or the bounded stretched
    ///         fit receives assumeEndpoint without an explicit endpoint.
    ////////////////////////////////////////////////////////////
    ModelDataResult ModelData(
        const std::map<std::size_t, std::tuple<double, double>>& faultData,
        double confidenceLevel,
        const std::string& circuitConfig,
        const std::string& decoderIdentifier,
        const std::vector<std::size_t>& faultCounts = {},
        std::vector<std::pair<std::size_t, double>> faultCountFitWeights = {},
        std::pair<std::size_t, bool> explicitEndpointFaultCount = {0, false},
        const std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>>& projectedFaultDistributions =
            {},
        double convergenceThreshold = 0.01,
        std::optional<double> faultScalingExponent = std::nullopt,
        bool assumeEndpoint = false,
        std::optional<double> meanFaultProbability = std::nullopt,
        const std::map<std::size_t, std::pair<double, std::optional<double>>>& stratumSamples = {},
        std::map<std::int64_t, std::vector<double>>* logicalDraws = nullptr,
        std::set<std::int64_t>* measuredStrataPoints = nullptr) const;

    ////////////////////////////////////////////////////////////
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
    ///   until a match or a noise-limited interior tail, and bisects unresolved transition brackets. Sampling
    ///   stops early when a confidence-bounded tail lies within one percentage point of an
    ///   established constant endpoint plateau.
    ///   Every stop, including a noise-limited interior, requires four observed strata beyond the
    ///   correction/scaling prefix; zero-variance observations count, while analytical ideal points do not.
    ///   Missing observations are requested from the lowest eligible unsampled count; only an exhausted
    ///   fault-count range ends a curve with fewer observations.
    ///   Max-@c k endpoints that fail the configured precision criterion are matched as
    ///   fixed 0.5 endpoints; resolved anchors retain their measured variances.
    ///
    /// @param confidenceLevel Confidence level for fits and estimator comparisons.
    /// @param convergenceThreshold Relative change threshold for mass-mode mean changes and
    ///        interpolate-mode anchor checks.
    /// @return Fault counts to simulate next (never includes already-converged strata).
    ////////////////////////////////////////////////////////////
    std::set<std::size_t> AdaptiveSamples(double confidenceLevel, double convergenceThreshold);

    ////////////////////////////////////////////////////////////
    /// @brief Returns experiment data paths keyed by canonical decoder identifier.
    ///
    /// Uses the experiment's circuit, encoding, noise, simulator, and configured decoders.
    /// Keys use canonical identifiers: the minimum-weight perfect matching (MWPM) decoder's MWPM(Adaptive) becomes
    /// MWPM; uniform modes retain their arguments. Path components are filesystem-safe (e.g. MWPM_UniformGeneral_).
    ///
    /// @return Map from decoder identifier to relative path under @c DATA_PATH / @c RESULTS_PATH.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::filesystem::path> GetExperimentPaths() const;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs the filesystem path to a specific experiment's data.
    ///
    /// Assembles a path under @c DATA_PATH or @c RESULTS_PATH from circuit, encoding, noise,
    /// simulator backend, and decoder identifiers. The filesystem-safe levels are, in order: circuit, encoding,
    /// noise cache identifier, physical metric, `NoisePlacement`, placement, simulator and decoder. Beneath it in
    /// @c DATA_PATH, `ReplaySetup/` holds the saved replay setup and each strength folder holds the trial files
    /// that TrialStorageFile() names.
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
    /// @param loadedNoiseIdentity Optional identity captured by an existing Noise object.
    /// @return Relative filesystem path to the experiment folder.
    ////////////////////////////////////////////////////////////
    static std::filesystem::path GetExperimentPath(
        const std::string& circuitConfig,
        const std::string& encodingScheme,
        const std::string& noiseScheme,
        const std::string& physicalMetric,
        const std::string& simulatorIdentifier,
        const std::string& decoderName,
        NoisePlacement noisePlacement = NoisePlacement::AFTER,
        double decompositionApproximationTolerance = 0.0,
        const std::string& loadedNoiseIdentity = "");

    ////////////////////////////////////////////////////////////
    /// @brief Checks whether the collated experiment data is up-to-date.
    ///
    /// Stratified products use per-point validation during collation and return false here.
    /// Direct products compare every available stratum against its saved source state.
    ///
    /// @param circuitConfig The circuit configuration string (e.g., "Memory(AVG)").
    /// @param encodingScheme The quantum encoding scheme used in the experiment.
    /// @param noiseScheme The noise model applied during simulation.
    /// @param decoderName The decoder applied to simulation outputs.
    /// @return Whether direct-backend strata match their saved source states; false for stratified data.
    ////////////////////////////////////////////////////////////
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
    bool HasSharedConditionalFaultDistribution(const std::vector<double>& noiseParameters) const;

    ////////////////////////////////////////////////////////////
    /// @brief Whether every noisy location keeps fixed normalized fault-type ratios at every strength.
    ///
    /// See LocalizationBase::HasFixedFaultTypeRatios(). FourTwoTwo then fits one F(k) and one P(A|k) to all strengths.
    ///
    /// @return Whether the fault-type ratios are strength independent.
    ////////////////////////////////////////////////////////////
    bool HasFixedFaultTypeRatios() const;

    ////////////////////////////////////////////////////////////
    /// @brief Whether collation fits the strength-dependent fault-count model (FitStrengthDependentModel()).
    ///
    /// True for bounded-model encodings when every noise channel is unitary and nothing is corrected (the encoding
    /// advertises no code distance, or its correctable fault count is zero): there a sampled fault is a real error
    /// only part of the time, and that fraction grows with strength, so F(k) cannot be one curve across strengths.
    ///
    /// @param decoderIdentifier Requested decoder identifier.
    /// @param circuitIdentifier Constituent circuit context.
    /// @return Whether the strength-dependent model applies.
    ////////////////////////////////////////////////////////////
    bool UsesStrengthDependentModel(const std::string& decoderIdentifier, const std::string& circuitIdentifier) const;

    ////////////////////////////////////////////////////////////
    /// @brief Importance-sampling denormalization factor for the active fault-count stratum.
    ///
    /// @param faultCount Number of faults in the current stratum.
    /// @return @c pow(maxImportanceWeight, faultCount) from the localization noise map.
    ////////////////////////////////////////////////////////////
    double GetTrialWeightDenormalizationFactor(std::size_t faultCount) const;

    ////////////////////////////////////////////////////////////
    /// @brief Target-specific weight denormalization, evaluated without changing decoder calibration.
    ///
    /// @param targetParameter Target physical parameter.
    /// @param faultCount Number of faults in the sampled stratum.
    /// @return Multiplicative factor restoring normalized stored trial weights.
    ////////////////////////////////////////////////////////////
    double GetTrialWeightDenormalizationFactor(double targetParameter, std::size_t faultCount) const;

    ////////////////////////////////////////////////////////////
    /// @brief Bulk-imports and importance-resamples trial data for multiple target noise parameters.
    ///
    /// Reuses cumulative statistics when localized conditional distributions and normalized
    /// importance weights agree. Otherwise reads accepted and, when supported, rejected configurations,
    /// applies rejection sampling with a bound for each fault-count stratum, and accumulates
    /// target weights with saved reference-calibrated decoder expectations. Appends missing target/stratum
    /// entries to independently validated caches. Each entry checks exact strengths, effective
    /// localization and source contents. Strata read from their source files in this call are checked again
    /// against those files before new entries are written. Only the committed part of each stored file is read
    /// (StoredTrialLengths); without a readable statistics file, the complete frames count as committed. When the
    /// stored records of a stratum cannot be read or decoded, its rejection targets get empty statistics and its
    /// always-accept targets keep the stored totals when those loaded; nothing about that stratum is cached or
    /// recorded as a collation source, and its statistics file is discarded (DiscardDamagedStratumStatistics()) so the
    /// next load finds the damage and the next export restarts the stratum. The returned map contains only the
    /// requested targets and strata.
    ///
    /// @note Changes to rejection, target weighting, or import-statistics semantics require clearing
    /// affected ImportCache entries, per-reference `<reference>_data.bin` and `.sources`
    /// under CollatedData, together with dependent point models and aggregate products. Source
    /// freshness checks detect input changes, not changes to this implementation. Reuse raw trials
    /// only when their original generating distributions and recorded expectations remain applicable.
    ///
    /// @param referanceNoiseParameter  Reference noise parameter at which the original trials were simulated.
    /// @param targetNoiseParameters    A list of noise parameters for which to reweight the reference data.
    /// @param relevantFaultCounts      A set of fault-count values whose trial data should be processed.
    /// @param decoder                  Identifier of the decoder backend used to locate the raw data files.
    /// @param trialBatchSize           Accepted-row processing batch size; zero becomes one.
    ///                                Compressed frames are decoded whole; no trials are generated.
    /// @param showProgress             Whether to display progress while importing and resampling trials.
    /// @return Statistics keyed first by quantized target noise parameter and then by fault count.
    /// @throws std::runtime_error If @p decoder has no experiment path, @p relevantFaultCounts is empty, a source file
    ///         changes during the import, or the source metadata cannot be written.
    ////////////////////////////////////////////////////////////
    std::map<std::int64_t, std::map<std::size_t, ExperimentStats>> Import(
        const double& referanceNoiseParameter,
        const std::vector<double>& targetNoiseParameters,
        const std::set<std::size_t>& relevantFaultCounts,
        const std::string& decoder,
        std::size_t trialBatchSize,
        bool showProgress = true) const;

    ////////////////////////////////////////////////////////////
    /// @brief Identifies analysis settings and the effective context for one projected point.
    ///
    /// @param noiseParameters Reference and target parameters used by this point.
    /// @return Settings and localization identity controlling the fitted projection.
    ////////////////////////////////////////////////////////////
    std::string GetCollationContext(const std::vector<double>& noiseParameters) const;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Builds the request, effective-context and source-content cache identity of each stratum for one target.
    ///
    /// Builds the request and effective-localization fields once, then adds each stratum's number and source state.
    /// Records the target's bit representation and its QuantizeDouble lane.
    ///
    /// @param referenceNoiseParameter Saved reference strength.
    /// @param targetNoiseParameter Requested strength.
    /// @param decoderIdentifier Normalized decoder identifying the source experiment.
    /// @param sourceStates Canonical source paths, metadata and content checksums by stratum.
    /// @return Deterministic complete identity of each stratum in @p sourceStates, including effective localization
    ///         import factors.
    /// @throws std::runtime_error If an input cannot be read or the context is invalid.
    /// @throws std::filesystem::filesystem_error If a filesystem access fails.
    ////////////////////////////////////////////////////////////
    std::map<std::size_t, std::string> BuildImportCacheIdentities(
        double referenceNoiseParameter,
        double targetNoiseParameter,
        const std::string& decoderIdentifier,
        const std::map<std::size_t, std::string>& sourceStates) const;

    ////////////////////////////////////////////////////////////
    /// @struct AdaptiveCurveState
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
        /// @brief Whether the high-fault anchor is an assumed value rather than a measured estimate.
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
    /// @brief Gets the noise-aware correctable fault count for one decoder and constituent.
    ///
    /// Uses the smallest floor((d-1)/2) among the relevant error-sector distances.
    /// Missing guarantees remain distinct from a valid zero. Physical fitting does
    /// not depend on the QuickSimulation execution shortcut. Empty support or an
    /// absent or zero advertised distance yields no correction guarantee.
    ///
    /// @param decoderIdentifier Requested decoder identifier.
    /// @param circuitIdentifier Constituent circuit context.
    /// @return Guaranteed count, or no value when metadata or decoder support is absent.
    ////////////////////////////////////////////////////////////
    std::optional<std::size_t> GetCorrectableFaultCount(
        const std::string& decoderIdentifier,
        const std::string& circuitIdentifier) const;

    ////////////////////////////////////////////////////////////
    /// @brief Gets the first sampled fault count.
    ///
    /// Always 1, in quick simulation too: the code-distance guarantee holds only for fault-tolerant circuits, so
    /// single faults are measured rather than assumed ideal. The fit holds a sampled stratum within the guarantee
    /// ideal only when every trial was ideal.
    ///
    /// @return Minimum positive sampled fault count; explicit zero handling is separate.
    ////////////////////////////////////////////////////////////
    std::size_t GetMinimumSampledFaultCount() const;

    ////////////////////////////////////////////////////////////
    /// @brief Rejects a configured fault-count window that holds no fault count to sample.
    ///
    /// @param lowestFaultCount Lowest fault count the caller samples in the window.
    /// @param highestFaultCount Highest fault count of the window: @c min(MaxFaultCount, fault locations).
    /// @param faultLocationCount Number of fault locations in the circuit.
    /// @throws std::invalid_argument If @p lowestFaultCount exceeds @p highestFaultCount; the message names
    ///         MinFaultCount, MaxFaultCount and @p faultLocationCount.
    ////////////////////////////////////////////////////////////
    void RequireNonEmptyFaultCountRange(
        std::size_t lowestFaultCount,
        std::size_t highestFaultCount,
        std::size_t faultLocationCount) const;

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
    /// when the precision criterion passes; otherwise records 0.5 as a fixed assumed endpoint.
    /// A rejecting encoding whose @c adaptiveHighK stops below the fully faulted end instead anchors
    /// at its model's large-fault fidelity, assumed (Encoding::GetLargeFaultFidelity()).
    /// The selected anchor is retained in @p curveState; an absent endpoint is not invented.
    ///
    /// @param faultData Converged mean/variance values keyed by fault count.
    /// @param curveState Adaptive curve state to update.
    /// @param confidenceLevel Confidence level for endpoint precision.
    /// @param convergenceThreshold Absolute and relative endpoint CI half-width threshold.
    /// @return Whether the max-@c k endpoint was available and recorded.
    ////////////////////////////////////////////////////////////
    bool RecordAdaptiveCurveEndpoint(
        const std::map<std::size_t, std::tuple<double, double>>& faultData,
        AdaptiveCurveState& curveState,
        double confidenceLevel,
        double convergenceThreshold) const;

    ////////////////////////////////////////////////////////////
    /// @brief Whether a stratum without accepted trials carries negligible accepted mass.
    ///
    /// Zero accepted in @p attempts gives the two-sided Clopper-Pearson bound
    /// @c U = 1 - (alpha/2)^(1/attempts) on @c P(A|k). The stratum is negligible when, at every target the
    /// reference covers, @c P(k) U <= tau M, where @c M = P(0) + sum_j P(j) s_j/n_j over the other measured
    /// strata. If no accepted mass is measured, @c U <= tau is required instead.
    ///
    /// @param decoder Decoder identifier.
    /// @param circuitConfig Circuit configuration.
    /// @param faultCount Stratum fault count.
    /// @param attempts Attempts made at the stratum (all rejected).
    /// @param confidenceLevel Two-sided confidence level in percent.
    /// @param convergenceThreshold Tolerance @c tau.
    /// @return True when the stratum needs no further sampling.
    ////////////////////////////////////////////////////////////
    bool AcceptanceOnlyStratumIsNegligible(
        const std::string& decoder,
        const std::string& circuitConfig,
        std::size_t faultCount,
        double attempts,
        double confidenceLevel,
        double convergenceThreshold) const;

    ////////////////////////////////////////////////////////////
    /// @brief Gets the output targets a reference noise parameter covers.
    ///
    /// @param noiseParameter Reference noise parameter.
    /// @return Assigned output targets, or the reference itself if none are assigned.
    ////////////////////////////////////////////////////////////
    std::vector<double> GetCoveredTargets(double noiseParameter) const;

    ////////////////////////////////////////////////////////////
    /// @brief Writes current @c batchStatistics into @c convergedFaultCountResults.
    ///
    /// For each enabled estimator, decoder, and circuit configuration, reduces the summed
    /// @c batchStatistics records to a @c (mean, variance) pair at the active @c faultCount and stores
    /// it in @c convergedFaultCountResults. Used when a probe batch is committed before the
    /// stratum map already contains that fault count.
    ///
    /// @param confidenceLevel Two-sided confidence level (0-100) passed to the estimator helpers.
    /// @param estimators Enabled estimators to stage.
    ////////////////////////////////////////////////////////////
    void StageActiveStratumFromBatchStatistics(double confidenceLevel, const std::vector<std::string>& estimators);

    ////////////////////////////////////////////////////////////
    /// @brief Loads existing cumulative stats for the active noise/fault stratum.
    ///
    /// Each decoder/circuit context is loaded on its own with LoadStoredStratum(): a readable statistics file supplies
    /// the totals and committed lengths, and a missing or unreadable one is rebuilt by decoding the stored records.
    /// Every loaded stratum is kept in @c loadedStrata for the next Export(). A context whose totals record neither
    /// trials nor configuration attempts starts fresh; the others keep their totals as the first record of
    /// @c batchStatistics, so the next Export() adds to them. A damaged context starts fresh, and the next Export()
    /// deletes its stored files. Loading takes no write lock, so this method writes nothing itself.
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
    std::unordered_map<
        std::string,
        std::unordered_map<
            std::string,
            std::unordered_map<std::string, std::map<std::size_t, std::tuple<double, double>>>>>
        convergedFaultCountResults;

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
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<RejectedTrialData>>>
        batchRejectedConfigurations;

    ////////////////////////////////////////////////////////////
    /// @brief Ordered proposal/context seeds for each completed run in the current batch.
    /// Export writes these alongside trial records to preserve cross-initialization pairing.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<std::map<std::string, std::uint64_t>>> batchProposalSeeds;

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
    /// @brief Two-sided confidence level (0-100) for the mass-mode threshold in GetRelevantFaultCounts().
    ///
    /// Also forwarded from @c [DataProcessing] @c ConfidenceLevel at construction.
    ////////////////////////////////////////////////////////////
    double confidenceLevel = 95.0;

    ////////////////////////////////////////////////////////////
    /// @brief Scaling summary over this experiment's complete, immutable target grid.
    ///
    /// Resolved once for adaptive planning; changing the current reference does not
    /// change the target grid or its physical fault-probability exponent.
    ////////////////////////////////////////////////////////////
    std::optional<double> adaptiveFaultScalingExponent;

    ////////////////////////////////////////////////////////////
    /// @brief Per-curve interpolate-mode search state keyed as [estimator][decoder][circuitConfig].
    ////////////////////////////////////////////////////////////
    std::unordered_map<
        std::string,
        std::unordered_map<std::string, std::unordered_map<std::string, AdaptiveCurveState>>>
        adaptiveCurveStates;

    ////////////////////////////////////////////////////////////
    /// @brief Accepted and attempted counts per measured stratum of a rejecting encoding.
    ///
    /// Keyed as [decoder][circuitConfig][faultCount]. Cleared when the noise parameter changes.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<std::string, std::map<std::size_t, std::pair<double, double>>>>
        stratumAcceptanceCounts;

    ////////////////////////////////////////////////////////////
    /// @brief Converged strata with attempts but no accepted trial, keyed as [decoder][circuitConfig].
    ///
    /// They measure @c P(A|k) only; AdaptiveSamples() treats them as sampled. Cleared when the noise
    /// parameter changes.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<std::string, std::set<std::size_t>>> acceptanceOnlyFaultCounts;

    ////////////////////////////////////////////////////////////
    /// @brief Tail tolerance for GetAdaptiveHighFaultCount(), set by GetRelevantFaultCounts().
    ////////////////////////////////////////////////////////////
    mutable double adaptiveTailTolerance = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Interpolate-mode low search endpoint (initially @c 1).
    ////////////////////////////////////////////////////////////
    mutable std::size_t adaptiveLowK = 1;

    ////////////////////////////////////////////////////////////
    /// @brief Interpolate-mode high search endpoint (typically @c GetFaultLocationCount()).
    ////////////////////////////////////////////////////////////
    mutable std::size_t adaptiveHighK = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Whether the max-@c k endpoint stratum has stopped and its endpoint state is recorded.
    ////////////////////////////////////////////////////////////
    mutable bool maxEndpointProbeCompleted = false;

    ////////////////////////////////////////////////////////////
    /// @brief ReplaySetup directories that Export() has saved or checked for this experiment.
    ////////////////////////////////////////////////////////////
    std::set<std::filesystem::path> savedReplaySetupDirectories;

    ////////////////////////////////////////////////////////////
    /// @brief Write locks on the experiment folders Export() has written, keyed by folder.
    ///
    /// Export() takes a folder's lock before its first write there; the lock is held until this experiment is
    /// destroyed. Import, collation and replay take none. Import, collation and circuit-diagram replay delete the
    /// statistics file of a stratum whose committed records fail to decode (DiscardDamagedStratumStatistics()), so the
    /// next Export() finds the damage and restarts that stratum; replay also writes and deletes the regenerable
    /// `.diagram-index` sidecars in strength folders. Otherwise they only read. Copies of this experiment
    /// share the same locks, and the process keeps a folder locked until the last experiment holding it is destroyed.
    /// Worker circuits hold no locks.
    ////////////////////////////////////////////////////////////
    std::map<std::filesystem::path, std::shared_ptr<ExperimentFolderWriteLock>> experimentFolderWriteLocks;

    ////////////////////////////////////////////////////////////
    /// @brief Accepted-trial files whose stratum Export() has cleared of interrupted appends, keyed by file.
    ////////////////////////////////////////////////////////////
    std::set<std::filesystem::path> repairedTrialFiles;

    ////////////////////////////////////////////////////////////
    /// @struct LoadedStratum
    /// @brief One stratum as LoadCumulativeStatsForActiveStratum() loaded it, without the folder's write lock.
    ////////////////////////////////////////////////////////////
    struct LoadedStratum {
        ////////////////////////////////////////////////////////////
        /// @brief Experiment folder holding the stratum.
        ////////////////////////////////////////////////////////////
        std::filesystem::path experimentFolder;

        ////////////////////////////////////////////////////////////
        /// @brief Strength directory holding the stratum.
        ////////////////////////////////////////////////////////////
        std::filesystem::path stratumDirectory;

        ////////////////////////////////////////////////////////////
        /// @brief Fault count of the stratum; zero for direct backends.
        ////////////////////////////////////////////////////////////
        std::size_t faultCount = 0;

        ////////////////////////////////////////////////////////////
        /// @brief Statistics, committed lengths and damaged flag as loaded.
        ////////////////////////////////////////////////////////////
        StoredStratum stored;
    };

    ////////////////////////////////////////////////////////////
    /// @brief Strata loaded since their last append, keyed by accepted-trial file.
    ///
    /// Export() re-reads the entries of a folder right after taking its write lock and adopts any batch another run
    /// committed meanwhile; it trims a stratum to the committed lengths recorded here, or deletes and restarts it when
    /// it is damaged. An entry is removed once its stratum has been prepared for appending.
    ////////////////////////////////////////////////////////////
    std::map<std::filesystem::path, LoadedStratum> loadedStrata;

    ////////////////////////////////////////////////////////////
    /// @brief Grants the experiment test fixture access to private sampling state.
    ////////////////////////////////////////////////////////////
    friend class ExperimentTest;
};

#endif  // EXPERIMENT_HPP
