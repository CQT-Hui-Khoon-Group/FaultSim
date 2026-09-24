////////////////////////////////////////////////////////////
/// @file Collation.hpp
/// @brief Statistical analysis and data processing functions for FaultSim results.
///
/// This file declares collation functions for statistical analysis and data processing of
/// configured circuit-simulation results.
/// The functions perform importance sampling estimation, confidence interval computation,
/// Hill function fitting, and data aggregation across multiple circuit configurations,
/// providing processed results for visualization and further analysis.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef COLLATION_HPP
#define COLLATION_HPP

#include <Simulation/Experiment/ExperimentHelpers.hpp>

#include <alglib/ap.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

class Experiment;

////////////////////////////////////////////////////////////
/// @brief Freshness information for one concrete result successfully read during this invocation.
///
/// Records input metadata, not simulation objects. Changed paths, modification times,
/// file sizes, analysis settings, or data roots prevent pre-construction reuse.
/// File contents are not compared; same-size edits preserving timestamps are not detected.
////////////////////////////////////////////////////////////
struct CompletedCollation {
    ////////////////////////////////////////////////////////////
    /// @brief Lossless serialization of the analysis settings and input resource roots.
    ////////////////////////////////////////////////////////////
    std::string settings;

    ////////////////////////////////////////////////////////////
    /// @brief Input paths mapped to modification time and file size; directories have size zero.
    ////////////////////////////////////////////////////////////
    std::map<std::filesystem::path, std::pair<std::filesystem::file_time_type, std::uintmax_t>> inputMetadata;
};

////////////////////////////////////////////////////////////
/// @brief Concrete result directories and their invocation-local freshness records; caller-serialized.
////////////////////////////////////////////////////////////
using CompletedCollations = std::map<std::filesystem::path, CompletedCollation>;

////////////////////////////////////////////////////////////
/// @brief Runs collation process for a circuit or set of component circuits.
///
/// Aggregates encoding components for each concrete circuit, then aggregates circuit
/// components using Circuit::AggregateData. Estimator series remain separate. Saves raw
/// and fitted logical-infidelity series; with fitting disabled, the fitted series copies
/// the raw series.
///
/// @param circuitConfig The top-level circuit configuration string (may represent a composition).
/// @param encodingScheme The quantum information encoding method.
/// @param noiseScheme The noise model applied during simulation.
/// @param noiseRange A tuple (min, max, resolution) specifying the configured physical metric range.
/// @param physicalMetric Physical metric represented by values in @p noiseRange.
/// @param simulatorIdentifier Quantum simulator backend used for the underlying experiment data.
/// @param decoderName The decoder used for syndrome decoding.
/// @param confidenceLevel The confidence level for statistical confidence intervals.
/// @param quickSimulation Whether to shortcut some computations based on known symmetries.
/// @param curveFittingMode Collated curve model (@c Hill or @c None).
/// @param estimators Fault-count estimators to compute (@c IS, @c NIS, @c RIS, or a combination).
/// @param plotExtension Forwarded to CollateData; unused by collation.
/// @param batchSize Batch size forwarded when importing experiment data.
/// @param useRejectionSampling Forwarded to @c Experiment (sparse references vs full grid).
/// @param minimumRejectionAcceptance Minimum acceptable rejection-sampling probability.
/// @param interpolateFaultCounts Forwarded to @c Experiment (interpolate vs mass seeding).
/// @param useFaultCountRange Forwarded to @c Experiment (fixed fault-count range).
/// @param minFaultCount Inclusive minimum fault count when range mode is enabled.
/// @param maxFaultCount Inclusive maximum fault count when range mode is enabled.
/// @param forceCollation Regenerate concrete data unless a fresh result is recorded in
///        @p completedCollations for this run. Parent aggregates are still rebuilt.
/// @param noisePlacement Configured placement for noise around ordinary operations.
/// @param decompositionApproximationTolerance Relative PTM allowance used by
///        stabilizer-channel decomposition and cache identity.
/// @param convergenceThreshold Absolute and relative CI half-width threshold for measured fidelity endpoints.
/// @param completedCollations Optional invocation-local records of successfully read concrete results.
///        Matching analysis settings, input metadata, and required output files allow reuse before
///        constructing an Experiment, including repeated forced or invalidation-driven requests.
///        Changed settings or inputs invalidate the record and force regeneration. Use a new map
///        for each invocation. Null preserves independent-call behavior. Access must be serialized.
////////////////////////////////////////////////////////////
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
    std::size_t batchSize = 0,
    bool useRejectionSampling = true,
    double minimumRejectionAcceptance = 0.85,
    bool interpolateFaultCounts = true,
    bool useFaultCountRange = false,
    std::size_t minFaultCount = 1,
    std::size_t maxFaultCount = 100,
    bool forceCollation = false,
    NoisePlacement noisePlacement = NoisePlacement::after,
    double decompositionApproximationTolerance = 0.0,
    double convergenceThreshold = 0.01,
    CompletedCollations* completedCollations = nullptr);

////////////////////////////////////////////////////////////
/// @brief Loads or triggers collation of data for a specific circuit configuration.
///
/// If the existing collated data is outdated, this function will regenerate the data.
/// Otherwise, it returns the precomputed fitted data. With fitting disabled, that series
/// contains the raw collated values.
///
/// @param circuitConfig The circuit configuration string.
/// @param encodingScheme The quantum encoding used in the simulation.
/// @param noiseScheme The noise model string.
/// @param noiseRange Tuple specifying the configured physical metric range.
/// @param physicalMetric Physical metric represented by values in @p noiseRange.
/// @param simulatorIdentifier Quantum simulator backend for the experiment path.
/// @param decoderName The name of the decoder used.
/// @param confidenceLevel Confidence level for interval bounds.
/// @param quickSimulation Whether to use simulation shortcuts.
/// @param curveFittingMode Collated curve model (@c Hill or @c None).
/// @param estimators One fault-count estimator to load or compute. Multi-estimator callers
///        should use @c Collation, which preserves separate output series.
/// @param plotExtension Forwarded to CollateData; unused by collation.
/// @param batchSize Batch size forwarded when importing experiment data.
/// @param useRejectionSampling Forwarded to @c Experiment when data are regenerated.
/// @param minimumRejectionAcceptance Minimum acceptable rejection-sampling probability.
/// @param interpolateFaultCounts Forwarded to @c Experiment; collation evaluates a dense fault-count grid.
/// @param useFaultCountRange Forwarded to @c Experiment to configure explicit fault-count bounds.
/// @param minFaultCount Inclusive minimum fault count when range mode is enabled.
/// @param maxFaultCount Inclusive maximum fault count when range mode is enabled.
/// @param forceCollation If true, ignore timestamp freshness and regenerate collated data.
/// @param noisePlacement Configured placement for noise around ordinary operations.
/// @param decompositionApproximationTolerance Relative PTM allowance used by
///        stabilizer-channel decomposition and cache identity.
/// @param convergenceThreshold Absolute and relative CI half-width threshold for measured fidelity endpoints.
///
/// @return The fitted data for the single requested estimator or direct simulation.
/// @throws std::invalid_argument If multiple estimator series are requested.
////////////////////////////////////////////////////////////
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
    std::size_t batchSize = 0,
    bool useRejectionSampling = true,
    double minimumRejectionAcceptance = 0.85,
    bool interpolateFaultCounts = true,
    bool useFaultCountRange = false,
    std::size_t minFaultCount = 1,
    std::size_t maxFaultCount = 100,
    bool forceCollation = false,
    NoisePlacement noisePlacement = NoisePlacement::after,
    double decompositionApproximationTolerance = 0.0,
    double convergenceThreshold = 0.01);

////////////////////////////////////////////////////////////
/// @brief Computes collated and fitted results from raw simulation data.
///
/// For fault-stratified simulation data, this function computes raw IS/NIS/RIS estimators and complete
/// fault-count distributions for every channel-infidelity point. Rejection-supporting encodings
/// use acceptance-conditioned distributions. When conditioning on fault count produces the same
/// distribution at every physical point, one endpoint-aware predictor is reused. Otherwise, each
/// physical point is fitted from its own strata and projected over only its own fault distribution.
/// Each fit selects its endpoint from the largest imported fault count with accepted trials.
/// NIS may instead recover a measured full-fault endpoint from reference statistics when the
/// reference and target share the same conditional fault distribution. Resolved endpoints retain
/// their estimator mean and variance; unresolved observed endpoints use a fixed 0.5 anchor.
/// Accepted NIS endpoint trials with exactly cancelling signed weights use the same assumption;
/// the undefined normalized observation is omitted from exact-data exports, not replaced by zero.
/// Only distribution-derived scaling metadata is shared across target-specific fits.
/// Zero-trial strata cannot supply an endpoint, and raw trial data are not modified.
/// The evaluation grid still spans all fault locations, including unsampled counts beyond the anchor.
/// Direct-evolution data bypass fault-count projection. Collated data are exported to the results
/// directory. Fault-count modeling is performed independently of @p curveFittingMode;
/// @c None disables only the subsequent physical-metric curve fit.
///
/// @param experiment Mutable experiment context; collation selects the appropriate physical
///        parameter before importing importance-sampling statistics.
/// @param circuitConfig The configuration string for the circuit.
/// @param encodingScheme The encoding method used.
/// @param noiseScheme The noise model name.
/// @param noiseRange Range of physical metric values to evaluate.
/// @param decoderName The decoder to use.
/// @param confidenceLevel The desired statistical confidence level.
/// @param curveFittingMode Curve model used for collated fits.
/// @param estimators Fault-count estimators to compute.
/// @param plotExtension Unused; this function exports data, not plots.
/// @param batchSize Batch size forwarded when importing experiment data.
/// @param convergenceThreshold Absolute and relative CI half-width threshold for measured fidelity endpoints.
/// @throws std::runtime_error If no accepted trials are available for endpoint selection or a
///         selected endpoint is missing without a verified zero-weight assumption.
///         Import and fitting errors propagate.
////////////////////////////////////////////////////////////
void CollateData(
    Experiment& experiment,
    const std::string& circuitConfig,
    const std::string& encodingScheme,
    const std::string& noiseScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& decoderName,
    const double& confidenceLevel,
    const std::string& curveFittingMode,
    const std::vector<std::string>& estimators,
    const std::string& plotExtension,
    std::size_t batchSize,
    double convergenceThreshold = 0.01);

////////////////////////////////////////////////////////////
/// @brief Applies a statistical predictor to input values and computes confidence intervals.
///
/// Given a mean and variance predictor, this function returns vectors of the mean, variance,
/// and confidence intervals over the input values.
///
/// @param predictor A function mapping input to (mean, variance).
/// @param inputValues The x-values to evaluate the predictor on.
/// @param confidenceLevel Confidence level to compute CI bounds.
///
/// @return A tuple of vectors: (mean, variance, lower CI, upper CI).
////////////////////////////////////////////////////////////
std::tuple<std::vector<double>, std::vector<double>, std::vector<double>, std::vector<double>> ApplyPredictor(
    const std::function<std::tuple<double, double>(double)>& predictor,
    const std::vector<double> inputValues,
    const double& confidenceLevel);

////////////////////////////////////////////////////////////
/// @brief Applies a fault-count predictor at integer @c k.
///
/// This overload accepts a precomputed confidence half-width, not a variance.
/// Negative widths become zero; lower/upper bounds are clamped to [0,1].
/// It does not consume the EstimatorStats maps returned by Experiment::ModelData().
///
/// @param predictor Maps fault count @c k to @c {mean, mcHalfWidth}.
/// @param inputFaultCounts Discrete fault counts @c k to evaluate.
/// @param confidenceLevel Unused (CI width is already encoded in the predictor).
/// @return Tuple of vectors: mean, squared nonnegative half-width, lower CI, and upper CI.
///         The second vector is not a calibrated estimator variance.
////////////////////////////////////////////////////////////
std::tuple<std::vector<double>, std::vector<double>, std::vector<double>, std::vector<double>> ApplyPredictor(
    const std::function<std::tuple<double, double>(std::size_t)>& predictor,
    const std::vector<std::size_t>& inputFaultCounts,
    const double& confidenceLevel);

////////////////////////////////////////////////////////////
/// @brief Computes the stratified estimator for logical error based on fault distribution.
///
/// Weights means by P(k) and variances by P(k)^2, without cross-stratum covariance.
/// The returned bounds are weighted sums of per-stratum normal-interval endpoints;
/// they are not recomputed from the combined variance or calibrated as a joint interval.
///
/// @param strataPredictor A function mapping fault count to (mean, variance).
/// @param faultDistribution Pairs of fault count and its probability.
/// @param confidenceLevel The confidence level for CI estimation.
///
/// @return A tuple: (mean, variance, lower CI, upper CI).
////////////////////////////////////////////////////////////
std::tuple<double, double, double, double> ComputeStratifiedEstimator(
    const std::function<std::tuple<double, double>(double)>& strataPredictor,
    const std::vector<std::pair<std::size_t, double>>& faultDistribution,
    const double& confidenceLevel);

////////////////////////////////////////////////////////////
/// @brief Integer-fault-count counterpart of the double-predictor stratified estimator.
///
/// Uses the same weighted mean, squared-weight variance, and averaged endpoint formulas.
///
/// @param strataPredictor Function mapping integer fault count to `(mean, variance)`.
/// @param faultDistribution Fault-count probabilities used as stratum weights.
/// @param confidenceLevel Confidence level for CI estimation.
/// @return A tuple: (mean, variance, lower CI, upper CI).
////////////////////////////////////////////////////////////
std::tuple<double, double, double, double> ComputeStratifiedEstimator(
    const std::function<std::tuple<double, double>(std::size_t)>& strataPredictor,
    const std::vector<std::pair<std::size_t, double>>& faultDistribution,
    const double& confidenceLevel);

////////////////////////////////////////////////////////////
/// @brief Computes importance sampling estimators for each fault count value.
///
/// Given raw IS statistics from simulation and weight magnitude normalization, this function
/// returns a per-fault-count map of (mean, variance) and a vector of values for export.
///
/// @param experiment The experiment used to compute weight magnitudes.
/// @param channelInfidelity Unused; weight magnitudes use the experiment's active parameter.
/// @param faultData Accumulated IS statistics keyed by fault count.
/// @param confidenceLevel The confidence level for CI estimation.
///
/// @return A tuple:
///   - map from fault count to (mean, variance)
///   - matrix of vectors: {faultCount, mean, variance, lowerCI, upperCI, trialCount}
////////////////////////////////////////////////////////////
std::tuple<std::map<std::size_t, std::tuple<double, double>>, std::vector<std::vector<double>>> ComputeISEstimators(
    const Experiment& experiment,
    double channelInfidelity,
    const std::map<std::size_t, ExperimentStats>& faultData,
    const double confidenceLevel);

////////////////////////////////////////////////////////////
/// @brief Computes regression importance-sampling estimators for each fault count value.
///
/// Uses the same stored moments as standard IS and estimates the control-variate coefficient
/// independently in each fault-count stratum.
///
/// @param experiment The experiment used to compute weight magnitudes.
/// @param channelInfidelity Unused; weight magnitudes use the experiment's active parameter.
/// @param faultData A map of faultCount to accumulated experiment statistics.
/// @param confidenceLevel The confidence level for CI estimation.
/// @return The mean/variance map for strata with trials and the exported columns
///         {faultCount, mean, variance, lowerCI, upperCI, trialCount} for all input strata.
////////////////////////////////////////////////////////////
std::tuple<std::map<std::size_t, std::tuple<double, double>>, std::vector<std::vector<double>>> ComputeRISEstimators(
    const Experiment& experiment,
    double channelInfidelity,
    const std::map<std::size_t, ExperimentStats>& faultData,
    double confidenceLevel);

////////////////////////////////////////////////////////////
/// @brief Computes normalized importance sampling (NIS) estimators for each fault count.
///
/// Computes mean and variance from raw NIS statistics, clamps the mean to [0,1], and
/// rebuilds normal confidence bounds clipped to [0,1]. The model map excludes strata
/// without trials or with zero total weight. Accepted strata with cancelling weights
/// are also omitted from exported observations because their normalized estimates are
/// undefined. Their raw sampling status remains available to endpoint selection.
///
/// @param faultData Accumulated NIS statistics keyed by fault count.
/// @param confidenceLevel The confidence level for CI estimation.
///
/// @return A tuple:
///   - map from fault count to (mean, variance)
///   - matrix of vectors: {faultCount, mean, variance, lowerCI, upperCI, trialCount}
////////////////////////////////////////////////////////////
std::tuple<std::map<std::size_t, std::tuple<double, double>>, std::vector<std::vector<double>>> ComputeNISEstimators(
    const std::map<std::size_t, ExperimentStats>& faultData,
    const double confidenceLevel);

////////////////////////////////////////////////////////////
/// @brief Computes direct-simulation mean and estimator variance from fault-count-zero stats.
///
/// Direct statevector/density-matrix runs store per-trial expectations with unit trial
/// weights. This estimator uses @c totalExpectationSum and @c totalSqrWeightSqrExpectSum as
/// @f$\sum E_i@f$ and @f$\sum E_i^2@f$, then returns the Bessel-corrected variance of the
/// sample mean and normal bounds clipped to [0,1]. No trials returns four zeros; one
/// trial has zero estimated variance.
///
/// @param stats Fault-count-zero direct simulation statistics.
/// @param confidenceLevel Confidence level for CI estimation.
/// @return A tuple: (mean, variance, lower CI, upper CI).
/// @throws std::runtime_error If accepted trials have unavailable or invalid unweighted totals.
////////////////////////////////////////////////////////////
std::tuple<double, double, double, double> ComputeDirectEstimator(const ExperimentStats& stats, double confidenceLevel);

////////////////////////////////////////////////////////////
/// @brief ALGLIB callback: computes
///        y = A*(x/B)^C * [1 + (x/B)^(1/D)]^(-C*D)
///
/// @param coeffs  array of length 4: [A,B,C,D]
/// @param abscissa input vector (length 1) whose [0] is x
/// @param ordinate Output y value written for ALGLIB.
/// @param context Unused callback context pointer required by the ALGLIB external API.
////////////////////////////////////////////////////////////
void HillFunction(
    const alglib::real_1d_array& coeffs,
    const alglib::real_1d_array& abscissa,
    double& ordinate,
    void* context);

////////////////////////////////////////////////////////////
/// @brief Fit a 4-parameter "Hill" curve
///        y = A*(x/B)^C * [1+(x/B)^(1/D)]^(-C*D)
///        to weighted data via ALGLIB nonlinear least squares.
///
/// @param xData            vector of x_i
/// @param yData            vector of mean y_i
/// @param variances        vector of Var[y_i]
/// @return A tuple containing a predictor (fitted mean, delta-method variance) and
///         a length-4 vector of (parameter estimate, parameter variance) for A,B,C,D.
/// @throws std::invalid_argument If inputs are empty, have unequal lengths, or contain
///         fewer than four data points.
////////////////////////////////////////////////////////////
std::tuple<std::function<std::tuple<double, double>(double)>, std::vector<std::tuple<double, double>>> FitHill(
    const std::vector<double>& xData,
    const std::vector<double>& yData,
    const std::vector<double>& variances);

////////////////////////////////////////////////////////////
/// @brief Finds direct-simulation noise-parameter folders with non-empty @c Direct/trials_data.bin.zst files.
///
/// @param circuitConfig Circuit configuration string.
/// @param encodingScheme Encoding identifier.
/// @param noiseScheme Noise identifier.
/// @param physicalMetric Physical metric path segment for the stored data.
/// @param simulatorIdentifier Direct simulator backend identifier.
/// @param decoderName Decoder identifier.
/// @param lowerBound Inclusive lower noise-parameter bound.
/// @param upperBound Inclusive upper noise-parameter bound.
/// @param noisePlacement Configured placement for noise around ordinary operations.
/// @param decompositionApproximationTolerance Relative PTM allowance encoded
///        in the experiment path.
/// @return Sorted noise parameters with data on disk.
////////////////////////////////////////////////////////////
std::vector<double> DiscoverDirectChannelInfidelitiesWithDataOnDisk(
    const std::string& circuitConfig,
    const std::string& encodingScheme,
    const std::string& noiseScheme,
    const std::string& physicalMetric,
    const std::string& simulatorIdentifier,
    const std::string& decoderName,
    double lowerBound,
    double upperBound,
    NoisePlacement noisePlacement = NoisePlacement::after,
    double decompositionApproximationTolerance = 0.0);

////////////////////////////////////////////////////////////
/// @brief Column-major physical-metric series.
///
/// Columns are physical-metric value, logical infidelity, estimator variance, lower confidence bound,
/// and upper confidence bound, in that order.
////////////////////////////////////////////////////////////
using CollatedSeries = std::vector<std::vector<double>>;

////////////////////////////////////////////////////////////
/// @brief Raw and fitted physical-metric series keyed by estimator identifier.
///
/// Each mapped pair stores the raw collated series first and its fitted series second.
/// Direct-evolution data use an empty estimator identifier because IS estimators do not apply.
////////////////////////////////////////////////////////////
using CollatedEstimatorData = std::map<std::string, std::pair<CollatedSeries, CollatedSeries>>;

////////////////////////////////////////////////////////////
/// @brief Snapshots a concrete experiment's input files and directories without constructing it.
///
/// Records paths, regular-file sizes, and modification times rather than content hashes.
/// Added or removed entries change the snapshot; same-size edits preserving timestamps
/// do not. Symlinked subdirectories disable this fast path.
///
/// @param directory Concrete experiment directory below DATA_PATH.
/// @return Path-ordered modification times and sizes, or null when traversal cannot be completed.
////////////////////////////////////////////////////////////
std::optional<decltype(CompletedCollation::inputMetadata)> SnapshotCollationInputs(
    const std::filesystem::path& directory);

////////////////////////////////////////////////////////////
/// @brief Discovers direct-simulation data below a resolved experiment directory.
///
/// @param experimentDir Directory containing physical-parameter subdirectories.
/// @param lowerBound Inclusive lower physical-metric bound.
/// @param upperBound Inclusive upper physical-metric bound.
/// @return Sorted unique quantized values with nonempty Direct/trials_data.bin.zst files.
////////////////////////////////////////////////////////////
std::vector<double> DiscoverDirectNoiseParametersAtPath(
    const std::filesystem::path& experimentDir,
    double lowerBound,
    double upperBound);

////////////////////////////////////////////////////////////
/// @brief Samples acceptance-conditioned fault-count distributions from a fitted binomial model.
///
/// Each bootstrap replicate draws accepted counts at the recorded stratum attempt counts, refits
/// the non-increasing acceptance curve, and conditions the supplied fault distribution on that
/// curve. Attempt counts are validated and rounded, and nominal acceptance probabilities are
/// evaluated and clamped to [0,1], once per stratum. Replicates reuse those binomial parameters,
/// not the draws or refitted curves.
///
/// @param faultDistribution Unconditioned fault-count distribution.
/// @param trialsByFaultCount Recorded configuration-attempt counts by fault count.
/// @param acceptancePredictor Fitted nominal acceptance probability by fault count; must return
///        a finite value that depends only on the fault count.
/// @param bootstrapSampleCount Number of conditional distributions to sample.
/// @return Bootstrap samples of the acceptance-conditioned fault distribution.
/// @throws std::runtime_error If a recorded attempt count is negative, nonfinite, or exceeds
///         the supported count range.
////////////////////////////////////////////////////////////
std::vector<std::vector<std::pair<std::size_t, double>>> BuildConditionalFaultDistributionSamples(
    const std::vector<std::pair<std::size_t, double>>& faultDistribution,
    const std::vector<std::pair<std::size_t, double>>& trialsByFaultCount,
    const std::function<double(std::size_t)>& acceptancePredictor,
    std::size_t bootstrapSampleCount);

////////////////////////////////////////////////////////////
/// @brief Loads or regenerates separate raw and fitted series for every requested estimator.
///
/// @param circuitConfig Resolved circuit identifier.
/// @param encodingScheme Encoding identifier.
/// @param noiseScheme Noise identifier.
/// @param noiseRange Physical-metric minimum, maximum, and resolution.
/// @param physicalMetric Metric used by the supplied range.
/// @param simulatorIdentifier Simulator backend identifier.
/// @param decoderName Decoder identifier.
/// @param confidenceLevel Confidence percentage for interval bounds.
/// @param quickSimulation Whether to enable simulation shortcuts.
/// @param curveFittingMode Physical-curve fitting mode.
/// @param estimators Requested IS, NIS, or RIS series.
/// @param plotExtension Forwarded to CollateData; unused by collation.
/// @param batchSize Import batch-size hint.
/// @param useRejectionSampling Whether to reuse compatible reference data.
/// @param minimumRejectionAcceptance Minimum reference-envelope acceptance.
/// @param interpolateFaultCounts Forwarded to Experiment; collation uses a dense fault-count grid.
/// @param useFaultCountRange Whether explicit fault-count bounds apply.
/// @param minFaultCount Inclusive lower fault-count bound.
/// @param maxFaultCount Inclusive upper fault-count bound.
/// @param forceCollation Whether to regenerate data not already completed and fresh in this run.
/// @param noisePlacement Placement of ordinary gate noise.
/// @param decompositionApproximationTolerance Relative PTM approximation allowance.
/// @param convergenceThreshold Absolute and relative CI half-width threshold for measured fidelity endpoints.
/// @param completedCollations Optional concrete outputs and input metadata from this invocation.
///        Reuse requires expected files, matching settings, and unchanged inputs. Fresh entries
///        bypass forced or invalidation-driven regeneration; the caller serializes access.
///
/// @return Estimator-keyed raw/fitted series. Direct-evolution data contain one entry with
///         an empty estimator identifier.
////////////////////////////////////////////////////////////
CollatedEstimatorData GetCollatedDataByEstimator(
    const std::string& circuitConfig,
    const std::string& encodingScheme,
    const std::string& noiseScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& physicalMetric,
    const std::string& simulatorIdentifier,
    const std::string& decoderName,
    double confidenceLevel,
    bool quickSimulation,
    const std::string& curveFittingMode,
    const std::vector<std::string>& estimators,
    const std::string& plotExtension,
    std::size_t batchSize,
    bool useRejectionSampling,
    double minimumRejectionAcceptance,
    bool interpolateFaultCounts,
    bool useFaultCountRange,
    std::size_t minFaultCount,
    std::size_t maxFaultCount,
    bool forceCollation,
    NoisePlacement noisePlacement,
    double decompositionApproximationTolerance,
    double convergenceThreshold,
    CompletedCollations* completedCollations = nullptr);

#endif  // COLLATION_HPP
