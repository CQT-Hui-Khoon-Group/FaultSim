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
/// @struct CompletedCollation
/// @brief Freshness information for one concrete direct-backend result successfully read during this invocation.
///
/// Stores input metadata without retaining simulation objects. Changed paths, modification times,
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
/// @brief Runs the collation process for a circuit or set of component circuits.
///
/// Aggregates encoding components for each concrete circuit, then aggregates circuit
/// components using Circuit::AggregateData. Estimator series remain separate. Saves raw
/// and fitted logical-infidelity series; with fitting disabled, the fitted series copies
/// the raw series. Memory component draws are treated as jointly simulated, and paired by rank,
/// exactly when Circuit::ResolveCompositeCircuitConfigurations() keeps the composite whole for this
/// noise. Each aggregate folder's COLLATION_SETTINGS_FILE is removed before any
/// component is collated and written only after every aggregate product is saved.
///
/// Each composite aggregate folder also receives `<estimator>_Component_Uncertainty.json` (`Component_Uncertainty.json`
/// for direct results), which records how the component uncertainties were combined: the Cauchy-Schwarz variance
/// bound used when no joint covariance is available, the strengths whose shared-run covariance was verified
/// (`pairedParameters`, direct Memory runs only), the strengths whose fitted draws were paired (`drawParameters`)
/// and how those draws were paired, and that worst-state uncertainty is conditional on the selected state.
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
/// @param estimators Fault-count estimators to compute: @c IS (importance sampling), @c NIS (normalized
///        importance sampling), @c RIS (regression importance sampling), or a combination.
/// @param batchSize Batch size forwarded when importing experiment data.
/// @param useRejectionSampling Forwarded to @c Experiment (sparse references vs full grid).
/// @param minimumRejectionAcceptance Minimum acceptable rejection-sampling probability.
/// @param interpolateFaultCounts Forwarded to @c Experiment (interpolate vs mass seeding).
/// @param useFaultCountRange Forwarded to @c Experiment (fixed fault-count range).
/// @param minFaultCount Inclusive minimum fault count when range mode is enabled.
/// @param maxFaultCount Inclusive maximum fault count when range mode is enabled.
/// @param forceCollation Regenerates concrete data when true; a direct-backend result recorded fresh in
///        @p completedCollations for this run is reused instead. Parent aggregates are always rebuilt.
/// @param noisePlacement Configured placement for noise around ordinary operations.
/// @param decompositionApproximationTolerance Relative Pauli transfer matrix (PTM) allowance used by
///        stabilizer-channel decomposition and cache identity.
/// @param convergenceThreshold Absolute and relative confidence-interval (CI) half-width threshold for measured
///        fidelity endpoints.
/// @param completedCollations Optional invocation-local records of direct-backend results read successfully;
///        stratified results never use them. Matching analysis settings, input metadata, and required output
///        files allow reuse before constructing an Experiment, including repeated forced or invalidation-driven
///        requests.
///        Changed settings or inputs invalidate the record and force regeneration. Use a new map
///        for each invocation. Null preserves independent-call behavior. Access must be serialized.
/// @throws std::invalid_argument If @p confidenceLevel is not in (0, 100).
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
    std::size_t batchSize = 0,
    bool useRejectionSampling = true,
    double minimumRejectionAcceptance = 0.85,
    bool interpolateFaultCounts = true,
    bool useFaultCountRange = false,
    std::size_t minFaultCount = 1,
    std::size_t maxFaultCount = 100,
    bool forceCollation = false,
    NoisePlacement noisePlacement = NoisePlacement::AFTER,
    double decompositionApproximationTolerance = 0.0,
    double convergenceThreshold = 0.01,
    CompletedCollations* completedCollations = nullptr);

////////////////////////////////////////////////////////////
/// @brief Computes collated and fitted results from raw simulation data.
///
/// For fault-stratified data, computes the requested IS/NIS/RIS strata and the fault-count distribution at every
/// channel-infidelity point, fits F(k) with the encoding's fault-count model, and projects each point over its own
/// distribution. Rejection-supporting encodings use P(k|A); those with a signed acceptance projection
/// (Encoding::UsesSignedAcceptanceProjection()) weight P(k) by the signed accepted mass, which can give negative
/// entries for non-stabilizer channels. Bounded-model encodings without rejection, and FourTwoTwo when every
/// location keeps fixed fault-type ratios (which also pools its acceptance counts), fit one curve to strata pooled
/// across points (PoolStrataAcrossStrengths()). Where Experiment::UsesStrengthDependentModel() holds, one
/// strength-dependent curve covers every point (FitStrengthDependentModel()). Other encodings fit each point alone.
/// Each fit's endpoint is the largest imported fault count with accepted trials. NIS may instead take a measured
/// full-fault endpoint from reference statistics that share the target's conditional fault distribution, and an
/// NIS endpoint whose accepted signed weights cancel exactly is assumed to follow the model's tail. The evaluation
/// grid spans every fault count up to the fault-location count. Each sampled logical curve is then made
/// nondecreasing in infidelity across points (ProjectLogicalDrawsMonotone()). Direct-evolution data bypass
/// fault-count projection. @c None in @p curveFittingMode disables only the physical-metric curve fit.
///
/// @note Changes to estimator, endpoint, scaling, or fitting semantics require clearing affected
/// `<estimator>_Point.txt` models and derived series/aggregate products, or forcing their rebuild
/// through @p forceCollation. Settings/source freshness does not detect implementation changes.
/// If imported statistics also change, follow Experiment::Import() invalidation first.
///
/// @param experiment Mutable experiment context; collation selects the appropriate physical
///        parameter before importing importance-sampling statistics.
/// @param circuitConfig The configuration string for the circuit.
/// @param encodingScheme The encoding method used.
/// @param noiseRange Range of physical metric values to evaluate.
/// @param decoderName The decoder to use.
/// @param confidenceLevel The desired statistical confidence level.
/// @param curveFittingMode Curve model used for collated fits.
/// @param estimators Fault-count estimators to compute.
/// @param batchSize Batch size forwarded when importing experiment data.
/// @param forceCollation Rebuilds point models even when their source metadata matches.
/// @param convergenceThreshold Absolute and relative CI half-width threshold for measured fidelity endpoints.
/// @throws std::invalid_argument If no estimator is selected, or @p curveFittingMode is neither None nor Hill when
///         at least four points are fitted.
/// @throws std::runtime_error If no direct-simulation data lie in the requested range, a selected reference has no
///         raw fault-count data, no accepted trials are available for endpoint selection, a selected endpoint is
///         missing without a verified zero-weight assumption, accepted and attempted configuration counts disagree,
///         or the signed accepted mass is nonpositive where the proposal accepted mass is positive. Import and
///         fitting errors propagate.
////////////////////////////////////////////////////////////
void CollateData(
    Experiment& experiment,
    const std::string& circuitConfig,
    const std::string& encodingScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& decoderName,
    const double& confidenceLevel,
    const std::string& curveFittingMode,
    const std::vector<std::string>& estimators,
    std::size_t batchSize,
    double convergenceThreshold = 0.01,
    bool forceCollation = false);

////////////////////////////////////////////////////////////
/// @brief Applies a statistical predictor to input values and computes confidence intervals.
///
/// Given a mean and variance predictor, this function returns vectors of the mean, variance,
/// and confidence intervals over the input values.
///
/// @param predictor A function mapping input to (mean, variance).
/// @param inputValues The x-values to evaluate the predictor on.
/// @param confidenceLevel Confidence level to compute CI bounds.
/// @return A tuple of vectors: (mean, variance, lower CI, upper CI).
////////////////////////////////////////////////////////////
std::tuple<std::vector<double>, std::vector<double>, std::vector<double>, std::vector<double>> ApplyPredictor(
    const std::function<std::tuple<double, double>(double)>& predictor,
    const std::vector<double> inputValues,
    const double& confidenceLevel);

////////////////////////////////////////////////////////////
/// @brief Applies a fault-count predictor at integer @c k.
///
/// Pass a precomputed confidence half-width to this overload; variance inputs require conversion first.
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
/// The estimate normalizes by the trial count rather than by the summed weights, so it is correct only when the
/// weights of the retained trials average one. Under stabilizer noise every weight is one. Under non-stabilizer
/// noise, such as amplitude damping or coherent rotations, each run carries a signed weight, and for encodings that
/// reject runs (CliNR and FourTwoTwoCode) acceptance conditions those weights, so only NIS (ComputeNISEstimators())
/// is correct there.
///
/// @param experiment The experiment used to compute weight magnitudes.
/// @param channelInfidelity Target physical parameter used to evaluate weight denormalization.
/// @param faultData Accumulated IS statistics keyed by fault count.
/// @param confidenceLevel The confidence level for CI estimation.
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
/// independently in each fault-count stratum. Like IS, RIS is correct for encodings that reject runs only under
/// stabilizer noise (see ComputeISEstimators()).
///
/// @param experiment The experiment used to compute weight magnitudes.
/// @param channelInfidelity Target physical parameter used to evaluate weight denormalization.
/// @param faultData A map of faultCount to accumulated experiment statistics.
/// @param confidenceLevel The confidence level for CI estimation.
/// @return The mean/variance map and the exported columns
///         {faultCount, mean, variance, lowerCI, upperCI, trialCount}, both for strata with trials.
////////////////////////////////////////////////////////////
std::tuple<std::map<std::size_t, std::tuple<double, double>>, std::vector<std::vector<double>>> ComputeRISEstimators(
    const Experiment& experiment,
    double channelInfidelity,
    const std::map<std::size_t, ExperimentStats>& faultData,
    double confidenceLevel);

////////////////////////////////////////////////////////////
/// @brief Computes normalized importance sampling (NIS) estimators for each fault count.
///
/// Computes mean and variance from raw NIS statistics. Exported columns clamp the mean to [0,1] and
/// rebuild normal confidence bounds clipped to [0,1]; the model map keeps the unclamped mean.
/// The model map excludes strata without trials or with undefined normalized estimates. Identical retained expectations
/// give their common value with zero empirical variance, including cancelling weights.
/// Nonconstant strata with cancelling weights are omitted from exported observations;
/// their raw sampling status remains available to endpoint selection.
///
/// @param faultData Accumulated NIS statistics keyed by fault count.
/// @param confidenceLevel The confidence level for CI estimation.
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
/// @brief Checks whether a stratum's accepted signed weight sum is distinguishable from zero.
///
/// Stored weights have magnitude at most one, so sqrt(N - S^2/N) bounds the standard deviation
/// of the sum S over N accepted trials. Unit-weight strata with accepted trials are always resolved.
///
/// @param stats Accepted-trial moments of one fault-count stratum.
/// @param confidenceLevel Two-sided confidence percentage for the normal quantile.
/// @return True when |S| exceeds the normal half-width of that bound; false without accepted trials.
////////////////////////////////////////////////////////////
bool IsSignedWeightSumResolved(const ExperimentStats& stats, double confidenceLevel);

////////////////////////////////////////////////////////////
/// @brief Extends an acceptance predictor P(A|k) to the signed accepted mass E[w*1_A | K=k].
///
/// Multiplies P(A|k) by the mean accepted true weight of strata whose signed weight sum is resolved.
/// Other fault counts reuse the nearest resolved stratum below them; counts below the first resolved stratum
/// use weight one.
/// With w = 1 the result equals P(A|k).
///
/// @param acceptancePredictor Fitted proposal acceptance P(A|k).
/// @param faultData Accepted-trial moments keyed by fault count.
/// @param weightDenormalization Factor restoring true weights from stored weights at a fault count.
/// @param confidenceLevel Two-sided confidence percentage for weight-sum resolution.
/// @return Callable mapping a fault count to its signed accepted mass, which may be negative.
////////////////////////////////////////////////////////////
std::function<double(std::size_t)> BuildSignedAcceptancePredictor(
    const std::function<double(std::size_t)>& acceptancePredictor,
    const std::map<std::size_t, ExperimentStats>& faultData,
    const std::function<double(std::size_t)>& weightDenormalization,
    double confidenceLevel);

////////////////////////////////////////////////////////////
/// @brief Makes every sampled logical curve nondecreasing in infidelity and summarizes each point from its draws.
///
/// Draw @c s of every point, taken in increasing physical-metric key order, forms one sampled curve. Each curve
/// is replaced by its least-squares closest curve in log logical infidelity that never decreases with the
/// physical metric (pool-adjacent violators, equal weights); draws outside a pooled block keep their values.
/// A point without a full set of draws enters every curve as its own mean. Each point's mean becomes the median of
/// its projected draws, its variance their sample variance, and its bounds their central @p confidenceLevel
/// interval; the projected draws replace the point's draws. Nothing changes when no point has two or more draws.
///
/// @param stats Logical-fidelity summaries keyed by quantized physical metric; updated in place.
/// @param draws Logical-fidelity draws keyed by quantized physical metric; updated in place.
/// @param confidenceLevel Two-sided interval level in percent.
/// @return Keys whose summary or draws changed.
////////////////////////////////////////////////////////////
std::set<std::int64_t> ProjectLogicalDrawsMonotone(
    std::map<std::int64_t, EstimatorStats>& stats,
    std::map<std::int64_t, std::vector<double>>& draws,
    double confidenceLevel);

////////////////////////////////////////////////////////////
/// @brief ALGLIB (numerical analysis library) callback: computes
///        y = A*(x/B)^C * [1 + (x/B)^(1/D)]^(-C*D)
///
/// @param coeffs  array of length 4: [A,B,C,D]
/// @param abscissa input vector (length 1) whose [0] is x
/// @param ordinate Output y value written for ALGLIB.
/// @param context Unused callback context pointer required by the ALGLIB callback signature.
////////////////////////////////////////////////////////////
void HillFunction(
    const alglib::real_1d_array& coeffs,
    const alglib::real_1d_array& abscissa,
    double& ordinate,
    void* context);

////////////////////////////////////////////////////////////
/// @brief Fits a 4-parameter "Hill" curve
///        y = A*(x/B)^C * [1+(x/B)^(1/D)]^(-C*D)
///        to weighted data via ALGLIB nonlinear least squares.
///
/// Each point is weighted by 1/sqrt(Var[y_i]), or 1 when Var[y_i] is zero; ALGLIB squares the
/// weights, so residuals enter the objective scaled by 1/Var[y_i].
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
    NoisePlacement noisePlacement = NoisePlacement::AFTER,
    double decompositionApproximationTolerance = 0.0);

////////////////////////////////////////////////////////////
/// @brief Column-major physical-metric series.
///
/// Columns are physical-metric value, logical infidelity, estimator variance, lower confidence bound,
/// and upper confidence bound, in that order.
////////////////////////////////////////////////////////////
using CollatedSeries = std::vector<std::vector<double>>;

////////////////////////////////////////////////////////////
/// @brief Number of columns in a CollatedSeries.
////////////////////////////////////////////////////////////
inline constexpr std::size_t COLLATED_SERIES_COLUMNS = 5;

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
/// Records paths, regular-file sizes, and modification times; file contents are not hashed.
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
/// @brief Name of the file in each collated output folder that records the settings the folder was completed with.
////////////////////////////////////////////////////////////
inline const std::string COLLATION_SETTINGS_FILE = "CollationSettings.txt";

////////////////////////////////////////////////////////////
/// @brief Builds the settings record that collation saves in every output folder it completes.
///
/// The record lists the data and resource roots, the physical-metric range, every analysis setting that changes
/// collated values and the requested estimators, with doubles at full precision. Direct backends record rejection
/// sampling as disabled because they never use it. A folder's outputs belong to these settings only when its saved
/// record equals the returned string (CollationSettingsMatch()).
///
/// @param noiseRange Minimum, maximum and resolution of the configured physical metric.
/// @param simulatorIdentifier Simulation backend identifier.
/// @param confidenceLevel Confidence percentage for logical estimators.
/// @param quickSimulation Whether simulation shortcuts are enabled.
/// @param curveFittingMode Physical-metric curve fitting mode.
/// @param estimators Requested statistical estimators, in their configured order.
/// @param useRejectionSampling Whether rejection-sampled trial records are reused.
/// @param minimumRejectionAcceptance Minimum reference-envelope acceptance.
/// @param interpolateFaultCounts Whether adaptive fault-count selection is enabled.
/// @param useFaultCountRange Whether an explicit sampled fault-count range is configured.
/// @param minFaultCount Inclusive minimum sampled fault count.
/// @param maxFaultCount Inclusive maximum sampled fault count.
/// @param convergenceThreshold Endpoint confidence threshold.
/// @return Settings record saved as COLLATION_SETTINGS_FILE.
////////////////////////////////////////////////////////////
std::string BuildCollationSettings(
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& simulatorIdentifier,
    double confidenceLevel,
    bool quickSimulation,
    const std::string& curveFittingMode,
    const std::vector<std::string>& estimators,
    bool useRejectionSampling,
    double minimumRejectionAcceptance,
    bool interpolateFaultCounts,
    bool useFaultCountRange,
    std::size_t minFaultCount,
    std::size_t maxFaultCount,
    double convergenceThreshold);

////////////////////////////////////////////////////////////
/// @brief Checks whether a collated output folder was completed with the given settings.
///
/// @param folder Collated output folder.
/// @param settings Settings record from BuildCollationSettings().
/// @return True when the folder's COLLATION_SETTINGS_FILE exists and equals @p settings.
////////////////////////////////////////////////////////////
bool CollationSettingsMatch(const std::filesystem::path& folder, const std::string& settings);

////////////////////////////////////////////////////////////
/// @brief Marks a collated output folder as completed with the given settings.
///
/// Replaces COLLATION_SETTINGS_FILE in @p folder with @p settings atomically (WriteFileAtomically()).
///
/// @param folder Existing collated output folder.
/// @param settings Settings record from BuildCollationSettings().
/// @throws std::runtime_error If the temporary file cannot be created or written.
/// @throws std::filesystem::filesystem_error If the temporary file cannot be renamed into place.
////////////////////////////////////////////////////////////
void WriteCollationSettings(const std::filesystem::path& folder, const std::string& settings);

////////////////////////////////////////////////////////////
/// @brief Loads or regenerates constituent-specific estimator and plotting products.
///
/// Rejection-capable encodings fit their acceptance predictor once per constituent
/// and strength. Logical uncertainty excludes this predictor's uncertainty. A rebuild first removes the folder's
/// COLLATION_SETTINGS_FILE and writes it again only after every product is saved, so a failed rebuild leaves
/// outputs that match no settings. Stored series that cannot be read or lack the five equal-length collated columns,
/// and fault-count products or stored points that are incomplete, are deleted or replaced by recollation without
/// any message.
///
/// @param circuitConfig Concrete circuit identifier.
/// @param encodingScheme Concrete encoding identifier.
/// @param noiseScheme Channel and localization identifier.
/// @param noiseRange Minimum, maximum, and resolution of physical strengths.
/// @param physicalMetric Physical channel metric used by the saved data.
/// @param simulatorIdentifier Simulation backend identifier.
/// @param decoderName Decoder identifier.
/// @param confidenceLevel Confidence percentage for logical estimators.
/// @param quickSimulation Whether to enable simulation shortcuts in the experiment metadata.
/// @param curveFittingMode Physical-metric curve fitting mode, separate from the encoding's fault-count model.
/// @param estimators Requested statistical estimators.
/// @param batchSize Import batch-size hint.
/// @param useRejectionSampling Whether to reuse rejection-sampled trial records.
/// @param minimumRejectionAcceptance Minimum reference-envelope acceptance.
/// @param interpolateFaultCounts Whether adaptive fault-count selection is enabled.
/// @param useFaultCountRange Whether an explicit sampled fault-count range is configured.
/// @param minFaultCount Inclusive minimum sampled fault count.
/// @param maxFaultCount Inclusive maximum sampled fault count.
/// @param forceCollation Regenerates existing products unless they were already completed and are fresh in this
///        invocation.
/// @param noisePlacement Noise placement relative to circuit operations.
/// @param decompositionApproximationTolerance Channel decomposition approximation tolerance.
/// @param convergenceThreshold Endpoint confidence threshold.
/// @param completedCollations Optional same-invocation direct-backend result reuse registry. Reuse requires
///        matching settings, unchanged input metadata and expected files; the caller serializes access.
///        Stratified results bypass this registry and final-output timestamps so Import can validate its inputs.
/// @return Separate raw and fitted series for each requested estimator. Direct backends use an empty key.
/// @throws std::invalid_argument If @p confidenceLevel is not in (0, 100).
/// @throws std::runtime_error If a collated series read back after collation cannot be read or lacks five
///         equal-length columns.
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
