////////////////////////////////////////////////////////////
/// @file ExperimentHelpers.hpp
/// @brief Internal helper routines used by Experiment implementation.
///
/// Collects trial persistence, fault-distribution and estimator utilities used
/// by experiments. Compressed record access, reference-point reuse and bootstrap
/// helpers share statistical conventions with collation and seeded replay.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef EXPERIMENT_HELPERS_HPP
#define EXPERIMENT_HELPERS_HPP

#include <Simulation/Utility/Utility.hpp>

#include <Eigen/Dense>
#include <alglib/ap.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <execution>
#include <filesystem>
#include <fstream>
#include <functional>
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
#include <type_traits>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Resolves the trial/statistics path beneath an experiment's strength directory.
///
/// Direct backends use Direct/; sampled-fault records use a fault-count filename prefix.
///
/// @param simulatorIdentifier Backend selecting sampled faults or direct channels.
/// @param faultCount Sampled stratum, ignored for direct backends.
/// @param suffix data.bin.zst, rejected_configurations.bin.zst, or cumulative_stats.bin.
/// @return Relative backend-specific file path.
////////////////////////////////////////////////////////////
std::filesystem::path TrialStorageFile(
    const std::string& simulatorIdentifier,
    std::size_t faultCount,
    const std::string& suffix);

class LocalizationBase;
class Noise;

////////////////////////////////////////////////////////////
/// @brief Fits bounded batches of bootstrap attempts, retaining successful results in attempt order.
///
/// At most 32 inputs are retained per batch. Batch size never exceeds the number of
/// still-needed successes, so no inputs are generated beyond the serial stopping point.
/// Preparation and acceptance are serial; only fit calls execute concurrently. Exceptions
/// from any callback propagate to the caller. The caller classifies expected fit failures.
/// Unsequenced policies are excluded because fit callbacks may synchronize, including
/// ALGLIB's internal pool locks. The standard-library backend controls concurrency.
///
/// @param sampleCount Required number of accepted fits.
/// @param maxAttempts Maximum number of generated attempts, including failed fits.
/// @param prepare Serial generator of one fit input; may own the random-number stream.
/// @param fit Concurrent fit operation taking ownership of an input and returning an optional result.
///        Null results are rejected attempts. Mutable solver state must be private to each call.
/// @param accept Serial consumer of each successful result, called in generation order.
/// @return Number of accepted results, possibly smaller than sampleCount when attempts are exhausted.
////////////////////////////////////////////////////////////
template <typename Prepare, typename Fit, typename Accept>
std::size_t CollectBootstrapSamples(
    std::size_t sampleCount,
    std::size_t maxAttempts,
    Prepare prepare,
    Fit fit,
    Accept accept) {
  ////////////////////////////////////////////////////////////
  /// @brief Prepared input passed to one bootstrap fit.
  ////////////////////////////////////////////////////////////
  using Input = std::invoke_result_t<Prepare>;

  ////////////////////////////////////////////////////////////
  /// @brief Fit result passed to the acceptance callback.
  ////////////////////////////////////////////////////////////
  using Result = std::invoke_result_t<Fit, Input>;
  std::size_t acceptedCount = 0;
  std::size_t attemptCount = 0;
  while (acceptedCount < sampleCount && attemptCount < maxAttempts) {
    const std::size_t batchCount = std::min({std::size_t{32}, sampleCount - acceptedCount, maxAttempts - attemptCount});
    std::vector<Input> inputs;
    inputs.reserve(batchCount);
    for (std::size_t index = 0; index < batchCount; ++index) {
      inputs.push_back(prepare());
    }
    std::vector<Result> results(batchCount);
    std::vector<std::exception_ptr> errors(batchCount);
    std::vector<std::size_t> indices(batchCount);
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    std::for_each(std::execution::par, indices.begin(), indices.end(), [&](std::size_t index) {
      try {
        results[index] = fit(std::move(inputs[index]));
      } catch (...) {
        errors[index] = std::current_exception();
      }
    });
    for (std::size_t index = 0; index < batchCount; ++index) {
      if (errors[index]) {
        std::rethrow_exception(errors[index]);
      }
      if (results[index].has_value()) {
        accept(std::move(*results[index]));
        ++acceptedCount;
      }
    }
    attemptCount += batchCount;
  }
  return acceptedCount;
}

////////////////////////////////////////////////////////////
/// @brief Accumulated moments and counts used by simulation batches and imported results.
///
/// Moments are sums, not normalized estimates, so independent batches can be combined.
/// Accepted-trial counts and attempted-configuration counts have different denominators.
////////////////////////////////////////////////////////////
struct ExperimentStats {
    ////////////////////////////////////////////////////////////
    /// @brief Sum of trial importance weights.
    ////////////////////////////////////////////////////////////
    double totalWeightSum = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Sum of squared importance weights.
    ////////////////////////////////////////////////////////////
    double totalSqrWeightSum = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Sum of weighted trial expectations.
    ////////////////////////////////////////////////////////////
    double totalWeightExpectSum = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Sum of squared weights times expectations.
    ////////////////////////////////////////////////////////////
    double totalSqrWeightExpectSum = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Sum of squared weighted expectations.
    ////////////////////////////////////////////////////////////
    double totalSqrWeightSqrExpectSum = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Number of accepted trials represented.
    ////////////////////////////////////////////////////////////
    double totalNumTrials = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Sum of unweighted trial expectations; NaN when absent from legacy statistics.
    ////////////////////////////////////////////////////////////
    double totalExpectationSum = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Accepted and rejected configuration attempts.
    ////////////////////////////////////////////////////////////
    double totalConfigurationAttempts = 0.0;
};

////////////////////////////////////////////////////////////
/// @brief Appends one compressed batch of accepted trial records to a stream.
///
/// Each call appends one independently compressed block. A complete accepted-trial file is the
/// concatenation of zero or more blocks with this outer layout:
/// @code
/// uint64_t compressedByteCount
/// byte     zstandardFrame[compressedByteCount]
/// @endcode
/// The size prefix uses the host binary representation and does not include its own size. The
/// decompressed frame contains:
/// @code
/// varuint trialCount
/// repeat trialCount times:
///   uint64_t randomSeed
///   double  trialWeight
///   double  trialExpectation
///   double  configurationAcceptanceProbability
///   varuint faultConfigurationCount
///   repeat faultConfigurationCount times: compactFaultConfiguration
/// @endcode
/// Each compact fault configuration is canonicalized before writing. Cycles are sorted by cycle
/// index, and each before-cycle and after-cycle fault list is sorted by
/// `(scheduleIndex, labelIndex)`. Its layout is:
/// @code
/// varuint cycleCount
/// repeat cycleCount times:
///   varuint cycleIndexDelta
///   compactCycleFaultList beforeCycleFaults
///   compactCycleFaultList afterCycleFaults
///
/// compactCycleFaultList:
///   varuint faultCount
///   repeat faultCount times:
///     varuint scheduleIndexDelta
///     varuint labelIndex
/// @endcode
/// The first index in each sequence is stored directly; later indices are stored as deltas from
/// the preceding index. `varuint` is an unsigned base-128 integer whose high bit indicates that
/// another byte follows. Fixed-width values use their host binary representation.
///
/// @param out Binary output stream positioned at the append location.
/// @param trialData Complete accepted-trial batch to write as one frame.
/// @throws std::runtime_error if compact serialization, compression, or stream output fails.
////////////////////////////////////////////////////////////
void WriteCompressedTrialDataBatch(std::ostream& out, const std::vector<TrialData>& trialData);

////////////////////////////////////////////////////////////
/// @brief Reads one compressed batch of accepted trial records from a stream.
///
/// Each call consumes exactly one size-prefixed frame in the format documented by
/// WriteCompressedTrialDataBatch(). The decoded frame must contain exactly one complete payload;
/// truncated frames, malformed compact records, and trailing decompressed bytes are rejected.
/// Repeated calls therefore traverse every appended block in an accepted-trial file.
///
/// @param in Binary input stream positioned at a frame-size prefix or clean end-of-file.
/// @param trialData Destination cleared and populated with the decoded batch.
/// @param selected Optional sorted unique indices to materialize; all other records are still validated.
/// @param recordCount Optional destination for the full frame count, independent of selection.
/// @return True when one complete batch was read; false when the initial stream peek reports EOF.
/// @throws std::runtime_error for truncated, invalid, or malformed data.
////////////////////////////////////////////////////////////
bool ReadCompressedTrialDataBatch(
    std::istream& in,
    std::vector<TrialData>& trialData,
    const std::vector<std::size_t>* selected = nullptr,
    std::size_t* recordCount = nullptr);

////////////////////////////////////////////////////////////
/// @brief Appends one compressed batch of rejected attempts, including their seeds and faults.
///
/// The outer file layout is the same sequence of size-prefixed Zstandard frames documented by
/// WriteCompressedTrialDataBatch(). The decompressed frame contains:
/// @code
/// varuint configurationCount
/// repeat configurationCount times:
///   uint64_t randomSeed
///   compactFaultConfiguration
/// @endcode
/// `compactFaultConfiguration` uses the canonical cycle, before/after fault-list, delta, and
/// unsigned base-128 integer encoding documented by WriteCompressedTrialDataBatch().
///
/// @param out Binary output stream positioned at the append location.
/// @param configurations Complete rejected-attempt batch to write as one frame.
/// @throws std::runtime_error if compact serialization, compression, or stream output fails.
////////////////////////////////////////////////////////////
void WriteCompressedRejectedConfigurationBatch(std::ostream& out, const std::vector<RejectedTrialData>& configurations);

////////////////////////////////////////////////////////////
/// @brief Reads one compressed batch of rejected attempts, including their seeds and faults.
///
/// Each call consumes exactly one size-prefixed frame in the format documented by
/// WriteCompressedRejectedConfigurationBatch(). The decoded frame must contain exactly one
/// complete payload; truncated frames, malformed compact records, and trailing decompressed bytes
/// are rejected. Repeated calls therefore traverse every appended block in a rejection file.
///
/// @param in Binary input stream positioned at a frame-size prefix or clean end-of-file.
/// @param configurations Destination cleared and populated with the decoded batch.
/// @param selected Optional sorted unique indices to materialize; skipped records remain validated.
/// @param recordCount Optional destination for the full frame count.
/// @return True when one complete batch was read; false when the initial stream peek reports EOF.
/// @throws std::runtime_error for truncated, invalid, or malformed data.
////////////////////////////////////////////////////////////
bool ReadCompressedRejectedConfigurationBatch(
    std::istream& in,
    std::vector<RejectedTrialData>& configurations,
    const std::vector<std::size_t>* selected = nullptr,
    std::size_t* recordCount = nullptr);

////////////////////////////////////////////////////////////
/// @brief Accumulates one trial into experiment statistics.
///
/// @param stats Statistics record updated in place.
/// @param trialWeight Importance weight for the trial.
/// @param trialExpectation Observable expectation recorded for the trial.
/// @param trialCountContribution Increment for @c ExperimentStats::totalNumTrials; also scales
///        the unweighted expectation contribution, but not the weighted moments.
/// @param configurationAttemptContribution Increment for the number of attempted configurations.
////////////////////////////////////////////////////////////
void AccumulateExperimentStats(
    ExperimentStats& stats,
    double trialWeight,
    double trialExpectation,
    double trialCountContribution = 1.0,
    double configurationAttemptContribution = 0.0);

////////////////////////////////////////////////////////////
/// @brief Writes experiment statistics to a binary file.
///
/// Writes the eight @c double members of @c ExperimentStats in declaration order using their host
/// binary representation. The destination is replaced rather than appended.
///
/// @param path Output binary file path.
/// @param data Experiment statistics to serialize.
////////////////////////////////////////////////////////////
void WriteExperimentStatsToFile(const std::filesystem::path& path, const ExperimentStats& data);

////////////////////////////////////////////////////////////
/// @brief Reads experiment statistics from a binary file.
///
/// Reads the eight host-representation @c double values written by
/// WriteExperimentStatsToFile(). Also accepts legacy six-value records and seven-value
/// records whose final value is the configuration-attempt count. For both legacy forms,
/// the unavailable unweighted expectation sum is marked as NaN;
/// the six-value form leaves the attempt count at zero.
///
/// @param path Input binary file path.
/// @return Deserialized experiment statistics.
/// @throws std::runtime_error If opening fails or the file size does not match a supported layout.
////////////////////////////////////////////////////////////
ExperimentStats ReadExperimentStatsFromFile(const std::filesystem::path& path);

////////////////////////////////////////////////////////////
/// @brief Sums a vector of experiment statistics elementwise.
///
/// @param stats Statistics records to add.
/// @return Elementwise sum of all supplied records.
////////////////////////////////////////////////////////////
ExperimentStats SumExperimentStats(const std::vector<ExperimentStats>& stats);

////////////////////////////////////////////////////////////
/// @brief Writes stratified rejection sampling results to a binary file.
///
/// Replaces the destination with a host-representation @c size_t target count, then for
/// each target a representative @c double parameter and @c size_t stratum count. Each
/// stratum stores a @c size_t fault count followed by the eight @c double statistics in
/// declaration order. Quantized target keys are converted using RepresentativeDouble().
///
/// @param filename Output binary file path.
/// @param allResults Results keyed by target noise parameter and fault count.
////////////////////////////////////////////////////////////
void WriteStratifiedRejectionResults(
    const std::filesystem::path& filename,
    const std::map<std::int64_t, std::map<std::size_t, ExperimentStats>>& allResults);

////////////////////////////////////////////////////////////
/// @brief Returns whether a stratified result file matches a candidate stats record width.
///
/// This lightweight probe walks the binary file layout without deserializing the
/// records and succeeds only when the final read position exactly matches the
/// file size.
///
/// @param filename Stratified rejection result file to inspect.
/// @param statsValueCount Number of double values expected in each stats record.
/// @return True when the file layout matches @p statsValueCount.
////////////////////////////////////////////////////////////
bool StratifiedResultsFileMatchesStatsValueCount(const std::filesystem::path& filename, std::size_t statsValueCount);

////////////////////////////////////////////////////////////
/// @brief Detects the stats record width stored in a stratified result file.
///
/// Current files store eight double values per `ExperimentStats` record, while
/// legacy imports may store seven values without @c totalExpectationSum. Their last
/// value is @c totalConfigurationAttempts.
///
/// @param filename Stratified rejection result file to inspect.
/// @return Supported stats value count, either `8` or legacy `7`.
/// @throws std::runtime_error if the file does not match a supported layout.
////////////////////////////////////////////////////////////
std::size_t StratifiedResultsStatsValueCount(const std::filesystem::path& filename);

////////////////////////////////////////////////////////////
/// @brief Reads stratified rejection sampling results from a binary file.
///
/// Reads the layout written by WriteStratifiedRejectionResults(), quantizing target
/// parameters back to map keys. Legacy seven-value records mark the unavailable unweighted
/// expectation sum as NaN. Duplicate keys replace earlier records.
///
/// @param filename Input binary file path.
/// @return Results keyed by quantized target noise parameter and fault count.
////////////////////////////////////////////////////////////
std::map<std::int64_t, std::map<std::size_t, ExperimentStats>> ReadStratifiedRejectionResults(
    const std::filesystem::path& filename);

////////////////////////////////////////////////////////////
/// @brief Evaluates the fixed-asymptote logistic fault-count model.
///
/// @param shiftedFaultCount Fault count after subtracting the ideal low-fault region.
/// @param asymptoteTop Ideal small-fault fidelity.
/// @param asymptoteBottom Canonical large-fault fidelity.
/// @param shiftB Additional low-fault shoulder length.
/// @param scaleC Positive transition scale.
/// @param steepnessG Positive transition steepness.
/// @return Logical fidelity clamped to `[0, 1]`.
////////////////////////////////////////////////////////////
double EvaluateFixedAsymptoteLogistic(
    double shiftedFaultCount,
    double asymptoteTop,
    double asymptoteBottom,
    double shiftB,
    double scaleC,
    double steepnessG);

////////////////////////////////////////////////////////////
/// @struct ProjectedOrderFitContext
/// @brief Immutable inputs used by the constrained projected-order optimizer.
///
/// Stores observed fault-count rows, prepared channel-dependent fault
/// distributions, asymptotes, target order, and fit constraints needed by
/// `ProjectedOrderLogisticObjective`. Distribution inputs are prepared before
/// evaluation; copying a context gives a fit its own prepared inputs.
////////////////////////////////////////////////////////////
struct ProjectedOrderFitContext {
    ////////////////////////////////////////////////////////////
    /// @brief Fault counts corresponding to the observed fidelity rows.
    ////////////////////////////////////////////////////////////
    std::vector<std::size_t> faultCounts;

    ////////////////////////////////////////////////////////////
    /// @brief Observed logical fidelities corresponding to `faultCounts`.
    ////////////////////////////////////////////////////////////
    std::vector<double> observedFidelities;

    ////////////////////////////////////////////////////////////
    /// @brief Squares of the ALGLIB residual weights used by stage one.
    ///
    /// These include inverse-variance weighting for observed rows and the
    /// existing bounded weight for an assumed endpoint.
    ////////////////////////////////////////////////////////////
    std::vector<double> squaredResidualWeights;

    ////////////////////////////////////////////////////////////
    /// @brief Validates and prepares fault distributions for projected-order evaluation.
    ///
    /// Retains every nonzero probability in its original order and precomputes
    /// each positive physical point's logarithm and unnormalized order weight.
    /// Finite nonpositive physical points are excluded. Rejection-supporting
    /// encodings supply the conditional distributions used by collation.
    /// Existing inputs remain unchanged if preparation fails.
    ///
    /// @param distributions Physical channel infidelities paired with fault probabilities.
    /// @throws std::runtime_error For non-finite physical points, invalid probabilities,
    ///         or probability sums differing from one by more than 1e-8.
    ////////////////////////////////////////////////////////////
    void SetProjectedFaultDistributions(
        const std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>>& distributions);

    ////////////////////////////////////////////////////////////
    /// @brief Largest low-fault count treated as exactly ideal.
    ////////////////////////////////////////////////////////////
    std::size_t shiftFaultCountLeft = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Inclusive fault-count endpoint used by the asymptote constraint.
    ////////////////////////////////////////////////////////////
    std::size_t endpointFaultCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Ideal logical fidelity at small fault count.
    ////////////////////////////////////////////////////////////
    double asymptoteTop = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Logical fidelity approached at large fault count, supplied by endpoint selection.
    ////////////////////////////////////////////////////////////
    double asymptoteBottom = 0.5;

    ////////////////////////////////////////////////////////////
    /// @brief Required logical-infidelity power-law order in channel infidelity.
    ////////////////////////////////////////////////////////////
    double targetOrder = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Absolute tolerance allowed around the required projected order.
    ////////////////////////////////////////////////////////////
    double projectedOrderTolerance = 0.01;

    ////////////////////////////////////////////////////////////
    /// @brief Maximum normalized transition amplitude allowed at the endpoint.
    ////////////////////////////////////////////////////////////
    double endpointExcessLimit = 1e-3;

    ////////////////////////////////////////////////////////////
    /// @brief Whether the endpoint constraint should be evaluated.
    ////////////////////////////////////////////////////////////
    bool enforceEndpoint = false;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Evaluates the objective and constraints, optionally with their shape derivatives.
    ///
    /// @param parameters Logistic parameters `{B, C, G}`.
    /// @param values Three objective/constraint values, in callback order.
    /// @param jacobian Optional three-by-three output matrix, with parameters in columns.
    ////////////////////////////////////////////////////////////
    void Evaluate(
        const alglib::real_1d_array& parameters,
        alglib::real_1d_array& values,
        alglib::real_2d_array* jacobian) const;

    ////////////////////////////////////////////////////////////
    /// @brief Prepared physical points and their nonzero fault probabilities.
    ///
    /// Each tuple stores `{log(channelInfidelity), exp(-E[k]), probabilities}`.
    /// Probability entries preserve their original fault counts and order.
    ////////////////////////////////////////////////////////////
    std::vector<std::tuple<double, double, std::vector<std::pair<std::size_t, double>>>> preparedFaultDistributions;

    ////////////////////////////////////////////////////////////
    /// @brief Allows the objective to read the prepared inputs without exposing mutable storage.
    ////////////////////////////////////////////////////////////
    friend void ProjectedOrderLogisticObjective(
        const alglib::real_1d_array& parameters,
        alglib::real_1d_array& values,
        void* context);

    ////////////////////////////////////////////////////////////
    /// @brief Allows the derivative callback to evaluate the prepared fit inputs.
    ////////////////////////////////////////////////////////////
    friend void ProjectedOrderLogisticJacobian(
        const alglib::real_1d_array& parameters,
        alglib::real_1d_array& values,
        alglib::real_2d_array& jacobian,
        void* context);
};

////////////////////////////////////////////////////////////
/// @brief Logistic callback with three fitted parameters and two fixed asymptotes.
///
/// @param coeffs Model coefficients in the order `{B, C, G}`.
/// @param abscissa One-dimensional input `x`.
/// @param ordinate Output value filled by the callback.
/// @param context Pointer to two doubles in the order `{asymptoteTop, asymptoteBottom}`.
////////////////////////////////////////////////////////////
void LogisticFixedAsymptotes(
    const alglib::real_1d_array& coeffs,
    const alglib::real_1d_array& abscissa,
    double& ordinate,
    void* context);

////////////////////////////////////////////////////////////
/// @brief Evaluates fault-data error and projected-order fit constraints.
///
/// `values[0]` is the weighted fault-data objective.
/// `values[1]` is the projected-order error normalized by its tolerance.
/// `values[2]` is the normalized endpoint excess.
/// Projected infidelity is accumulated from logistic losses directly, preserving positive
/// values below machine epsilon without subtracting projected fidelity from the ideal.
/// Distribution validation and removal of exactly-zero terms occur in
/// `ProjectedOrderFitContext::SetProjectedFaultDistributions`; every nonzero term is retained.
/// Prepared logarithms and unnormalized weights are reused, but zero-loss point exclusion
/// and weight normalization are evaluated for each parameter vector.
/// Loss fractions are evaluated on first use of each fault count and reused within this call only.
/// The context describes one fitted curve; collation supplies multiple physical points together
/// only when their localized conditional fault distributions agree. Separate fits and bootstrap
/// refits do not share calculated losses. The local lookup grows through the largest evaluated count.
/// Positive physical points with zero representable loss are omitted from the log-log
/// regression. Fewer than two informative points yield order zero, not a fitted slope.
/// Finite nonpositive physical points are excluded from this order calculation.
/// Probability sums tolerate absolute roundoff up to 1e-8; distributions are not renormalized.
///
/// @param parameters Logistic parameters in the order `{B, C, G}`.
/// @param values Output objective and normalized nonlinear constraints.
/// @param context Pointer to a `ProjectedOrderFitContext`.
/// @throws std::runtime_error For invalid logistic parameters or invalid projected losses.
/// @throws std::length_error If an evaluated fault count exceeds the lookup vector's capacity.
////////////////////////////////////////////////////////////
void ProjectedOrderLogisticObjective(
    const alglib::real_1d_array& parameters,
    alglib::real_1d_array& values,
    void* context);

////////////////////////////////////////////////////////////
/// @brief Evaluates the projected-order objective and its analytic shape Jacobian.
///
/// Values have the same definition as ProjectedOrderLogisticObjective.
/// Rows correspond to the data objective, order constraint, and endpoint constraint;
/// columns correspond to `{B, C, G}`. Derivatives use the current set of positive-loss
/// physical points. Clipped values and the inactive transition branch use zero
/// derivatives, including exactly at the transition boundary. A boundary with G=1
/// has distinct one-sided derivatives; the inactive-side convention is used there.
///
/// @param parameters Logistic shape parameters.
/// @param values Output objective and normalized constraints.
/// @param jacobian Output three-by-three derivative matrix, allocated by the caller.
/// @param context Pointer to a ProjectedOrderFitContext.
/// @throws std::runtime_error For invalid parameters, projected losses, or non-finite derivatives.
/// @throws std::length_error If an evaluated fault count exceeds lookup capacity.
////////////////////////////////////////////////////////////
void ProjectedOrderLogisticJacobian(
    const alglib::real_1d_array& parameters,
    alglib::real_1d_array& values,
    alglib::real_2d_array& jacobian,
    void* context);

////////////////////////////////////////////////////////////
/// @brief Verifies a model confidence band is finite, ordered, and contains its mean.
///
/// @param context Caller label used in the error message.
/// @param faultCount Fault count associated with the model row.
/// @param mean Point estimate.
/// @param lowerCI Lower confidence bound.
/// @param upperCI Upper confidence bound.
/// @throws std::runtime_error if the band is malformed.
////////////////////////////////////////////////////////////
void ValidateConfidenceBandContainsMean(
    const std::string& context,
    std::size_t faultCount,
    double mean,
    double lowerCI,
    double upperCI);

////////////////////////////////////////////////////////////
/// @brief Inverts a logistic-fit information matrix with small diagonal ridge retries.
///
/// @param information Fisher/information matrix.
/// @param covariance Output covariance estimate when inversion succeeds.
/// @return True when a regularized inversion succeeds.
////////////////////////////////////////////////////////////
bool InvertInformationMatrix(const Eigen::Matrix3d& information, Eigen::Matrix3d& covariance);

////////////////////////////////////////////////////////////
/// @brief Tests whether a physical fidelity endpoint satisfies absolute or relative precision.
///
/// Accepts the endpoint when its confidence-interval half-width is at most the
/// configured threshold, either directly or after relative scaling.
/// A zero threshold accepts only zero-width intervals.
/// Stability or stalled sampling alone does not establish endpoint precision.
///
/// @param mean Estimated fidelity in [0,1].
/// @param variance Variance of the fidelity estimator.
/// @param confidenceLevel Two-sided normal confidence level in percent.
/// @param convergenceThreshold Threshold for absolute and relative CI half-width.
/// @return Whether the endpoint is physical, finite, and sufficiently precise.
////////////////////////////////////////////////////////////
bool IsResolvedFidelityEndpoint(double mean, double variance, double confidenceLevel, double convergenceThreshold);

////////////////////////////////////////////////////////////
/// @brief Computes the unweighted fidelity of accepted trials represented by sufficient statistics.
///
/// Uses the expectation sum and accepted-trial count, not importance weights or rejected attempts.
/// This describes the sampled trajectories and need not equal a signed channel estimator.
///
/// @param stats Statistics for one fault count and target physical-metric value.
/// @return Physical finite mean, or no value when the count, sum, or mean is unavailable or invalid.
////////////////////////////////////////////////////////////
std::optional<double> ComputeUnweightedFidelity(const ExperimentStats& stats);

////////////////////////////////////////////////////////////
/// @brief Classifies a fault-count stratum from mean and variance of logical success.
///
/// Return codes: `0` informative, `1` pinned near 0 or 1, `2` low-variance plateau,
/// and `3` high variance. In canonical-endpoint mode, return codes `1` and `2`
/// are emitted only for low-variance means within @c ANCHOR_MEAN_MATCH_TOLERANCE
/// of `0`/`1` and `0.5`, respectively; other values return `3`. This diagnostic
/// classification does not establish endpoint precision; use IsResolvedFidelityEndpoint.
///
/// @param mean Sample mean of the Pauli-projector observable in `[0,1]`.
/// @param variance Sample variance of the observable.
/// @param idealLogicalSuccess Noise-free logical success for the circuit.
/// @param canonicalEndpointOnly Whether to classify only canonical max-k endpoints.
/// @return Stratum classification code.
////////////////////////////////////////////////////////////
int ClassifyFaultStratum(double mean, double variance, double idealLogicalSuccess, bool canonicalEndpointOnly = false);

////////////////////////////////////////////////////////////
/// @brief Weighted mean of predictor values over an empirical fault distribution `P(k)`.
///
/// @param predictor Maps fault count to `{mean, variance}`.
/// @param faultDistribution Empirical fault-count probabilities.
/// @return Stratified mean estimate.
////////////////////////////////////////////////////////////
double StratifiedMean(
    const std::function<std::tuple<double, double>(std::size_t)>& predictor,
    const std::vector<std::pair<std::size_t, double>>& faultDistribution);

////////////////////////////////////////////////////////////
/// @brief Returns whether a stratum mean matches the adaptive high-fault anchor.
///
/// Accepts absolute closeness, overlapping normal intervals, or a sufficiently small
/// relative difference. In assumed-endpoint mode, only containment of the anchor mean in the candidate
/// interval is checked.
///
/// @param mean Stratum mean in `[0,1]`.
/// @param variance Estimator variance for @p mean.
/// @param anchorMean Converged mean at the high-fault anchor.
/// @param anchorVariance Estimator variance for @p anchorMean.
/// @param confidenceLevel Two-sided confidence level for uncertainty overlap.
/// @param convergenceThreshold Relative difference accepted as no substantial change.
/// @param anchorAssumed If true, matches only when this stratum's CI contains @p anchorMean.
/// @return True when the mean is within the configured anchor tolerance.
////////////////////////////////////////////////////////////
bool MeanMatchesAnchor(
    double mean,
    double variance,
    double anchorMean,
    double anchorVariance,
    double confidenceLevel,
    double convergenceThreshold,
    bool anchorAssumed = false);

////////////////////////////////////////////////////////////
/// @brief Finds the largest sampled fault count below the high endpoint that differs from anchor.
///
/// @param faultData Converged per-fault-count means and variances.
/// @param sampledFaultCounts Fault counts already simulated.
/// @param highFaultCount Upper search endpoint.
/// @param anchorMean Mean at the high-fault endpoint.
/// @param anchorVariance Estimator variance for @p anchorMean.
/// @param confidenceLevel Two-sided confidence level for uncertainty overlap.
/// @param convergenceThreshold Relative difference accepted as no substantial change.
/// @param anchorAssumed If true, matches only when the candidate's CI contains @p anchorMean.
/// @return `{true, faultCount}` when found; `{false, 0}` when none exists.
////////////////////////////////////////////////////////////
std::pair<bool, std::size_t> LargestNonMatchingFaultCountBelowHigh(
    const std::map<std::size_t, std::tuple<double, double>>& faultData,
    const std::set<std::size_t>& sampledFaultCounts,
    std::size_t highFaultCount,
    double anchorMean,
    double anchorVariance,
    double confidenceLevel,
    double convergenceThreshold,
    bool anchorAssumed = false);

////////////////////////////////////////////////////////////
/// @brief Finds the smallest sampled fault count below the high endpoint that matches anchor.
///
/// @param faultData Converged per-fault-count means and variances.
/// @param sampledFaultCounts Fault counts already simulated.
/// @param highFaultCount Upper search endpoint.
/// @param anchorMean Mean at the high-fault endpoint.
/// @param anchorVariance Estimator variance for @p anchorMean.
/// @param confidenceLevel Two-sided confidence level for uncertainty overlap.
/// @param convergenceThreshold Relative difference accepted as no substantial change.
/// @param anchorAssumed If true, matches only when the candidate's CI contains @p anchorMean.
/// @return `{true, faultCount}` when found; `{false, 0}` when none exists.
////////////////////////////////////////////////////////////
std::pair<bool, std::size_t> SmallestMatchingFaultCountBelowHigh(
    const std::map<std::size_t, std::tuple<double, double>>& faultData,
    const std::set<std::size_t>& sampledFaultCounts,
    std::size_t highFaultCount,
    double anchorMean,
    double anchorVariance,
    double confidenceLevel,
    double convergenceThreshold,
    bool anchorAssumed = false);

////////////////////////////////////////////////////////////
/// @brief Accumulates one trial into experiment statistics.
///
/// @param stats Statistics record updated in place.
/// @param trialWeight Importance weight for the trial.
/// @param trialExpectation Observable expectation recorded for the trial.
/// @param trialCountContribution Increment for @c ExperimentStats::totalNumTrials.
////////////////////////////////////////////////////////////
void AccumulateTrialStats(
    ExperimentStats& stats,
    double trialWeight,
    double trialExpectation,
    double trialCountContribution = 1.0);

////////////////////////////////////////////////////////////
/// @brief Appends imported trials and fills per-row probability buffers.
///
/// Each accepted trial contributes one row to the shared import-rejection population. Its stored
/// estimator values are retained, @p configurationAccepted receives true, and its reference and
/// target configuration log probabilities are calculated when @p hasRejectTargets is true.
/// Per-parameter all-identity log probabilities are reused across rows. The input batch is cleared
/// after its records are appended.
///
/// @param trialBatch Pending trials read from disk, cleared after processing.
/// @param hasRejectTargets Whether any target requires importance-ratio rejection.
/// @param rejectCount Number of rejection targets.
/// @param rejectTargets Noise parameters used as rejection targets.
/// @param referanceNoiseParameter Reference noise parameter at which trials were simulated.
/// @param localization Localization model for event log probabilities.
/// @param noise Noise model providing channel sampling distributions.
/// @param trialWeight Per-trial importance weights.
/// @param trialExpectation Per-trial observable expectations.
/// @param configurationAccepted Per-row accepted status; appended entries are true.
/// @param referenceEventLogProbabilities Per-trial reference event log probabilities.
/// @param targetEventLogProbabilitiesFlat Row-major `accepted row x rejectCount` target log
///        probabilities.
////////////////////////////////////////////////////////////
void AppendImportTrialBatch(
    std::vector<TrialData>& trialBatch,
    bool hasRejectTargets,
    std::size_t rejectCount,
    const std::vector<double>& rejectTargets,
    const double& referanceNoiseParameter,
    const LocalizationBase& localization,
    const Noise& noise,
    std::vector<double>& trialWeight,
    std::vector<double>& trialExpectation,
    std::vector<std::uint8_t>& configurationAccepted,
    std::vector<double>& referenceEventLogProbabilities,
    std::vector<double>& targetEventLogProbabilitiesFlat);

////////////////////////////////////////////////////////////
/// @brief Appends rejected configurations to the shared import-rejection row buffers.
///
/// A rejected configuration contributes a row with zero estimator weight and expectation,
/// @p configurationAccepted set to false, and the same reference/target configuration log
/// probabilities calculated for accepted rows. Keeping both kinds of row permits the retained
/// target population to estimate configuration acceptance rather than conditioning prematurely on
/// success. The input batch is cleared after its records are appended.
///
/// @param configurationBatch Pending rejected configurations, cleared after processing.
/// @param rejectCount Number of rejection targets.
/// @param rejectTargets Noise parameters used as rejection targets.
/// @param referanceNoiseParameter Reference noise parameter at which configurations were sampled.
/// @param localization Localization model for event log probabilities.
/// @param noise Noise model providing channel sampling distributions.
/// @param trialWeight Per-row trial weights; rejected rows receive zero.
/// @param trialExpectation Per-row expectations; rejected rows receive zero.
/// @param configurationAccepted Per-row accepted status; appended entries are false.
/// @param referenceEventLogProbabilities Per-row reference event log probabilities.
/// @param targetEventLogProbabilitiesFlat Row-major `row x rejectCount` target log probabilities.
////////////////////////////////////////////////////////////
void AppendImportRejectedConfigurationBatch(
    std::vector<RejectedTrialData>& configurationBatch,
    std::size_t rejectCount,
    const std::vector<double>& rejectTargets,
    const double& referanceNoiseParameter,
    const LocalizationBase& localization,
    const Noise& noise,
    std::vector<double>& trialWeight,
    std::vector<double>& trialExpectation,
    std::vector<std::uint8_t>& configurationAccepted,
    std::vector<double>& referenceEventLogProbabilities,
    std::vector<double>& targetEventLogProbabilitiesFlat);

////////////////////////////////////////////////////////////
/// @brief Computes per-target log importance-weight cutoffs for import rejection sampling.
///
/// Sorts the observed target/reference ratios and chooses the first ratio reaching the
/// requested fraction of their summed mass. This is an empirical cutoff, not a bound on
/// all possible configurations. Rows with either log probability equal to negative infinity
/// are skipped. Buffer dimensions and @p massCoverage are caller preconditions.
///
/// @param rowCount Total number of accepted and rejected configuration rows.
/// @param rejectCount Number of reject targets.
/// @param massCoverage Target cumulative mass in `(0,1]`.
/// @param referenceEventLogProbabilities Per-row reference configuration log probabilities.
/// @param targetEventLogProbabilitiesFlat Row-major `row x rejectCount` target log probabilities.
/// @return Per-target log cutoffs; non-finite entries mean no valid weights for that target.
////////////////////////////////////////////////////////////
std::vector<double> ComputeImportRejectionCutoffs(
    std::size_t rowCount,
    std::size_t rejectCount,
    double massCoverage,
    const std::vector<double>& referenceEventLogProbabilities,
    const std::vector<double>& targetEventLogProbabilitiesFlat);

////////////////////////////////////////////////////////////
/// @brief Applies import rejection to configuration rows and accumulates per-target statistics.
///
/// For each target, rows above the supplied log-ratio cutoff are discarded. Remaining rows
/// are retained with probability exp(logRatio - cutoff). Rows with either log probability
/// equal to negative infinity are skipped. Retained accepted rows contribute their stored estimator values;
/// retained rejected rows contribute only to the configuration-attempt count when
/// @p countConfigurationAttempts is true.
///
/// @param rowCount Total number of accepted and rejected configuration rows.
/// @param rejectCount Number of reject targets.
/// @param logImportRejectionCutoffs Per-target log cutoffs from ComputeImportRejectionCutoffs().
/// @param referenceEventLogProbabilities Per-row reference configuration log probabilities.
/// @param targetEventLogProbabilitiesFlat Row-major `row x rejectCount` target log probabilities.
/// @param trialWeight Per-row importance weights; rejected rows contain zero.
/// @param trialExpectation Per-row observable expectations; rejected rows contain zero.
/// @param configurationAccepted Per-row accepted or rejected status.
/// @param countConfigurationAttempts Whether retained rows contribute to the attempt-count slot.
/// @return Per-target sufficient statistics for collation.
////////////////////////////////////////////////////////////
std::vector<ExperimentStats> AccumulateImportRejectionStats(
    std::size_t rowCount,
    std::size_t rejectCount,
    const std::vector<double>& logImportRejectionCutoffs,
    const std::vector<double>& referenceEventLogProbabilities,
    const std::vector<double>& targetEventLogProbabilitiesFlat,
    const std::vector<double>& trialWeight,
    const std::vector<double>& trialExpectation,
    const std::vector<std::uint8_t>& configurationAccepted,
    bool countConfigurationAttempts);

////////////////////////////////////////////////////////////
/// @brief Appends an unsigned base-128 integer, least-significant group first.
///
/// @param payload Destination byte buffer, extended in place.
/// @param value Integer to encode.
////////////////////////////////////////////////////////////
void ExperimentHelpersAppendVarUint(std::vector<std::uint8_t>& payload, std::uint64_t value);

////////////////////////////////////////////////////////////
/// @brief Decodes a base-128 integer, rejecting truncation and overflow.
///
/// @param payload Source byte buffer.
/// @param offset Cursor advanced past the encoded integer.
/// @param fieldName Field description included in errors.
/// @return Decoded unsigned integer.
/// @throws std::runtime_error For malformed or truncated input.
////////////////////////////////////////////////////////////
std::uint64_t ExperimentHelpersReadVarUint(
    const std::vector<std::uint8_t>& payload,
    std::size_t& offset,
    const std::string& fieldName);

////////////////////////////////////////////////////////////
/// @brief Reads a base-128 count representable as size_t.
///
/// @param payload Source byte buffer.
/// @param offset Cursor advanced past the count.
/// @param fieldName Field description included in errors.
/// @return Decoded count.
/// @throws std::runtime_error For malformed input or an unrepresentable count.
////////////////////////////////////////////////////////////
std::size_t ExperimentHelpersReadSize(
    const std::vector<std::uint8_t>& payload,
    std::size_t& offset,
    const std::string& fieldName);

////////////////////////////////////////////////////////////
/// @brief Appends sorted schedule-index deltas and labels for one cycle side.
///
/// @param payload Destination byte buffer, extended in place.
/// @param cycleFaults Parallel schedule-index and label-index vectors; not modified.
/// @throws std::runtime_error If the vector lengths differ.
////////////////////////////////////////////////////////////
void ExperimentHelpersAppendCompactCycleFaults(
    std::vector<std::uint8_t>& payload,
    const std::pair<std::vector<std::size_t>, std::vector<std::uint16_t>>& cycleFaults);

////////////////////////////////////////////////////////////
/// @brief Appends sorted cycle deltas followed by before/after fault lists.
///
/// @param payload Destination byte buffer, extended in place.
/// @param faultConfiguration Configuration to encode without modifying its ordering.
/// @see WriteCompressedTrialDataBatch
////////////////////////////////////////////////////////////
void ExperimentHelpersAppendCompactFaultConfiguration(
    std::vector<std::uint8_t>& payload,
    const SampledFaultConfiguration& faultConfiguration);

////////////////////////////////////////////////////////////
/// @brief Decodes the fault list for one side of a cycle.
///
/// @param payload Source byte buffer.
/// @param offset Cursor advanced past the fault list.
/// @param materialize False validates without allocating the returned fault vectors.
/// @return Parallel schedule-index and label-index vectors.
/// @throws std::runtime_error For malformed counts, deltas, labels, or truncation.
////////////////////////////////////////////////////////////
std::pair<std::vector<std::size_t>, std::vector<std::uint16_t>> ExperimentHelpersReadCompactCycleFaults(
    const std::vector<std::uint8_t>& payload,
    std::size_t& offset,
    bool materialize = true);

////////////////////////////////////////////////////////////
/// @brief Decodes cycle deltas and both fault lists for one configuration.
///
/// @param payload Source byte buffer.
/// @param offset Cursor advanced past the configuration.
/// @param materialize False validates every field without constructing the returned map.
/// @return Reconstructed configuration keyed by cycle index.
/// @throws std::runtime_error For malformed input, overflow, or duplicate cycles.
////////////////////////////////////////////////////////////
SampledFaultConfiguration ExperimentHelpersReadCompactFaultConfiguration(
    const std::vector<std::uint8_t>& payload,
    std::size_t& offset,
    bool materialize = true);

////////////////////////////////////////////////////////////
/// @brief Appends a host uint64_t byte count and one Zstandard frame.
///
/// @param out Binary output stream positioned at the append location.
/// @param payload Complete uncompressed batch payload.
/// @throws std::runtime_error If compression or writing fails.
////////////////////////////////////////////////////////////
void ExperimentHelpersWriteCompressedPayload(std::ostream& out, const std::vector<std::uint8_t>& payload);

////////////////////////////////////////////////////////////
/// @brief Reads and validates one size-prefixed Zstandard frame.
///
/// @param in Binary input stream positioned at a size prefix.
/// @param payload Destination cleared before reading and filled with decoded bytes.
/// @return False if the initial peek reports EOF; true after decoding a complete frame.
/// @throws std::runtime_error For invalid sizes, a malformed frame, or decompression failure.
////////////////////////////////////////////////////////////
bool ExperimentHelpersReadCompressedPayload(std::istream& in, std::vector<std::uint8_t>& payload);

////////////////////////////////////////////////////////////
/// @brief Rejects bytes remaining after the expected payload has been decoded.
///
/// @param payload Decoded byte buffer.
/// @param offset Cursor expected to equal the payload size.
/// @throws std::runtime_error If the cursor is not at the payload end.
////////////////////////////////////////////////////////////
void ExperimentHelpersRequirePayloadEnd(const std::vector<std::uint8_t>& payload, const std::size_t offset);

////////////////////////////////////////////////////////////
/// @brief Appends a fixed-width value in host binary representation.
///
/// @tparam T Trivially copyable serialized value type.
/// @param payload Destination byte buffer, extended in place.
/// @param value Value whose object bytes are copied.
////////////////////////////////////////////////////////////
template <typename T>
void AppendPod(std::vector<std::uint8_t>& payload, const T& value) {
  const std::size_t oldSize = payload.size();
  payload.resize(oldSize + sizeof(T));
  std::memcpy(payload.data() + oldSize, &value, sizeof(T));
}

////////////////////////////////////////////////////////////
/// @brief Reads a fixed-width value in host binary representation.
///
/// @tparam T Trivially copyable serialized value type.
/// @param payload Source byte buffer.
/// @param offset Cursor advanced by sizeof(T).
/// @param fieldName Field description included in errors.
/// @return Decoded value.
/// @throws std::runtime_error If too few bytes remain.
////////////////////////////////////////////////////////////
template <typename T>
T ReadPod(const std::vector<std::uint8_t>& payload, std::size_t& offset, const std::string& fieldName) {
  if (payload.size() - std::min(offset, payload.size()) < sizeof(T)) {
    throw std::runtime_error("Compressed experiment data ends while reading " + std::string(fieldName) + ".");
  }
  T value;
  std::memcpy(&value, payload.data() + offset, sizeof(T));
  offset += sizeof(T);
  return value;
}
#endif  // EXPERIMENT_HELPERS_HPP
