////////////////////////////////////////////////////////////
/// @file ExperimentHelpers.hpp
/// @brief Internal helper routines used by Experiment implementation.
///
/// Collects trial persistence, fault-distribution and estimator utilities used
/// by experiments. Compressed record access, reference-point reuse and bootstrap
/// helpers share statistical conventions with collation and seeded replay.
/// Shared scaling metadata, bounded logistic objectives, and analytic derivatives
/// support constituent-specific fault-count fits without sharing observed fidelities.
/// Shape-information checks and constrained Gaussian sampling propagate uncertainty
/// without relaxing physical parameter bounds or treating failed diagnostics as precision.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef EXPERIMENT_HELPERS_HPP
#define EXPERIMENT_HELPERS_HPP

#include <Simulation/Utility/Utility.hpp>

#include <Eigen/Dense>
#include <alglib/ap.h>
#include <alglib/interpolation.h>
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
    /// @brief Sum of unweighted retained-trial expectations.
    ////////////////////////////////////////////////////////////
    double totalExpectationSum = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Accepted and rejected configuration attempts.
    ////////////////////////////////////////////////////////////
    double totalConfigurationAttempts = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Smallest retained-trial expectation; infinity when no trials are retained.
    ////////////////////////////////////////////////////////////
    double minimumTrialExpectation = std::numeric_limits<double>::infinity();

    ////////////////////////////////////////////////////////////
    /// @brief Largest retained-trial expectation; negative infinity when no trials are retained.
    ////////////////////////////////////////////////////////////
    double maximumTrialExpectation = -std::numeric_limits<double>::infinity();
};

////////////////////////////////////////////////////////////
/// @brief Numerical variance floor used only for observed-row fit and information weights.
///
/// Empirical variances and plotted observation intervals remain unchanged. Assumed
/// endpoints anchor the objective separately and contribute no empirical information.
////////////////////////////////////////////////////////////
inline constexpr double FitVarianceFloor = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Returns the common expectation when every retained trial has the same value.
///
/// This is an empirical constant-data assumption, including cancelling signed weights;
/// it does not assert that unsampled executions have the same expectation.
///
/// @param stats Retained-trial moments and expectation extrema.
/// @return Common finite expectation, or no value for empty or nonconstant data.
////////////////////////////////////////////////////////////
std::optional<double> GetConstantTrialExpectation(const ExperimentStats& stats);

////////////////////////////////////////////////////////////
/// @brief Computes NIS statistics, resolving constant retained observations before dividing by weights.
///
/// @param stats Retained-trial moments and expectation extrema.
/// @param confidenceLevel Requested confidence level in percent.
/// @return Mean, empirical variance, lower and upper confidence limits.
/// @throws std::runtime_error For a nonconstant sample with zero signed weight sum.
////////////////////////////////////////////////////////////
std::tuple<double, double, double, double> ComputeNISEstimators(const ExperimentStats& stats, double confidenceLevel);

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
/// @note Changes to moment definitions require rebuilding affected cumulative_stats.bin files
/// from compatible raw trials, then clearing imported statistics and dependent collation products.
/// A matching serialized layout alone does not establish that old statistics have the new meaning.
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
/// Writes the ten @c double members of @c ExperimentStats in declaration order using their host
/// binary representation. The destination is replaced rather than appended.
///
/// @param path Output binary file path.
/// @param data Experiment statistics to serialize.
////////////////////////////////////////////////////////////
void WriteExperimentStatsToFile(const std::filesystem::path& path, const ExperimentStats& data);

////////////////////////////////////////////////////////////
/// @brief Reads experiment statistics from a binary file.
///
/// Reads the ten host-representation @c double values written by
/// WriteExperimentStatsToFile(). Derived statistics must be regenerated when their layout changes.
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
/// @brief Identifies the current raw, cumulative, and rejected data for one stratum.
/// @param directory Reference trial directory.
/// @param backend Simulator identifier used to name stored trial files.
/// @param faultCount Stratum whose source files are inspected.
/// @return File presence, size, modification time, and cumulative-statistics bytes.
/// Cumulative bytes detect same-size updates on filesystems with coarse timestamps.
////////////////////////////////////////////////////////////
std::string GetTrialDataSourceState(
    const std::filesystem::path& directory,
    const std::string& backend,
    std::size_t faultCount);

////////////////////////////////////////////////////////////
/// @brief Writes stratified rejection sampling results to a binary file.
///
/// Replaces the destination with a host-representation @c size_t target count, then for
/// each target a representative @c double parameter and @c size_t stratum count. Each
/// stratum stores a @c size_t fault count followed by the ten @c double statistics in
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
/// @brief Validates the current stats record width in a stratified result file.
///
/// Files store ten double values per ExperimentStats record. Older derived files
/// must be regenerated from trial records rather than interpreted as current statistics.
///
/// @param filename Stratified rejection result file to inspect.
/// @return Current stats value count, `10`.
/// @throws std::runtime_error if the file does not match a supported layout.
////////////////////////////////////////////////////////////
std::size_t StratifiedResultsStatsValueCount(const std::filesystem::path& filename);

////////////////////////////////////////////////////////////
/// @brief Reads stratified rejection sampling results from a binary file.
///
/// Reads the layout written by WriteStratifiedRejectionResults(), quantizing target
/// parameters back to map keys. Duplicate keys replace earlier records.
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
/// @brief Estimates how expected fault count scales with channel infidelity.
///
/// Uses valid positive physical points with weights exp(-E[K]). Zero physical points
/// and zero expected counts are excluded. Positive-point distributions must sum to
/// one within 1e-8; they are not renormalized. This is fitting metadata only;
/// sharing the exponent does not share constituent observations.
///
/// @param projectedFaultDistributions Physical infidelities paired with complete P(k) distributions.
/// @return Weighted positive log-log exponent, or zero when the data do not establish one.
/// @throws std::runtime_error If a positive-point distribution is invalid or a physical
///         value is negative or nonfinite.
////////////////////////////////////////////////////////////
double GetFaultProbabilityScalingExponent(
    const std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>>& projectedFaultDistributions);

////////////////////////////////////////////////////////////
/// @brief Returns the maximum slope of a unit-scale normalized logistic transition.
///
/// The maximum normalized slope at scale C is h(G) / C.
///
/// @param steepness Finite logistic exponent G, strictly greater than one.
/// @return Positive peak-slope factor h(G).
/// @throws std::runtime_error When steepness is outside the supported domain.
////////////////////////////////////////////////////////////
double LogisticPeakSlope(double steepness);

////////////////////////////////////////////////////////////
/// @struct BoundedLogisticFitContext
/// @brief Inputs used by the shared bounded logistic optimizer.
///
/// Stores one constituent's observed rows, asymptotes, and the coupled width
/// and endpoint constraints. Each fit and bootstrap refit owns its context;
/// no direct-simulation reference or another constituent's data enters the objective.
////////////////////////////////////////////////////////////
struct BoundedLogisticFitContext {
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
    /// @brief Correctable-fault prefix removed before evaluating the logistic shape.
    ///
    /// The shift B can extend the ideal region beyond this prefix. Adaptive eligibility
    /// uses this prefix plus the structural lower bound of B, not its fitted value.
    ////////////////////////////////////////////////////////////
    std::size_t idealFaultCount = 0;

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
    /// @brief Multiplier of LogisticPeakSlope(G) in the minimum allowed scale C.
    ///
    /// Set to lambda * (m - 1) when shared bounds apply; zero disables this
    /// constraint. Calibration constants are shared across channels and codes.
    ////////////////////////////////////////////////////////////
    double minimumScaleFactor = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Maximum normalized transition amplitude allowed at the endpoint.
    ///
    /// Normalizes the remaining distance to asymptoteBottom by the full transition
    /// amplitude. This constrains the smooth tail; it does not pin its value exactly.
    ////////////////////////////////////////////////////////////
    double endpointExcessLimit = 1e-3;

    ////////////////////////////////////////////////////////////
    /// @brief Whether the endpoint constraint should be evaluated.
    ////////////////////////////////////////////////////////////
    bool enforceEndpoint = false;

    ////////////////////////////////////////////////////////////
    /// @brief Inclusive physical lower bounds for B, C, and G.
    ////////////////////////////////////////////////////////////
    Eigen::Vector3d lowerBounds = Eigen::Vector3d(0.0, 1e-6, 1.0);

    ////////////////////////////////////////////////////////////
    /// @brief Physical upper bounds; infinity denotes an inactive bound.
    ////////////////////////////////////////////////////////////
    Eigen::Vector3d upperBounds = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());

    ////////////////////////////////////////////////////////////
    /// @brief Gets the feasible interval for one coordinate conditional on the others.
    ///
    /// Includes coupled minimum-width and endpoint-tail constraints. A bracketed
    /// monotone solve handles the steepness restriction; bounds are never relaxed.
    ///
    /// @param parameter Coordinate index in B, C, G order.
    /// @param parameters Current feasible joint shape parameters.
    /// @return Inclusive lower and upper conditional bounds.
    /// @throws std::runtime_error For empty intervals or invalid parameters.
    ////////////////////////////////////////////////////////////
    std::pair<double, double> GetConditionalParameterBounds(
        std::size_t parameter, const Eigen::Vector3d& parameters) const;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Evaluates the objective and constraints, optionally with their shape derivatives.
    ///
    /// @param parameters Logistic parameters `{B, C, G}`.
    /// @param values Three objective/constraint values, in callback order.
    /// @param jacobian Optional three-by-three output matrix, with parameters in columns.
    /// @throws std::runtime_error For invalid parameters, inconsistent fit inputs,
    ///         or nonfinite derivatives.
    ////////////////////////////////////////////////////////////
    void Evaluate(
        const alglib::real_1d_array& parameters,
        alglib::real_1d_array& values,
        alglib::real_2d_array* jacobian) const;

    // Grants access to constituent fit inputs; the callback is documented below.
    friend void BoundedLogisticObjective(
        const alglib::real_1d_array& parameters,
        alglib::real_1d_array& values,
        void* context);

    // Grants access to constituent derivatives; the callback is documented below.
    friend void BoundedLogisticJacobian(
        const alglib::real_1d_array& parameters,
        alglib::real_1d_array& values,
        alglib::real_2d_array& jacobian,
        void* context);
};

////////////////////////////////////////////////////////////
/// @brief Fitted shape, endpoint statistics, and weighted observations for one logistic curve.
///
/// Keeps nominal fit success separate from covariance availability. Source rows can
/// constrain the nominal curve without supplying independent stochastic information;
/// an assumed endpoint anchors the curve but does not count as measured information.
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
    /// @brief Resolved estimator fidelity or the fixed 0.5 assumed endpoint.
    ////////////////////////////////////////////////////////////
    double endpointMean = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Estimator variance retained for a resolved right-asymptote observation.
    ////////////////////////////////////////////////////////////
    double endpointVariance = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Whether the endpoint is the fixed 0.5 assumption rather than a resolved estimator.
    ////////////////////////////////////////////////////////////
    bool endpointAnchorAssumed = false;

    ////////////////////////////////////////////////////////////
    /// @brief Number of source rows above the correctable prefix, excluding the extra left anchor.
    ///
    /// Includes zero-weight rows and an assumed endpoint row. This is neither the
    /// observed-stratum stopping count nor the number of informative sensitivity rows.
    ////////////////////////////////////////////////////////////
    std::size_t rowCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Whether fitting was performed and ALGLIB returned coefficients.
    ////////////////////////////////////////////////////////////
    bool succeeded = false;

    ////////////////////////////////////////////////////////////
    /// @brief Whether a usable shape-parameter covariance was obtained.
    ///
    /// Uses scaled information with a precision floor for weak directions. Invalid
    /// information still fails; a false value does not mean zero statistical uncertainty.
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
    /// @brief Observed-row information weights, using the same variance floor as the objective.
    ///
    /// Zero empirical variances use FitVarianceFloor without changing stored observations.
    /// Assumed endpoint rows contribute no empirical information.
    ////////////////////////////////////////////////////////////
    std::vector<double> informationWeights;

    ////////////////////////////////////////////////////////////
    /// @brief Shared physical bounds and constituent observations used by every fit consumer.
    ////////////////////////////////////////////////////////////
    BoundedLogisticFitContext context;

    ////////////////////////////////////////////////////////////
    /// @brief Number of distinct observed strata with non-negligible shape sensitivity.
    ///
    /// Counts only positive finite information weights and excludes assumed endpoints.
    /// This covariance diagnostic never requests additional adaptive samples.
    ////////////////////////////////////////////////////////////
    std::size_t informativeStrata = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Weighted gradient outer-product sum, without a diagonal ridge or regularization.
    ////////////////////////////////////////////////////////////
    Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
};

////////////////////////////////////////////////////////////
/// @brief Gets the fidelity sensitivity to B, C, and G at one stratum.
///
/// @param context Constituent asymptotes and ideal prefix.
/// @param faultCount Observed or candidate stratum.
/// @param parameters Shape vector in B, C, G order.
/// @return Analytic gradient, zero in the ideal region or a constant model.
////////////////////////////////////////////////////////////
Eigen::Vector3d GetLogisticGradient(
    const BoundedLogisticFitContext& context, std::size_t faultCount, const Eigen::Vector3d& parameters);

////////////////////////////////////////////////////////////
/// @brief Gets observed shape information without counting imposed anchors.
///
/// @param fit Nominal constituent fit with observed information weights.
/// @param informativeStrata Output count of distinct sensitive observed strata.
/// @return Weighted three-parameter information matrix, without regularization.
////////////////////////////////////////////////////////////
Eigen::Matrix3d GetFitInformation(const LogisticFitResult& fit, std::size_t& informativeStrata);

////////////////////////////////////////////////////////////
/// @brief Gets the structural shift imposed by correction order and fault-probability scaling.
///
/// The same lower bound defines the fitted ideal prefix and which observed strata
/// count toward the stopping minimum, not the first fault count executed. It does
/// not depend on fitted sensitivity or QuickSimulation.
///
/// @param correctableFaultCount Noise-aware correction guarantee, absent when unavailable.
/// @param scalingExponent Nonnegative exponent of fault probability versus channel infidelity.
/// @return Minimum shift beyond the correctable prefix; zero without a scaling deficit.
/// @throws std::runtime_error If the scaling exponent is negative or nonfinite.
////////////////////////////////////////////////////////////
double GetMinimumFitShift(std::optional<std::size_t> correctableFaultCount, double scalingExponent);

////////////////////////////////////////////////////////////
/// @brief Samples a joint Gaussian conditioned on all physical fit constraints.
///
/// Four truncated-normal chains retain covariance coupling. Box-only bounds use
/// covariance-aligned directions; coupled width/tail bounds use conditional coordinate
/// updates with ordered overrelaxation. Warm-up, split-chain agreement, batch-mean
/// effective sizes, and 0.5%/99.5% tail stability are checked before returning draws.
/// The retained-chain effective-size target is twice the requested output count;
/// output vectors are sampled without replacement and remain jointly aligned.
/// Work is bounded and draws are not guaranteed to be independent.
///
/// @param mean Nominal feasible B, C, G vector.
/// @param covariance Positive-definite unconstrained shape covariance.
/// @param context Shared box, width, and endpoint constraints.
/// @param minimumSampleCount Positive number of joint draws to return after diagnostics pass.
/// @param rng Caller-owned random stream.
/// @return Joint parameter draws; all retained draws satisfy the original constraints.
/// @throws std::runtime_error For invalid covariance, infeasibility, or failed diagnostics.
////////////////////////////////////////////////////////////
std::vector<std::array<double, 3>> SampleConstrainedFitParameters(
    const Eigen::Vector3d& mean,
    const Eigen::Matrix3d& covariance,
    const BoundedLogisticFitContext& context,
    std::size_t minimumSampleCount,
    std::mt19937& rng);

////////////////////////////////////////////////////////////
/// @brief Samples a bounded Gaussian in the model's actual parameter dimension.
///
/// Shares the existing four-chain, covariance-aligned sampler and convergence
/// diagnostics between two-parameter exponential and three-parameter logistic fits.
///
/// @param mean Nominal feasible parameter vector.
/// @param covariance Positive-definite shape covariance.
/// @param lowerBounds Inclusive box lower bounds.
/// @param upperBounds Inclusive box upper bounds.
/// @param boxOnly Whether all constraints are rectangular.
/// @param conditionalBounds Feasible coordinate interval at the current joint vector.
/// @param minimumSampleCount Number of paired draws to retain.
/// @param rng Caller-owned random stream.
/// @return Joint draws after the existing chain diagnostics pass.
/// @throws std::runtime_error For infeasibility or failed sampling diagnostics.
////////////////////////////////////////////////////////////
std::vector<Eigen::VectorXd> SampleBoundedFitParameters(
    const Eigen::VectorXd& mean,
    const Eigen::MatrixXd& covariance,
    const Eigen::VectorXd& lowerBounds,
    const Eigen::VectorXd& upperBounds,
    bool boxOnly,
    const std::function<std::pair<double, double>(std::size_t, const Eigen::VectorXd&)>& conditionalBounds,
    std::size_t minimumSampleCount,
    std::mt19937& rng);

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
/// @brief Evaluates weighted fault-data error and the shared nonlinear constraints.
///
/// Outputs are the data objective, minimumScaleFactor * h(G) / C, and normalized
/// endpoint excess. Both constraint outputs must be at most one. A zero scale
/// factor disables the width constraint. No physical-range order regression is used.
///
/// @param parameters Logistic shape parameters in the order {B, C, G}.
/// @param values Three output objective/constraint values, allocated by the caller.
/// @param context Pointer to the constituent's BoundedLogisticFitContext.
/// @throws std::runtime_error For invalid parameters or inconsistent fit inputs.
////////////////////////////////////////////////////////////
void BoundedLogisticObjective(
    const alglib::real_1d_array& parameters,
    alglib::real_1d_array& values,
    void* context);

////////////////////////////////////////////////////////////
/// @brief Evaluates the bounded logistic objective and its analytic Jacobian.
///
/// Rows are the weighted objective, coupled width constraint, and endpoint
/// constraint; columns are {B, C, G}. Inactive or clipped transitions have zero
/// derivatives. At a G=1 transition boundary the inactive-side convention is used.
///
/// @param parameters Logistic shape parameters.
/// @param values Three output objective/constraint values.
/// @param jacobian Output three-by-three derivative matrix, allocated by the caller.
/// @param context Pointer to the constituent's BoundedLogisticFitContext.
/// @throws std::runtime_error For invalid inputs or non-finite derivatives.
////////////////////////////////////////////////////////////
void BoundedLogisticJacobian(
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
/// @brief Inverts scaled shape information with a small precision floor for weak directions.
///
/// Eigenvalues below 1e-12 times the larger of one and the largest normalized eigenvalue
/// are raised to that floor. This numerical assumption gives broad finite uncertainty,
/// rather than discarding null directions. Materially negative information is rejected.
///
/// @param information Fisher/information matrix.
/// @param covariance Output covariance estimate when inversion succeeds.
/// @return True when valid information produces finite regularized covariance.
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
/// In ordinary mode, a physical estimate first passes when its CI half-width divided
/// by max(abs(mean), abs(1-mean)) meets the supplied positive tolerance. Otherwise,
/// pinned means with variance at or above VARIANCE_GIVE_UP_CEILING are noise-limited.
/// Interior means are noise-limited when estimator variance exceeds
/// one quarter of mean*(1-mean). These are stopping heuristics, not a guarantee that
/// variance increases at every larger fault count.
///
/// @param mean Estimated projector fidelity; signed-weight estimates may lie outside `[0,1]`.
/// @param variance Variance of the fidelity estimator, not the variance of individual trials.
/// @param idealLogicalSuccess Noise-free logical success for the circuit.
/// @param canonicalEndpointOnly Whether to classify only canonical max-k endpoints.
/// @param confidenceLevel Confidence percentage for ordinary precision classification.
/// @param convergenceThreshold Positive precision tolerance; zero retains heuristic-only classification.
/// @return Stratum classification code.
////////////////////////////////////////////////////////////
int ClassifyFaultStratum(
    double mean, double variance, double idealLogicalSuccess, bool canonicalEndpointOnly = false,
    double confidenceLevel = 99.0, double convergenceThreshold = 0.0);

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
/// expectation is retained, target weights are recalculated, @p configurationAccepted receives true, and its reference and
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
/// @param targetTrialWeightsFlat Row-major target normalized weights; rejected rows receive zero.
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
    std::vector<double>& targetEventLogProbabilitiesFlat,
    std::vector<double>& targetTrialWeightsFlat);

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
/// @param targetTrialWeightsFlat Row-major target normalized weights; rejected rows receive zero.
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
    std::vector<double>& targetEventLogProbabilitiesFlat,
    std::vector<double>& targetTrialWeightsFlat);

////////////////////////////////////////////////////////////
/// @brief Applies import rejection to configuration rows and accumulates per-target statistics.
///
/// Rows are retained with probability exp(logRatio - envelope). A violated envelope raises an error.
/// Rows with either log probability equal to negative infinity are skipped.
/// Retained accepted rows contribute target weights and saved reference-decoder expectations;
/// retained rejected rows contribute only to the configuration-attempt count when
/// @p countConfigurationAttempts is true.
///
/// @param rowCount Total number of accepted and rejected configuration rows.
/// @param rejectCount Number of reject targets.
/// @param logImportRejectionCutoffs Per-target unconditional log-ratio envelopes for the imported stratum.
/// @param referenceEventLogProbabilities Per-row reference configuration log probabilities.
/// @param targetTrialWeightsFlat Row-major target normalized weights; rejected rows receive zero.
/// @param targetEventLogProbabilitiesFlat Row-major `row x rejectCount` target log probabilities.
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
    const std::vector<double>& targetTrialWeightsFlat,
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
