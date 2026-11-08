////////////////////////////////////////////////////////////
/// @file ExperimentHelpers.hpp
/// @brief Internal helper routines used by Experiment implementation.
///
/// Collects trial persistence, fault-distribution and estimator utilities used
/// by experiments. Compressed record access and reference-point reuse share
/// statistical conventions with collation and seeded replay. Numerical fitting
/// models, derivatives and bounded sampling belong to FidelityFitting.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef EXPERIMENT_HELPERS_HPP
#define EXPERIMENT_HELPERS_HPP

#include <Simulation/Numerics/FidelityFitting.hpp>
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
/// @brief Computes run-cluster covariance of paired, unweighted component infidelity means.
///
/// Shared proposal groups preserve acceptance stopping and measurement dependencies.
/// Missing pairing, repeated seeds, weighted trials or mismatched means return no covariance.
///
/// @param componentDirectories Context identifiers mapped to their strength directories.
/// @param expectedMeans Collated infidelity means used to verify the raw records.
/// @param simulatorIdentifier Backend selecting the trial storage layout.
/// @param faultCount Sampled stratum; ignored for direct backends.
/// @return Context-pair covariance, or no value when the paired estimate is unavailable.
////////////////////////////////////////////////////////////
std::optional<std::map<std::pair<std::string, std::string>, double>> ReadSharedComponentCovariance(
    const std::map<std::string, std::filesystem::path>& componentDirectories,
    const std::map<std::string, double>& expectedMeans,
    const std::string& simulatorIdentifier,
    std::size_t faultCount = 0);

////////////////////////////////////////////////////////////
/// @brief Resolves the trial/statistics path beneath an experiment's strength directory.
///
/// Direct backends use Direct/; sampled-fault records use a fault-count filename prefix.
///
/// @param simulatorIdentifier Backend selecting sampled faults or direct channels.
/// @param faultCount Sampled stratum, ignored for direct backends.
/// @param suffix Trial, rejection, statistics or proposal-group filename.
/// @return Relative backend-specific file path.
////////////////////////////////////////////////////////////
std::filesystem::path TrialStorageFile(
    const std::string& simulatorIdentifier,
    std::size_t faultCount,
    const std::string& suffix);

class LocalizationBase;
class Noise;

////////////////////////////////////////////////////////////
/// @brief Accumulated moments and counts used by simulation batches and imported results.
///
/// Moments are stored as sums so independent batches can be combined before normalization.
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
    /// @brief Smallest retained-trial expectation; the largest finite double until one is recorded.
    ////////////////////////////////////////////////////////////
    double minimumTrialExpectation = std::numeric_limits<double>::max();

    ////////////////////////////////////////////////////////////
    /// @brief Largest retained-trial expectation; the lowest finite double until one is recorded.
    ////////////////////////////////////////////////////////////
    double maximumTrialExpectation = std::numeric_limits<double>::lowest();
};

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
/// @brief Checksums bytes from the current stream position to EOF using FNV-1a.
///
/// This detects accidental changes and provides no protection against adversarial collisions or tampering.
///
/// @param input Stream whose remaining bytes are consumed.
/// @return Noncryptographic checksum of the consumed bytes.
/// @throws std::runtime_error If reading fails before EOF.
////////////////////////////////////////////////////////////
std::uint64_t CalculateImportCacheChecksum(std::istream& input);

////////////////////////////////////////////////////////////
/// @brief Reads a complete import-cache entry with exact request membership.
///
/// Metadata must contain the full request identity and an unsigned payload checksum.
/// Missing, malformed, incomplete, checksum-mismatched or differently
/// identified entries are cache misses. Filesystem/open/read failures propagate.
/// Payload sizes and counts are bounded by the requested key sets before parsing.
///
/// @param directory Immutable published entry containing identity.json and results.bin.
/// @param expectedIdentity Full serialized request and source identity, compared in addition to its hash.
/// @param targetLanes Exact required outer keys.
/// @param faultCounts Exact required inner keys for every target.
/// @return Validated statistics, or std::nullopt for an unusable derived entry.
/// @throws std::runtime_error On operational stream failures.
/// @throws std::filesystem::filesystem_error On filesystem access failures.
////////////////////////////////////////////////////////////
std::optional<std::map<std::int64_t, std::map<std::size_t, ExperimentStats>>> ReadMatchingImportCache(
    const std::filesystem::path& directory,
    const std::string& expectedIdentity,
    const std::set<std::int64_t>& targetLanes,
    const std::set<std::size_t>& faultCounts);

////////////////////////////////////////////////////////////
/// @brief Publishes a complete import-cache directory atomically.
///
/// Uses the existing stratified serializer, verifies the written payload, then
/// renames a unique sibling staging directory. A valid same-identity entry wins;
/// conflicting identities are never replaced. Unusable same-identity/incomplete
/// entries are moved to unique preserved siblings before publication. Staging
/// and displaced evidence are retained on failure.
///
/// @param directory Destination entry, on the same filesystem as its staging sibling.
/// @param identity Full serialized request/source identity.
/// @param results Target-lane and fault-count keyed statistics to persist.
/// @throws std::runtime_error On write/validation failure or an identity conflict.
/// @throws std::filesystem::filesystem_error On filesystem publication failures.
////////////////////////////////////////////////////////////
void WriteImportCache(
    const std::filesystem::path& directory,
    const std::string& identity,
    const std::map<std::int64_t, std::map<std::size_t, ExperimentStats>>& results);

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
/// binary representation. Replaces the destination's contents.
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
/// @return Canonical source directory, file presence, size, modification time and content checksums.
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
/// Files store ten double values per ExperimentStats record. Files with another record width
/// must be regenerated from trial records.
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
/// @brief Computes the unweighted fidelity of accepted trials represented by sufficient statistics.
///
/// Uses the expectation sum and accepted-trial count; importance weights and rejected attempts are excluded.
/// This describes the sampled trajectories and need not equal a signed channel estimator. A mean within 1e-12 of
/// [0, 1] is floating-point rounding of exact trial fidelities, for example every trial of a state the noise cannot
/// change, and is clamped into the range.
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
/// one quarter of mean*(1-mean). These stopping heuristics provide no guarantee that
/// variance increases at every larger fault count.
///
/// @param mean Estimated projector fidelity; signed-weight estimates may lie outside `[0,1]`.
/// @param variance Variance of the fidelity estimator after averaging trials.
/// @param idealLogicalSuccess Noise-free logical success for the circuit.
/// @param canonicalEndpointOnly Whether to classify only canonical max-k endpoints.
/// @param confidenceLevel Confidence percentage for ordinary precision classification.
/// @param convergenceThreshold Positive precision tolerance; zero retains heuristic-only classification.
/// @return Stratum classification code.
////////////////////////////////////////////////////////////
int ClassifyFaultStratum(
    double mean,
    double variance,
    double idealLogicalSuccess,
    bool canonicalEndpointOnly = false,
    double confidenceLevel = 99.0,
    double convergenceThreshold = 0.0);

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
/// expectation is retained, target weights are recalculated, @p configurationAccepted receives true, and its
/// reference and target configuration log probabilities are calculated when @p hasRejectTargets is true.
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
/// target population to estimate configuration acceptance before conditioning on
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
/// @param cycleFaults Parallel schedule-index and label-index vectors, read-only.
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
