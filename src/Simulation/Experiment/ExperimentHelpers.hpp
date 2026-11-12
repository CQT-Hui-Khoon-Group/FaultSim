////////////////////////////////////////////////////////////
/// @file ExperimentHelpers.hpp
/// @brief Trial storage, statistics and adaptive-search helpers shared by experiments, collation and replay.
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
#include <memory>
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

class LocalizationBase;
class Noise;

////////////////////////////////////////////////////////////
/// @brief Computes run-cluster covariance of paired, unweighted component infidelity means.
///
/// Shared proposal groups preserve acceptance stopping and measurement dependencies.
/// Only the committed part of each stored file is read (GetCommittedStoredTrialLengths()). Missing pairing, repeated
/// seeds, weighted trials, mismatched means, and proposal-group or trial files that cannot be read or decoded return
/// no covariance; a committed trial or rejected-configuration frame that fails to decode, or a committed
/// proposal-group line that fails to parse, also discards that stratum's statistics file
/// (DiscardDamagedStratumStatistics()).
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
/// Direct backends use Direct/; sampled-fault records use a fault-count filename prefix. StabilizerState stores
/// stratum k as `<k>_data.bin.zst`, `<k>_rejected_configurations.bin.zst`, `<k>_proposal_groups.jsonl` and
/// `<k>_cumulative_stats.bin`; every other backend stores `Direct/trials_<suffix>` and `Direct/cumulative_stats.bin`.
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

////////////////////////////////////////////////////////////
/// @brief Name of the lock file a writing run holds inside an experiment folder.
////////////////////////////////////////////////////////////
inline constexpr const char* EXPERIMENT_WRITE_LOCK_FILENAME = ".write.lock";

////////////////////////////////////////////////////////////
/// @class ExperimentFolderWriteLock
/// @brief Exclusive advisory lock on one experiment folder, held while a run appends trials there.
///
/// Opens EXPERIMENT_WRITE_LOCK_FILENAME in the folder and locks it with @c flock, exclusive and without waiting
/// (@c LOCK_EX and @c LOCK_NB; macOS and Linux). The lock belongs to the open file, so the operating system releases
/// it when the descriptor is closed: on destruction, or when the process ends for any reason. On a file system without
/// file locks the folder is used unlocked, with a one-line note in verbose mode.
////////////////////////////////////////////////////////////
class ExperimentFolderWriteLock {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Opens the folder's lock file and takes the exclusive lock without waiting.
    ///
    /// @param experimentFolder Existing experiment folder.
    /// @throws std::runtime_error If another process holds the lock, or the lock file cannot be opened or locked.
    ////////////////////////////////////////////////////////////
    explicit ExperimentFolderWriteLock(const std::filesystem::path& experimentFolder);

    ////////////////////////////////////////////////////////////
    /// @brief Closes the lock file, which releases the lock.
    ////////////////////////////////////////////////////////////
    ~ExperimentFolderWriteLock();

    ////////////////////////////////////////////////////////////
    /// @brief Disallows copying: a copy would close the same descriptor twice.
    ///
    /// @param other Lock that must not be copied.
    ////////////////////////////////////////////////////////////
    ExperimentFolderWriteLock(const ExperimentFolderWriteLock& other) = delete;

    ////////////////////////////////////////////////////////////
    /// @brief Disallows assignment: it would close the same descriptor twice.
    ///
    /// @param other Lock that must not be copied.
    ////////////////////////////////////////////////////////////
    ExperimentFolderWriteLock& operator=(const ExperimentFolderWriteLock& other) = delete;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Open descriptor of the lock file.
    ////////////////////////////////////////////////////////////
    int fileDescriptor = -1;
};

////////////////////////////////////////////////////////////
/// @brief Returns this process's write lock on an experiment folder, taking it when no experiment here holds it.
///
/// Experiments in one process share one lock per folder: the folder stays locked until the last of them releases its
/// handle. Creates the folder when missing.
///
/// @param experimentFolder Experiment folder under @c DATA_PATH.
/// @return Shared handle to the held lock.
/// @throws std::runtime_error If another process holds the lock, or the lock file cannot be opened or locked.
/// @throws std::filesystem::filesystem_error If the folder cannot be created or resolved.
////////////////////////////////////////////////////////////
std::shared_ptr<ExperimentFolderWriteLock> AcquireExperimentFolderWriteLock(
    const std::filesystem::path& experimentFolder);

////////////////////////////////////////////////////////////
/// @brief Deletes every stored trial and record of an experiment folder except its write lock.
///
/// Removes every strength folder (trial, rejected-configuration, proposal-group, record-index and statistics files)
/// and the ReplaySetup folder; EXPERIMENT_WRITE_LOCK_FILENAME stays, so the caller keeps its lock. A one-line note is
/// printed in verbose mode. The caller must hold the folder's write lock.
///
/// @param experimentFolder Experiment folder whose stored data no longer matches the run.
/// @throws std::filesystem::filesystem_error If an entry cannot be removed.
////////////////////////////////////////////////////////////
void ClearStoredExperimentRecords(const std::filesystem::path& experimentFolder);

////////////////////////////////////////////////////////////
/// @brief Deletes one stratum's stored files so the stratum starts fresh.
///
/// Removes its trial, rejected-configuration, proposal-group and cumulative statistics files and the record indexes
/// of the trial and rejected-configuration files. A one-line note is printed in verbose mode. The caller must hold
/// the folder's write lock.
///
/// @param directory Strength directory holding the stratum.
/// @param backend Simulator identifier used to name stored trial files.
/// @param faultCount Stratum to delete; ignored for direct backends.
/// @throws std::filesystem::filesystem_error If a file cannot be removed.
////////////////////////////////////////////////////////////
void RemoveStoredStratum(const std::filesystem::path& directory, const std::string& backend, std::size_t faultCount);

////////////////////////////////////////////////////////////
/// @brief Number of double fields of ExperimentStats, which is the width of a statistics record in its binary files.
////////////////////////////////////////////////////////////
inline constexpr std::size_t EXPERIMENT_STATS_VALUE_COUNT = 10;

////////////////////////////////////////////////////////////
/// @struct ExperimentStats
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

    ////////////////////////////////////////////////////////////
    /// @brief Compares every member exactly.
    ///
    /// @param other Statistics to compare with.
    /// @return Whether all members are equal.
    ////////////////////////////////////////////////////////////
    bool operator==(const ExperimentStats& other) const = default;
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
/// @brief Checksums bytes from the current stream position to the end of the stream with the 64-bit FNV-1a
///        (Fowler-Noll-Vo) hash, HashFnv1a64().
///
/// This detects accidental changes and provides no protection against adversarial collisions or tampering.
///
/// @param input Stream whose remaining bytes are consumed.
/// @return Noncryptographic checksum of the consumed bytes.
/// @throws std::runtime_error If reading fails before the end of the stream.
////////////////////////////////////////////////////////////
std::uint64_t CalculateImportCacheChecksum(std::istream& input);

////////////////////////////////////////////////////////////
/// @brief Reads a complete import-cache entry with exact request membership.
///
/// Metadata must contain the full request identity and an unsigned payload checksum.
/// Missing, unreadable, malformed, incomplete, checksum-mismatched or differently
/// identified entries are cache misses, which Experiment::Import() recomputes and WriteImportCache() replaces.
/// Payload sizes and counts are bounded by the requested key sets before parsing.
///
/// @param directory Immutable published entry containing identity.json and results.bin.
/// @param expectedIdentity Full serialized request and source identity, compared in addition to its hash.
/// @param targetLanes Exact required outer keys.
/// @param faultCounts Exact required inner keys for every target.
/// @return Validated statistics, or std::nullopt for an unusable derived entry.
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
/// renames a unique sibling staging directory. A valid same-identity entry wins and the staging directory is removed;
/// any other entry at @p directory (unusable, or recorded for a different identity) is deleted and replaced. The
/// staging directory is also removed when writing, validation or publication throws.
///
/// @param directory Destination entry, on the same filesystem as its staging sibling.
/// @param identity Full serialized request/source identity.
/// @param results Target-lane and fault-count keyed statistics to persist.
/// @throws std::runtime_error If writing or validating the entry fails, or the targets of @p results differ in strata.
/// @throws std::filesystem::filesystem_error If publishing the entry on the filesystem fails.
////////////////////////////////////////////////////////////
void WriteImportCache(
    const std::filesystem::path& directory,
    const std::string& identity,
    const std::map<std::int64_t, std::map<std::size_t, ExperimentStats>>& results);

////////////////////////////////////////////////////////////
/// @brief Computes normalized importance sampling (NIS) statistics, resolving constant retained observations before
///        dividing by weights.
///
/// @param stats Retained-trial moments and expectation extrema.
/// @param confidenceLevel Requested confidence level in percent.
/// @return Mean, empirical variance, lower and upper confidence limits.
/// @throws std::runtime_error If a nonconstant sample has a zero signed weight sum.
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
/// @throws std::runtime_error If compact serialization, compression, or stream output fails.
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
/// @return True when one complete batch was read; false when the initial stream peek reports the end of the stream.
/// @throws std::runtime_error If the data are truncated, invalid, or malformed.
/// @throws std::invalid_argument If @p selected is not sorted and unique or holds an index past the batch.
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
/// @throws std::runtime_error If compact serialization, compression, or stream output fails.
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
/// @return True when one complete batch was read; false when the initial stream peek reports the end of the stream.
/// @throws std::runtime_error If the data are truncated, invalid, or malformed.
/// @throws std::invalid_argument If @p selected is not sorted and unique or holds an index past the batch.
////////////////////////////////////////////////////////////
bool ReadCompressedRejectedConfigurationBatch(
    std::istream& in,
    std::vector<RejectedTrialData>& configurations,
    const std::vector<std::size_t>* selected = nullptr,
    std::size_t* recordCount = nullptr);

////////////////////////////////////////////////////////////
/// @brief Byte length of the complete size-prefixed frames at the start of a trial or rejected-configuration file.
///
/// Follows the frame-size prefixes with seeks only, without decompressing, within the first @p limit bytes. The walk
/// stops at the first prefix that is cut short, is zero, or declares a frame reaching past the end of the file or past
/// @p limit; the readers reject that frame, so nothing from it onward can be read.
///
/// @param file File in the layout of WriteCompressedTrialDataBatch(); a missing file holds no frames.
/// @param limit Number of leading bytes examined; the whole file by default.
/// @return Length of the complete-frame prefix within the examined bytes; zero for a missing file.
/// @throws std::runtime_error If the file exists but cannot be opened or read.
////////////////////////////////////////////////////////////
std::uintmax_t GetCompleteCompressedFrameLength(
    const std::filesystem::path& file,
    std::uintmax_t limit = std::numeric_limits<std::uintmax_t>::max());

////////////////////////////////////////////////////////////
/// @brief Byte length of the newline-terminated lines at the start of a text file.
///
/// @param file Line-delimited file, such as a proposal-group file; a missing file holds no lines.
/// @param limit Number of leading bytes examined; the whole file by default.
/// @return Offset just past the last newline within the examined bytes; zero when there is none.
/// @throws std::runtime_error If the file exists but cannot be opened or read.
////////////////////////////////////////////////////////////
std::uintmax_t GetCompleteLineLength(
    const std::filesystem::path& file,
    std::uintmax_t limit = std::numeric_limits<std::uintmax_t>::max());

////////////////////////////////////////////////////////////
/// @struct StoredTrialLengths
/// @brief Committed byte lengths of one stratum's stored files, recorded in its statistics file.
///
/// Experiment::Export() appends a batch to the files and then replaces the statistics file, so bytes past these lengths
/// belong to a batch that was never committed; every reader ignores them.
////////////////////////////////////////////////////////////
struct StoredTrialLengths {
    ////////////////////////////////////////////////////////////
    /// @brief Committed bytes of the accepted-trial file.
    ////////////////////////////////////////////////////////////
    std::uint64_t trialBytes = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Committed bytes of the rejected-configuration file.
    ////////////////////////////////////////////////////////////
    std::uint64_t rejectedBytes = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Committed bytes of the proposal-group file.
    ////////////////////////////////////////////////////////////
    std::uint64_t proposalBytes = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Compares the three lengths.
    ///
    /// @param other Lengths to compare with.
    /// @return Whether all lengths are equal.
    ////////////////////////////////////////////////////////////
    bool operator==(const StoredTrialLengths& other) const = default;
};

////////////////////////////////////////////////////////////
/// @brief Names the stratum file that sits beside a stratum's statistics file.
///
/// Inverts TrialStorageFile(): `<k>_cumulative_stats.bin` pairs with `<k>_<suffix>`, and
/// `Direct/cumulative_stats.bin` with `Direct/trials_<suffix>`.
///
/// @param statisticsFile Statistics file of a stratum.
/// @param suffix Trial, rejection or proposal-group filename suffix.
/// @return The sibling file, or an empty path when @p statisticsFile is not named as a stratum statistics file.
////////////////////////////////////////////////////////////
std::filesystem::path GetStratumFileBesideStatistics(
    const std::filesystem::path& statisticsFile,
    const std::string& suffix);

////////////////////////////////////////////////////////////
/// @brief Byte lengths of the complete records in one stratum's trial, rejected-configuration and proposal-group files.
///
/// Frames are measured with GetCompleteCompressedFrameLength() and proposal lines with GetCompleteLineLength(); a
/// missing file has length zero.
///
/// @param directory Strength directory holding the stratum.
/// @param backend Simulator identifier used to name stored trial files.
/// @param faultCount Stratum; ignored for direct backends.
/// @return Complete-record lengths.
/// @throws std::runtime_error If a file exists but cannot be read.
////////////////////////////////////////////////////////////
StoredTrialLengths GetCompleteStoredTrialLengths(
    const std::filesystem::path& directory,
    const std::string& backend,
    std::size_t faultCount);

////////////////////////////////////////////////////////////
/// @brief Names the statistics file of the stratum a stored trial, rejected-configuration or proposal-group file
///        belongs to.
///
/// Inverts TrialStorageFile(): `<k>_<suffix>` pairs with `<k>_cumulative_stats.bin`, and `Direct/trials_<suffix>` with
/// `Direct/cumulative_stats.bin`.
///
/// @param stratumFile Stored file of a stratum.
/// @return The statistics file, or an empty path when @p stratumFile is not named as a stratum file.
////////////////////////////////////////////////////////////
std::filesystem::path GetStatisticsFileBesideStratumFile(const std::filesystem::path& stratumFile);

////////////////////////////////////////////////////////////
/// @brief Byte lengths of the committed part of one stratum's stored files.
///
/// Uses the lengths recorded in the stratum's statistics file when that file can be read, and the complete-record
/// lengths (GetCompleteStoredTrialLengths()) otherwise.
///
/// @param directory Strength directory holding the stratum.
/// @param backend Simulator identifier used to name stored trial files.
/// @param faultCount Stratum; ignored for direct backends.
/// @return Committed lengths.
/// @throws std::runtime_error If the statistics file is unusable and a stratum file exists but cannot be read.
////////////////////////////////////////////////////////////
StoredTrialLengths GetCommittedStoredTrialLengths(
    const std::filesystem::path& directory,
    const std::string& backend,
    std::size_t faultCount);

////////////////////////////////////////////////////////////
/// @brief Byte lengths of the committed part of the stored files beside a stratum's statistics file.
///
/// Uses the lengths recorded in @p statisticsFile when it can be read, and otherwise the complete-record lengths of the
/// sibling files (GetStratumFileBesideStatistics()).
///
/// @param statisticsFile Statistics file of a stratum; it need not exist.
/// @return Committed lengths.
/// @throws std::runtime_error If the statistics file is unusable and a stratum file exists but cannot be read.
////////////////////////////////////////////////////////////
StoredTrialLengths GetCommittedStoredTrialLengths(const std::filesystem::path& statisticsFile);

////////////////////////////////////////////////////////////
/// @brief Deletes the statistics file of a stratum whose committed records a reader could not decode.
///
/// Readers (Experiment::Import(), ReadSharedComponentCovariance(), circuit-diagram record selection) call this when a
/// frame inside the committed part fails to decode, or a committed proposal-group line fails to parse. Without the
/// statistics file, the next LoadStoredStratum() decodes and parses the records, finds the damage and reports the
/// stratum damaged, so the next Experiment::Export() deletes and restarts it. Readers do this without the folder's
/// write lock: at worst it makes the next load rebuild the statistics from the stored records. Removal errors are
/// ignored.
///
/// @param statisticsFile Statistics file of the damaged stratum; an empty path does nothing.
////////////////////////////////////////////////////////////
void DiscardDamagedStratumStatistics(const std::filesystem::path& statisticsFile);

////////////////////////////////////////////////////////////
/// @brief Reads the frames of one stored-trial file that lie within its committed length.
///
/// @tparam Record @c TrialData for an accepted-trial file or @c RejectedTrialData for a rejected-configuration file.
/// @param file File to read; it may be missing only when @p committedBytes is zero.
/// @param committedBytes Committed length of @p file.
/// @param consume Called with each decoded batch, in file order.
/// @throws std::runtime_error If the file cannot be read, a frame cannot be decoded, or the frames do not end exactly
///         at @p committedBytes.
////////////////////////////////////////////////////////////
template <typename Record>
void ReadCommittedFrames(
    const std::filesystem::path& file,
    std::uint64_t committedBytes,
    const std::function<void(std::vector<Record>&)>& consume);

////////////////////////////////////////////////////////////
/// @brief Reads the proposal groups of one proposal-group file that lie within its committed length.
///
/// Each committed line is one run's ordered proposals, each mapping a circuit context to its seed.
///
/// @param file Proposal-group file; it may be missing only when @p committedBytes is zero.
/// @param committedBytes Committed length of @p file.
/// @return Proposal groups in file order.
/// @throws std::runtime_error If the file holds fewer than @p committedBytes bytes or a committed line does not parse
///         as a proposal group.
////////////////////////////////////////////////////////////
std::vector<std::vector<std::map<std::string, std::uint64_t>>> ReadCommittedProposalGroups(
    const std::filesystem::path& file,
    std::uint64_t committedBytes);

////////////////////////////////////////////////////////////
/// @brief Cuts one stratum's stored files back to their committed lengths before an append.
///
/// Bytes past the committed lengths belong to a batch whose statistics were never written. A note is printed in
/// verbose mode when bytes are removed. The caller must hold the folder's write lock.
///
/// @param directory Strength directory holding the stratum.
/// @param backend Simulator identifier used to name stored trial files.
/// @param faultCount Stratum; ignored for direct backends.
/// @param committedLengths Lengths the stratum's statistics count.
/// @return False when a file is shorter than its committed length, so the stratum must start fresh; true otherwise.
/// @throws std::filesystem::filesystem_error If a file cannot be truncated.
////////////////////////////////////////////////////////////
bool TrimStoredStratum(
    const std::filesystem::path& directory,
    const std::string& backend,
    std::size_t faultCount,
    const StoredTrialLengths& committedLengths);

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
/// @brief Writes a stratum's statistics file, which commits the stratum's stored files at their current lengths.
///
/// Writes the ten @c double members of @c ExperimentStats in declaration order, then the current byte lengths of the
/// stratum's trial, rejected-configuration and proposal-group files as a StoredTrialLengths record, all in host binary
/// representation. The stratum files are found beside @p path (GetStratumFileBesideStatistics()); missing files, and
/// every file of a path not named as a stratum statistics file, count as zero bytes. Replaces the destination
/// atomically (WriteFileAtomically()), so one write commits a whole batch.
///
/// @param path Output binary file path; its folder is created when missing.
/// @param data Experiment statistics to serialize.
/// @throws std::runtime_error If the temporary file cannot be created, written or closed.
/// @throws std::filesystem::filesystem_error If a stratum file cannot be measured, the folder cannot be created or the
///         rename fails.
////////////////////////////////////////////////////////////
void WriteExperimentStatsToFile(const std::filesystem::path& path, const ExperimentStats& data);

////////////////////////////////////////////////////////////
/// @brief Reads a stratum's statistics file.
///
/// Reads the layout written by WriteExperimentStatsToFile(). Derived statistics must be regenerated when their layout
/// changes.
///
/// @param path Input binary file path.
/// @param committedLengths When non-null, receives the committed lengths recorded with the statistics.
/// @return Deserialized experiment statistics.
/// @throws std::runtime_error If opening or reading fails or the file does not hold exactly that layout.
////////////////////////////////////////////////////////////
ExperimentStats ReadExperimentStatsFromFile(
    const std::filesystem::path& path,
    StoredTrialLengths* committedLengths = nullptr);

////////////////////////////////////////////////////////////
/// @brief Rebuilds one stratum's cumulative statistics from its stored trial and rejected-configuration files.
///
/// Uses the accumulation of Experiment::Import() when stored statistics are unusable: each accepted trial adds one
/// trial, and one configuration attempt when @p tracksConfigurationAcceptance holds; each rejected configuration adds
/// one attempt. Only the first @p lengths bytes of each file are read (ReadCommittedFrames()).
///
/// @param trialFile Accepted-trial file of the stratum.
/// @param rejectedFile Rejected-configuration file of the stratum; read only when @p tracksConfigurationAcceptance.
/// @param lengths Bytes of each file to read; the proposal-group length is not used.
/// @param tracksConfigurationAcceptance Whether the encoding stores rejected configurations.
/// @return Statistics of every stored record within @p lengths.
/// @throws std::runtime_error If a needed file cannot be read, or its frames cannot be decoded or do not end at the
///         given length.
////////////////////////////////////////////////////////////
ExperimentStats RebuildExperimentStatsFromTrialFiles(
    const std::filesystem::path& trialFile,
    const std::filesystem::path& rejectedFile,
    const StoredTrialLengths& lengths,
    bool tracksConfigurationAcceptance);

////////////////////////////////////////////////////////////
/// @struct StoredStratum
/// @brief One stratum's statistics and the committed lengths of its stored files, as loaded by LoadStoredStratum().
////////////////////////////////////////////////////////////
struct StoredStratum {
    ////////////////////////////////////////////////////////////
    /// @brief Statistics of the committed records; empty for a damaged stratum.
    ////////////////////////////////////////////////////////////
    ExperimentStats stats;

    ////////////////////////////////////////////////////////////
    /// @brief Committed lengths the statistics count; zero for a damaged stratum.
    ////////////////////////////////////////////////////////////
    StoredTrialLengths committedLengths;

    ////////////////////////////////////////////////////////////
    /// @brief Whether the stored files cannot be read or decoded, or do not hold their committed lengths.
    ////////////////////////////////////////////////////////////
    bool damaged = false;

    ////////////////////////////////////////////////////////////
    /// @brief Whether the stratum holds statistics worth carrying: it is not damaged and counts trials or attempts.
    ///
    /// @return Whether the statistics record trials or configuration attempts of an undamaged stratum.
    ////////////////////////////////////////////////////////////
    bool CountsRecords() const {
      return !damaged && (stats.totalNumTrials > 0.0 || stats.totalConfigurationAttempts > 0.0);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Compares statistics, committed lengths and the damaged flag.
    ///
    /// @param other Loaded stratum to compare with.
    /// @return Whether both describe the same committed state.
    ////////////////////////////////////////////////////////////
    bool operator==(const StoredStratum& other) const = default;
};

////////////////////////////////////////////////////////////
/// @brief Loads one stratum's statistics together with the committed lengths of its stored files.
///
/// A readable statistics file supplies both; its committed lengths must end on complete records of files at least
/// that long. A missing or unreadable statistics file is replaced by the stored records themselves: the complete
/// frames are decoded (RebuildExperimentStatsFromTrialFiles()), the complete proposal-group lines are parsed
/// (ReadCommittedProposalGroups()), and their lengths become the committed lengths, with a note in verbose mode when
/// an unreadable statistics file is rebuilt. A stratum that fails either way is reported damaged.
///
/// @param directory Strength directory holding the stratum.
/// @param backend Simulator identifier used to name stored trial files.
/// @param faultCount Stratum; ignored for direct backends.
/// @param tracksConfigurationAcceptance Whether the encoding stores rejected configurations.
/// @return Loaded statistics and committed lengths, or a damaged stratum.
////////////////////////////////////////////////////////////
StoredStratum LoadStoredStratum(
    const std::filesystem::path& directory,
    const std::string& backend,
    std::size_t faultCount,
    bool tracksConfigurationAcceptance);

////////////////////////////////////////////////////////////
/// @brief Sums a vector of experiment statistics elementwise.
///
/// @param stats Statistics records to add.
/// @return Elementwise sum of all supplied records.
////////////////////////////////////////////////////////////
ExperimentStats SumExperimentStats(const std::vector<ExperimentStats>& stats);

////////////////////////////////////////////////////////////
/// @brief Identifies the current raw, cumulative, and rejected data for one stratum.
///
/// @param directory Reference trial directory.
/// @param backend Simulator identifier used to name stored trial files.
/// @param faultCount Stratum whose source files are inspected.
/// @return Canonical source directory, file presence, size, modification time and content checksums.
/// @throws std::runtime_error If a file cannot be read.
////////////////////////////////////////////////////////////
std::string GetTrialDataSourceState(
    const std::filesystem::path& directory,
    const std::string& backend,
    std::size_t faultCount);

////////////////////////////////////////////////////////////
/// @brief Writes stratified rejection sampling results to a binary file.
///
/// Replaces the destination atomically (WriteFileAtomically()) with a host-representation @c size_t target count,
/// then for each target a representative @c double parameter and @c size_t stratum count. Each
/// stratum stores a @c size_t fault count followed by the ten @c double statistics in
/// declaration order. Quantized target keys are converted using RepresentativeDouble().
///
/// @param filename Output binary file path.
/// @param allResults Results keyed by target noise parameter and fault count.
/// @throws std::runtime_error If the temporary file beside @p filename cannot be created or written.
/// @throws std::filesystem::filesystem_error If the folder cannot be created or the temporary file cannot be renamed
///         onto @p filename.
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
/// @brief Reads stratified rejection sampling results from a binary file.
///
/// Reads the layout written by WriteStratifiedRejectionResults(), quantizing target
/// parameters back to map keys. Duplicate keys replace earlier records.
///
/// @param filename Input binary file path.
/// @return Results keyed by quantized target noise parameter and fault count.
/// @throws std::runtime_error If the file cannot be opened or does not store ten doubles per stats record.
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
/// @enum FaultStratumClassification
/// @brief Classification of a fault-count stratum returned by ClassifyFaultStratum().
////////////////////////////////////////////////////////////
enum class FaultStratumClassification {
  ////////////////////////////////////////////////////////////
  /// @brief Informative stratum.
  ////////////////////////////////////////////////////////////
  INFORMATIVE,

  ////////////////////////////////////////////////////////////
  /// @brief Stratum pinned near zero or one.
  ////////////////////////////////////////////////////////////
  PINNED,

  ////////////////////////////////////////////////////////////
  /// @brief Low-variance plateau.
  ////////////////////////////////////////////////////////////
  PLATEAU,

  ////////////////////////////////////////////////////////////
  /// @brief High-variance stratum.
  ////////////////////////////////////////////////////////////
  HIGH_VARIANCE
};

////////////////////////////////////////////////////////////
/// @brief Classifies a fault-count stratum from mean and variance of logical success.
///
/// A nonfinite mean or variance, a negative variance or a mean outside `[0,1]` gives
/// FaultStratumClassification::HIGH_VARIANCE. In canonical-endpoint mode, FaultStratumClassification::PINNED and
/// FaultStratumClassification::PLATEAU are returned only for low-variance means within
/// @c ANCHOR_MEAN_MATCH_TOLERANCE of `0`/`1` and `0.5`, respectively; other values return
/// FaultStratumClassification::HIGH_VARIANCE. This diagnostic classification does not establish endpoint precision;
/// use IsResolvedFidelityEndpoint.
/// In ordinary mode, a physical estimate first passes when its confidence-interval half-width divided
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
/// @return Stratum classification.
////////////////////////////////////////////////////////////
FaultStratumClassification ClassifyFaultStratum(
    double mean,
    double variance,
    double idealLogicalSuccess,
    bool canonicalEndpointOnly = false,
    double confidenceLevel = 99.0,
    double convergenceThreshold = 0.0);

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
/// @param anchorAssumed If true, matches only when this stratum's confidence interval contains @p anchorMean.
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
/// @param anchorAssumed If true, matches only when the candidate's confidence interval contains @p anchorMean.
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
/// @param anchorAssumed If true, matches only when the candidate's confidence interval contains @p anchorMean.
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
/// @brief Appends imported trials and fills per-row probability buffers.
///
/// Each accepted trial contributes one row to the shared import-rejection population. Its stored
/// expectation is retained, target weights are recalculated, @p configurationAccepted receives true, and its
/// reference and target configuration log probabilities are calculated. Callers use it only when at least one
/// rejection target exists. Per-parameter all-identity log probabilities are reused across rows. The input batch is
/// cleared after its records are appended.
///
/// @param trialBatch Pending trials read from disk, cleared after processing.
/// @param rejectCount Number of rejection targets.
/// @param rejectTargets Noise parameters used as rejection targets.
/// @param referanceNoiseParameter Reference noise parameter at which trials were simulated.
/// @param localization Localization model for event log probabilities.
/// @param noise Noise model providing channel sampling distributions.
/// @param trialExpectation Per-trial observable expectations; its size is the row count.
/// @param configurationAccepted Per-row accepted status; appended entries are true.
/// @param referenceEventLogProbabilities Per-trial reference event log probabilities.
/// @param targetTrialWeightsFlat Row-major target normalized weights; rejected rows receive zero.
/// @param targetEventLogProbabilitiesFlat Row-major `accepted row x rejectCount` target log
///        probabilities.
////////////////////////////////////////////////////////////
void AppendImportTrialBatch(
    std::vector<TrialData>& trialBatch,
    std::size_t rejectCount,
    const std::vector<double>& rejectTargets,
    const double& referanceNoiseParameter,
    const LocalizationBase& localization,
    const Noise& noise,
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
/// @param trialExpectation Per-row expectations; rejected rows receive zero, and its size is the row count.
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
/// @throws std::invalid_argument If @p targetTrialWeightsFlat does not hold @p rowCount times @p rejectCount entries,
///         or a target's envelope is NaN (not a number) or positive infinity.
/// @throws std::runtime_error If a row's finite log weight exceeds its target's envelope.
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
/// @throws std::runtime_error If the input is malformed or truncated.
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
/// @throws std::runtime_error If the input is malformed or the count does not fit std::size_t.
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
/// @throws std::runtime_error If a count, delta or label is malformed, or the input is truncated.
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
/// @throws std::runtime_error If the input is malformed, a cycle index overflows, or a cycle repeats.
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
/// @return False if the initial peek reports the end of the stream; true after decoding a complete frame.
/// @throws std::runtime_error If a size is invalid, the frame is malformed, or decompression fails.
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
