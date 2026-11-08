////////////////////////////////////////////////////////////
/// @file LocalizationBase.hpp
/// @brief Foundational abstract base class for noise localization strategies and spatial-temporal noise distribution.
///
/// This file defines the LocalizationBase class, which serves as the foundational abstract base class for all
/// noise localization strategies used within FaultSim. LocalizationBase manages noise homogeneity settings
/// across qubits, time, space, and quantum gates, and builds localized fault schedules for simulation.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef LOCALIZATION_BASE_HPP
#define LOCALIZATION_BASE_HPP

#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <execution>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <ranges>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Destination where localization calculations are saved.
///
/// @return Path to the localization resource/cache directory.
////////////////////////////////////////////////////////////
std::filesystem::path GetLocalizationDir();

////////////////////////////////////////////////////////////
/// @brief Clears localization caches that depend on an explicitly cleared channel seed.
///
/// Uses recorded channel dependencies and direct identifiers to locate affected caches.
/// Simulation data is outside this tree.
///
/// @param seedIdentifier Canonical shared-seed or derived-variant identifier.
////////////////////////////////////////////////////////////
void ClearChannelDependentLocalizationCaches(const std::string& seedIdentifier);

////////////////////////////////////////////////////////////
/// @brief Flag indicating whether two-qubit operations have a two qubit channel applied,
///        or if they have a single-qubit channel applied to each qubit.
////////////////////////////////////////////////////////////
inline const bool USE_TWO_QUBIT_CHANNELS = false;

////////////////////////////////////////////////////////////
/// @brief Multiplicative interval tolerance used when refining rejection-range boundaries.
///
/// Refinement stops once the absolute log-ratio between the upper and lower physical-parameter
/// bounds is no greater than this value.
////////////////////////////////////////////////////////////
inline constexpr double REJECTION_RANGE_BOUNDARY_LOG_TOLERANCE = 1e-6;

class Noise;
class Configurator;

// The public plotting contract is documented in Visualization.hpp.

////////////////////////////////////////////////////////////
/// @brief Localized schedule indices of one noisy cycle: pre-ideal indices, then post-ideal indices.
////////////////////////////////////////////////////////////
using LocalizedScheduleIndices = std::pair<std::vector<std::size_t>, std::vector<std::size_t>>;

////////////////////////////////////////////////////////////
/// @cond INTERNAL_FORWARD_DECLARATIONS
////////////////////////////////////////////////////////////
void VisualizeRejectionRanges(const Configurator& cfg, const std::string& physicalMetric);

////////////////////////////////////////////////////////////
/// @endcond
////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////
/// @struct LocalizedFaultLocationSamplingState
/// @brief Prepared log-mass tables used to sample localized
///        fault locations conditioned on an exact count.
///
/// Each LocalizationBase object owns one instance. The state
/// is copied normally when a circuit/localization is cloned.
/// It contains no schedule indices or channel objects.
////////////////////////////////////////////////////////////
struct LocalizedFaultLocationSamplingState {
    ////////////////////////////////////////////////////////////
    /// @brief Per-group log masses for selecting each possible number of faults.
    ///
    /// Entry `[g][m]` is the combinatorial log mass for selecting @c m fault locations
    /// from equal-probability group @c g, including the group's fault log-odds.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<double>> faultGroupLogMasses;

    ////////////////////////////////////////////////////////////
    /// @brief Per-group log masses for selecting each possible number of nonfaults.
    ///
    /// Entry `[g][m]` is the combinatorial log mass for selecting @c m nonfault locations
    /// from equal-probability group @c g, using the inverse fault log-odds.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<double>> nonFaultGroupLogMasses;

    ////////////////////////////////////////////////////////////
    /// @brief Suffix log masses used while allocating a fixed number of faults across groups.
    ///
    /// Entry `[g][m]` is the total log mass for selecting @c m faults from groups after @c g.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<double>> faultSuffixLogMasses;

    ////////////////////////////////////////////////////////////
    /// @brief Suffix log masses used while allocating a fixed number of nonfaults across groups.
    ///
    /// Entry `[g][m]` is the total log mass for selecting @c m nonfaults from groups after @c g.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<double>> nonFaultSuffixLogMasses;

    ////////////////////////////////////////////////////////////
    /// @brief Largest fixed fault-selection count covered by the fault tables.
    ////////////////////////////////////////////////////////////
    std::size_t preparedFaultDepth = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Largest fixed nonfault-selection count covered by the nonfault tables.
    ////////////////////////////////////////////////////////////
    std::size_t preparedNonFaultDepth = 0;
};

////////////////////////////////////////////////////////////
/// @class LocalizationBase
/// @brief Abstract base class for localization strategies within
///        configured quantum circuits.
///
/// The LocalizationBase class defines the interface for specifying
/// localization strategies that determine the scope of noise application.
/// Derived classes should implement the specific localization mechanisms.
////////////////////////////////////////////////////////////
class LocalizationBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a LocalizationBase object with a given scheme.
    ///
    /// This constructor initializes the localization strategy with a
    /// user-defined scheme name and optional parameters.
    ///
    /// @param localizationIdentifier The unique identifier for the localization scheme.
    ////////////////////////////////////////////////////////////
    LocalizationBase(const std::string& localizationIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Virtual destructor for deleting derived localization objects through base pointers.
    ///
    /// Allows base-pointer deletion to invoke derived destructors.
    ////////////////////////////////////////////////////////////
    virtual ~LocalizationBase() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Initializes the localization based on the provided encoding and noise object.
    ///
    /// This function sets up the noise map according to the specific localization strategy.
    ///
    /// @param encoding The Encoding object representing the circuit layout.
    /// @param noise The noise object to be used within the localization.
    ////////////////////////////////////////////////////////////
    virtual void Initialize(const Encoding& encoding, const Noise& noise) = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Determines if fault tolerance is required for the localization scheme.
    ///
    /// This function returns the value of the `requiresFaultTolerance` member variable,
    /// which is set based on the specific localization scheme.
    ///
    /// @return True if fault tolerance is required, false otherwise.
    ////////////////////////////////////////////////////////////
    bool RequiresFaultTolerance() const;

    ////////////////////////////////////////////////////////////
    /// @brief Determines if an operation is noisy based on the localization scheme.
    ///
    /// This function checks if a given operation is considered noisy
    /// according to the specific localization scheme.
    ///
    /// @param circuitLocation The circuit location of the operation.
    /// @param operationLevel The level of the operation (Logical or Encoded).
    /// @return True if the operation is localized as noisy.
    ////////////////////////////////////////////////////////////
    virtual bool IsNoisyOperation(const CircuitLocation circuitLocation, const std::string& operationLevel = "Encoded")
        const = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs a noise map based on the encoding and noise object.
    ///
    /// Builds reusable categorical parameters, normalized importance weights, serialized labels,
    /// and per-location sampler indices for the schedule supplied by Initialize, then prepares
    /// fixed-count location sampling. All derived sampling tables are rebuilt for the active strength.
    ///
    /// @param encoding The Encoding object representing the circuit's layout.
    /// @param noise The noise object to apply within the localization.
    ////////////////////////////////////////////////////////////
    virtual void ConstructNoiseMap(const Encoding& encoding, const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Samples noise from the constructed noise map.
    ///
    /// Samples exactly the active fault count using cached distributions; does not
    /// execute the circuit. Encodes sampled sites and labels in pre/post-cycle groups.
    /// Operation draws reuse prepared parameters with a thread-local random engine. Location
    /// metadata and aligned weights/labels avoid resolving channels or strings during each draw.
    /// @pre ConstructNoiseMap has prepared the current localized schedule and noise-parameter lane.
    ///
    /// @return A pair containing:
    ///         - The compact sampled fault configuration grouped by cycle and placement.
    ///         - Its normalized importance weight; see GetTrialWeightDenormalizationFactor.
    ////////////////////////////////////////////////////////////
    virtual std::pair<SampledFaultConfiguration, double> SampleCircuit() const;

    ////////////////////////////////////////////////////////////
    /// @brief Recomputes per-location fault probabilities used by SampleCircuit.
    ///
    /// This refreshes `encodedLocalizedFaultProbabilities` from current
    /// localization data and the active noise parameter.
    ///
    /// @param noise The active noise object.
    ////////////////////////////////////////////////////////////
    void UpdateLocalizedFaultProbabilities(const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Returns a unique identifier for the localization scheme.
    ///
    /// This function formats the localization scheme identifier along with
    /// any specific parameters.
    ///
    /// @param filesystemSafe Whether to escape characters that are unsafe in filenames.
    /// @return A formatted string representing the localization identifier.
    ////////////////////////////////////////////////////////////
    std::string GetLocalizationIdentifier(bool filesystemSafe = false) const;

    ////////////////////////////////////////////////////////////
    /// @brief Calculates the fault-count distribution for the localized layout.
    ///
    /// This function computes the probability of each fault count for the
    /// currently localized circuit layout at the specified noise parameter.
    ///
    /// @note Changes to this probability calculation or its localized channel/strength mapping
    /// require clearing affected FaultDistribution_*.bin files and dependent coverage, imported
    /// statistics, and collation products. Rebuild fixed-count tables too if their probability law changes.
    ///
    /// @param noise The noise object used to compute sampling distributions.
    /// @param noiseParameter The configured physical noise-parameter value.
    ///
    /// @return `(faultCount, probability)` pairs sorted by decreasing probability,
    ///         with increasing fault count breaking ties.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<std::size_t, double>> CalculateFaultDistribution(const Noise& noise, double noiseParameter)
        const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the fault distribution for a circuit.
    ///
    /// This function checks if the fault distribution is already cached
    /// in a file within the appropriate localization scheme directory.
    /// If the file exists, it loads the data. Otherwise, it computes the
    /// distribution, saves it to a file, and returns it.
    ///
    /// @param circuitIdentifier The already-formatted circuit identifier for the current layout.
    /// @param noise The noise object used to compute sampling distributions.
    /// @param encoding The Encoding object representing the circuit's layout.
    /// @param noiseParameter The configured physical noise-parameter value.
    /// @return A vector of `(faultCount, probability)` pairs.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<std::size_t, double>> GetFaultDistribution(
        const std::string& circuitIdentifier,
        const Noise& noise,
        const Encoding& encoding,
        double noiseParameter) const;

    ////////////////////////////////////////////////////////////
    /// @brief Computes noise parameters for the given channel and encoding.
    ///
    /// This function generates a list of possible noise strengths based on
    /// the encoding scheme and noise channel properties. It selects a subset
    /// of references using greedy interval coverage of the configured physical metric range.
    /// Candidates can lie outside that range; each selected reference retains its full
    /// validated interval, including overlaps, for reuse by later output grids.
    ///
    /// @param circuitIdentifier Forwarded to coverage construction; currently unused there.
    /// @param noise The noise object being used.
    /// @param encoding Encoding whose correction capacity defines significant fault counts.
    /// @param minimumRejectionAcceptance Minimum full-envelope acceptance for reference reuse.
    /// @return A vector of doubles representing the computed noise parameters.
    ////////////////////////////////////////////////////////////
    std::vector<double> CalculateNoiseParameters(
        const std::string& circuitIdentifier,
        const Noise& noise,
        const Encoding& encoding,
        double minimumRejectionAcceptance) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the noise parameters for the circuit.
    ///
    /// Loads established rejection partitions independently of the requested output range.
    /// Each configured target is assigned once, and only references owning a target are returned.
    /// Missing coverage is constructed and appended without changing existing assignments.
    /// Partitions are stored as numbered binary snapshots in the circuit's `Acceptance_<lane>`
    /// directory. Existing `Range_*_Acceptance_<lane>/NoiseParameters.bin` files are imported
    /// on first use. Snapshot order defines precedence; the requested resolution only filters
    /// established coverage. Explicit invalidation clears both layouts for this acceptance setting.
    ///
    /// @param circuitIdentifier Initialized circuit identifier used to isolate the cache.
    /// @param noise The noise object used in the simulation.
    /// @param encoding Encoding whose correction capacity defines significant fault counts.
    /// @param minimumRejectionAcceptance Minimum full-envelope acceptance for reference reuse.
    /// @param availableReferences When supplied, restricts selection to references with raw data;
    ///        values are matched using the existing scientific-notation directory names while
    ///        sampling retains the cached reference precision. Missing coverage throws instead
    ///        of constructing unsampled references.
    /// @param componentCircuitIdentifiers Components sharing this initialized sampling model.
    ///        During simulation preparation, complete validated partitions are also persisted
    ///        for these identifiers. Existing partitions retain precedence; identical snapshots
    ///        are not duplicated. Ignored when availableReferences restricts collation.
    /// @return A vector of doubles representing selected noise parameters.
    ////////////////////////////////////////////////////////////
    std::vector<double> GetNoiseParameters(
        const std::string& circuitIdentifier,
        const Noise& noise,
        const Encoding& encoding,
        double minimumRejectionAcceptance,
        const std::optional<std::vector<double>>& availableReferences = std::nullopt,
        const std::vector<std::string>& componentCircuitIdentifiers = {}) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the reference assigned to a configured physical-metric target.
    ///
    /// @param physicalMetricValue Target selected by the most recent GetNoiseParameters call.
    /// @return Reference physical-metric value used to sample that target.
    /// @throws std::out_of_range If the target has no established assignment.
    ////////////////////////////////////////////////////////////
    double GetReferenceNoiseParameter(double physicalMetricValue) const;

    ////////////////////////////////////////////////////////////
    /// @brief Selects saved data references whose established coverage intersects an interval.
    ///
    /// Reads existing partitions without changing them; earlier partitions retain overlap precedence.
    /// Selection uses the same quantized boundaries as simulation. Within a partition, ranges
    /// include both endpoints; ordering by lower bound and reference breaks overlaps. Every saved
    /// reference claims its interval in that order, including references without stored data, so a
    /// shared boundary stays with its owner. Target assignment remains unique, independently of the
    /// saved overlapping intervals.
    ///
    /// @param circuitIdentifier Circuit key used by the saved coverage partitions.
    /// @param noise Noise model identifying the coverage.
    /// @param encoding Encoding identifying the coverage.
    /// @param availableReferences Reference strengths with stored trial data.
    /// @param minimumPhysicalMetric Lower bound of the requested interval.
    /// @param maximumPhysicalMetric Upper bound of the requested interval.
    /// @param minimumRejectionAcceptance Required coverage acceptance threshold.
    /// @return Available references whose saved coverage intersects the interval.
    ////////////////////////////////////////////////////////////
    std::vector<double> GetStoredNoiseReferencesCoveringRange(
        const std::string& circuitIdentifier,
        const Noise& noise,
        const Encoding& encoding,
        const std::vector<double>& availableReferences,
        double minimumPhysicalMetric,
        double maximumPhysicalMetric,
        double minimumRejectionAcceptance) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the current sampling strength and conditioned fault count.
    ///
    /// @return Tuple `(noiseParameter, faultCount)` last set by UpdateNoiseParameter().
    ////////////////////////////////////////////////////////////
    virtual std::tuple<double, std::size_t> GetNoiseParameter() const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the number of fault locations in the circuit.
    ///
    /// This function retrieves the number of possible fault locations in the circuit
    ///
    /// @return Number of localized schedule entries.
    ////////////////////////////////////////////////////////////
    virtual std::size_t GetFaultLocationCount() const;

    ////////////////////////////////////////////////////////////
    /// @brief Sets the noise parameter and conditioned fault count.
    ///
    /// A changed parameter lane clears prepared location and operation sampling state;
    /// ConstructNoiseMap rebuilds it before sampling faults. At the same lane, extends
    /// prepared tables for the new count when a cache path is available.
    ///
    /// @param noiseParameter The new configured physical noise-parameter value.
    /// @param faultCount The number of faults to be considered in the simulation.
    ////////////////////////////////////////////////////////////
    void UpdateNoiseParameter(double noiseParameter, std::size_t faultCount);

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the covered range of physical metric values for a given noise parameter.
    ///
    /// This function checks whether the given noise parameter is in `coveredRanges`.
    /// If it is, the function returns the corresponding range. Otherwise, it returns a
    /// default range where both the lower and upper bounds are equal to the noise parameter.
    ///
    /// @param noiseParameter The noise parameter for which the covered range is retrieved.
    /// @return A pair of doubles representing the lower and upper bounds of the covered range.
    ////////////////////////////////////////////////////////////
    std::tuple<double, double> GetCoveredRange(double noiseParameter) const;

    ////////////////////////////////////////////////////////////
    /// @brief Computes the log probability of a fault event for a given TrialData instance.
    ///
    /// Uses the fault-type probability at recorded fault locations and the
    /// identity probability at all other localized locations. The optional
    /// `allIdentityLogProbability` reuses the value from `GetAllIdentityLogProbability`;
    /// forced-fault locations use their recorded operation probabilities.
    ///
    /// @param noise The quantum noise model used in the simulation.
    /// @param noiseParameter The value in the configured physical metric.
    /// @param trialData The fault event data from a single Monte Carlo trial.
    /// @param allIdentityLogProbability Optional log probability of the all-identity event.
    ///
    /// @return Natural logarithm of the fault-event probability.
    ////////////////////////////////////////////////////////////
    double GetEventLogProbability(
        const Noise& noise,
        const double& noiseParameter,
        const TrialData& trialData,
        double allIdentityLogProbability = 1.0) const;

    ////////////////////////////////////////////////////////////
    /// @brief Computes the log probability of one sampled fault configuration.
    ///
    /// @param noise Quantum noise model used in the simulation.
    /// @param noiseParameter Value in the configured physical metric.
    /// @param faultConfiguration Fault locations and labels for one attempted configuration.
    /// @param allIdentityLogProbability Optional reusable all-identity log probability.
    /// @return Natural logarithm of the sampled configuration probability.
    ////////////////////////////////////////////////////////////
    double GetEventLogProbability(
        const Noise& noise,
        const double& noiseParameter,
        const SampledFaultConfiguration& faultConfiguration,
        double allIdentityLogProbability = 1.0) const;

    ////////////////////////////////////////////////////////////
    /// @brief Computes the reusable log probability of the all-identity event.
    ///
    /// Sums log identity probabilities across all encoded localized locations.
    /// A forced-fault location makes the all-identity event impossible.
    ///
    /// @param noise The quantum noise model used in the simulation.
    /// @param noiseParameter The value in the configured physical metric.
    ///
    /// @return Natural logarithm of the all-identity probability, or negative infinity when zero.
    ////////////////////////////////////////////////////////////
    double GetAllIdentityLogProbability(const Noise& noise, const double& noiseParameter) const;

    ////////////////////////////////////////////////////////////
    /// @brief Checks conditional label weights and the common change in fault odds between scales.
    ///
    /// Walks all encoded fault locations, applies the same effective noise-parameter and channel-index
    /// resolution as `GetEventLogProbability`, resolves that configured metric value for channel sampling,
    /// and compares normalized non-identity sampling distributions and fault-odds ratios across sites. Used for
    /// rejection-sampling and
    /// collation shortcuts in heterogeneous settings.
    ///
    /// @param noise Noise model providing channel sampling distributions.
    /// @param referenceNoiseParameter Reference global noise-parameter scale.
    /// @param targetNoiseParameter Target global noise-parameter scale.
    /// @param relativeTolerance Allowed relative deviation for normalized weights.
    /// @return True when compared label weights agree and all sites have a common fault-odds ratio.
    /// @pre Identity and nonidentity masses must be positive at both scales for finite ratios.
    ////////////////////////////////////////////////////////////
    bool CheckLocalizedSamplingDistributionEquality(
        const Noise& noise,
        double referenceNoiseParameter,
        double targetNoiseParameter,
        double relativeTolerance) const;

    ////////////////////////////////////////////////////////////
    /// @brief Checks that every encoded fault location's channel has strength-independent fault-type ratios.
    ///
    /// True when the decomposition is exact and, for every encoded location, the channel's sampling distribution
    /// conditioned on a nonidentity outcome does not depend on its strength at the location's arity
    /// (ChannelBase::HasParameterIndependentConditionalDistribution). Unlike CheckLocalizedSamplingDistributionEquality
    /// it does not require every location's fault odds to change by a common factor.
    ///
    /// @param noise Noise model providing the channels.
    /// @return Whether every location keeps fixed normalized fault-type ratios at every strength.
    ////////////////////////////////////////////////////////////
    bool HasFixedFaultTypeRatios(const Noise& noise) const;

    ////////////////////////////////////////////////////////////
    /// @brief Preloads channel sampling distributions for parallel importance sampling.
    ///
    /// For each noise parameter in @p noiseParameters, touches every encoded localized site using the
    /// same configured metric-to-channel sampling resolution as `GetEventLogProbability`.
    /// This warms channel distributions; localization event-log tables remain unchanged.
    /// Callers must separately ensure concurrent operations do not mutate shared caches.
    ///
    /// @param noise The noise model providing channel instances.
    /// @param noiseParameters Global noise scales to warm (reference and reject targets).
    ////////////////////////////////////////////////////////////
    void WarmSamplingDistributionsForNoiseParameters(const Noise& noise, const std::vector<double>& noiseParameters)
        const;

    ////////////////////////////////////////////////////////////
    /// @brief Denormalization factor for stored trial importance weights.
    ///
    /// Trial weights written during sampling are divided by a global @c maxImportanceWeight
    /// in @c ConstructNoiseMap. Stored weight @f$w_{\mathrm{stored}}@f$ relates to the true
    /// importance weight by @f$w_{\mathrm{true}} = w_{\mathrm{stored}} \times
    /// \mathrm{GetTrialWeightDenormalizationFactor}(k)@f$ for @f$k@f$ faults.
    ///
    /// @param faultCount Number of localized faults in the trial stratum.
    /// @return @c 1.0 when @p faultCount == 0; otherwise @c pow(maxImportanceWeight, faultCount).
    ////////////////////////////////////////////////////////////
    double GetTrialWeightDenormalizationFactor(std::size_t faultCount) const;

    ////////////////////////////////////////////////////////////
    /// @brief Maximum unconditional target/reference log ratio at a fixed fault count.
    ///
    /// @param noise Active noise model supplying the localized distributions.
    /// @param referenceParameter Physical parameter of the sampled source configurations.
    /// @param targetParameter Physical parameter to which configurations are reweighted.
    /// @param faultCount Number of nonidentity fault locations.
    /// @return A log envelope; negative infinity for an empty target stratum.
    /// @throws std::runtime_error If target configurations lack reference support.
    ////////////////////////////////////////////////////////////
    double GetImportLogEnvelope(
        const Noise& noise,
        double referenceParameter,
        double targetParameter,
        std::size_t faultCount) const;

    ////////////////////////////////////////////////////////////
    /// @brief Serializes the effective localized probability/weight context used by import.
    ///
    /// Includes ordered schedule, serialized fault-label meanings, exact parameter bits/lanes,
    /// identity probabilities, event log ratios and normalized weights. Unordered factors are
    /// sorted; floating-point bit patterns are preserved. Populates the existing probability
    /// cache as needed; does not independently certify physical channel decomposition.
    ///
    /// @param noise Active noise model for the initialized localization.
    /// @param noiseParameters Parameters to describe; exact duplicates and ordering are normalized.
    /// @return Deterministic identity of the effective import context.
    /// @throws std::runtime_error If native probability/context construction fails.
    ////////////////////////////////////////////////////////////
    std::string GetImportContextIdentity(const Noise& noise, const std::vector<double>& noiseParameters) const;

    ////////////////////////////////////////////////////////////
    /// @brief Recalculates the saved configuration's normalized signed weight at a target parameter.
    ///
    /// @param noise Active noise model supplying target operation weights.
    /// @param targetParameter Target physical parameter.
    /// @param trial Saved trial and its sampled fault configuration.
    /// @return Product of target c/p factors divided by the target maximum per fault.
    ////////////////////////////////////////////////////////////
    double GetNormalizedTrialWeight(const Noise& noise, double targetParameter, const TrialData& trial) const;

    ////////////////////////////////////////////////////////////
    /// @brief Compares normalized per-operation weights for cumulative-statistics reuse.
    ///
    /// @param noise Active noise model supplying the localized distributions.
    /// @param referenceParameter Source physical parameter.
    /// @param targetParameter Target physical parameter.
    /// @param relativeTolerance Relative tolerance for comparing normalized weights.
    /// @return Whether every localized operation has matching normalized weights.
    ////////////////////////////////////////////////////////////
    bool CheckLocalizedNormalizedWeightEquality(
        const Noise& noise,
        double referenceParameter,
        double targetParameter,
        double relativeTolerance) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the target maximum importance weight raised to the stratum fault count.
    ///
    /// Evaluates target distributions without changing the active noise parameter or decoder.
    ///
    /// @param noise Active noise model supplying target operation weights.
    /// @param targetParameter Target physical parameter.
    /// @param faultCount Number of faults in the sampled stratum.
    /// @return Multiplicative factor restoring normalized stored trial weights.
    ////////////////////////////////////////////////////////////
    double GetTrialWeightDenormalizationFactor(const Noise& noise, double targetParameter, std::size_t faultCount)
        const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the required channel identifiers for this localization.
    ///
    /// File-backed localizations can override this to report the deduplicated
    /// set of channel configurations they need the owning Noise object to build.
    ///
    /// @return A vector of channel identifier strings.
    ////////////////////////////////////////////////////////////
    virtual std::vector<std::string> GetRequiredChannelIdentifiers() const;

    ////////////////////////////////////////////////////////////
    /// @brief Records the channel dependencies of this localization's cache subtree.
    ///
    /// @param noise Loaded noise model whose channel identifiers are retained.
    ////////////////////////////////////////////////////////////
    void RegisterChannelCacheDependencies(const Noise& noise) const;

    ////////////////////////////////////////////////////////////
    /// @brief Indicates whether configured per-location physical-metric values are multipliers.
    ///
    /// @return True if configured per-location values scale the global physical metric.
    ////////////////////////////////////////////////////////////
    bool RelativePhysicalMetricValues() const;

    ////////////////////////////////////////////////////////////
    /// @brief Indicates whether two-qubit channels are enabled for two-qubit gates.
    ///
    /// @return True if two-qubit channels are enabled.
    ////////////////////////////////////////////////////////////
    bool UseTwoQubitChannels() const;

    ////////////////////////////////////////////////////////////
    /// @brief Read-only view of encoded localized fault sites (cycle, op, qubits) and channel index.
    ///
    /// @return Reference to the internal schedule built by Initialize.
    ////////////////////////////////////////////////////////////
    const std::vector<std::pair<CircuitLocation, uint8_t>>& GetEncodedLocalizedSchedule() const;

    ////////////////////////////////////////////////////////////
    /// @brief Read-only view of localized physical-metric multipliers or absolute values.
    ///
    /// Entries align by index with GetEncodedLocalizedSchedule().
    ///
    /// @return Reference to the aligned per-location physical-metric values.
    ////////////////////////////////////////////////////////////
    const std::vector<double>& GetEncodedLocalizedMultipliers() const;

    ////////////////////////////////////////////////////////////
    /// @brief Validates saved fault sites, placement, and nonidentity support before replay.
    ///
    /// @param faults Saved configuration with each localized site used at most once.
    /// @param noise Noise model at the restored physical-metric value.
    /// @throws std::invalid_argument If a site, cycle, placement, or operation is invalid.
    ////////////////////////////////////////////////////////////
    void ValidateFaultConfiguration(const SampledFaultConfiguration& faults, const Noise& noise) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves pre- and post-ideal localized schedule indices for a noisy cycle.
    ///
    /// Locations are partitioned according to the resolved noise-placement policy.
    ///
    /// @param noisyCycleIndex Noisy cycle index to query.
    /// @return Pair of vectors: pre-ideal indices, then post-ideal indices.
    ////////////////////////////////////////////////////////////
    const LocalizedScheduleIndices& GetEncodedLocalizedScheduleIndices(std::uint64_t noisyCycleIndex) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the resolved placement of one encoded localized site.
    ///
    /// The result is read from the pre/post partition constructed by
    /// @c ConstructNoiseMap, keeping all downstream consumers on one policy.
    ///
    /// @param localizedScheduleIndex Index into @c GetEncodedLocalizedSchedule().
    /// @return Resolved pre- or post-ideal placement.
    /// @throws std::out_of_range If @p localizedScheduleIndex is outside the localized schedule.
    /// @throws std::runtime_error If the site is missing from the pre/post partition or appears in both slots.
    ////////////////////////////////////////////////////////////
    NoisePlacement GetEncodedLocalizedNoisePlacement(std::size_t localizedScheduleIndex) const;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a copy of the derived LocalizationBase object.
    ///
    /// This function enables polymorphic cloning of localization
    /// objects, allowing derived classes to be duplicated as base
    /// class pointers.
    ///
    /// @return A unique pointer to the cloned LocalizationBase object.
    ////////////////////////////////////////////////////////////
    virtual std::unique_ptr<LocalizationBase> Clone() const = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Whether every localized channel can be built at a physical-metric value.
    ///
    /// Applies each location's multiplier and channel arity. A channel whose infidelity cannot be
    /// resolved or whose transfer matrix cannot be built at that strength makes the value unreachable.
    ///
    /// @param noise Channels and physical metric.
    /// @param parameter Physical-metric value.
    /// @return True when every location's channel exists at that strength.
    ////////////////////////////////////////////////////////////
    bool IsStrengthReachable(const Noise& noise, double parameter) const;

    ////////////////////////////////////////////////////////////
    /// @brief Largest reachable physical-metric value between a reachable and an unreachable bound.
    ///
    /// @param noise Channels and physical metric.
    /// @param reachable A reachable value.
    /// @param unreachable A larger, unreachable value.
    /// @return The reachable end of the bracket after 40 bisection steps.
    ////////////////////////////////////////////////////////////
    double GetMaximumReachableStrength(const Noise& noise, double reachable, double unreachable) const;

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Resolves a reusable search domain valid for the localized channel strengths.
    /// @param noise Channels, physical metric, and requested output interval.
    /// @return Positive bounds, extending beyond the output interval where channels permit.
    /// Coverage construction further backs off where stable decomposition cannot be validated.
    ////////////////////////////////////////////////////////////
    std::pair<double, double> GetReferenceSearchRange(const Noise& noise) const;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs one rejection partition over an explicitly supplied uncovered range.
    ///
    /// @note Changes to the search domain, reference selection, rejection envelope, or coverage
    /// validation require clearing affected `Acceptance_<lane>/*.bin` partitions. Clear dependent
    /// imported statistics and collation products when assignments or rejection semantics change.
    /// Changing only the requested output grid uses the existing incremental coverage workflow.
    ///
    /// @param circuitIdentifier Initialized circuit identifier.
    /// @param noise Noise model used to evaluate sampling distributions.
    /// @param encoding Encoding defining significant fault counts.
    /// @param minimumRejectionAcceptance Minimum required rejection acceptance.
    /// @param constructionRange Physical-metric bounds and candidate resolution for this partition.
    /// @return References in the constructed partition; replaces coveredRanges.
    /// Searches use 0.005 acceptance headroom (capped at one) to reduce sensitivity
    /// to numerical variation at interval endpoints. Near ties between adjacent
    /// significant fault counts use the worse of their rejection envelopes.
    /// Selected intervals are checked
    /// on local interior probes and requested targets; detected acceptance dips shrink
    /// the interval before the finite target cover is selected again.
    /// Continuous intervals are preferred. If refinement cannot advance or costs more
    /// references than the requested grid, cover that grid using validated intervals
    /// and direct references. Singleton ranges certify only their represented target.
    ////////////////////////////////////////////////////////////
    std::vector<double> CalculateNoiseParameterCoverage(
        const std::string& circuitIdentifier,
        const Noise& noise,
        const Encoding& encoding,
        double minimumRejectionAcceptance,
        const std::tuple<double, double, std::size_t>& constructionRange) const;

    ////////////////////////////////////////////////////////////
    /// @struct EventLogProbabilityData
    /// @brief Cached log-probability factors for one configured noise parameter.
    ///
    /// Positive identity probabilities supply a finite log baseline. Sampled events
    /// add log ratios at those locations; forced-fault sites instead contribute
    /// their operation log probabilities and must occur in each configuration.
    ////////////////////////////////////////////////////////////
    struct EventLogProbabilityData {
        ////////////////////////////////////////////////////////////
        /// @brief Sum of log probabilities at locations with positive identity probability.
        ////////////////////////////////////////////////////////////
        double allIdentityLogProbability = 0.0;

        ////////////////////////////////////////////////////////////
        /// @brief Locations whose sampling distribution assigns zero probability to identity.
        ////////////////////////////////////////////////////////////
        std::unordered_set<std::size_t> forcedFaultSites;

        ////////////////////////////////////////////////////////////
        /// @brief Per-location operation log ratios, or operation log probabilities at forced sites.
        ////////////////////////////////////////////////////////////
        std::vector<std::unordered_map<std::uint16_t, double>> faultLogRatios = {};

        ////////////////////////////////////////////////////////////
        /// @brief Per-location normalized c/p weights indexed by serialized operation label.
        ////////////////////////////////////////////////////////////
        std::vector<std::unordered_map<std::uint16_t, double>> normalizedWeights = {};

        ////////////////////////////////////////////////////////////
        /// @brief Largest absolute c/p over all localized nonidentity operations.
        ////////////////////////////////////////////////////////////
        double maximumImportanceWeight = 1.0;

        ////////////////////////////////////////////////////////////
        /// @brief Identity probabilities used to validate event-ratio envelopes.
        ////////////////////////////////////////////////////////////
        std::vector<double> identityProbabilities = {};
    };

    ////////////////////////////////////////////////////////////
    /// @brief Returns cached event log-probability factors for one physical parameter.
    ///
    /// The cache is owned by this localization and is cleared whenever its noise map is rebuilt,
    /// so entries cannot outlive the channel assignment or localization multipliers that formed
    /// them. During construction, identical channel/arity/resolved-infidelity distributions
    /// are retrieved once per call; locations retain separate factors and their original order.
    ///
    /// @param noise Active noise model supplying localized channel distributions.
    /// @param noiseParameter Configured physical noise parameter to evaluate.
    /// @return Cached factors associated with the quantized parameter key.
    ////////////////////////////////////////////////////////////
    const EventLogProbabilityData& GetEventLogProbabilityData(const Noise& noise, double noiseParameter) const;

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes two-qubit channel localization arguments.
    ///
    /// Supported forms: empty or `0` (single-qubit channels on two-qubit gates),
    /// `1` (dedicated two-qubit channels with unit physical-metric multipliers),
    /// `1|<two-qubit multiplier>`, and
    /// `1|<single-qubit multiplier>|<two-qubit multiplier>`.
    /// Multiplier pairs are divided by their maximum and formatted to three significant
    /// digits. A lone nonnegative integer other than 1 also normalizes to `0`.
    ///
    /// @param localizationArgs Raw localization argument string.
    /// @return Canonical argument string.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeTwoQubitChannelArgumentFormat(const std::string& localizationArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Parses normalized two-qubit channel localization arguments.
    ///
    /// @param normalizedArgs Canonical string from NormalizeTwoQubitChannelArgumentFormat.
    /// @return Tuple of (use dedicated two-qubit channels,
    ///         single-qubit physical-metric multiplier,
    ///         two-qubit physical-metric multiplier).
    ////////////////////////////////////////////////////////////
    static std::tuple<bool, double, double> ParseTwoQubitChannelArguments(const std::string& normalizedArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the configured physical-metric multiplier for a circuit location.
    ///
    /// @param circuitLocation Encoded circuit location.
    /// @return Relative noise-parameter multiplier for the location.
    ////////////////////////////////////////////////////////////
    double GetLocalizedPhysicalMetricMultiplier(const CircuitLocation& circuitLocation) const;

    ////////////////////////////////////////////////////////////
    /// @brief Partitions localized schedule indices into pre-ideal and post-ideal slots.
    ///
    /// Derived localization strategies call this after populating the encoded
    /// localized schedule so placement is available before channel-map construction.
    ///
    /// @param noise The active noise configuration used to resolve each operation.
    ////////////////////////////////////////////////////////////
    void ConstructNoisePlacementMap(const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Loads fault distribution from a binary file.
    ///
    /// This function reads a previously saved fault distribution from a binary file
    /// and reconstructs it as a vector of `(faultCount, probability)` pairs.
    ///
    /// @param filename The name of the binary file containing the fault distribution.
    /// @return The stored fault distribution.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<std::size_t, double>> LoadFaultDistribution(const std::string& filename) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves fault distribution to a binary file.
    ///
    /// Writes a native size_t entry count followed by size_t fault-count and double
    /// probability pairs in vector order. The format is platform-dependent.
    ///
    /// @param filename The name of the binary file to save the distribution.
    /// @param faultDistribution The fault distribution vector to save.
    ////////////////////////////////////////////////////////////
    void SaveFaultDistribution(
        const std::string& filename,
        const std::vector<std::pair<std::size_t, double>>& faultDistribution) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads noise parameters from a cached file.
    ///
    /// Reads and validates a native binary partition: size_t reference count, reference doubles,
    /// size_t interval count, then one record per reference containing four doubles
    /// (reference, lower bound, upper bound, worst acceptance) and two size_t fault-count
    /// diagnostics. Replaces coveredRanges; intervals retain the original partition boundaries.
    ///
    /// @param filename The path to the file containing stored noise parameters.
    /// @return A vector of doubles representing noise parameters.
    ////////////////////////////////////////////////////////////
    std::vector<double> LoadNoiseParameters(const std::string& filename) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves noise parameters to a file for caching.
    ///
    /// Writes the partition format documented by LoadNoiseParameters to a temporary file and
    /// atomically renames it after a successful close. Each snapshot retains its original
    /// boundaries; snapshots are not joined across unvalidated gaps.
    ///
    /// @param filename The path to the file where noise parameters will be saved.
    /// @param data A vector of noise parameters to be written to the file.
    ////////////////////////////////////////////////////////////
    void SaveNoiseParameters(const std::string& filename, const std::vector<double>& data) const;

    ////////////////////////////////////////////////////////////
    /// @brief Extends exact fixed-count sampling tables for the active fault count.
    ///
    /// @note Changes to table recurrence, grouping semantics, or the persisted table layout require
    /// clearing affected Tables_*.bin files. Probability fingerprints identify inputs, not changes
    /// to the algorithm. If the sampling law changes, apply the raw-trial restriction in ChannelBase.hpp.
    ///
    /// @param sampledFaultCount Total number of localized faults to sample.
    ////////////////////////////////////////////////////////////
    void PrepareFaultLocationSampling(std::size_t sampledFaultCount);

    ////////////////////////////////////////////////////////////
    /// @brief Samples localized schedule indices conditioned on an exact fault count.
    ///
    /// Group counts follow the prepared conditional Bernoulli law. Within each
    /// equal-probability group, an exact uniform subset is drawn; sparse selections
    /// avoid population-sized temporary arrays. Probability-one sites are cached.
    ///
    /// @param sampledFaultCount Total number of localized faults to sample.
    /// @return Sorted unique localized schedule indices.
    ////////////////////////////////////////////////////////////
    std::vector<std::size_t> SampleFaultLocations(std::size_t sampledFaultCount) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads and validates a persistent fixed-count sampling table.
    ///
    /// @param cacheFile Cache file to read.
    /// @param state Loaded state when validation succeeds.
    /// @return True when the cache was loaded and validated.
    ////////////////////////////////////////////////////////////
    bool LoadLocalizedFaultLocationSamplingCache(
        const std::filesystem::path& cacheFile,
        LocalizedFaultLocationSamplingState& state) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves a fixed-count sampling table through an atomic file replacement.
    ///
    /// @param cacheFile Destination cache file.
    /// @param state Prepared state to save.
    ////////////////////////////////////////////////////////////
    void SaveLocalizedFaultLocationSamplingCache(
        const std::filesystem::path& cacheFile,
        const LocalizedFaultLocationSamplingState& state) const;

    ////////////////////////////////////////////////////////////
    /// Name of the localization scheme.
    ////////////////////////////////////////////////////////////
    std::string localizationIdentifier;

    ////////////////////////////////////////////////////////////
    /// Whether the scheme requires fault tolerance assumptions.
    ////////////////////////////////////////////////////////////
    bool requiresFaultTolerance = false;

    ////////////////////////////////////////////////////////////
    /// Current value in the configured physical metric.
    ////////////////////////////////////////////////////////////
    double noiseParameter = 0.0;

    ////////////////////////////////////////////////////////////
    /// Number of faults to sample/apply in the current configuration.
    ////////////////////////////////////////////////////////////
    std::size_t faultCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Quantized reference to (lower bound, upper bound, worst probed acceptance,
    ///        significant fault count at lower bound, significant fault count at upper bound).
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<std::int64_t, std::tuple<double, double, double, std::size_t, std::size_t>>
        coveredRanges = {};

    ////////////////////////////////////////////////////////////
    /// @brief Quantized configured target to reference assignments for the active selection.
    ///
    /// Shared boundaries and overlapping cached partitions assign each target exactly once.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<std::int64_t, std::int64_t> referenceAssignments;

    ////////////////////////////////////////////////////////////
    /// @brief Grants rejection-range visualization read access to cached coverage and assignments.
    ////////////////////////////////////////////////////////////
    friend void VisualizeRejectionRanges(const Configurator& cfg, const std::string& physicalMetric);

    ////////////////////////////////////////////////////////////
    /// @brief Localized circuit locations and their channel index at encoded level.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<CircuitLocation, uint8_t>> encodedLocalizedInfo = {};

    ////////////////////////////////////////////////////////////
    /// @brief Relative physical-metric multipliers, or exact values for absolute localization.
    ////////////////////////////////////////////////////////////
    std::vector<double> encodedLocalizedMultipliers = {};

    ////////////////////////////////////////////////////////////
    /// @brief Localized schedule indices grouped by noisy cycle and pre/post slot.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::uint64_t, LocalizedScheduleIndices> encodedLocalizedScheduleIndices = {};

    ////////////////////////////////////////////////////////////
    /// @brief Canonical per-location fault probabilities used for exact fixed-count sampling.
    ////////////////////////////////////////////////////////////
    std::vector<double> encodedLocalizedFaultProbabilities = {};

    ////////////////////////////////////////////////////////////
    /// @brief Variable localized schedule indices grouped by equal canonical fault probability.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<std::size_t>> localizedEqualFaultProbabilityGroups = {};

    ////////////////////////////////////////////////////////////
    /// @brief Quantized fault-probability lane for each variable location group.
    ////////////////////////////////////////////////////////////
    std::vector<std::int64_t> localizedGroupFaultProbabilityLanes = {};

    ////////////////////////////////////////////////////////////
    /// @brief Prepared exact fixed-count group masses and suffix tables.
    ////////////////////////////////////////////////////////////
    LocalizedFaultLocationSamplingState localizedFaultLocationSamplingState = {};

    ////////////////////////////////////////////////////////////
    /// @brief Persistent cache file for the active grouped probability layout.
    ////////////////////////////////////////////////////////////
    std::filesystem::path localizedFaultLocationSamplingCacheFile = {};

    ////////////////////////////////////////////////////////////
    /// @brief Number of localized schedule entries with fault probability one.
    ////////////////////////////////////////////////////////////
    std::size_t localizedAlwaysFaultCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Localized schedule indices whose canonical fault probability is one.
    ////////////////////////////////////////////////////////////
    std::vector<std::size_t> localizedAlwaysFaultLocations;

    ////////////////////////////////////////////////////////////
    /// @brief Number of localized schedule entries with fault probability zero.
    ////////////////////////////////////////////////////////////
    std::size_t localizedAlwaysNonFaultCount = 0;

    ////////////////////////////////////////////////////////////
    /// @struct OperationSamplingData
    /// @brief Prepared nonidentity operation distribution for one channel, arity, and effective-strength lane.
    ///
    /// All member sequences use the same operation index; parameters normalize probabilities for draws.
    ////////////////////////////////////////////////////////////
    struct OperationSamplingData {
        ////////////////////////////////////////////////////////////
        /// @brief Nonidentity labels in sampling-index order.
        ////////////////////////////////////////////////////////////
        std::vector<std::string> operations;

        ////////////////////////////////////////////////////////////
        /// @brief Channel sampling probabilities with identity omitted, before nonidentity renormalization.
        ////////////////////////////////////////////////////////////
        std::vector<double> probabilities;

        ////////////////////////////////////////////////////////////
        /// @brief Categorical parameters normalized over the nonidentity labels for independent draws.
        ////////////////////////////////////////////////////////////
        std::discrete_distribution<std::size_t>::param_type parameters;

        ////////////////////////////////////////////////////////////
        /// @brief Quasi-to-sampling ratios divided by maxImportanceWeight, in sampling-index order.
        ////////////////////////////////////////////////////////////
        std::vector<double> importanceWeights;

        ////////////////////////////////////////////////////////////
        /// @brief Serialized operation-label indices in sampling-index order.
        ////////////////////////////////////////////////////////////
        std::vector<std::uint16_t> operationLabels;
    };

    ////////////////////////////////////////////////////////////
    /// @brief Prepared operation samplers, deduplicated by channel, arity, and effective strength.
    ///
    /// Rebuilt by ConstructNoiseMap; copies own their parameters and aligned weights and labels.
    ////////////////////////////////////////////////////////////
    std::vector<OperationSamplingData> operationSamplingData;

    ////////////////////////////////////////////////////////////
    /// @brief Resolved cycle, placement, and operation sampler for one localized fault site.
    ////////////////////////////////////////////////////////////
    struct SamplingLocation {
        ////////////////////////////////////////////////////////////
        /// @brief Noisy cycle index used in sampled fault configurations.
        ////////////////////////////////////////////////////////////
        std::uint64_t cycleIndex;

        ////////////////////////////////////////////////////////////
        /// @brief Position of the fault relative to the ideal cycle.
        ////////////////////////////////////////////////////////////
        NoisePlacement placement;

        ////////////////////////////////////////////////////////////
        /// @brief Index into this localization's operationSamplingData vector.
        ////////////////////////////////////////////////////////////
        std::size_t samplerIndex;
    };

    ////////////////////////////////////////////////////////////
    /// @brief Sampling metadata indexed by localized schedule index; rebuilt with the noise map.
    ////////////////////////////////////////////////////////////
    std::vector<SamplingLocation> samplingLocations;

    ////////////////////////////////////////////////////////////
    /// @brief Quasi-to-sampling weight ratios by channel, qubit count, effective noise-parameter lane, and operation.
    ////////////////////////////////////////////////////////////
    std::unordered_map<
        uint8_t,
        std::unordered_map<std::size_t, std::unordered_map<std::int64_t, std::unordered_map<std::string, double>>>>
        operationWeights = {};

    ////////////////////////////////////////////////////////////
    /// @brief Quasi-distributions by channel, qubit count, and effective noise-parameter lane.
    ////////////////////////////////////////////////////////////
    std::unordered_map<
        uint8_t,
        std::unordered_map<std::size_t, std::unordered_map<std::int64_t, std::unordered_map<std::string, double>>>>
        quasiChannelDistributions = {};

    ////////////////////////////////////////////////////////////
    /// @brief In-memory event log-probability tables keyed by quantized noise parameter.
    ///
    /// This avoids rebuilding every localized channel distribution for each imported trial.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<std::int64_t, EventLogProbabilityData> eventLogProbabilityData = {};

    ////////////////////////////////////////////////////////////
    /// @brief Whether to use dedicated two-qubit channels for two-qubit gates.
    ///
    /// If true, applies a single two-qubit channel to two-qubit gates.
    /// If false, independently applies two single-qubit channels (one per qubit) to two-qubit gates.
    ////////////////////////////////////////////////////////////
    bool useTwoQubitChannels = USE_TWO_QUBIT_CHANNELS;

    ////////////////////////////////////////////////////////////
    /// @brief Physical-metric multiplier for single-qubit channel locations.
    ////////////////////////////////////////////////////////////
    double singleQubitPhysicalMetricMultiplier = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Physical-metric multiplier for dedicated two-qubit channel locations.
    ////////////////////////////////////////////////////////////
    double twoQubitPhysicalMetricMultiplier = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Whether configured per-location physical-metric values are relative multipliers.
    ////////////////////////////////////////////////////////////
    bool relativePhysicalMetricValues = true;

    ////////////////////////////////////////////////////////////
    /// @brief Global maximum quasi/sampling importance ratio before per-operation normalization.
    ////////////////////////////////////////////////////////////
    double maxImportanceWeight = 1.0;
};

////////////////////////////////////////////////////////////
/// @brief Selects an exact uniform subset from an equal-probability location group.
///
/// Floyd sampling stores only the smaller of the selected and excluded index sets.
/// Output order is unspecified; the caller sorts the complete fault configuration.
///
/// @param locations Unique localized schedule indices in the group.
/// @param count Number of indices to return, at most locations.size().
/// @return Distinct group members with equal probability for every subset of the requested size.
/// @throws std::invalid_argument If count exceeds the group size.
////////////////////////////////////////////////////////////
std::vector<std::size_t> SampleUniformLocations(const std::vector<std::size_t>& locations, const std::size_t count);

////////////////////////////////////////////////////////////
/// @brief Sums the largest fixed-count log-ratio contributions, respecting group multiplicities.
///
/// @param contributions Log-ratio bounds and their available location counts.
/// @param count Number of fault locations whose contributions are required.
/// @return Negative infinity when fewer than count fault locations have target support.
////////////////////////////////////////////////////////////
double SumLargestFixedCountContributions(std::vector<std::pair<double, std::size_t>> contributions, std::size_t count);

#endif  // LOCALIZATION_BASE_HPP
