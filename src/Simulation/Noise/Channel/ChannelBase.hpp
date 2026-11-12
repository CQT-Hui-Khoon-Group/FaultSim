////////////////////////////////////////////////////////////
/// @file ChannelBase.hpp
/// @brief Foundational abstract base class for quantum noise channel implementations and precise noise description.
///
/// WRST and AVG denote worst-case and average channel infidelity; CPTP means completely positive and
/// trace-preserving.
///
/// This file defines the ChannelBase class, which serves as the foundational abstract base class for all quantum
/// noise channel implementations used within FaultSim. ChannelBase manages
/// caching, file-based storage, infidelity computations, Kraus operator management, Pauli Transfer Matrix (PTM)
/// generation, stabilizer decomposition via convex and mixed-integer programming, and optimized sampling
/// distribution construction for precise quantum noise description and analysis.
///
/// @note Developer maintenance: the cache notes below apply when implementation changes alter
/// existing results or persisted formats under unchanged cache keys. Clear only affected entries
/// and recreate live channel/localization objects before reuse. Ordinary parameter changes use
/// the existing cache keys and validation; they do not require manual clearing. If a reference
/// sampling law changes, existing raw trials remain valid only with their original generating law;
/// clearing derived caches does not make those trials compatible with a different law.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CHANNEL_BASE_HPP
#define CHANNEL_BASE_HPP

#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <ClpSimplex.hpp>
#include <CoinPackedMatrix.hpp>
#include <CoinPackedVector.hpp>
#include <Eigen/Dense>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <unsupported/Eigen/KroneckerProduct>
#include <unsupported/Eigen/MatrixFunctions>
#include <utility>
#include <vector>

#include "ChannelCalculations.hpp"

////////////////////////////////////////////////////////////
/// @brief Directory path for persisted channel cache resources.
///
/// @return Path to the channel resource directory.
////////////////////////////////////////////////////////////
std::filesystem::path GetChannelDir();

////////////////////////////////////////////////////////////
/// @brief Lower WRST infidelity bound of the stable-region domain.
////////////////////////////////////////////////////////////
inline constexpr double MINIMUM_STABLE_DISTRIBUTION_INFIDELITY = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Smallest upper WRST infidelity endpoint of the stable-region domain; requested endpoints are raised to it.
////////////////////////////////////////////////////////////
inline constexpr double MINIMUM_STABLE_DISTRIBUTION_UPPER_INFIDELITY = 1e-1;

////////////////////////////////////////////////////////////
/// @brief Largest number of bisection or interpolation steps in one loop of a channel-strength search.
////////////////////////////////////////////////////////////
inline constexpr std::size_t CHANNEL_STRENGTH_SEARCH_MAXIMUM_ITERATIONS = 128;

////////////////////////////////////////////////////////////
/// @brief Smallest first probe strength when ChannelBase::SolveMonotoneChannelMetric() brackets a target metric.
////////////////////////////////////////////////////////////
inline constexpr double CHANNEL_STRENGTH_SEARCH_MINIMUM_PROBE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Fraction of the bracket width that an interpolated strength must keep from both bracket ends.
////////////////////////////////////////////////////////////
inline constexpr double CHANNEL_STRENGTH_INTERPOLATION_SAFEGUARD = 0.1;

////////////////////////////////////////////////////////////
/// @brief Absolute floor of the metric error allowed when a channel strength is resolved for a target metric.
////////////////////////////////////////////////////////////
inline constexpr double CHANNEL_STRENGTH_ABSOLUTE_METRIC_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Metric error allowed when a channel strength is resolved, as a fraction of the target metric.
////////////////////////////////////////////////////////////
inline constexpr double CHANNEL_STRENGTH_RELATIVE_METRIC_TOLERANCE = 1e-3;

////////////////////////////////////////////////////////////
/// @brief Number of WRST infidelities on the grid that validates a randomly generated channel definition.
////////////////////////////////////////////////////////////
inline constexpr std::size_t RANDOM_CHANNEL_VALIDATION_POINT_COUNT = 9;

////////////////////////////////////////////////////////////
/// @brief Lowest WRST infidelity on the grid that validates a randomly generated channel definition.
////////////////////////////////////////////////////////////
inline constexpr double RANDOM_CHANNEL_VALIDATION_MINIMUM_INFIDELITY = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Highest WRST infidelity on the grid that validates a randomly generated channel definition.
////////////////////////////////////////////////////////////
inline constexpr double RANDOM_CHANNEL_VALIDATION_MAXIMUM_INFIDELITY = 1e-1;

////////////////////////////////////////////////////////////
/// @brief Number of candidate definitions drawn before random channel generation gives up.
////////////////////////////////////////////////////////////
inline constexpr std::size_t RANDOM_CHANNEL_MAXIMUM_ATTEMPTS = 200;

////////////////////////////////////////////////////////////
/// @brief Divisor of the WRST infidelity giving a random definition's allowed normalization error and required
///        negativity, which is one percent of the infidelity.
////////////////////////////////////////////////////////////
inline constexpr double RANDOM_CHANNEL_VALIDATION_INFIDELITY_DIVISOR = 100.0;

////////////////////////////////////////////////////////////
/// @brief Number of persisted channel-payload kinds (ChannelBase::CacheIndex), each with one membership index file.
////////////////////////////////////////////////////////////
inline constexpr std::size_t CHANNEL_CACHE_INDEX_COUNT = 4;

////////////////////////////////////////////////////////////
/// @brief Number of channel cache index files: one membership file per payload kind, then the strength log.
////////////////////////////////////////////////////////////
inline constexpr std::size_t CHANNEL_CACHE_INDEX_FILE_COUNT = CHANNEL_CACHE_INDEX_COUNT + 1;

////////////////////////////////////////////////////////////
/// @struct StableChannelDistributionRegion
/// @brief Restricted-basis reference for one contiguous
///        range of canonical WRST channel infidelities.
///
/// Bounds are quantized channel-infidelity lanes; the lower lane is inclusive and the upper lane exclusive.
/// `referenceDistribution` is a signed decomposition certified at its cache tolerance and at
/// `referenceChannelInfidelityLane`, and every nonidentity coefficient meets the loader's normalized-magnitude
/// tolerance. Its labels must cover the active operations of every target in the region; target coefficients may
/// vanish.
////////////////////////////////////////////////////////////
struct StableChannelDistributionRegion {
    ////////////////////////////////////////////////////////////
    /// @brief Inclusive lower canonical WRST-infidelity lane.
    ////////////////////////////////////////////////////////////
    std::int64_t minimumChannelInfidelityLane = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Exclusive upper canonical WRST-infidelity lane.
    ////////////////////////////////////////////////////////////
    std::int64_t maximumChannelInfidelityLaneExclusive = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Canonical lane represented by @c referenceDistribution.
    ////////////////////////////////////////////////////////////
    std::int64_t referenceChannelInfidelityLane = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Exact signed stabilizer-channel decomposition used
    ///        as the restricted basis throughout this region.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> referenceDistribution;
};

////////////////////////////////////////////////////////////
/// @class ChannelBase
/// @brief Base class for quantum noise channels.
///
/// Provides shared logic for channel-strength resolution, Kraus/PTM generation, file-backed caches,
/// ownership of QuEST (Quantum Exact Simulation Toolkit) payloads, and sampling distributions across
/// single- and multi-qubit channel implementations.
////////////////////////////////////////////////////////////
class ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructor for ChannelBase.
    ///
    /// Creates the channel's cache folder, or loads its index snapshot. When `--clear-cache` is set or `ClearData`
    /// names the channel, first removes the index files and derived payload folders through ClearCachePath(), also
    /// when the folder does not exist yet, so each is cleared at most once per process and caches written later in the
    /// process survive further constructions.
    ///
    /// @param channelIdentifier The identifier for the channel.
    /// @param noiseRange Configured physical noise-parameter range; stored for GetChannelInfidelityRange() only.
    ////////////////////////////////////////////////////////////
    ChannelBase(const std::string& channelIdentifier, const std::tuple<double, double, std::size_t>& noiseRange);

    ////////////////////////////////////////////////////////////
    /// @brief Virtual destructor for ChannelBase.
    ///
    /// Ensures derived class destructors are called correctly
    /// when using base class pointers.
    ////////////////////////////////////////////////////////////
    virtual ~ChannelBase() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the Kraus operators for the specified canonical WRST channel infidelity.
    ///
    /// This function will check for precomputed Kraus operators; if they are
    /// unavailable, it will compute, cache, and save them for future use.
    ///
    /// @note If Kraus construction changes the channel at an existing key, clear its Kraus and PTM
    /// caches (including kraus_cache.bin and ptm_cache.bin), then the dependent caches documented
    /// by GetQuasiDistribution(). Calibration changes also require the GetStrength() invalidation.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity.
    /// @param numQubits The number of qubits in the channel.
    /// @return A vector of Kraus operators as complex matrices.
    ////////////////////////////////////////////////////////////
    virtual std::vector<Eigen::MatrixXcd> GetKrausOperators(double channelInfidelity, std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves immutable coherent Kraus expansions, without QuEST allocation.
    ///
    /// Cache construction is per-instance, as for the QuEST caches; concurrent first
    /// construction on a shared instance is unsupported. Clearing the cache does not
    /// invalidate shared expansions already held by callers.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity.
    /// @param numQubits Channel arity.
    /// @return Shared expansions retaining their lifetime across cache clearing.
    /// @throws std::runtime_error If the generated Kraus operators fail validation.
    ////////////////////////////////////////////////////////////
    std::shared_ptr<const KrausPauliExpansion> GetKrausPauliExpansion(double channelInfidelity, std::size_t numQubits)
        const;

    ////////////////////////////////////////////////////////////
    /// @brief Computes the Pauli Transfer Matrix (PTM) for a quantum channel.
    ///
    /// This function constructs the PTM for the current channel by applying the
    /// action of each Kraus operator on the Pauli basis vectors and calculating
    /// the resultant matrix in the Pauli basis representation.
    ///
    /// @note Changes to PTM construction or basis conventions require clearing affected PTM files
    /// and ptm_cache.bin, plus the decomposition-dependent caches listed by GetQuasiDistribution().
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity for retrieving
    ///        the appropriate Kraus operators.
    /// @param numQubits The number of qubits in the channel.
    /// @return The Pauli Transfer Matrix (PTM) as an Eigen::MatrixXd with dimension d^2 x d^2.
    ////////////////////////////////////////////////////////////
    Eigen::MatrixXd GetPauliTransferMatrix(double channelInfidelity, std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the quasi-distribution for a specified canonical WRST channel infidelity.
    ///
    /// The channel is written as a quasi-probability distribution over stabilizer channels, the decomposition of
    /// Bennink et al. (2017, arXiv:1703.00111). For supported one- and two-qubit targets inside the validated domain,
    /// this function selects the unique stable region containing the target and
    /// solves over that region's restricted stabilizer basis. A positive
    /// approximation tolerance instead requests a certified CPTP reconstruction;
    /// regional sampling profiles are retargeted by identity dilution when certification
    /// permits, then fitted on the region basis. If regional fitting fails, one- and
    /// two-qubit channels minimize approximate negativity on the exact incumbent's
    /// basis. Failed certification retains the exact incumbent. Targets below an existing
    /// region domain extend its lower boundary only after validation; otherwise
    /// additional lower regions are constructed without replacing the original references.
    /// Upper-domain extensions append regions and preserve existing coefficients and bounds.
    ///
    /// @note Changes to decomposition constraints, coefficient selection, or certification require
    /// clearing affected QuasiDistributions, SamplingDistributions, ApproximateQuasiDistributions
    /// (including .bound sidecars), ApproximateSamplingDistributions, and StableDistributionRegions,
    /// plus quasi_dist_cache.bin and sampling_dist_cache.bin. Also clear dependent localized
    /// sampling tables, fault-count distributions, reference coverage, imported statistics, and collation products.
    /// The same requirement applies to changes in the Calculate*ChannelDistribution helpers.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity for the quasi-distribution.
    /// @param numQubits The number of qubits in the channel.
    /// @param approximationTolerance Relative PTM reconstruction allowance in `[0, 1]`.
    /// @return Signed quasi-probability coefficients keyed by operation label.
    /// @throws std::invalid_argument If @p approximationTolerance is outside `[0, 1]` or nonfinite, or is positive
    ///         for a channel on more than two qubits.
    /// @throws std::runtime_error If decomposition or stable-region construction fails.
    ////////////////////////////////////////////////////////////
    virtual std::unordered_map<std::string, double> GetQuasiDistribution(
        double channelInfidelity,
        std::size_t numQubits,
        double approximationTolerance = 0.0) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves stable quasi-distribution regions for an arity.
    ///
    /// Returns the in-memory regions when available. Otherwise, validates and
    /// loads the persistent region cache or reconstructs and atomically saves it. Any exception from loading or
    /// validating the cache file, whatever its type, counts as an unreadable file: the rebuilt regions replace it, with
    /// a notice in verbose mode when the file was present.
    /// Extending the lower endpoint preserves existing regions and their reference coefficients.
    ///
    /// @param minimumChannelInfidelity Positive lower WRST endpoint required by localized strengths.
    /// @param numQubits Channel arity.
    /// @param maximumChannelInfidelity Requested WRST upper endpoint, raised to
    ///        at least 0.1 and capped by the generated channel's physical endpoint.
    ///        Existing wider cached regions are reused.
    /// @param approximationTolerance Relative PTM allowance; zero selects exact regions.
    /// @return Ordered nonoverlapping stable-distribution regions.
    /// @throws std::invalid_argument If @p numQubits is not one or two, an endpoint is nonfinite, the minimum is not
    ///         positive or exceeds the maximum, or @p approximationTolerance is nonfinite or outside `[0, 1]`.
    /// @throws std::runtime_error If valid regions cannot be constructed or saved.
    ////////////////////////////////////////////////////////////
    const std::vector<StableChannelDistributionRegion>& GetStableChannelDistributionRegions(
        std::size_t numQubits,
        double maximumChannelInfidelity = MINIMUM_STABLE_DISTRIBUTION_UPPER_INFIDELITY,
        double approximationTolerance = 0.0,
        double minimumChannelInfidelity = MINIMUM_STABLE_DISTRIBUTION_INFIDELITY) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the sampling distribution for a specified canonical WRST channel infidelity.
    ///
    /// This function converts the selected quasi-probability distribution into a
    /// non-negative sampling distribution used for Monte Carlo sampling, adapting the quasi-probability sampling of
    /// Bennink et al. (2017, arXiv:1703.00111). If the
    /// quasi-distribution is already non-negative, it is returned unchanged;
    /// otherwise non-identity terms are reweighted proportionally to absolute
    /// coefficient magnitude while preserving normalization.
    ///
    /// With zero tolerance, a distribution loaded from disk is checked against the operations of the current
    /// quasi-distribution only for one- and two-qubit channels at positive infidelity that either compute their
    /// quasi-distribution directly (ComputesQuasiDistributionDirectly()) or lie inside the stable
    /// channel-distribution regions; other loaded distributions are used as stored. Stable regions are built only
    /// for one- and two-qubit channels at positive infidelity without a direct construction. With a positive
    /// tolerance, a loaded approximate distribution is used only if every probability matches the one computed from
    /// the current quasi-distribution and the probabilities sum to one, both within 1e-12. Distributions already
    /// held in memory are returned unchanged.
    ///
    /// @note Changes to the sampling-probability mapping require clearing affected SamplingDistributions,
    /// ApproximateSamplingDistributions, and sampling_dist_cache.bin, plus dependent localized
    /// sampling tables, fault-count distributions, reference coverage, imported statistics, and collation.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity for the sampling distribution.
    /// @param numQubits The number of qubits in the channel.
    /// @param approximationTolerance Relative PTM reconstruction allowance in `[0, 1]`.
    /// @return A cached unordered map from operation name (string) to probability (double).
    /// @throws std::invalid_argument If @p approximationTolerance is outside `[0, 1]` or nonfinite.
    ////////////////////////////////////////////////////////////
    virtual const std::unordered_map<std::string, double>& GetSamplingDistribution(
        double channelInfidelity,
        std::size_t numQubits,
        double approximationTolerance = 0.0) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the configured physical noise-parameter range.
    ///
    /// The returned tuple contains the minimum, maximum, and resolution passed to the constructor. Channel
    /// calculations do not read it.
    ///
    /// @return Tuple `(min physical metric, max physical metric, resolution)`.
    ////////////////////////////////////////////////////////////
    virtual std::tuple<double, double, std::size_t> GetChannelInfidelityRange() const;

    ////////////////////////////////////////////////////////////
    /// @brief Reports unitary capability declared by the channel implementation.
    ///
    /// The base implementation returns false; it does not inspect Kraus operators.
    ///
    /// @return True only when a derived override declares unitary behavior.
    ////////////////////////////////////////////////////////////
    virtual bool IsUnitary() const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the upper endpoint used by strength calibration and sampling-region construction.
    ///
    /// Defaults to pi for unitary channels and one otherwise. Channels with a
    /// different strength coordinate override this bound.
    ///
    /// @param numQubits Number of qubits acted on by the channel.
    /// @return Maximum supported scalar strength.
    ////////////////////////////////////////////////////////////
    virtual double GetMaximumStrength(std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns whether the nonidentity sampling distribution is independent
    ///        of the channel's physical-metric value for the requested arity.
    ///
    /// This property permits an exact fixed-fault-count sampling fast path when
    /// every active localized location belongs to the same channel signature.
    ///
    /// @param numQubits Number of qubits acted on by the channel.
    /// @return True when conditioning on a nonidentity outcome removes all
    ///         physical-metric dependence.
    ////////////////////////////////////////////////////////////
    virtual bool HasParameterIndependentConditionalDistribution(std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns whether the zero-tolerance quasi-distribution comes from the channel's own
    ///        construction rather than from the stable channel-distribution regions.
    ///
    /// Decoder fault tables use the operations a direct construction samples, because the stable
    /// regions may describe the same channel with a different operation support.
    /// A channel that overrides GetQuasiDistribution with its own construction must return true here,
    /// or the decoder's fault table may miss operations the channel samples and minimum-weight perfect matching
    /// (MWPM) decoder setup can throw.
    ///
    /// @param numQubits Number of qubits acted on by the channel.
    /// @return False for the generic numerical decomposition.
    ////////////////////////////////////////////////////////////
    virtual bool ComputesQuasiDistributionDirectly(std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves a cached QuEST Kraus map for direct density-matrix evolution.
    ///
    /// Builds the map from @c GetKrausOperators on first use and owns the QuEST
    /// allocation through shared ownership. Copies may retain the payload after
    /// this object's caches are cleared or the object is destroyed.
    /// A temporary channel-sized register completes QuEST's CPTP validation before
    /// publication, preventing first-use validation writes to shared worker payloads.
    /// Cache containers remain per-instance; concurrent construction on one instance is unsupported.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity used to retrieve/build Kraus operators.
    /// @param numQubits Number of qubits acted on by the channel.
    /// @return Cached QuEST Kraus map.
    ////////////////////////////////////////////////////////////
    const KrausMap& GetQuestKrausMap(double channelInfidelity, std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves cached QuEST matrices for a trace-preserving Kraus channel.
    ///
    /// Preserves operator ordering and validates finite entries, dimensions and completeness
    /// once on construction. Shared matrix owners may outlive cache clearing; the returned
    /// vector reference is invalidated when this channel's cache is cleared.
    /// Single-operator channels also complete QuEST's unitary validation before publication.
    /// Operator entries are unchanged; QuEST's relevant validation metadata is ready for sharing.
    /// Cache containers remain per-instance; concurrent construction on one instance is unsupported.
    ///
    /// @param channelInfidelity Canonical WRST infidelity identifying the channel.
    /// @param numQubits Number of channel target qubits.
    /// @return Cached owning pointers to Kraus matrices with unchanged operator entries.
    /// @throws std::overflow_error If @p numQubits is zero or too large for a QuEST target count.
    /// @throws std::runtime_error If the Kraus representation is invalid.
    ////////////////////////////////////////////////////////////
    const std::vector<std::shared_ptr<CompMatr>>& GetQuestKrausMatrices(double channelInfidelity, std::size_t numQubits)
        const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves a cached QuEST dense matrix for unitary direct evolution.
    ///
    /// Uses @c GetQuestKrausMatrices and requires exactly one operator.
    /// QuEST's cached unitarity validation is completed before the matrix is shared.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity used to retrieve/build the unitary.
    /// @param numQubits Number of target qubits for the matrix.
    /// @return Cached QuEST dense matrix.
    /// @throws std::runtime_error If the channel does not have exactly one Kraus operator.
    ////////////////////////////////////////////////////////////
    const CompMatr& GetQuestCompMatr(double channelInfidelity, std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Clears in-memory Kraus-derived caches.
    ///
    /// Drops Eigen, coherent Pauli-expansion, and QuEST Kraus/matrix payloads. Disk cache
    /// markers, PTM caches, and sampling/quasi-distribution caches are preserved.
    ////////////////////////////////////////////////////////////
    void ClearKrausCaches() const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the channel identifier.
    ///
    /// This function provides a unique identifier for the noise channel,
    /// typically used for file naming or logging purposes.
    ///
    /// @param filesystemSafe Whether to escape characters that are unsafe in filenames.
    /// @return A string representing the unique identifier for the channel.
    ////////////////////////////////////////////////////////////
    std::string GetChannelIdentifier(bool filesystemSafe = false) const;

    ////////////////////////////////////////////////////////////
    /// @brief Clones the current ChannelBase-derived object.
    ///
    /// This function enables the creation of a copy of the derived channel
    /// object using polymorphism.
    ///
    /// @return A unique pointer to the cloned ChannelBase object.
    ////////////////////////////////////////////////////////////
    virtual std::unique_ptr<ChannelBase> Clone() const = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Generates Kraus operators for a specified channel strength.
    ///
    /// Derived classes should implement this function to generate Kraus
    /// operators specific to the noise channel model.
    ///
    /// @param channelStrength The channel strength parameter.
    /// @param numQubits The number of qubits in the channel.
    /// @return A vector of Kraus operators as complex matrices.
    ////////////////////////////////////////////////////////////
    virtual std::vector<Eigen::MatrixXcd> GenerateKrausOperators(double channelStrength, std::size_t numQubits)
        const = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Computes Kraus operators for a specified target channel infidelity.
    ///
    /// Resolves the channel strength for the requested WRST infidelity, then
    /// invokes the derived Kraus generator. Validation is performed by those
    /// called routines; this wrapper performs no additional check.
    /// Derived channels may provide an exact strength-resolution override.
    ///
    /// @param targetInfidelity Desired WRST channel infidelity.
    /// @param numQubits The number of qubits in the channel.
    /// @return A tuple containing a vector of Kraus operators as complex matrices with dimension d x d,
    ///         and the resolved channel strength (not the achieved infidelity).
    /// @throws std::invalid_argument If the target infidelity or arity is invalid.
    /// @throws std::runtime_error If the requested metric is unreachable or
    ///         the resulting Kraus representation is not physical.
    ////////////////////////////////////////////////////////////
    std::tuple<std::vector<Eigen::MatrixXcd>, double> ComputeKrausOperators(
        double targetInfidelity,
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Computes the channel strength at a given target infidelity.
    ///
    /// Generic monotone channel families are resolved with a safeguarded
    /// bracketed root solve. Derived channels may provide exact overrides.
    ///
    /// @param targetInfidelity Target WRST channel infidelity.
    /// @param numQubits The number of qubits in the channel.
    /// @return The channel strength at the target infidelity.
    /// @throws std::invalid_argument If the target lies outside @f$[0,1]@f$.
    /// @throws std::runtime_error If the target is unreachable or resolution fails.
    ////////////////////////////////////////////////////////////
    virtual double ComputeChannelStrengthAtTargetInfidelity(double targetInfidelity, std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Computes the channel strength at a given target average infidelity.
    ///
    /// Generic monotone channel families are resolved with a safeguarded
    /// bracketed root solve. Derived channels may provide exact overrides.
    ///
    /// @param targetInfidelity Target average channel infidelity.
    /// @param numQubits Channel arity.
    /// @return Channel strength that best matches @p targetInfidelity.
    /// @throws std::invalid_argument If the target lies outside @f$[0,1]@f$.
    /// @throws std::runtime_error If the target is unreachable or resolution fails.
    ////////////////////////////////////////////////////////////
    virtual double ComputeChannelStrengthAtTargetAverageInfidelity(double targetInfidelity, std::size_t numQubits)
        const;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves a configured physical noise parameter to the WRST key used by channel caches.
    ///
    /// @note Changes to metric conversion require clearing affected PhysicalMetrics mappings
    /// (resolved_worst_channel_infidelity.bin) and dependent localization and collation caches.
    /// If canonical WRST calibration changes too, follow GetStrength() invalidation.
    ///
    /// @param noiseParameter Value in the configured physical metric.
    /// @param numQubits Channel arity.
    /// @param physicalMetric Canonical physical metric identifier.
    /// @return Worst-case channel infidelity used by low-level channel caches.
    /// @throws std::invalid_argument If @p physicalMetric is not ChannelInfidelity, ChannelInfidelity(WRST) or
    ///         ChannelInfidelity(AVG).
    ////////////////////////////////////////////////////////////
    virtual double ResolveChannelInfidelity(
        double noiseParameter,
        std::size_t numQubits,
        const std::string& physicalMetric) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the channel strength that yields the specified channel infidelity.
    ///
    /// This function checks if the channel strength for the given infidelity is already cached.
    /// If not, it computes the channel strength using ComputeChannelStrengthAtTargetInfidelity,
    /// caches the result, and appends it to channel_strength_cache.bin as one record
    /// (ChannelBaseAppendCacheRecord()).
    ///
    /// @note Changes to strength calibration or infidelity evaluation require clearing affected
    /// channel_strength_cache.bin and PhysicalMetrics mappings, Kraus/PTM payloads and their indexes,
    /// and all decomposition-dependent caches listed by GetQuasiDistribution().
    ///
    /// @param infidelity The desired channel infidelity.
    /// @param numQubits The number of qubits in the channel.
    /// @return The channel strength that produces the specified infidelity.
    /// @throws std::runtime_error If a new strength cannot be appended to the strength log; the message names the log.
    ////////////////////////////////////////////////////////////
    double GetStrength(double infidelity, std::size_t numQubits) const;

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Resolves a target value of a monotone channel
    ///        metric with safeguarded bracket refinement.
    ///
    /// The evaluator must be callable as:
    ///
    /// @code
    /// std::optional<double> evaluateMetric(double strength)
    /// @endcode
    ///
    /// A finite contained value represents a physical channel
    /// and its metric. `std::nullopt` represents a strength at
    /// which channel construction is not physical. Exceptions
    /// produced while evaluating the metric itself remain
    /// failures.
    ///
    /// Strength probes are expanded until the target or the physical
    /// endpoint is bracketed. The resulting sign-changing bracket is
    /// refined with safeguarded interpolation and bisection fallback.
    ///
    /// @tparam MetricEvaluator Callable metric evaluator type.
    /// @param targetMetric Requested metric value.
    /// @param maximumStrength Configured strength upper bound.
    /// @param allowedError Allowed final metric error.
    /// @param evaluateMetric Physical-channel metric evaluator.
    /// @param errorContext Prefix used in diagnostic exceptions.
    /// @return Strength whose metric matches the requested target.
    /// @throws std::invalid_argument If the target metric or allowed error is negative, or the maximum
    ///         strength is not positive.
    /// @throws std::runtime_error If the target is unreachable or
    ///         the bracketed solve cannot meet the tolerance.
    ////////////////////////////////////////////////////////////
    template <typename MetricEvaluator>
    double SolveMonotoneChannelMetric(
        double targetMetric,
        double maximumStrength,
        double allowedError,
        MetricEvaluator&& evaluateMetric,
        const std::string& errorContext) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads Kraus operators from a file for a specified canonical WRST channel infidelity.
    ///
    /// The file holds a native uint64 matrix dimension @f$d=2^n@f$, then one or more native complex-double
    /// @f$d\times d@f$ matrices in Eigen storage order. No operator count is stored, so the payload size must be a
    /// positive multiple of one matrix. Completeness is not checked here.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity for which to load the Kraus operators.
    /// @param numQubits The number of qubits in the channel.
    /// @return A vector of Kraus operators as complex matrices.
    /// @throws std::runtime_error If the file cannot be read, has the wrong dimension or size, or holds a
    ///         nonfinite entry.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> LoadKrausFromFile(double channelInfidelity, std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves Kraus operators to a file for caching.
    ///
    /// Writes the format documented by LoadKrausFromFile() to a unique temporary file in the same folder, checks
    /// the stream, renames it into place, and only then appends a native uint64 arity and double infidelity to
    /// the cache index.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity associated with the Kraus operators.
    /// @param numQubits The number of qubits in the channel.
    /// @param krausOps Kraus operators to save as complex matrices.
    /// @throws std::runtime_error If the set is empty, the matrices are not equal square matrices, or a write
    ///         fails.
    ////////////////////////////////////////////////////////////
    void SaveKrausToFile(double channelInfidelity, std::size_t numQubits, const std::vector<Eigen::MatrixXcd>& krausOps)
        const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads the Pauli Transfer Matrix (PTM) from a file for a specified canonical WRST channel infidelity.
    ///
    /// The file holds a native uint64 dimension @f$D=4^n@f$ and exactly one native-double @f$D\times D@f$ matrix in
    /// Eigen storage order.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity for which to load the PTM.
    /// @param numQubits The number of qubits in the channel.
    /// @return The Pauli Transfer Matrix as an Eigen::MatrixXd with dimension d^2 x d^2.
    /// @throws std::runtime_error If the file cannot be read, has the wrong dimension or size, or holds a
    ///         nonfinite entry.
    ////////////////////////////////////////////////////////////
    Eigen::MatrixXd LoadPTMFromFile(double channelInfidelity, std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves the Pauli Transfer Matrix (PTM) to a file for caching.
    ///
    /// Writes the format documented by LoadPTMFromFile() to a unique temporary file in the same folder, checks
    /// the stream, renames it into place, and only then appends the arity/infidelity cache-index record.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity associated with the PTM.
    /// @param numQubits The number of qubits in the channel.
    /// @param channelPTM The Pauli Transfer Matrix to save with dimension d^2 x d^2.
    /// @throws std::runtime_error If the matrix is not square or a write fails.
    ////////////////////////////////////////////////////////////
    void SavePTMToFile(double channelInfidelity, std::size_t numQubits, const Eigen::MatrixXd& channelPTM) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads the quasi-distribution from a file for a specified canonical WRST channel infidelity.
    ///
    /// The native format is size_t entry count, then size_t label length,
    /// label bytes, and double coefficient per entry. Checks field limits,
    /// finite coefficients, unique nonempty labels, and absence of trailing data;
    /// this reader does not verify channel reconstruction.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity for which to load the quasi-distribution.
    /// @param numQubits The number of qubits in the channel.
    /// @return A map of operation names to probabilities.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> LoadQuasiDistributionFromFile(
        double channelInfidelity,
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves the quasi-distribution to a file for caching.
    ///
    /// Writes the labeled-map format documented by LoadQuasiDistributionFromFile()
    /// through a sibling temporary file and rename, then appends an arity/infidelity
    /// cache-index record. Coefficients may be negative.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity associated with the quasi-distribution.
    /// @param numQubits The number of qubits in the channel.
    /// @param distribution The quasi-distribution to save.
    ////////////////////////////////////////////////////////////
    void SaveQuasiDistributionToFile(
        double channelInfidelity,
        std::size_t numQubits,
        const std::unordered_map<std::string, double>& distribution) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads a tolerance-specific approximate quasi-distribution.
    ///
    /// Uses the native format and structural checks of LoadQuasiDistributionFromFile(), then reads the
    /// `.bound` sidecar and checks that the map's proxy negativity does not exceed it. GetQuasiDistribution()
    /// certifies the loaded map with CertifyApproximateDistribution().
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity.
    /// @param numQubits Channel arity.
    /// @param approximationTolerance Relative PTM reconstruction allowance.
    /// @return Cached signed quasi-probability coefficients.
    /// @throws std::runtime_error If the file or sidecar is invalid or the map exceeds its stored bound.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> LoadApproximateQuasiDistributionFromFile(
        double channelInfidelity,
        std::size_t numQubits,
        double approximationTolerance) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves a tolerance-specific approximate quasi-distribution.
    ///
    /// Uses the labeled-map format and temporary-file replacement described by
    /// SaveQuasiDistributionToFile(), without an appended cache-index record. Also writes the map's
    /// conditional negativity to a `.bound` sidecar read by LoadApproximateQuasiDistributionFromFile().
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity.
    /// @param numQubits Channel arity.
    /// @param approximationTolerance Relative PTM reconstruction allowance.
    /// @param distribution Signed quasi-probability coefficients to persist.
    ////////////////////////////////////////////////////////////
    void SaveApproximateQuasiDistributionToFile(
        double channelInfidelity,
        std::size_t numQubits,
        double approximationTolerance,
        const std::unordered_map<std::string, double>& distribution) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads the sampling distribution from a file for a specified canonical WRST channel infidelity.
    ///
    /// Uses the labeled-map format and structural checks described by
    /// LoadQuasiDistributionFromFile(); this reader does not enforce nonnegativity
    /// or normalization.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity for which to load the sampling distribution.
    /// @param numQubits The number of qubits in the channel.
    /// @return A map of operation names to probabilities.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> LoadSamplingDistributionFromFile(
        double channelInfidelity,
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves the sampling distribution to a file for caching.
    ///
    /// Uses the same native map format, temporary-file replacement, and cache-index
    /// record as SaveQuasiDistributionToFile(). Normalization is the caller's responsibility.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity associated with the sampling distribution.
    /// @param numQubits The number of qubits in the channel.
    /// @param distribution The sampling distribution to save.
    ////////////////////////////////////////////////////////////
    void SaveSamplingDistributionToFile(
        double channelInfidelity,
        std::size_t numQubits,
        const std::unordered_map<std::string, double>& distribution) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads a tolerance-specific approximate sampling distribution.
    ///
    /// Uses the format and structural checks of LoadSamplingDistributionFromFile().
    /// The caller checks agreement with the current quasi-distribution.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity.
    /// @param numQubits Channel arity.
    /// @param approximationTolerance Relative PTM reconstruction allowance.
    /// @return Cached nonnegative sampling probabilities.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> LoadApproximateSamplingDistributionFromFile(
        double channelInfidelity,
        std::size_t numQubits,
        double approximationTolerance) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves a tolerance-specific approximate sampling distribution.
    ///
    /// Uses the native map format and temporary-file replacement described by
    /// SaveSamplingDistributionToFile(), without an appended cache-index record.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity.
    /// @param numQubits Channel arity.
    /// @param approximationTolerance Relative PTM reconstruction allowance.
    /// @param distribution Nonnegative sampling probabilities to persist.
    ////////////////////////////////////////////////////////////
    void SaveApproximateSamplingDistributionToFile(
        double channelInfidelity,
        std::size_t numQubits,
        double approximationTolerance,
        const std::unordered_map<std::string, double>& distribution) const;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs stable restricted-basis regions for an arity.
    ///
    /// Builds compact supports by normalized candidate pruning and partitions the validated WRST domain into
    /// contiguous half-open regions that pass continuation and sampled interior checks. These numerical checks
    /// cover a subset of lanes. When a region is extended to a new target, labels of that target's unrestricted
    /// solution that the support lacks are added only if they enlarge the support's PTM span; other support
    /// unions are not span-checked.
    /// When support expansion recovers all unrestricted labels, reuses their
    /// coefficients if reconstruction passes, then applies the same reference
    /// cleanup and region checks. Compact support selection retains only
    /// validated solutions. Restricted solves share CalculateChannelDistribution()
    /// numerical recovery with runtime continuation, amplifying weak-noise
    /// residuals before solving and rescaling the resulting coefficients. Positive-tolerance
    /// regions use certified approximate solves and continuation of the reconstructed PTM.
    /// Reference selection compares conditional sampling envelopes; approximate candidates
    /// also test a shared stochastic mixture, accepting it only after certifying physicality, WRST
    /// infidelity, the PTM-distance bound on the nonidentity weight, and the approximation error.
    /// Exact regions may enlarge the reference basis with unrestricted labels when that lowers the
    /// sampling envelope within the conditional-negativity allowance.
    ///
    /// @note Changes to region construction, continuation, or validation require clearing affected
    /// StableDistributionRegions files, including tolerance-specific lanes. Clear derived quasi/sampling
    /// distributions and downstream caches as documented by GetQuasiDistribution(), since their
    /// coefficients can depend on the selected region basis.
    ///
    /// @param minimumChannelInfidelity Positive lower WRST endpoint required by localized strengths.
    /// @param numQubits Channel arity.
    /// @param maximumChannelInfidelity Requested upper WRST infidelity, capped by
    ///        the generated channel's physical endpoint.
    /// @param approximationTolerance Relative PTM allowance; zero selects exact regions.
    /// @return Ordered nonoverlapping stable-distribution regions.
    /// @throws std::invalid_argument If @p numQubits is not one or two.
    /// @throws std::runtime_error If validated contiguous coverage cannot be constructed.
    ////////////////////////////////////////////////////////////
    std::vector<StableChannelDistributionRegion> ConstructStableChannelDistributionRegions(
        std::size_t numQubits,
        double maximumChannelInfidelity = MINIMUM_STABLE_DISTRIBUTION_UPPER_INFIDELITY,
        double approximationTolerance = 0.0,
        double minimumChannelInfidelity = MINIMUM_STABLE_DISTRIBUTION_INFIDELITY) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads and validates stable regions for an arity from disk.
    ///
    /// Checks contiguous bounds, reference coefficient magnitudes, normalization,
    /// and reference-channel reconstruction. It does not repeat interior solves.
    /// The binary layout is documented by SaveStableChannelDistributionRegionsToFile().
    ///
    /// @param numQubits Channel arity.
    /// @param approximationTolerance Relative PTM allowance; zero selects exact regions.
    /// @param minimumChannelInfidelity Positive lower WRST endpoint required by localized strengths.
    /// @return Loaded ordered stable-distribution regions.
    /// @throws std::runtime_error If the file is absent, malformed, incomplete, noncontiguous, extends past the
    ///         physical maximum, or contains an invalid reference decomposition.
    ////////////////////////////////////////////////////////////
    std::vector<StableChannelDistributionRegion> LoadStableChannelDistributionRegionsFromFile(
        std::size_t numQubits,
        double approximationTolerance = 0.0,
        double minimumChannelInfidelity = MINIMUM_STABLE_DISTRIBUTION_INFIDELITY) const;

    ////////////////////////////////////////////////////////////
    /// @brief Atomically saves stable regions for an arity to disk.
    ///
    /// Writes native uint64 region count; per region, three int64 lanes (lower,
    /// upper-exclusive, reference) and uint64 entry count; per sorted label,
    /// uint64 byte length, label bytes, and double coefficient. Uses a unique sibling
    /// temporary file and rename. The caller supplies validated regions.
    ///
    /// @param numQubits Channel arity.
    /// @param regions Ordered stable-distribution regions.
    /// @param approximationTolerance Relative PTM allowance identifying the cache lane.
    /// @throws std::runtime_error If the cache file cannot be written or replaced.
    ////////////////////////////////////////////////////////////
    void SaveStableChannelDistributionRegionsToFile(
        std::size_t numQubits,
        const std::vector<StableChannelDistributionRegion>& regions,
        double approximationTolerance = 0.0) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads this channel's resolved-infidelity log for @p physicalMetric once and returns its path.
    ///
    /// The log is `PhysicalMetrics/<metric>/resolved_worst_channel_infidelity.bin` in the channel cache folder. On the
    /// first call for @p physicalMetric its records are read into the in-memory mapping; a log that fails to load
    /// is deleted, because later appends would stay misaligned behind a partial record, and is rebuilt by later
    /// resolutions. Later calls only return the path.
    ///
    /// @param physicalMetric Canonical physical metric of the log.
    /// @return Path of the log, for appending newly resolved entries.
    /// @throws std::filesystem::filesystem_error If a log that failed to load cannot be deleted.
    ////////////////////////////////////////////////////////////
    std::filesystem::path LoadResolvedChannelInfidelityCache(const std::string& physicalMetric) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads resolved physical-metric-to-WRST infidelity mappings from a cache file.
    ///
    /// Reads native uint64 arity and two doubles per record until the end of the file. The file size must be a whole
    /// number of records and every value finite; entries are stored only after the whole file passes.
    ///
    /// @param cacheFilePath File containing `(numQubits, physicalMetricValue, resolvedWrstInfidelity)` records.
    /// @param physicalMetric Canonical physical metric represented by the cache file.
    /// @throws std::runtime_error If the file cannot be read, ends in a partial record, or holds a nonfinite value.
    ////////////////////////////////////////////////////////////
    void LoadResolvedChannelInfidelityCacheFromFile(
        const std::filesystem::path& cacheFilePath,
        const std::string& physicalMetric) const;

    ////////////////////////////////////////////////////////////
    /// @brief Appends a resolved physical-metric-to-WRST infidelity mapping to a cache file.
    ///
    /// Appends a native uint64 arity and two doubles (input metric, resolved WRST) as one record
    /// (ChannelBaseAppendCacheRecord()); the folder is created when missing.
    ///
    /// @param cacheFilePath File to append the record to.
    /// @param numQubits Channel arity.
    /// @param noiseParameter Value in the configured physical metric.
    /// @param resolvedWrstInfidelity Resolved worst-case channel infidelity.
    /// @throws std::runtime_error If the record cannot be appended; the message names @p cacheFilePath.
    /// @throws std::filesystem::filesystem_error If the folder cannot be created.
    ////////////////////////////////////////////////////////////
    void SaveResolvedChannelInfidelityCacheEntryToFile(
        const std::filesystem::path& cacheFilePath,
        std::size_t numQubits,
        double noiseParameter,
        double resolvedWrstInfidelity) const;

    ////////////////////////////////////////////////////////////
    /// @brief Owning pointer for QuEST KrausMap payloads.
    ////////////////////////////////////////////////////////////
    using QuestKrausMapPtr = std::shared_ptr<KrausMap>;

    ////////////////////////////////////////////////////////////
    /// @brief Owning pointer for QuEST CompMatr payloads.
    ////////////////////////////////////////////////////////////
    using QuestCompMatrPtr = std::shared_ptr<CompMatr>;

    ////////////////////////////////////////////////////////////
    /// @brief Channel identifier including normalized channel arguments.
    ////////////////////////////////////////////////////////////
    std::string channelIdentifier;

    ////////////////////////////////////////////////////////////
    /// @brief Configured physical noise-parameter range passed to the constructor; returned by
    ///        GetChannelInfidelityRange() and not read by channel calculations.
    ////////////////////////////////////////////////////////////
    std::tuple<double, double, std::size_t> channelInfidelityRange;

    ////////////////////////////////////////////////////////////
    /// @enum CacheIndex
    /// @brief Identifies a persisted channel-payload membership index.
    ////////////////////////////////////////////////////////////
    enum class CacheIndex {
      ////////////////////////////////////////////////////////////
      /// @brief Saved Kraus-operator payloads.
      ////////////////////////////////////////////////////////////
      KRAUS,

      ////////////////////////////////////////////////////////////
      /// @brief Saved Pauli-transfer matrices.
      ////////////////////////////////////////////////////////////
      PTM,

      ////////////////////////////////////////////////////////////
      /// @brief Saved quasi-distributions.
      ////////////////////////////////////////////////////////////
      QUASI_DISTRIBUTION,

      ////////////////////////////////////////////////////////////
      /// @brief Saved sampling distributions.
      ////////////////////////////////////////////////////////////
      SAMPLING_DISTRIBUTION
    };

    ////////////////////////////////////////////////////////////
    /// @brief Maps channel arity to persisted canonical infidelity lanes.
    ////////////////////////////////////////////////////////////
    using CacheMembership = std::unordered_map<std::size_t, std::unordered_set<std::int64_t>>;

    ////////////////////////////////////////////////////////////
    /// @brief Per-arity lane overrides: true adds an entry; false suppresses a shared entry.
    ////////////////////////////////////////////////////////////
    using CacheMembershipOverrides = std::unordered_map<std::size_t, std::unordered_map<std::int64_t, bool>>;

    ////////////////////////////////////////////////////////////
    /// @struct ChannelCacheIndexes
    /// @brief Immutable indexes and their source bytes for one channel-cache directory.
    ///
    /// Membership records which payloads may be loaded; it does not own their matrices
    /// or distributions. Per-instance overrides track later writes and failed loads
    /// without mutating a snapshot shared with other channel instances.
    ////////////////////////////////////////////////////////////
    struct ChannelCacheIndexes {
        ////////////////////////////////////////////////////////////
        /// @brief Payload indexes in CacheIndex order.
        ////////////////////////////////////////////////////////////
        std::array<CacheMembership, CHANNEL_CACHE_INDEX_COUNT> membership;

        ////////////////////////////////////////////////////////////
        /// @brief Persisted strength values indexed by arity and canonical infidelity lane.
        ////////////////////////////////////////////////////////////
        std::unordered_map<std::size_t, std::unordered_map<std::int64_t, double>> strengths;

        ////////////////////////////////////////////////////////////
        /// @brief Exact contents of the four membership files followed by the strength file.
        ////////////////////////////////////////////////////////////
        std::array<std::string, CHANNEL_CACHE_INDEX_FILE_COUNT> serializedFiles;
    };

    ////////////////////////////////////////////////////////////
    /// @brief Tests local membership overrides before the shared disk index.
    ///
    /// @param index Payload index to query.
    /// @param numQubits Channel arity.
    /// @param infidelityLane Quantized canonical channel infidelity.
    /// @return Whether this instance considers the indexed payload available.
    ////////////////////////////////////////////////////////////
    bool HasCachedIndex(CacheIndex index, std::size_t numQubits, std::int64_t infidelityLane) const;

    ////////////////////////////////////////////////////////////
    /// @brief Updates payload membership for this instance without changing the shared snapshot.
    ///
    /// @param index Payload index to update.
    /// @param numQubits Channel arity.
    /// @param infidelityLane Quantized canonical channel infidelity.
    /// @param available True adds an entry; false suppresses a shared entry after a load failure.
    ////////////////////////////////////////////////////////////
    void SetCachedIndex(CacheIndex index, std::size_t numQubits, std::int64_t infidelityLane, bool available) const;

    ////////////////////////////////////////////////////////////
    /// @brief Clears this instance's index snapshot, overrides, and locally resolved strengths.
    ///
    /// Does not delete files or clear operator/distribution payload caches.
    ////////////////////////////////////////////////////////////
    void ClearCacheIndexes() const;

    ////////////////////////////////////////////////////////////
    /// @brief Clears a channel family's caches so they are rebuilt from the channel definition.
    ///
    /// Removes every channel-cache folder whose name contains the filesystem-safe @p familyIdentifier at its start
    /// or after `_` (the channel, its weighted variants and channels that wrap it), the localization caches that
    /// depend on it, and this instance's index snapshot. Each family is cleared at most once per process for each
    /// channel directory, and each path at most once, so caches written after the first clear are kept; later calls
    /// for the same family return without scanning.
    ///
    /// @param familyIdentifier Canonical identifier of a base channel or of one variant.
    ////////////////////////////////////////////////////////////
    void ClearChannelFamilyCaches(const std::string& familyIdentifier) const;

    ////////////////////////////////////////////////////////////
    /// @brief Applies a `ClearData` request for a generated channel.
    ///
    /// When `ClearData` names @p baseIdentifier, clears the whole family with ClearChannelFamilyCaches(); otherwise,
    /// when it names this channel's own identifier, clears only this variant's family. Because the definition is
    /// derived from the identifier, the channel then regenerates identically.
    ///
    /// @param baseIdentifier Canonical identifier of the base channel that this variant shares its definition with.
    ////////////////////////////////////////////////////////////
    void ClearRequestedFamilyCaches(const std::string& baseIdentifier) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns exact stable regions for the channel's current definition, from the region cache when possible.
    ///
    /// Loads the region cache file with LoadStableChannelDistributionRegionsFromFile(), which accepts it only when its
    /// references reconstruct the current channel. Any exception from loading or validating the file, whatever its
    /// type, counts as an unreadable file: the regions are then constructed, and the file is neither deleted nor
    /// overwritten. Nothing is saved, so generation can test candidate definitions and save the regions of the
    /// accepted one, which replace an unreadable file.
    ///
    /// @param numQubits Channel arity.
    /// @return The regions, and true when they were constructed rather than loaded.
    /// @throws std::runtime_error If construction fails.
    ////////////////////////////////////////////////////////////
    std::pair<std::vector<StableChannelDistributionRegion>, bool> LoadOrConstructStableChannelDistributionRegions(
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Shared disk-index snapshot captured during construction, or null before loading/after clearing.
    ///
    /// Later disk writes do not mutate this snapshot; instance-local overrides track local changes.
    ////////////////////////////////////////////////////////////
    mutable std::shared_ptr<const ChannelCacheIndexes> sharedCacheIndexes;

    ////////////////////////////////////////////////////////////
    /// @brief Per-instance membership changes relative to the shared snapshot.
    ////////////////////////////////////////////////////////////
    mutable std::array<CacheMembershipOverrides, CHANNEL_CACHE_INDEX_COUNT> cacheMembershipOverrides;

    ////////////////////////////////////////////////////////////
    /// @brief Cached Kraus operator payloads.
    ///
    /// Maps qubit count -> infidelity lane -> Kraus operators.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<std::size_t, std::unordered_map<std::int64_t, std::vector<Eigen::MatrixXcd>>>
        cachedKrausOperators;

    ////////////////////////////////////////////////////////////
    /// @brief Immutable coherent expansions indexed by arity and canonical infidelity lane.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<
        std::size_t,
        std::unordered_map<std::int64_t, std::shared_ptr<const KrausPauliExpansion>>>
        cachedKrausPauliExpansions;

    ////////////////////////////////////////////////////////////
    /// @brief Cached QuEST KrausMap payloads.
    ///
    /// Maps qubit count -> infidelity lane -> owned, prevalidated QuEST KrausMap.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<std::size_t, std::unordered_map<std::int64_t, QuestKrausMapPtr>> cachedQuestKrausMaps;

    ////////////////////////////////////////////////////////////
    /// @brief Cached ordered QuEST Kraus matrices for direct statevector evolution.
    ///
    /// Maps qubit count -> infidelity lane -> shared operator matrices. Single-operator
    /// payloads have completed QuEST's unitary validation before publication.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<std::size_t, std::unordered_map<std::int64_t, std::vector<QuestCompMatrPtr>>>
        cachedQuestKrausMatrices;

    ////////////////////////////////////////////////////////////
    /// @brief Cached sampling-distribution payloads.
    ///
    /// Maps qubit count -> infidelity lane -> operation probabilities.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<std::size_t, std::unordered_map<std::int64_t, std::unordered_map<std::string, double>>>
        cachedSamplingDistributions;

    ////////////////////////////////////////////////////////////
    /// @brief Approximate quasi-distributions keyed by tolerance, arity, and infidelity lane.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<
        std::int64_t,
        std::unordered_map<std::size_t, std::unordered_map<std::int64_t, std::unordered_map<std::string, double>>>>
        cachedApproximateQuasiDistributions;

    ////////////////////////////////////////////////////////////
    /// @brief Approximate sampling distributions keyed by tolerance, arity, and infidelity lane.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<
        std::int64_t,
        std::unordered_map<std::size_t, std::unordered_map<std::int64_t, std::unordered_map<std::string, double>>>>
        cachedApproximateSamplingDistributions;

    ////////////////////////////////////////////////////////////
    /// @brief Cached stable regions keyed by approximation tolerance and channel arity.
    ///
    /// Each vector is ordered by its inclusive lower lane and forms a
    /// nonoverlapping partition of the validated WRST-infidelity domain.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<
        std::int64_t,
        std::unordered_map<std::size_t, std::vector<StableChannelDistributionRegion>>>
        cachedStableChannelDistributionRegions;

    ////////////////////////////////////////////////////////////
    /// @brief Per-instance channel strengths, overriding values in the shared disk snapshot.
    ///
    /// Maps qubit count to canonical infidelity lane to channel strength.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<std::size_t, std::unordered_map<std::int64_t, double>> cachedChannelStrengths;

    ////////////////////////////////////////////////////////////
    /// @brief Cached physical metric values resolved to canonical WRST channel infidelities.
    ///
    /// Maps physical metric -> qubit count -> metric-value lane -> WRST channel infidelity.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<std::string, std::unordered_map<std::size_t, std::unordered_map<std::int64_t, double>>>
        cachedResolvedChannelInfidelities;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Reads the five index files and reuses the last parsed snapshot when bytes match.
    ///
    /// Serializes reads with in-process index writes. Missing files supply empty indexes.
    /// Every call reads the files; matching bytes allow reuse of parsed results.
    /// Live instances retain their prior snapshots, so do not edit these files while a run is using them. An index
    /// file that cannot be read, ends in a partial record, or holds a nonfinite value is deleted and treated as empty,
    /// so its payloads are recomputed and indexed again.
    ///
    /// @param directory Channel-cache directory, resolved before comparison.
    /// @return Immutable parsed indexes; membership files precede the strength file.
    /// @throws std::filesystem::filesystem_error If a damaged index file cannot be removed.
    ////////////////////////////////////////////////////////////
    static std::shared_ptr<const ChannelCacheIndexes> LoadCacheIndexes(const std::filesystem::path& directory);

    ////////////////////////////////////////////////////////////
    /// @brief Parses native binary index records into an immutable snapshot.
    ///
    /// Membership records contain uint64 arity and double infidelity; strength records
    /// append a double strength. Infidelities are quantized with QuantizeDouble.
    /// Duplicate strengths use the last record. The files hold whole records, as LoadCacheIndexes() ensures.
    ///
    /// @param serializedFiles Four membership files followed by the strength file.
    /// @return Parsed indexes retaining their source bytes for exact reuse checks.
    ////////////////////////////////////////////////////////////
    static std::shared_ptr<const ChannelCacheIndexes> ParseCacheIndexes(
        std::array<std::string, CHANNEL_CACHE_INDEX_FILE_COUNT> serializedFiles);

    ////////////////////////////////////////////////////////////
    /// @brief Lists the channel-cache folders named after a channel or variant identifier.
    ///
    /// A folder matches when its name contains the filesystem-safe identifier at its start or after `_`.
    ///
    /// @param familyIdentifier Canonical identifier of a base channel or variant.
    /// @return Matching entries of the channel directory.
    ////////////////////////////////////////////////////////////
    static std::vector<std::filesystem::path> FindChannelFamilyPaths(const std::string& familyIdentifier);
};

template <typename MetricEvaluator>
double ChannelBase::SolveMonotoneChannelMetric(
    double targetMetric,
    double maximumStrength,
    double allowedError,
    MetricEvaluator&& evaluateMetric,
    const std::string& errorContext) const {
  if (targetMetric < 0.0) {
    throw std::invalid_argument(errorContext + ": target metric must be nonnegative.");
  }
  if (maximumStrength <= 0.0) {
    throw std::invalid_argument(errorContext + ": maximum strength must be positive.");
  }
  if (allowedError < 0.0) {
    throw std::invalid_argument(errorContext + ": allowed error must be nonnegative.");
  }
  if (targetMetric == 0.0) {
    return 0.0;
  }

  std::unordered_map<std::int64_t, std::optional<double>> evaluatedMetrics;
  const auto Evaluate = [&](double channelStrength) -> std::optional<double> {
    const double boundedStrength = std::clamp(channelStrength, 0.0, maximumStrength);
    const std::int64_t strengthLane = QuantizeDouble(boundedStrength);
    const auto cachedIt = evaluatedMetrics.find(strengthLane);
    if (cachedIt != evaluatedMetrics.end()) {
      return cachedIt->second;
    }

    std::optional<double> metricValue = evaluateMetric(boundedStrength);
    evaluatedMetrics.emplace(strengthLane, metricValue);
    return metricValue;
  };

  const std::optional<double> zeroMetric = Evaluate(0.0);
  if (!zeroMetric.has_value()) {
    throw std::runtime_error(errorContext + ": the channel is not physical at zero strength.");
  }
  if (zeroMetric.value() > targetMetric + allowedError) {
    throw std::runtime_error(
        errorContext + ": requested metric " + std::to_string(targetMetric) + " is below the minimum achieved metric " +
        std::to_string(zeroMetric.value()) + ".");
  }

  double lowerStrength = 0.0;
  double lowerMetric = zeroMetric.value();
  double upperStrength = std::clamp(targetMetric, CHANNEL_STRENGTH_SEARCH_MINIMUM_PROBE, maximumStrength);
  double upperMetric = lowerMetric;
  bool targetBracketed = false;
  bool physicalEndpointFound = false;

  while (!targetBracketed && !physicalEndpointFound) {
    const std::optional<double> probeMetric = Evaluate(upperStrength);
    if (!probeMetric.has_value()) {
      double physicalStrength = lowerStrength;
      double physicalMetric = lowerMetric;
      double nonphysicalStrength = upperStrength;

      for (std::size_t iteration = 0; iteration < CHANNEL_STRENGTH_SEARCH_MAXIMUM_ITERATIONS; ++iteration) {
        const double midpoint = physicalStrength + 0.5 * (nonphysicalStrength - physicalStrength);
        if (QuantizeDouble(midpoint) == QuantizeDouble(physicalStrength) ||
            QuantizeDouble(midpoint) == QuantizeDouble(nonphysicalStrength)) {
          break;
        }

        const std::optional<double> midpointMetric = Evaluate(midpoint);
        if (!midpointMetric.has_value()) {
          nonphysicalStrength = midpoint;
          continue;
        }
        if (midpointMetric.value() + allowedError < physicalMetric) {
          throw std::runtime_error(errorContext + ": metric decreased while locating the physical endpoint.");
        }

        physicalStrength = midpoint;
        physicalMetric = midpointMetric.value();
        if (std::abs(physicalMetric - targetMetric) <= allowedError) {
          const std::optional<double> finalMetric = evaluateMetric(physicalStrength);
          if (!finalMetric.has_value() || std::abs(finalMetric.value() - targetMetric) > allowedError) {
            throw std::runtime_error(errorContext + ": physical-endpoint result failed final validation.");
          }
          return physicalStrength;
        }
        if (physicalMetric >= targetMetric) {
          upperStrength = physicalStrength;
          upperMetric = physicalMetric;
          targetBracketed = true;
          break;
        }
      }

      if (!targetBracketed) {
        lowerStrength = physicalStrength;
        lowerMetric = physicalMetric;
        physicalEndpointFound = true;
      }
      break;
    }

    if (probeMetric.value() + allowedError < lowerMetric) {
      throw std::runtime_error(errorContext + ": metric decreased while expanding the strength bracket.");
    }
    upperMetric = probeMetric.value();
    if (std::abs(upperMetric - targetMetric) <= allowedError) {
      const std::optional<double> finalMetric = evaluateMetric(upperStrength);
      if (!finalMetric.has_value() || std::abs(finalMetric.value() - targetMetric) > allowedError) {
        throw std::runtime_error(errorContext + ": expanded-bracket result failed final validation.");
      }
      return upperStrength;
    }
    if (upperMetric >= targetMetric) {
      targetBracketed = true;
      break;
    }

    lowerStrength = upperStrength;
    lowerMetric = upperMetric;
    if (upperStrength == maximumStrength) {
      physicalEndpointFound = true;
      break;
    }
    upperStrength = std::min(maximumStrength, 2.0 * upperStrength);
  }

  if (!targetBracketed) {
    throw std::runtime_error(
        errorContext + ": requested metric " + std::to_string(targetMetric) + " exceeds the maximum achieved metric " +
        std::to_string(lowerMetric) + " at maximum physical strength " + std::to_string(lowerStrength) + ".");
  }

  double lowerResidual = lowerMetric - targetMetric;
  double upperResidual = upperMetric - targetMetric;
  double bestStrength = ((std::abs(lowerResidual) <= std::abs(upperResidual)) ? lowerStrength : upperStrength);
  double bestMetric = ((std::abs(lowerResidual) <= std::abs(upperResidual)) ? lowerMetric : upperMetric);
  double thirdStrength = lowerStrength;
  double thirdResidual = lowerResidual;
  bool hasThirdPoint = false;

  for (std::size_t iteration = 0; iteration < CHANNEL_STRENGTH_SEARCH_MAXIMUM_ITERATIONS; ++iteration) {
    if (std::abs(bestMetric - targetMetric) <= allowedError) {
      break;
    }
    if (QuantizeDouble(lowerStrength) == QuantizeDouble(upperStrength)) {
      break;
    }

    const double bracketWidth = upperStrength - lowerStrength;
    double candidateStrength = lowerStrength + 0.5 * bracketWidth;

    bool interpolationAccepted = false;
    if (hasThirdPoint && lowerResidual != upperResidual && lowerResidual != thirdResidual &&
        upperResidual != thirdResidual) {
      const double inverseQuadraticStrength = lowerStrength * upperResidual * thirdResidual /
              ((lowerResidual - upperResidual) * (lowerResidual - thirdResidual)) +
          upperStrength * lowerResidual * thirdResidual /
              ((upperResidual - lowerResidual) * (upperResidual - thirdResidual)) +
          thirdStrength * lowerResidual * upperResidual /
              ((thirdResidual - lowerResidual) * (thirdResidual - upperResidual));
      const double safeguard = CHANNEL_STRENGTH_INTERPOLATION_SAFEGUARD * bracketWidth;
      if (inverseQuadraticStrength > lowerStrength + safeguard &&
          inverseQuadraticStrength < upperStrength - safeguard) {
        candidateStrength = inverseQuadraticStrength;
        interpolationAccepted = true;
      }
    }

    const double residualDifference = upperResidual - lowerResidual;
    if (!interpolationAccepted && std::abs(residualDifference) > std::numeric_limits<double>::epsilon()) {
      const double interpolatedStrength = upperStrength - upperResidual * bracketWidth / residualDifference;
      const double safeguard = CHANNEL_STRENGTH_INTERPOLATION_SAFEGUARD * bracketWidth;
      if (interpolatedStrength > lowerStrength + safeguard && interpolatedStrength < upperStrength - safeguard) {
        candidateStrength = interpolatedStrength;
      }
    }

    const std::optional<double> candidateMetric = Evaluate(candidateStrength);
    if (!candidateMetric.has_value()) {
      throw std::runtime_error(errorContext + ": bracket refinement encountered a nonphysical interior strength.");
    }
    if (candidateMetric.value() + allowedError < lowerMetric || candidateMetric.value() - allowedError > upperMetric) {
      throw std::runtime_error(errorContext + ": metric evaluation violated the required monotone bracket.");
    }

    const double candidateResidual = candidateMetric.value() - targetMetric;
    if (std::abs(candidateResidual) < std::abs(bestMetric - targetMetric)) {
      bestStrength = candidateStrength;
      bestMetric = candidateMetric.value();
    }

    if (candidateResidual < 0.0) {
      thirdStrength = lowerStrength;
      thirdResidual = lowerResidual;
      hasThirdPoint = true;
      lowerStrength = candidateStrength;
      lowerMetric = candidateMetric.value();
      lowerResidual = candidateResidual;
    } else {
      thirdStrength = upperStrength;
      thirdResidual = upperResidual;
      hasThirdPoint = true;
      upperStrength = candidateStrength;
      upperMetric = candidateMetric.value();
      upperResidual = candidateResidual;
    }
  }

  const std::optional<double> finalMetric = evaluateMetric(bestStrength);
  if (!finalMetric.has_value()) {
    throw std::runtime_error(errorContext + ": resolved strength is not physical during final validation.");
  }
  if (std::abs(finalMetric.value() - targetMetric) > allowedError) {
    throw std::runtime_error(
        errorContext + ": bracketed solve failed to resolve target " + std::to_string(targetMetric) + "; achieved " +
        std::to_string(finalMetric.value()) + " at strength " + std::to_string(bestStrength) + ".");
  }

  return bestStrength;
}

////////////////////////////////////////////////////////////
/// @brief Tests that serialized native doubles are all finite, without fast-math predicates.
///
/// @param bytes Serialized data.
/// @param firstByte Offset of the first double; the bytes after it must be whole doubles.
/// @return True when every double after @p firstByte is finite and no partial double remains.
////////////////////////////////////////////////////////////
bool ChannelBaseHasOnlyFiniteDoubles(const std::string& bytes, std::size_t firstByte);

////////////////////////////////////////////////////////////
/// @brief Checks normalized nonidentity magnitudes shared by reference construction and loading.
///
/// @param distribution Signed coefficients including identity.
/// @return True for positive finite 1-c_I and finite nonidentity magnitudes at least 1e-12.
////////////////////////////////////////////////////////////
bool ChannelBaseHasStableReferenceCoefficientMagnitudes(const std::unordered_map<std::string, double>& distribution);

////////////////////////////////////////////////////////////
/// @brief Loads a host-binary labeled coefficient map with structural checks.
///
/// @param filePath File containing size_t entry count, then size_t label length,
///        label bytes, and double coefficient for each entry.
/// @return Unique labels with finite coefficients; no trailing bytes are accepted.
/// @throws std::runtime_error If reading or writing fails, a field is oversized, or the data are malformed.
////////////////////////////////////////////////////////////
std::unordered_map<std::string, double> ChannelBaseLoadDistributionMap(const std::filesystem::path& filePath);

////////////////////////////////////////////////////////////
/// @brief Writes a coefficient map to a unique sibling temporary file, then renames it into place.
///
/// @param filePath Destination cache file; parent directories are created as needed.
/// @param distribution Labels and finite coefficients in the LoadDistributionMap() format.
/// @throws std::runtime_error If an entry is invalid, or writing or renaming the file fails.
////////////////////////////////////////////////////////////
void ChannelBaseSaveDistributionMap(
    const std::filesystem::path& filePath,
    const std::unordered_map<std::string, double>& distribution);

////////////////////////////////////////////////////////////
/// @brief Reads every byte of a channel cache file.
///
/// @param filePath File to read.
/// @return The file contents.
/// @throws std::runtime_error If @p filePath cannot be opened, measured, or read completely; the message names it.
////////////////////////////////////////////////////////////
std::string ChannelBaseReadFileBytes(const std::filesystem::path& filePath);

////////////////////////////////////////////////////////////
/// @brief Appends one record to a channel cache index or log.
///
/// Builds the record, a native uint64 arity followed by @p values as native doubles, in one buffer and appends it
/// with a single write, so records that several processes append to the same file stay contiguous. The stream is
/// checked after opening, after the write and after closing. Membership indexes such as kraus_cache.bin are
/// appended after their payload file is in place.
///
/// @param path Index or log file, such as kraus_cache.bin or channel_strength_cache.bin; its folder must exist.
/// @param numQubits Channel arity of the record.
/// @param values Doubles that follow the arity, such as the canonical WRST infidelity and its strength.
/// @throws std::runtime_error If @p path cannot be opened or the record cannot be written; the message names it.
////////////////////////////////////////////////////////////
void ChannelBaseAppendCacheRecord(
    const std::filesystem::path& path,
    std::size_t numQubits,
    std::initializer_list<double> values);

////////////////////////////////////////////////////////////
/// @brief Text added to a channel's base identifier to form the identity text of its derived two-qubit definition.
///
/// The derived definition for weight key `k` of base channel `B` is generated from DeriveSeed() of
/// `B|TwoQubit:k`, so every weight key has its own reproducible draws. The unweighted NonunitaryWithFixedRatios
/// channel does not use the suffix: it draws its correlated labels from its base engine right after its ratios.
////////////////////////////////////////////////////////////
inline constexpr std::string_view CHANNEL_TWO_QUBIT_IDENTITY_SUFFIX = "|TwoQubit:";

////////////////////////////////////////////////////////////
/// @brief Draws strictly positive weights that sum to one, uniformly on the simplex.
///
/// Sorts @p count minus one DrawUnitInterval() draws and returns the spacings between zero, the sorted draws and
/// one, with the last weight set to one minus the others. A set of draws that leaves a weight at or below zero is
/// redrawn. Only sorting, subtraction and addition follow the draws, so the result is the same on every platform.
///
/// @param count Number of weights.
/// @param engine Engine to draw from.
/// @return Weights in draw order.
/// @throws std::invalid_argument If @p count is zero.
////////////////////////////////////////////////////////////
std::vector<double> ChannelBaseDrawSimplexWeights(std::size_t count, std::mt19937_64& engine);

////////////////////////////////////////////////////////////
/// @brief Shuffles labels reproducibly with the Fisher-Yates method.
///
/// Swaps each position, from the last down to the second, with a position drawn by DrawIndex() at or below it, so
/// the same engine state and input order give the same permutation with every standard library. Callers sort the
/// labels first when their order comes from an unordered container.
///
/// @param labels Labels to permute in place.
/// @param engine Engine to draw from.
////////////////////////////////////////////////////////////
void ChannelBaseShuffleLabels(std::vector<std::string>& labels, std::mt19937_64& engine);

////////////////////////////////////////////////////////////
/// @brief Finds the upper usable strength by bisection when Kraus generation throws.
///
/// @tparam GenerateKrausOperators Callable accepting strength and returning Kraus operators.
/// @param maximumStrength Candidate upper strength bound; zero must be valid.
/// @param generateKrausOperators Generator whose exceptions mark unusable strengths.
/// @return WRST infidelity of the last successfully generated channel.
////////////////////////////////////////////////////////////
template <typename GenerateKrausOperators>
double CalculateMaximumPhysicalChannelInfidelity(
    double maximumStrength,
    GenerateKrausOperators&& generateKrausOperators) {
  double physicalStrength = 0.0;
  double nonphysicalStrength = maximumStrength;
  auto physicalKrausOperators = generateKrausOperators(physicalStrength);

  try {
    physicalKrausOperators = generateKrausOperators(maximumStrength);
    physicalStrength = maximumStrength;
  } catch (const std::exception&) {
    for (std::size_t iteration = 0; iteration < CHANNEL_STRENGTH_SEARCH_MAXIMUM_ITERATIONS; ++iteration) {
      const double midpoint = physicalStrength + 0.5 * (nonphysicalStrength - physicalStrength);
      if (QuantizeDouble(midpoint) == QuantizeDouble(physicalStrength) ||
          QuantizeDouble(midpoint) == QuantizeDouble(nonphysicalStrength)) {
        break;
      }

      try {
        physicalKrausOperators = generateKrausOperators(midpoint);
        physicalStrength = midpoint;
      } catch (const std::exception&) {
        nonphysicalStrength = midpoint;
      }
    }
  }

  return CalculateChannelInfidelity(physicalKrausOperators);
}

#endif  // CHANNEL_BASE_HPP
