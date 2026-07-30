////////////////////////////////////////////////////////////
/// @file ChannelBase.hpp
/// @brief Foundational abstract base class for quantum noise channel implementations and precise noise description.
///
/// This file defines the ChannelBase class, which serves as the foundational abstract base class for all quantum
/// noise channel implementations used within FaultSim. ChannelBase manages
/// caching, file-based storage, infidelity computations, Kraus operator management, Pauli Transfer Matrix (PTM)
/// generation, stabilizer decomposition via convex and mixed-integer programming, and optimized sampling
/// distribution construction for precise quantum noise description and analysis.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CHANNEL_BASE_HPP
#define CHANNEL_BASE_HPP

#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/Utility.hpp>

#include "ChannelCalculations.hpp"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wclass-memaccess"
#include <Eigen/Dense>
#include <unsupported/Eigen/KroneckerProduct>
#include <unsupported/Eigen/MatrixFunctions>
#pragma GCC diagnostic pop
#include <ClpSimplex.hpp>
#include <CoinPackedMatrix.hpp>
#include <CoinPackedVector.hpp>
#include <cmath>
#include <complex>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <functional>
#include <glpk.h>
#include <limits>
#include <memory>
#include <nlopt.hpp>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Destination where channel calculations are saved.
///
/// @return Path to the channel resource/cache directory.
////////////////////////////////////////////////////////////
/// @brief Directory path for persisted channel cache resources.
///
/// @return Path to the channel resource directory.
////////////////////////////////////////////////////////////
inline std::filesystem::path GetChannelDir() {
  return RESOURCES_PATH / "Noise/Channels";
}

////////////////////////////////////////////////////////////
/// @class ChannelBase
/// @brief Base class for quantum noise channels.
///
/// Provides shared logic for channel-strength resolution, Kraus/PTM generation,
/// file-backed caches, QuEST payload ownership, and sampling distributions across
/// single- and multi-qubit channel implementations.
////////////////////////////////////////////////////////////
class ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructor for ChannelBase.
    ///
    /// @param channelIdentifier The identifier for the channel.
    /// @param noiseRange Configured physical noise-parameter range used by channel-strength solvers.
    ////////////////////////////////////////////////////////////
    ChannelBase(
        const std::string& channelIdentifier,
        const std::tuple<double, double, std::size_t>& noiseRange);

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
    /// @param channelInfidelity Canonical WRST channel infidelity.
    /// @param numQubits The number of qubits in the channel.
    /// @return A vector of Kraus operators as complex matrices.
    ////////////////////////////////////////////////////////////
    virtual std::vector<Eigen::MatrixXcd> GetKrausOperators(
        double channelInfidelity,
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Computes the Pauli Transfer Matrix (PTM) for a quantum channel.
    ///
    /// This function constructs the PTM for the current channel by applying the
    /// action of each Kraus operator on the Pauli basis vectors and calculating
    /// the resultant matrix in the Pauli basis representation.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity for retrieving
    ///        the appropriate Kraus operators.
    /// @param numQubits The number of qubits in the channel.
    /// @return The Pauli Transfer Matrix (PTM) as an Eigen::MatrixXd with dimension d^2 x d^2.
    ////////////////////////////////////////////////////////////
    Eigen::MatrixXd GetPauliTransferMatrix(
        double channelInfidelity,
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the exact distribution for a specified canonical WRST channel infidelity.
    ///
    /// This function computes an exact quasi-probability decomposition of the
    /// target channel PTM over stabilizer channels. The implementation first
    /// computes a low-infidelity reference decomposition to select a restricted
    /// stabilizer basis, then solves for the target infidelity within that basis.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity for the exact distribution.
    /// @param numQubits The number of qubits in the channel.
    /// @return An unordered map from operation name (string) to probability (double).
    ////////////////////////////////////////////////////////////
    virtual std::unordered_map<std::string, double> GetExactDistribution(
        double channelInfidelity,
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the sampling distribution for a specified canonical WRST channel infidelity.
    ///
    /// This function converts the exact quasi-probability distribution into a
    /// non-negative sampling distribution used for Monte Carlo sampling. If the
    /// exact distribution is already non-negative, it is returned unchanged;
    /// otherwise non-identity terms are reweighted proportionally to absolute
    /// coefficient magnitude while preserving normalization.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity for the sampling distribution.
    /// @param numQubits The number of qubits in the channel.
    /// @return A cached unordered map from operation name (string) to probability (double).
    ////////////////////////////////////////////////////////////
    virtual const std::unordered_map<std::string, double>& GetSamplingDistribution(
        double channelInfidelity,
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the configured physical noise-parameter range.
    ///
    /// The method name is historical. The returned tuple contains the minimum,
    /// maximum, and resolution for the configured physical metric used by
    /// channel-strength solvers.
    ///
    /// @return Tuple `(min physical metric, max physical metric, resolution)`.
    ////////////////////////////////////////////////////////////
    virtual std::tuple<double, double, std::size_t> GetChannelInfidelityRange() const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns whether this channel is represented by a single unitary Kraus operator.
    ///
    /// @return True if the channel is unitary.
    ////////////////////////////////////////////////////////////
    virtual bool IsUnitary() const;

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
    virtual bool HasParameterIndependentConditionalDistribution(
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves a cached QuEST Kraus map for direct density-matrix evolution.
    ///
    /// Builds the map from @c GetKrausOperators on first use and owns the QuEST
    /// allocation until @c ClearKrausCaches or channel destruction.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity used to retrieve/build Kraus operators.
    /// @param numQubits Number of qubits acted on by the channel.
    /// @return Cached QuEST Kraus map.
    ////////////////////////////////////////////////////////////
    const KrausMap& GetQuestKrausMap(
        double channelInfidelity,
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves a cached QuEST dense matrix for unitary direct evolution.
    ///
    /// Builds a general @c CompMatr from the channel's single Kraus operator on first use.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity used to retrieve/build the unitary.
    /// @param numQubits Number of target qubits for the matrix.
    /// @return Cached QuEST dense matrix.
    ////////////////////////////////////////////////////////////
    const CompMatr& GetQuestCompMatr(
        double channelInfidelity,
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Clears in-memory Kraus-derived caches.
    ///
    /// Drops Eigen Kraus payloads and QuEST Kraus/matrix payloads. Disk cache
    /// markers, PTM caches, and sampling/exact-distribution caches are preserved.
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
    virtual std::vector<Eigen::MatrixXcd> GenerateKrausOperators(
        double channelStrength,
        std::size_t numQubits) const = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Computes Kraus operators for a specified target channel infidelity.
    ///
    /// This function uses NLopt's global optimization solvers to compute the optimal
    /// Kraus operators that approximate the desired channel infidelity as closely as possible.
    /// In case of optimization errors or failures, a fallback solver is used. This approach
    /// enables a flexible and accurate calculation of the Kraus operators that meet the
    /// target infidelity level.
    ///
    /// @param targetInfidelity The desired channel infidelity, indicating how close
    ///        the channel's transformation should match the target fidelity.
    /// @param numQubits The number of qubits in the channel.
    /// @return A tuple containing a vector of Kraus operators as complex matrices with dimension d x d,
    ///         and the actual achieved infidelity.
    ////////////////////////////////////////////////////////////
    std::tuple<std::vector<Eigen::MatrixXcd>, double> ComputeKrausOperators(
        double targetInfidelity,
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Computes the channel strength at a given target infidelity.
    ///
    /// This function uses the NLopt library to optimize the channel strength
    /// to achieve the target infidelity.
    ///
    /// @param targetInfidelity Target WRST channel infidelity.
    /// @param numQubits The number of qubits in the channel.
    /// @return The channel strength at the target infidelity.
    ////////////////////////////////////////////////////////////
    virtual double ComputeChannelStrengthAtTargetInfidelity(
        double targetInfidelity,
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Computes the channel strength at a given target average infidelity.
    ///
    /// @param targetInfidelity Target average channel infidelity.
    /// @param numQubits Channel arity.
    /// @return Channel strength that best matches @p targetInfidelity.
    ////////////////////////////////////////////////////////////
    virtual double ComputeChannelStrengthAtTargetAverageInfidelity(
        double targetInfidelity,
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves a configured physical noise parameter to the WRST key used by channel caches.
    ///
    /// @param noiseParameter Value in the configured physical metric.
    /// @param numQubits Channel arity.
    /// @param physicalMetric Canonical physical metric identifier.
    /// @return Worst-case channel infidelity used by low-level channel caches.
    ////////////////////////////////////////////////////////////
    virtual double ResolveChannelInfidelity(
        double noiseParameter,
        std::size_t numQubits,
        const std::string& physicalMetric) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the channel strength that yields the specified channel infidelity.
    ///
    /// This function checks if the channel strength for the given infidelity is already cached.
    /// If not, it computes the channel strength using ComputeChannelStrengthAtTargetInfidelity
    /// and caches the result for future use.
    ///
    /// @param infidelity The desired channel infidelity.
    /// @param numQubits The number of qubits in the channel.
    /// @return The channel strength that produces the specified infidelity.
    ////////////////////////////////////////////////////////////
    double GetStrength(
        double infidelity,
        std::size_t numQubits) const;

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Loads Kraus operators from a file for a specified canonical WRST channel infidelity.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity for which to load the Kraus operators.
    /// @param numQubits The number of qubits in the channel.
    /// @return A vector of Kraus operators as complex matrices.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> LoadKrausFromFile(
        double channelInfidelity,
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves Kraus operators to a file for caching.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity associated with the Kraus operators.
    /// @param numQubits The number of qubits in the channel.
    /// @param krausOps Kraus operators to save as complex matrices.
    ////////////////////////////////////////////////////////////
    void SaveKrausToFile(
        double channelInfidelity,
        std::size_t numQubits,
        const std::vector<Eigen::MatrixXcd>& krausOps) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads the Pauli Transfer Matrix (PTM) from a file for a specified canonical WRST channel infidelity.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity for which to load the PTM.
    /// @param numQubits The number of qubits in the channel.
    /// @return The Pauli Transfer Matrix as an Eigen::MatrixXd with dimension d^2 x d^2.
    ////////////////////////////////////////////////////////////
    Eigen::MatrixXd LoadPTMFromFile(
        double channelInfidelity,
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves the Pauli Transfer Matrix (PTM) to a file for caching.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity associated with the PTM.
    /// @param numQubits The number of qubits in the channel.
    /// @param channelPTM The Pauli Transfer Matrix to save with dimension d^2 x d^2.
    ////////////////////////////////////////////////////////////
    void SavePTMToFile(
        double channelInfidelity,
        std::size_t numQubits,
        const Eigen::MatrixXd& channelPTM) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads the exact distribution from a file for a specified canonical WRST channel infidelity.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity for which to load the exact distribution.
    /// @param numQubits The number of qubits in the channel.
    /// @return A map of operation names to probabilities.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> LoadExactDistributionFromFile(
        double channelInfidelity,
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves the exact distribution to a file for caching.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity associated with the exact distribution.
    /// @param numQubits The number of qubits in the channel.
    /// @param distribution The exact distribution to save.
    ////////////////////////////////////////////////////////////
    void SaveExactDistributionToFile(
        double channelInfidelity,
        std::size_t numQubits,
        const std::unordered_map<std::string, double>& distribution) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads the sampling distribution from a file for a specified canonical WRST channel infidelity.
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
    /// @param channelInfidelity Canonical WRST channel infidelity associated with the sampling distribution.
    /// @param numQubits The number of qubits in the channel.
    /// @param distribution The sampling distribution to save.
    ////////////////////////////////////////////////////////////
    void SaveSamplingDistributionToFile(
        double channelInfidelity,
        std::size_t numQubits,
        const std::unordered_map<std::string, double>& distribution) const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the stable exact distribution used as the restricted basis for an arity.
    ///
    /// Returns the in-memory value when available, otherwise loads it from the
    /// channel cache or constructs and saves it.
    ///
    /// @param numQubits Channel arity.
    /// @return Cached stable signed quasi-probability distribution.
    ////////////////////////////////////////////////////////////
    const std::unordered_map<std::string, double>& GetStableChannelDistribution(
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs a stable restricted-basis distribution for an arity.
    ///
    /// @param numQubits Channel arity.
    /// @return Stable signed quasi-probability distribution at the internal reference infidelity.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> ConstructStableChannelDistribution(
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads a stable distribution for an arity from the channel cache.
    ///
    /// @param numQubits Channel arity.
    /// @return Loaded stable signed quasi-probability distribution.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> LoadStableChannelDistributionFromFile(
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves a stable distribution for an arity to the channel cache.
    ///
    /// @param numQubits Channel arity.
    /// @param distribution Stable signed quasi-probability distribution.
    ////////////////////////////////////////////////////////////
    void SaveStableChannelDistributionToFile(
        std::size_t numQubits,
        const std::unordered_map<std::string, double>& distribution) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads resolved physical-metric-to-WRST infidelity mappings from a cache file.
    ///
    /// @param cacheFilePath File containing `(numQubits, physicalMetricValue, resolvedWrstInfidelity)` records.
    /// @param physicalMetric Canonical physical metric represented by the cache file.
    ////////////////////////////////////////////////////////////
    void LoadResolvedChannelInfidelityCacheFromFile(
        const std::filesystem::path& cacheFilePath,
        const std::string& physicalMetric) const;

    ////////////////////////////////////////////////////////////
    /// @brief Appends a resolved physical-metric-to-WRST infidelity mapping to a cache file.
    ///
    /// @param cacheFilePath File to append the record to.
    /// @param numQubits Channel arity.
    /// @param noiseParameter Value in the configured physical metric.
    /// @param resolvedWrstInfidelity Resolved worst-case channel infidelity.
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

    ///////////////////////////////////////////
    /// @brief Channel identifier including normalized channel arguments.
    ///////////////////////////////////////////
    std::string channelIdentifier;

    ///////////////////////////////////////////
    /// @brief Configured range used when searching channel strengths.
    /// Low-level channel cache methods still take canonical WRST channel infidelity keys.
    ///////////////////////////////////////////
    std::tuple<double, double, std::size_t> channelInfidelityRange;

    ///////////////////////////////////////////
    /// @brief Cached infidelity values for which Kraus operators were saved.
    /// Maps qubit count to set of infidelity values that have been cached.
    ///////////////////////////////////////////
    mutable std::unordered_map<std::size_t, std::unordered_set<std::int64_t>> cachedKraus;

    ///////////////////////////////////////////
    /// @brief Cached Kraus operator payloads.
    /// Maps qubit count -> infidelity lane -> Kraus operators.
    ///////////////////////////////////////////
    mutable std::unordered_map<std::size_t, std::unordered_map<std::int64_t, std::vector<Eigen::MatrixXcd>>> cachedKrausOperators;

    ///////////////////////////////////////////
    /// @brief Cached QuEST KrausMap payloads.
    /// Maps qubit count -> infidelity lane -> owned QuEST KrausMap.
    ///////////////////////////////////////////
    mutable std::unordered_map<std::size_t, std::unordered_map<std::int64_t, QuestKrausMapPtr>> cachedQuestKrausMaps;

    ///////////////////////////////////////////
    /// @brief Cached QuEST CompMatr payloads for unitary channels.
    /// Maps qubit count -> infidelity lane -> owned QuEST CompMatr.
    ///////////////////////////////////////////
    mutable std::unordered_map<std::size_t, std::unordered_map<std::int64_t, QuestCompMatrPtr>> cachedQuestCompMatrs;

    ///////////////////////////////////////////
    /// @brief Cached infidelity values for which PTMs were saved.
    /// Maps qubit count to set of infidelity values that have been cached.
    ///////////////////////////////////////////
    mutable std::unordered_map<std::size_t, std::unordered_set<std::int64_t>> cachedPTM;

    ///////////////////////////////////////////
    /// @brief Cached infidelity values for which exact distributions were saved.
    /// Maps qubit count to set of infidelity values that have been cached.
    ///////////////////////////////////////////
    mutable std::unordered_map<std::size_t, std::unordered_set<std::int64_t>> cachedExactDist;

    ///////////////////////////////////////////
    /// @brief Cached infidelity values for which sampling distributions were saved.
    /// Maps qubit count to set of infidelity values that have been cached.
    ///////////////////////////////////////////
    mutable std::unordered_map<std::size_t, std::unordered_set<std::int64_t>> cachedSamplingDist;

    ///////////////////////////////////////////
    /// @brief Cached sampling-distribution payloads.
    /// Maps qubit count -> infidelity lane -> operation probabilities.
    ///////////////////////////////////////////
    mutable std::unordered_map<std::size_t, std::unordered_map<std::int64_t, std::unordered_map<std::string, double>>> cachedSamplingDistributions;

    ///////////////////////////////////////////
    /// @brief Cached stable exact distributions keyed by channel arity.
    ///////////////////////////////////////////
    mutable std::unordered_map<std::size_t, std::unordered_map<std::string, double>> cachedStableChannelDistributions;

    ///////////////////////////////////////////
    /// @brief Cached channel strength values mapped to their corresponding infidelity values.
    /// Maps qubit count to map of infidelity lanes to channel strength values.
    ///////////////////////////////////////////
    mutable std::unordered_map<std::size_t, std::unordered_map<std::int64_t, double>> cachedChannelStrengths;

    ///////////////////////////////////////////
    /// @brief Cached physical metric values resolved to canonical WRST channel infidelities.
    /// Maps physical metric -> qubit count -> metric-value lane -> WRST channel infidelity.
    ///////////////////////////////////////////
    mutable std::unordered_map<std::string, std::unordered_map<std::size_t, std::unordered_map<std::int64_t, double>>> cachedResolvedChannelInfidelities;
};

#endif  // CHANNEL_BASE_HPP
