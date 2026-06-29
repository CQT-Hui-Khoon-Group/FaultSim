////////////////////////////////////////////////////////////
/// @file ChannelBase.hpp
/// @brief Foundational abstract base class for quantum noise channel implementations and precise noise description.
///
/// This file defines the ChannelBase class, which serves as the foundational abstract base class for all quantum
/// noise channel implementations used within FaultSim. ChannelBase provides comprehensive infrastructure for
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
#include <Simulation/Logging/Logging.hpp>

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
#include <chrono>
#include <cmath>
#include <complex>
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

// Destination where channel calculations are saved
inline std::filesystem::path GetChannelDir() {
  return RESOURCES_PATH / "Noise/Channels";
}

////////////////////////////////////////////////////////////
/// @class ChannelBase
/// @brief Base class for quantum noise channels, including
///        caching, file-based storage, and retrieval of Kraus
///        operators and infidelity values. Supports both single-qubit
///        and multi-qubit channels with separate caching for each
///        qubit count.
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
        const std::tuple<double, double, int>& noiseRange);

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
        int numQubits) const;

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
        int numQubits) const;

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
        int numQubits) const;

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
        int numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Indicates if the noise distribution scales proportionally.
    ///
    /// This function returns a boolean indicating whether the noise channel's
    /// error type ratios remain constant across different noise strengths. If
    /// true, it implies that the distribution of errors (e.g., X, Y, Z) is
    /// proportional, allowing for simplified sampling independent of the exact
    /// infidelity value. If false, the error distribution ratios vary with the
    /// infidelity, requiring recalculated distributions at each noise strength.
    ///
    /// @return The indicator for the level of proportiaonl scaling within the channel
    ///         - 0: The ratios between the non-identity terms are not 1:...:1
    ///         - 1: The ratios between the non-identity terms are 1:...:1, but the
    ///              magnitude of the weights differs between different infidelity values.
    ///         - 2: The ratios are 1:...:1 and the weight magnitudes ae the same for differing infidelities.
    ////////////////////////////////////////////////////////////
    virtual double ScalesProportionally() const;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the configured physical noise-parameter range.
    ///
    /// The method name is historical. The returned tuple contains the minimum,
    /// maximum, and resolution for the configured physical metric used by
    /// channel-strength solvers.
    ///
    /// @return Tuple `(min physical metric, max physical metric, resolution)`.
    ////////////////////////////////////////////////////////////
    virtual std::tuple<double, double, int> GetChannelInfidelityRange() const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns whether this channel is represented by a single unitary Kraus operator.
    ////////////////////////////////////////////////////////////
    virtual bool IsUnitary() const;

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
        int numQubits) const;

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
        int numQubits) const;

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
        int numQubits) const = 0;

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
        int numQubits) const;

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
        int numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Computes the channel strength at a given target average infidelity.
    ///
    /// @param targetInfidelity Target average channel infidelity.
    /// @param numQubits Channel arity.
    /// @return Channel strength that best matches @p targetInfidelity.
    ////////////////////////////////////////////////////////////
    virtual double ComputeChannelStrengthAtTargetAverageInfidelity(
        double targetInfidelity,
        int numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves a configured physical noise parameter to the WRST key used by channel caches.
    ///
    /// @param noiseParameter Value in the configured physical metric.
    /// @param numQubits Channel arity.
    /// @param physicalMetric Canonical physical metric identifier.
    /// @return Worst-case channel infidelity used by low-level channel caches.
    ////////////////////////////////////////////////////////////
    double ResolveChannelInfidelity(
        double noiseParameter,
        int numQubits,
        const std::string& physicalMetric) const;

    ////////////////////////////////////////////////////////////
    /// @brief Indicates if the noise distribution scales proportionally.
    ///
    /// This function returns a boolean indicating whether the noise channel's
    /// error type ratios remain constant across different noise strengths. If
    /// true, it implies that the distribution of errors (e.g., X, Y, Z) is
    /// proportional, allowing for simplified sampling independent of the exact
    /// infidelity value. If false, the error distribution ratios vary with the
    /// infidelity, requiring recalculated distributions at each noise strength.
    ///
    /// @return The indicator for the level of proportiaonl scaling within the channel
    ///         - 0: The ratios between the non-identity terms are not 1:...:1
    ///         - 1: The ratios between the non-identity terms are 1:...:1, but the
    ///              magnitude of the weights differs between different infidelity values.
    ///         - 2: The ratios are 1:...:1 and the weight magnitudes ae the same for differing infidelities.
    ////////////////////////////////////////////////////////////
    virtual double CheckProportionalScaling() const;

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
        int numQubits) const;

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
        int numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves Kraus operators to a file for caching.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity associated with the Kraus operators.
    /// @param numQubits The number of qubits in the channel.
    /// @param krausOps Kraus operators to save as complex matrices.
    ////////////////////////////////////////////////////////////
    void SaveKrausToFile(
        double channelInfidelity,
        int numQubits,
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
        int numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves the Pauli Transfer Matrix (PTM) to a file for caching.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity associated with the PTM.
    /// @param numQubits The number of qubits in the channel.
    /// @param channelPTM The Pauli Transfer Matrix to save with dimension d^2 x d^2.
    ////////////////////////////////////////////////////////////
    void SavePTMToFile(
        double channelInfidelity,
        int numQubits,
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
        int numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves the exact distribution to a file for caching.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity associated with the exact distribution.
    /// @param numQubits The number of qubits in the channel.
    /// @param distribution The exact distribution to save.
    ////////////////////////////////////////////////////////////
    void SaveExactDistributionToFile(
        double channelInfidelity,
        int numQubits,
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
        int numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves the sampling distribution to a file for caching.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity associated with the sampling distribution.
    /// @param numQubits The number of qubits in the channel.
    /// @param distribution The sampling distribution to save.
    ////////////////////////////////////////////////////////////
    void SaveSamplingDistributionToFile(
        double channelInfidelity,
        int numQubits,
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
        int numQubits,
        double noiseParameter,
        double resolvedWrstInfidelity) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves the channels scaling to a file for caching.
    ////////////////////////////////////////////////////////////
    void SaveProportionallyScalingToFile() const;

    ////////////////////////////////////////////////////////////
    /// @brief Owning pointer for QuEST KrausMap payloads.
    ////////////////////////////////////////////////////////////
    using QuestKrausMapPtr = std::shared_ptr<KrausMap>;

    ////////////////////////////////////////////////////////////
    /// @brief Owning pointer for QuEST CompMatr payloads.
    ////////////////////////////////////////////////////////////
    using QuestCompMatrPtr = std::shared_ptr<CompMatr>;

    ///////////////////////////////////////////
    /// Channel identifier. Uniquely identifies each channel and args.
    ///////////////////////////////////////////
    std::string channelIdentifier;

    ///////////////////////////////////////////
    /// Configured range used when searching channel strengths.
    /// Low-level channel cache methods still take canonical WRST channel infidelity keys.
    ///////////////////////////////////////////
    std::tuple<double, double, int> channelInfidelityRange;

    ///////////////////////////////////////////
    /// Cached proportional scaling indicator (computed on demand).
    ///////////////////////////////////////////
    mutable double scaling;

    ///////////////////////////////////////////
    /// Cached infidelity values for which Kraus operators were saved.
    /// Maps qubit count to set of infidelity values that have been cached.
    ///////////////////////////////////////////
    mutable std::unordered_map<int, std::unordered_set<std::int64_t>> cachedKraus;

    ///////////////////////////////////////////
    /// Cached Kraus operator payloads.
    /// Maps qubit count -> infidelity lane -> Kraus operators.
    ///////////////////////////////////////////
    mutable std::unordered_map<int, std::unordered_map<std::int64_t, std::vector<Eigen::MatrixXcd>>> cachedKrausOperators;

    ///////////////////////////////////////////
    /// Cached QuEST KrausMap payloads.
    /// Maps qubit count -> infidelity lane -> owned QuEST KrausMap.
    ///////////////////////////////////////////
    mutable std::unordered_map<int, std::unordered_map<std::int64_t, QuestKrausMapPtr>> cachedQuestKrausMaps;

    ///////////////////////////////////////////
    /// Cached QuEST CompMatr payloads for unitary channels.
    /// Maps qubit count -> infidelity lane -> owned QuEST CompMatr.
    ///////////////////////////////////////////
    mutable std::unordered_map<int, std::unordered_map<std::int64_t, QuestCompMatrPtr>> cachedQuestCompMatrs;

    ///////////////////////////////////////////
    /// Cached infidelity values for which PTMs were saved.
    /// Maps qubit count to set of infidelity values that have been cached.
    ///////////////////////////////////////////
    mutable std::unordered_map<int, std::unordered_set<std::int64_t>> cachedPTM;

    ///////////////////////////////////////////
    /// Cached infidelity values for which exact distributions were saved.
    /// Maps qubit count to set of infidelity values that have been cached.
    ///////////////////////////////////////////
    mutable std::unordered_map<int, std::unordered_set<std::int64_t>> cachedExactDist;

    ///////////////////////////////////////////
    /// Cached infidelity values for which sampling distributions were saved.
    /// Maps qubit count to set of infidelity values that have been cached.
    ///////////////////////////////////////////
    mutable std::unordered_map<int, std::unordered_set<std::int64_t>> cachedSamplingDist;

    ///////////////////////////////////////////
    /// Cached sampling-distribution payloads.
    /// Maps qubit count -> infidelity lane -> operation probabilities.
    ///////////////////////////////////////////
    mutable std::unordered_map<int, std::unordered_map<std::int64_t, std::unordered_map<std::string, double>>> cachedSamplingDistributions;

    ///////////////////////////////////////////
    /// Cached channel strength values mapped to their corresponding infidelity values.
    /// Maps qubit count to map of infidelity lanes to channel strength values.
    ///////////////////////////////////////////
    mutable std::unordered_map<int, std::unordered_map<std::int64_t, double>> cachedChannelStrengths;

    ///////////////////////////////////////////
    /// Cached physical metric values resolved to canonical WRST channel infidelities.
    /// Maps physical metric -> qubit count -> metric-value lane -> WRST channel infidelity.
    ///////////////////////////////////////////
    mutable std::unordered_map<std::string, std::unordered_map<int, std::unordered_map<std::int64_t, double>>> cachedResolvedChannelInfidelities;
};

#endif  // CHANNEL_BASE_HPP
