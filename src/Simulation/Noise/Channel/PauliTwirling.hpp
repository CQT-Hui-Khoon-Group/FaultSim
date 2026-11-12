////////////////////////////////////////////////////////////
/// @file PauliTwirling.hpp
/// @brief Defines a channel wrapper that converts an inner channel to its Pauli-twirled channel.
///
/// WRST denotes the worst-case channel infidelity.
///
/// Wraps an existing channel and removes its off-diagonal Pauli-transfer terms.
/// The wrapper participates in the ordinary channel factory and calibration interface
/// while retaining the wrapped channel identifier and noise-range configuration.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef PAULI_TWIRLING_HPP
#define PAULI_TWIRLING_HPP

#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "Channel.hpp"

////////////////////////////////////////////////////////////
/// @brief Tolerance at or below which Pauli-twirled probabilities are treated as zero.
////////////////////////////////////////////////////////////
inline constexpr double PAULI_TWIRLING_ZERO_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Tolerance for renormalizing numerically drifted Pauli-twirled distributions.
////////////////////////////////////////////////////////////
inline constexpr double PAULI_TWIRLING_NORMALIZATION_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @class PauliTwirling
/// @brief Wraps any channel and exposes the Pauli-twirled version of its Kraus representation.
///
/// The requested WRST channel infidelity is resolved by the inner channel first.
/// The resulting Kraus operators are expanded in the Pauli basis and converted
/// to a Pauli channel by discarding interference terms.
////////////////////////////////////////////////////////////
class PauliTwirling : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructor for PauliTwirling.
    ///
    /// @param channelArgs Wrapped channel identifier inside the PauliTwirling parentheses.
    /// @param noiseRange Configured physical noise-parameter range; stored for GetChannelInfidelityRange() only.
    ////////////////////////////////////////////////////////////
    PauliTwirling(const std::string& channelArgs, const std::tuple<double, double, std::size_t>& noiseRange);

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes the wrapped channel identifier.
    ///
    /// @param channelArgs Wrapped channel identifier.
    /// @return Canonical wrapped channel identifier.
    /// @throws std::invalid_argument If @p channelArgs is empty or names an invalid channel.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& channelArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the Pauli-twirled Kraus operators for the inner channel at the requested WRST infidelity.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity for the inner channel.
    /// @param numQubits Number of qubits in the channel.
    /// @return Kraus operators of the twirled Pauli channel.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GetKrausOperators(double channelInfidelity, std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves the requested physical metric on the inner channel before twirling.
    ///
    /// @param noiseParameter Requested physical-metric value of the inner channel.
    /// @param numQubits Number of qubits acted on by the channel.
    /// @param physicalMetric Physical metric used to interpret the requested value.
    /// @return Inner-channel WRST infidelity used to construct the twirled channel.
    ////////////////////////////////////////////////////////////
    double ResolveChannelInfidelity(double noiseParameter, std::size_t numQubits, const std::string& physicalMetric)
        const override;

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the Pauli quasi-distribution of the twirled inner channel.
    ///
    /// Zero approximation tolerance uses the direct Pauli probabilities. A
    /// nonzero tolerance delegates to the base channel decomposition path.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity for the inner channel.
    /// @param numQubits Number of qubits in the channel.
    /// @param approximationTolerance Relative Pauli-transfer-matrix (PTM) reconstruction allowance.
    /// @return Signed quasi-probability coefficients keyed by operation.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> GetQuasiDistribution(
        double channelInfidelity,
        std::size_t numQubits,
        double approximationTolerance = 0.0) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Reports the direct twirled Pauli construction used at zero approximation tolerance.
    ///
    /// @param numQubits Channel arity; unused by this override.
    /// @return True for every arity.
    ////////////////////////////////////////////////////////////
    bool ComputesQuasiDistributionDirectly(std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Generates Pauli-twirled Kraus operators for an inner channel strength.
    ///
    /// @param channelStrength Inner channel strength parameter.
    /// @param numQubits Number of qubits in the channel.
    /// @return Kraus operators of the twirled Pauli channel.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(double channelStrength, std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a copy of the current PauliTwirling object.
    ///
    /// @return A unique pointer to the cloned PauliTwirling object.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> Clone() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Calculates Pauli probabilities for a fixed operation or channel.
    ///
    /// Discards cross terms between distinct Pauli components. Equality of
    /// subsequent circuit measurement statistics is not guaranteed. Normalizes
    /// the total when it differs from one beyond the normalization tolerance;
    /// this helper does not validate trace preservation of the input Kraus map.
    ///
    /// @param krausOperators Nonempty Kraus representation; matrices must have dimension 2^numQubits.
    /// @param numQubits Number of qubits in the channel.
    /// @return Pauli probabilities with negligible terms omitted and identity retained.
    /// @throws std::invalid_argument If a Kraus matrix has the wrong dimensions.
    /// @throws std::runtime_error If the input is empty or the probabilities do not have a positive total.
    ////////////////////////////////////////////////////////////
    static std::unordered_map<std::string, double> CalculateTwirledPauliDistribution(
        const std::vector<Eigen::MatrixXcd>& krausOperators,
        std::size_t numQubits);

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Builds Kraus operators from a Pauli probability distribution.
    ///
    /// @param distribution Pauli operation probabilities.
    /// @param numQubits Number of qubits in the channel.
    /// @return Kraus operators sqrt(p_P) P for probabilities above the zero tolerance.
    /// @throws std::runtime_error If a probability is below -PAULI_TWIRLING_ZERO_TOLERANCE, a label is not a Pauli
    ///         operator, or no probability exceeds PAULI_TWIRLING_ZERO_TOLERANCE.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> BuildTwirledKrausOperators(
        const std::unordered_map<std::string, double>& distribution,
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Wrapped channel whose concrete channel model is Pauli-twirled.
    ////////////////////////////////////////////////////////////
    Channel innerChannel;
};

#endif  // PAULI_TWIRLING_HPP
