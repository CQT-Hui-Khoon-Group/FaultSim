////////////////////////////////////////////////////////////
/// @file Depolarizing.hpp
/// @brief Defines the Depolarizing class, implementing a customizable
///        depolarizing noise model as a derived class of ChannelBase.
///
/// WRST and AVG denote worst-case and average channel infidelity.
///
/// The Depolarizing class introduces random Pauli noise with a specified
/// infidelity, allowing customized ratios for X, Y, and Z errors.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef DEPOLARIZING_HPP
#define DEPOLARIZING_HPP

#include "ChannelBase.hpp"

////////////////////////////////////////////////////////////
/// @class Depolarizing
/// @brief Implements a customizable depolarizing noise model as a derived
///        class of ChannelBase.
///
/// The Depolarizing class allows custom ratios for the probabilities of
/// applying Pauli operations X, Y, and Z based on a specified infidelity.
/// Equal ratios give the uniform multi-qubit Pauli channel; unequal ratios act on each qubit independently, as the
/// tensor product of one-qubit channels.
////////////////////////////////////////////////////////////
class Depolarizing : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructor for Depolarizing.
    ///
    /// @param channelArgs Normalized argument string inside the channel parentheses.
    /// @param noiseRange Configured physical noise-parameter range; stored for GetChannelInfidelityRange() only.
    ////////////////////////////////////////////////////////////
    Depolarizing(const std::string& channelArgs, const std::tuple<double, double, std::size_t>& noiseRange);

    ////////////////////////////////////////////////////////////
    /// @brief Parses the channel argument string into Pauli operator ratios for the depolarizing model.
    ///
    /// Given an argument string formatted as "X:1|Y:1|Z:1" (or any subset), returns a map of Pauli
    /// operator names to reduced integer ratios. Missing operators default to 1 if no argument string
    /// is provided, or 0 if any argument is provided explicitly. An omitted ratio defaults to 1.
    ///
    /// @param channelArgs Input argument string (e.g., "X:2|Z:1").
    /// @return std::unordered_map<std::string, std::size_t> mapping "X", "Y", "Z" to their specified ratios.
    /// @throws std::invalid_argument If a Pauli key is not X, Y or Z, a ratio is not a nonnegative integer, or every
    ///         ratio is zero.
    ////////////////////////////////////////////////////////////
    static std::unordered_map<std::string, std::size_t> ParsePauliRatios(const std::string& channelArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes the argument string for a depolarizing channel specification.
    ///
    /// Parses pipe-separated integer Pauli ratios, reduces them by their greatest common
    /// divisor, and emits nonzero entries in X, Y, Z order. Whitespace and Pauli letter
    /// case are normalized; decimal ratios and alternate delimiters are not supported.
    ///
    /// @param channelArgs Argument string specifying depolarizing channel parameters.
    /// @return Normalized depolarizing channel argument string.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& channelArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the quasi-distribution for a specified canonical WRST channel infidelity.
    ///
    /// At zero approximation tolerance, uses direct Pauli probabilities. Balanced ratios weight every
    /// non-identity Pauli equally. Unequal ratios apply the single-qubit channel to each qubit
    /// independently, so each multi-qubit Pauli receives the product of its single-qubit probabilities.
    /// Nonzero approximation tolerance delegates to ChannelBase.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity for the quasi-distribution.
    /// @param numQubits The number of qubits in the channel.
    /// @param approximationTolerance Relative Pauli-transfer-matrix (PTM) reconstruction allowance.
    /// @return Signed quasi-probability coefficients keyed by operation.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> GetQuasiDistribution(
        double channelInfidelity,
        std::size_t numQubits,
        double approximationTolerance = 0.0) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Returns whether the conditional Pauli distribution is parameter independent.
    ///
    /// Single-qubit Pauli ratios are fixed. Multi-qubit ratios are fixed only
    /// for the equal-ratio depolarizing construction.
    ///
    /// @param numQubits Channel arity.
    /// @return True for one qubit or equal X/Y/Z ratios.
    ////////////////////////////////////////////////////////////
    bool HasParameterIndependentConditionalDistribution(std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Reports the direct Pauli construction used at zero approximation tolerance.
    ///
    /// @param numQubits Channel arity; unused by this override.
    /// @return True for every arity.
    ////////////////////////////////////////////////////////////
    bool ComputesQuasiDistributionDirectly(std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves balanced depolarizing WRST strength analytically.
    ///
    /// @param targetInfidelity Requested WRST channel infidelity.
    /// @param numQubits Channel arity.
    /// @return Total nonidentity Pauli probability; unequal ratios use the base solver.
    /// @throws std::runtime_error If the balanced target is outside its reachable range.
    ////////////////////////////////////////////////////////////
    double ComputeChannelStrengthAtTargetInfidelity(double targetInfidelity, std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves balanced depolarizing AVG strength analytically.
    ///
    /// @param targetInfidelity Requested average channel infidelity.
    /// @param numQubits Channel arity.
    /// @return Total nonidentity Pauli probability; unequal ratios use the base solver.
    ////////////////////////////////////////////////////////////
    double ComputeChannelStrengthAtTargetAverageInfidelity(double targetInfidelity, std::size_t numQubits)
        const override;

    ////////////////////////////////////////////////////////////
    /// @brief Uses the equality of AVG and WRST for balanced depolarizing noise.
    ///
    /// @param noiseParameter Value expressed in the requested physical metric.
    /// @param numQubits Channel arity.
    /// @param physicalMetric Metric identifier; other cases use the base implementation.
    /// @return Canonical WRST infidelity, caching the strength for the balanced AVG case.
    ////////////////////////////////////////////////////////////
    double ResolveChannelInfidelity(double noiseParameter, std::size_t numQubits, const std::string& physicalMetric)
        const override;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a copy of the current Depolarizing object.
    ///
    /// This function overrides the Clone method in ChannelBase, enabling
    /// the creation of a deep copy of the current Depolarizing channel object.
    ///
    /// @return A unique pointer to the cloned Depolarizing object.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> Clone() const override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Generates Kraus operators for a depolarizing channel.
    ///
    /// Balanced ratios distribute the total fault probability uniformly across every nonidentity
    /// n-qubit Pauli. Unequal ratios tensor-extend the corresponding one-qubit Pauli channel.
    ///
    /// @param channelStrength The channel strength parameter, determining the
    ///                        probability of depolarizing noise.
    /// @param numQubits The number of qubits in the channel.
    /// @return A vector of Kraus operators as complex matrices with dimension d x d.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(double channelStrength, std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Ratios for X, Y, Z error probabilities.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::size_t> pauliRatios;
};

#endif  // DEPOLARIZING_HPP
