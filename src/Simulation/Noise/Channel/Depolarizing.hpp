////////////////////////////////////////////////////////////
/// @file Depolarizing.hpp
/// @brief Defines the Depolarizing class, implementing a customizable
///        depolarizing noise model as a derived class of ChannelBase.
///
/// The Depolarizing class introduces random Pauli noise with a specified
/// infidelity, allowing customized ratios for X, Y, and Z errors.
///
/// Author: Mark Myers II with the aid of Cursor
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
////////////////////////////////////////////////////////////
class Depolarizing : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructor for Depolarizing.
    ///
    /// @param channelArgs Normalized argument string inside the channel parentheses.
    /// @param noiseRange Configured physical noise-parameter range used by channel-strength solvers.
    ////////////////////////////////////////////////////////////
    Depolarizing(
        const std::string& channelArgs,
        const std::tuple<double, double, std::size_t>& noiseRange);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Parses the channel argument string into Pauli operator ratios for the depolarizing model.
    ///
    /// Given an argument string formatted as "X:1|Y:1|Z:1" (or any subset), returns a map of Pauli
    /// operator names to their integer ratios. Missing operators default to 1 if no argument string
    /// is provided, or 0 if any argument is provided explicitly.
    ///
    /// @param channelArgs Input argument string (e.g., "X:2|Z:1").
    /// @return std::unordered_map<std::string, std::size_t> mapping "X", "Y", "Z" to their specified ratios.
    /// @throw std::invalid_argument if an unrecognized Pauli key is found.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::unordered_map<std::string, std::size_t> ParsePauliRatios(
        const std::string& channelArgs);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Normalizes the argument string for a depolarizing channel specification.
    ///
    /// Converts a depolarizing channel argument string (e.g., with different decimal formats,
    /// extraneous whitespace, or alternate delimiters) into a consistent, canonical format.
    /// This keeps depolarizing channel identifiers unique and comparable across
    /// the simulation pipeline. Extend this function if your depolarizing channel supports
    /// more parameters or requires further normalization.
    ///
    /// @param channelArgs Argument string specifying depolarizing channel parameters.
    /// @return Normalized depolarizing channel argument string.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(
        const std::string& channelArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Retrieves the quasi-distribution for a specified canonical WRST channel infidelity.
    ///
    /// This function returns a precise distribution over noise operations for
    /// the specified canonical WRST channel infidelity, derived from the exact channel model. It is
    /// intended for scenarios where exactness is prioritized over sampling speed.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity for the quasi-distribution.
    /// @param numQubits The number of qubits in the channel.
    /// @param approximationTolerance Relative PTM reconstruction allowance.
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
    ////////////////////////////////////////////////////////////
    bool HasParameterIndependentConditionalDistribution(
        std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves balanced depolarizing WRST strength analytically.
    ////////////////////////////////////////////////////////////
    double ComputeChannelStrengthAtTargetInfidelity(
        double targetInfidelity,
        std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves balanced depolarizing AVG strength analytically.
    ////////////////////////////////////////////////////////////
    double ComputeChannelStrengthAtTargetAverageInfidelity(
        double targetInfidelity,
        std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Uses the equality of AVG and WRST for balanced depolarizing noise.
    ////////////////////////////////////////////////////////////
    double ResolveChannelInfidelity(
        double noiseParameter,
        std::size_t numQubits,
        const std::string& physicalMetric) const override;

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
    /// Uses the parsed `channelArgs` ratios to determine the relative
    /// probabilities of applying Pauli X, Y, and Z operations.
    ///
    /// @param channelStrength The channel strength parameter, determining the
    ///                        probability of depolarizing noise.
    /// @param numQubits The number of qubits in the channel.
    /// @return A vector of Kraus operators as complex matrices with dimension d x d.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(
        double channelStrength,
        std::size_t numQubits) const override;

    ///////////////////////////////////////////
    /// Ratios for X, Y, Z error probabilities.
    ///////////////////////////////////////////
    std::unordered_map<std::string, std::size_t> pauliRatios;
};

#endif  // DEPOLARIZING_HPP
