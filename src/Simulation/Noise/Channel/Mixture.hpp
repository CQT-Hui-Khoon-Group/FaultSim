////////////////////////////////////////////////////////////
/// @file Mixture.hpp
/// @brief Defines a convex mixture of registered completely positive and trace-preserving (CPTP) channels.
///
/// WRST and AVG denote worst-case and average channel infidelity.
///
/// A mixture identifier contains alternating positive weights and recursively
/// parsed child identifiers, for example
/// `Mixture(2|Depolarizing|1|Unitary(Z))`. Weights are normalized, duplicate
/// children are merged, and components are sorted during canonicalization.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef MIXTURE_HPP
#define MIXTURE_HPP

#include "Channel.hpp"

////////////////////////////////////////////////////////////
/// @class Mixture
/// @brief Combines registered channels using normalized positive weights.
///
/// For normalized weights @f$w_j@f$ and child Kraus operators
/// @f$K_{jk}(s)@f$, the class constructs
/// @f[
///   \mathcal{M}_s(\rho)=
///   \sum_{j,k}w_jK_{jk}(s)\rho K_{jk}^{\dagger}(s),
/// @f]
/// represented by the combined operators @f$\sqrt{w_j}K_{jk}(s)@f$. Each child
/// is evaluated at the same requested WRST infidelity @f$s@f$. The achieved
/// WRST and AVG metrics of the completed mixture are calculated directly from
/// its Kraus representation by @c ChannelBase; they are not inferred by
/// averaging child infidelities.
////////////////////////////////////////////////////////////
class Mixture : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a convex mixture from alternating weight/channel terms.
    ///
    /// @param channelArgs Arguments formatted as `w1|Channel1|w2|Channel2|...`.
    /// @param noiseRange Configured physical noise-parameter range.
    ////////////////////////////////////////////////////////////
    Mixture(const std::string& channelArgs, const std::tuple<double, double, std::size_t>& noiseRange);

    ////////////////////////////////////////////////////////////
    /// @brief Canonicalizes weights and recursively canonicalizes child channels.
    ///
    /// Top-level parsing preserves delimiters inside nested channel and
    /// localization identifiers. Duplicate children are merged before the
    /// normalized components are sorted by canonical child identifier.
    ///
    /// @param channelArgs Raw argument text.
    /// @return Canonical alternating probability/channel arguments.
    /// @throws std::invalid_argument If weights, delimiters, or child channels
    ///         are invalid, or fewer than two distinct children remain.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& channelArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Creates a polymorphic copy of this channel mixture.
    ///
    /// @return A deep copy owned by a unique pointer.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> Clone() const override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Splits an argument string at delimiters outside nested brackets.
    ///
    /// @param channelArgs Argument text to split.
    /// @return Top-level tokens.
    /// @throws std::invalid_argument If a closing parenthesis or bracket is unmatched or a nested delimiter is left
    ///         open.
    ////////////////////////////////////////////////////////////
    static std::vector<std::string> SplitTopLevelTerms(const std::string& channelArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Formats a finite probability with a shortest round-trip representation.
    ///
    /// @param value Probability to format.
    /// @return Canonical floating-point token.
    /// @throws std::runtime_error If @p value cannot be formatted.
    ////////////////////////////////////////////////////////////
    static std::string FormatProbability(double value);

    ////////////////////////////////////////////////////////////
    /// @brief Parses canonical components and constructs child channel wrappers.
    ///
    /// @param channelArgs Canonical argument text.
    /// @param noiseRange Configured physical noise-parameter range.
    ////////////////////////////////////////////////////////////
    void ParseArgs(const std::string& channelArgs, const std::tuple<double, double, std::size_t>& noiseRange);

    ////////////////////////////////////////////////////////////
    /// @brief Generates the union of child Kraus sets with square-root weights.
    ///
    /// @param channelStrength Common child WRST infidelity.
    /// @param numQubits Channel arity.
    /// @return Kraus representation of the convex mixture.
    /// @throws std::invalid_argument If @p channelStrength is outside `[0, 1]`.
    /// @throws std::runtime_error If the components are not parsed, a child returns no Kraus operators or misses the
    ///         requested WRST metric, or the combined Kraus representation is malformed or incomplete.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(double channelStrength, std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Normalized child-channel probabilities.
    ////////////////////////////////////////////////////////////
    std::vector<double> componentWeights;

    ////////////////////////////////////////////////////////////
    /// @brief Canonical child channel wrappers.
    ////////////////////////////////////////////////////////////
    std::vector<Channel> componentChannels;
};

#endif  // MIXTURE_HPP
