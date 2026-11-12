////////////////////////////////////////////////////////////
/// @file JointComposition.hpp
/// @brief Defines ordered composition of registered quantum channels.
///
/// WRST and AVG denote worst-case and average channel infidelity.
///
/// A composition identifier contains alternating positive relative WRST
/// infidelities and recursively parsed child identifiers, for example
/// `JointComposition(2|AmplitudeDamping|1|Unitary(Z))`.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef JOINT_COMPOSITION_HPP
#define JOINT_COMPOSITION_HPP

#include "Channel.hpp"

////////////////////////////////////////////////////////////
/// @class JointComposition
/// @brief Composes registered channels at fixed relative WRST infidelities.
///
/// For positive ratios @f$a_i@f$ and latent strength @f$s@f$, the channel is
/// @f[
///   \mathcal{C}_s =
///   \mathcal{E}_{1,a_1s}\circ\mathcal{E}_{2,a_2s}\circ\cdots
///   \circ\mathcal{E}_{m,a_ms}.
/// @f]
/// The rightmost child acts first, the opposite of ScaledComposition; the two orders are deliberate. For example,
/// `JointComposition(2|AmplitudeDamping|1|Unitary(Z))` applies `Unitary(Z)` and then `AmplitudeDamping`, with child
/// WRST infidelities in a fixed 2:1 ratio. Ratios select child WRST infidelities and
/// never scale a child channel's Kraus operators or transfer matrix. The
/// completed channel is calibrated directly to the requested outer metric.
////////////////////////////////////////////////////////////
class JointComposition : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs an ordered composition from ratio/channel pairs.
    ///
    /// @param channelArgs Arguments formatted as
    ///        `a1|Channel1|a2|Channel2|...`.
    /// @param noiseRange Configured physical noise-parameter range.
    ////////////////////////////////////////////////////////////
    JointComposition(const std::string& channelArgs, const std::tuple<double, double, std::size_t>& noiseRange);

    ////////////////////////////////////////////////////////////
    /// @brief Canonicalizes ratios and recursively canonicalizes child channels.
    ///
    /// The component order and repeated channels are preserved. Proportional
    /// ratios are normalized so the smallest ratio is one.
    ///
    /// @param channelArgs Raw argument text.
    /// @return Canonical alternating ratio/channel arguments.
    /// @throws std::invalid_argument If ratios, delimiters, or child channels
    ///         are invalid, or fewer than two pairs are supplied.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& channelArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Reports whether every child channel is unitary.
    ///
    /// @return True only when the composition has a single-unitary Kraus form.
    ////////////////////////////////////////////////////////////
    bool IsUnitary() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a polymorphic copy of this composition.
    ///
    /// @return A deep copy owned by a unique pointer.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> Clone() const override;

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Resolves the smallest latent strength achieving a WRST target.
    ///
    /// @param targetInfidelity Requested final WRST channel infidelity.
    /// @param numQubits Channel arity.
    /// @return Latent strength on the first increasing metric branch.
    /// @throws std::invalid_argument If @p targetInfidelity is outside `[0, 1]`.
    /// @throws std::runtime_error If the target is unreachable or the bracketed solve fails.
    ////////////////////////////////////////////////////////////
    double ComputeChannelStrengthAtTargetInfidelity(double targetInfidelity, std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves the smallest latent strength achieving an AVG target.
    ///
    /// Child ratios remain defined using WRST infidelity while the completed
    /// channel is calibrated against its directly calculated AVG infidelity.
    ///
    /// @param targetInfidelity Requested final average channel infidelity.
    /// @param numQubits Channel arity.
    /// @return Latent strength on the first increasing metric branch.
    /// @throws std::invalid_argument If @p targetInfidelity is outside `[0, 1]`.
    /// @throws std::runtime_error If the target is unreachable or the bracketed solve fails.
    ////////////////////////////////////////////////////////////
    double ComputeChannelStrengthAtTargetAverageInfidelity(double targetInfidelity, std::size_t numQubits)
        const override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Splits arguments at pipe delimiters outside nested identifiers.
    ///
    /// @param channelArgs Argument text to split.
    /// @return Top-level tokens in their original order.
    /// @throws std::invalid_argument If a closing parenthesis or bracket is unmatched or a nested delimiter is left
    ///         open.
    ////////////////////////////////////////////////////////////
    static std::vector<std::string> SplitTopLevelTerms(const std::string& channelArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Formats a finite canonical ratio for an identifier.
    ///
    /// @param value Ratio to format.
    /// @return Shortest round-trip decimal representation.
    /// @throws std::runtime_error If @p value cannot be formatted.
    ////////////////////////////////////////////////////////////
    static std::string FormatRatio(double value);

    ////////////////////////////////////////////////////////////
    /// @brief Parses canonical ratios and constructs child channel wrappers.
    ///
    /// @param channelArgs Canonical argument text.
    /// @param noiseRange Configured physical noise-parameter range.
    ////////////////////////////////////////////////////////////
    void ParseArgs(const std::string& channelArgs, const std::tuple<double, double, std::size_t>& noiseRange);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the largest latent strength allowed by the ratios.
    ///
    /// @return @f$1/\max_i a_i@f$.
    /// @throws std::runtime_error If fewer than two components are parsed or the largest ratio is not positive.
    ////////////////////////////////////////////////////////////
    double GetMaximumLatentStrength() const;

    ////////////////////////////////////////////////////////////
    /// @brief Generates the ordered composition at one latent strength.
    ///
    /// Each child is independently resolved to @f$a_i s@f$ WRST infidelity.
    /// General maps are composed as Pauli transfer matrices (PTMs) and converted through a validated
    /// Choi representation. All-unitary maps are multiplied directly.
    ///
    /// @param channelStrength Latent relative-infidelity scale @f$s@f$.
    /// @param numQubits Channel arity.
    /// @return Kraus representation of the completed composition.
    /// @throws std::invalid_argument If the latent strength or arity is invalid.
    /// @throws std::runtime_error If a child misses its requested metric or the
    ///         completed channel is malformed or not trace preserving.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(double channelStrength, std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Canonical relative WRST-infidelity ratios.
    ////////////////////////////////////////////////////////////
    std::vector<double> componentRatios;

    ////////////////////////////////////////////////////////////
    /// @brief Canonical child channels in mathematical composition order.
    ////////////////////////////////////////////////////////////
    std::vector<Channel> componentChannels;
};

#endif  // JOINT_COMPOSITION_HPP
