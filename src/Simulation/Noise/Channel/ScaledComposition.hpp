////////////////////////////////////////////////////////////
/// @file ScaledComposition.hpp
/// @brief Defines ordered channel composition at weighted reference infidelities.
///
/// WRST and AVG denote worst-case and average channel infidelity; PTM is the Pauli transfer matrix.
///
/// Combines ordered child channels at independently weighted reference
/// infidelities and exposes the result as one channel. The scalar strength is the
/// reference child infidelity; reported infidelity describes the composite map.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef SCALED_COMPOSITION_HPP
#define SCALED_COMPOSITION_HPP

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "Channel.hpp"

////////////////////////////////////////////////////////////
/// @class ScaledComposition
/// @brief Composes channels whose target infidelities are multiples of a reference infidelity.
///
/// Scalar strength s is the reference child infidelity: child i targets w_i*s.
/// Children execute in argument order without normalizing weights or rescaling
/// the resulting channel. Infidelity-based getters use the achieved composite
/// WRST infidelity; GetStrength() recovers s on the supported numerical branch.
/// The leftmost child therefore acts first, the opposite of JointComposition, whose rightmost child acts first;
/// the two orders are deliberate. For example, `ScaledComposition(0.5|AmplitudeDamping|1|Depolarizing)` applies
/// damping at 0.5*s and then depolarizing at s.
///
/// The configured physical metric selects the child metric. An explicit `AVG|` or `WRST|` prefix fixes it in the
/// identifier, and a localized channel's prefix must then match the configured physical metric. Only one- and
/// two-qubit compositions are supported.
////////////////////////////////////////////////////////////
class ScaledComposition : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs an ordered composition of at least two channels.
    ///
    /// @param args `[WRST| or AVG|]w1|Channel1|w2|Channel2|...`; repeated children are retained.
    /// @param noiseRange Configured physical-metric sweep range and resolution.
    /// @param referenceMetric Child infidelity metric when args has no explicit metric prefix.
    /// @throws std::invalid_argument If arguments are malformed or weights are not
    ///         finite, nonnegative, and positive for at least one child.
    ////////////////////////////////////////////////////////////
    ScaledComposition(
        const std::string& args,
        const std::tuple<double, double, std::size_t>& noiseRange,
        const std::string& referenceMetric = "ChannelInfidelity(WRST)");

    ////////////////////////////////////////////////////////////
    /// @brief Validates and normalizes multipliers and child identifiers, preserving order.
    ///
    /// @param args Optional metric prefix followed by multiplier/channel pairs.
    /// @return Canonical arguments with any explicit metric prefix retained.
    /// @throws std::invalid_argument If parentheses are unmatched, fewer than two multiplier/channel pairs follow the
    ///         prefix, a multiplier is not a finite nonnegative number, a child channel is unknown, or no multiplier
    ///         is positive.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& args);

    ////////////////////////////////////////////////////////////
    /// @brief Creates an independent copy of this composition.
    ///
    /// @return A unique pointer to the copied channel.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> Clone() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Reports whether every nonzero-weight child declares unitary behavior.
    ///
    /// @return True when all active children are unitary.
    ////////////////////////////////////////////////////////////
    bool IsUnitary() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Finds and caches the numerical endpoint used for inverse calibration.
    ///
    /// Probes the initial increasing branch subject to child-domain limits. This
    /// selects a numerical domain; monotonicity between probes remains unproven.
    ///
    /// @param numQubits Channel arity (one or two).
    /// @return Maximum supported reference child infidelity.
    /// @throws std::invalid_argument If @p numQubits is not one or two.
    /// @throws std::runtime_error If no nonconstant branch is found.
    ////////////////////////////////////////////////////////////
    double GetMaximumStrength(std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs Kraus operators by composing children at their weighted targets.
    ///
    /// @param referenceChannelInfidelity Child infidelity s used as the reference strength; composite infidelity is
    ///        measured separately.
    /// @param numQubits Channel arity (one or two).
    /// @return Kraus representation of the ordered composite channel.
    /// @throws std::invalid_argument If the reference, arity, or child target is invalid.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(double referenceChannelInfidelity, std::size_t numQubits)
        const override;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves reference child infidelity to achieved composite WRST infidelity.
    ///
    /// @param referenceChannelInfidelity Reference s on the supported numerical branch.
    /// @param numQubits Channel arity (one or two).
    /// @param physicalMetric Must match the child metric selected at construction.
    /// @return Achieved composite WRST infidelity, including when children use AVG targets.
    /// @throws std::invalid_argument If the metric, reference, or arity is unsupported.
    /// @throws std::runtime_error If the branch cannot be resolved unambiguously.
    ////////////////////////////////////////////////////////////
    double ResolveChannelInfidelity(
        double referenceChannelInfidelity,
        std::size_t numQubits,
        const std::string& physicalMetric) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Composes channels at individually specified WRST infidelities.
    ///
    /// @param channels Channel/infidelity pairs in execution order; no ownership is transferred.
    /// @param numQubits Channel arity (one or two).
    /// @return Product of child Pauli transfer matrices (PTMs), with the first child rightmost; identity for an
    ///         empty list.
    /// @throws std::invalid_argument If the arity or a child infidelity is unsupported.
    ////////////////////////////////////////////////////////////
    static Eigen::MatrixXd ComposePTM(const std::vector<std::pair<Channel, double>>& channels, std::size_t numQubits);

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Splits top-level arguments while preserving nested channel expressions.
    ///
    /// @param args Scaled-composition argument string.
    /// @return Ordered terms separated by top-level pipes.
    /// @throws std::invalid_argument If the parentheses in @p args are unmatched.
    ////////////////////////////////////////////////////////////
    static std::vector<std::string> SplitTerms(const std::string& args);

    ////////////////////////////////////////////////////////////
    /// @brief Applies the default child metric unless args already contains a prefix.
    ///
    /// @param args Scaled-composition argument string.
    /// @param metric Default child infidelity metric.
    /// @return Normalized arguments with the resolved child metric.
    ////////////////////////////////////////////////////////////
    static std::string WithMetric(const std::string& args, const std::string& metric);

    ////////////////////////////////////////////////////////////
    /// @brief Execution-ordered pairs of child channel and nonnegative infidelity multiplier.
    ///
    /// Multipliers are not normalized; repeated channels retain separate entries.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<Channel, double>> components;

    ////////////////////////////////////////////////////////////
    /// @brief Whether weighted child targets use AVG infidelity; false selects WRST.
    ////////////////////////////////////////////////////////////
    bool averageChildren = false;

    ////////////////////////////////////////////////////////////
    /// @brief Supported reference-infidelity branch endpoints, cached by arity.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<std::size_t, double> maximumStrengths;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves weighted child targets and multiplies their PTMs in execution order.
    ///
    /// @param referenceChannelInfidelity Reference child infidelity s.
    /// @param numQubits Channel arity (one or two).
    /// @return Ordered composite PTM.
    /// @throws std::invalid_argument If @p referenceChannelInfidelity is negative or nonfinite, @p numQubits is not one
    ///         or two, or a weighted child target is nonfinite or exceeds one.
    ////////////////////////////////////////////////////////////
    Eigen::MatrixXd BuildPTM(double referenceChannelInfidelity, std::size_t numQubits) const;
};

#endif  // SCALED_COMPOSITION_HPP
