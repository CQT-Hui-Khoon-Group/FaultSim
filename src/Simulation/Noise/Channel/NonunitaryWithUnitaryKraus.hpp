////////////////////////////////////////////////////////////
/// @file NonunitaryWithUnitaryKraus.hpp
/// @brief Defines a random-unitary CPTP channel with configurable branch probabilities.
///
/// The accepted forms are `NonunitaryWithUnitaryKraus(n|index)` for uniform
/// weights and `NonunitaryWithUnitaryKraus(n|index|q)` for first-branch weight
/// @f$q@f$. The indexed random-axis ensemble is persisted independently of
/// @f$q@f$ so probability sweeps reuse the same unitaries.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef NONUNITARY_WITH_UNITARY_KRAUS_HPP
#define NONUNITARY_WITH_UNITARY_KRAUS_HPP

#include "ChannelBase.hpp"

////////////////////////////////////////////////////////////
/// @class NonunitaryWithUnitaryKraus
/// @brief Implements a convex mixture of independently oriented unitary rotations.
///
/// For @f$n\geq2@f$, @f$p_0=q@f$, and
/// @f$p_i=(1-q)/(n-1)@f$ for @f$i>0@f$, the channel is
/// @f[
///   \mathcal{N}_{\theta}(\rho)=
///   \sum_{i=0}^{n-1}p_iU_i(\theta)\rho U_i^{\dagger}(\theta).
/// @f]
/// One-qubit branches use
/// @f$U_i=\exp[-i\theta(\mathbf{n}_i\cdot\vec{\sigma})/2]@f$;
/// two-qubit branches replace the generator by
/// @f$(\mathbf{n}_i\cdot\vec{\sigma})\otimes
/// (\mathbf{n}_i\cdot\vec{\sigma})@f$. A persisted random-axis ensemble
/// is shared by every probability variant with the same component count and
/// index. The raw channel strength is the common angle @f$\theta\in[0,1]@f$;
/// WRST and AVG mappings are resolved by @c ChannelBase from the generated Kraus
/// representation without an analytic metric shortcut.
////////////////////////////////////////////////////////////
class NonunitaryWithUnitaryKraus : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a random-unitary Kraus channel.
    ///
    /// @param channelArgs Arguments formatted as `count|index` for uniform
    ///        weights or `count|index|q` for first-branch probability @f$q@f$.
    /// @param noiseRange Configured physical noise-parameter range.
    ////////////////////////////////////////////////////////////
    NonunitaryWithUnitaryKraus(
        const std::string& channelArgs,
        const std::tuple<double, double, std::size_t>& noiseRange);

    ////////////////////////////////////////////////////////////
    /// @brief Canonicalizes the component count, index, and optional first-branch probability.
    ///
    /// @param channelArgs Raw argument text.
    /// @return Canonical argument text.
    /// @throws std::invalid_argument If the count is below two, the index is
    ///         invalid, or @f$q\notin[0,1]@f$.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(
        const std::string& channelArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Creates a polymorphic copy of this channel.
    ///
    /// @return A deep copy owned by a unique pointer.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> Clone() const override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Parses canonical arguments and constructs branch probabilities.
    ///
    /// @param channelArgs Canonical argument text.
    ////////////////////////////////////////////////////////////
    void ParseArgs(
        const std::string& channelArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Loads the shared random axes or creates and persists a new ensemble.
    ////////////////////////////////////////////////////////////
    void SetRandomAxes();

    ////////////////////////////////////////////////////////////
    /// @brief Generates independent uniformly distributed Bloch-sphere axes.
    ////////////////////////////////////////////////////////////
    void GenerateRandomAxes();

    ////////////////////////////////////////////////////////////
    /// @brief Saves the axis ensemble to a binary cache file.
    ///
    /// Stores a native uint64 count followed by three native doubles (x, y,
    /// z) per axis. Opening and writing failures throw.
    ///
    /// @param filePath Destination file.
    ////////////////////////////////////////////////////////////
    void SaveRandomAxesToFile(
        const std::filesystem::path& filePath) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads and validates an axis ensemble from a binary cache file.
    ///
    /// Requires the configured count, finite unit vectors within tolerance,
    /// and no trailing bytes in the saved native format.
    ///
    /// @param filePath Source file.
    ////////////////////////////////////////////////////////////
    void LoadRandomAxesFromFile(
        const std::filesystem::path& filePath);

    ////////////////////////////////////////////////////////////
    /// @brief Attempts to clear channel-directory entries matching the ensemble's cache-name prefix.
    ////////////////////////////////////////////////////////////
    void InvalidateEnsembleCaches() const;

    ////////////////////////////////////////////////////////////
    /// @brief Formats a finite probability with a shortest round-trip representation.
    ///
    /// @param value Probability to format.
    /// @return Canonical floating-point token.
    ////////////////////////////////////////////////////////////
    static std::string FormatProbability(
        double value);

    ////////////////////////////////////////////////////////////
    /// @brief Generates one- or two-qubit Kraus operators at a common rotation angle.
    ///
    /// @param channelStrength Common rotation angle in radians.
    /// @param numQubits Channel arity; only one and two are supported.
    /// @return Kraus operators @f$\sqrt{p_i}U_i@f$ for positive branch weights.
    /// @throws std::invalid_argument If the angle or arity is unsupported.
    /// @throws std::runtime_error If the persisted ensemble is unavailable or
    ///         every branch has zero probability.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(
        double channelStrength,
        std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Configured number of unitary component axes.
    ////////////////////////////////////////////////////////////
    std::size_t numKrausOperators = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Persisted random-axis ensemble identifier.
    ////////////////////////////////////////////////////////////
    std::size_t identifier = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Probability assigned to the first configured component.
    ////////////////////////////////////////////////////////////
    double firstKrausProbability = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Normalized probability of each configured unitary component.
    ////////////////////////////////////////////////////////////
    std::vector<double> probabilities;

    ////////////////////////////////////////////////////////////
    /// @brief Persisted unit Bloch vectors defining component rotation axes.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::Vector3d> randomAxes;
};

#endif  // NONUNITARY_WITH_UNITARY_KRAUS_HPP
