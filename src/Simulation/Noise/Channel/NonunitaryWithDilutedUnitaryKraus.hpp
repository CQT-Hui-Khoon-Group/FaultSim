////////////////////////////////////////////////////////////
/// @file NonunitaryWithDilutedUnitaryKraus.hpp
/// @brief Defines an identity-diluted random-unitary noise channel.
///
/// The accepted forms are `NonunitaryWithDilutedUnitaryKraus(n|index)` and
/// `NonunitaryWithDilutedUnitaryKraus(n|index|theta)`. The optional fixed angle
/// defaults to @f$\pi/2@f$, while the runtime channel strength is the dilution
/// probability @f$\gamma@f$.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef NONUNITARY_WITH_DILUTED_UNITARY_KRAUS_HPP
#define NONUNITARY_WITH_DILUTED_UNITARY_KRAUS_HPP

#include "ChannelBase.hpp"

////////////////////////////////////////////////////////////
/// @class NonunitaryWithDilutedUnitaryKraus
/// @brief Implements a uniformly weighted fixed-angle random-unitary
///        channel diluted by an identity Kraus branch.
///
/// For internal strength @f$\gamma@f$, the channel uses @f$n@f$
/// independently persisted random axes and Kraus operators
/// @f$K_i=\sqrt{\gamma/n}U_i(\theta)@f$ together with
/// @f$K_0=\sqrt{1-\gamma}I@f$. One-qubit branches use
/// @f$U_i=\exp[-i\theta(\mathbf{n}_i\cdot\vec{\sigma})/2]@f$ and
/// two-qubit branches use the tensor-product generator
/// @f$(\mathbf{n}_i\cdot\vec{\sigma})\otimes
/// (\mathbf{n}_i\cdot\vec{\sigma})@f$. WRST and AVG mappings are
/// calculated from the generated Kraus operators by @c ChannelBase.
////////////////////////////////////////////////////////////
class NonunitaryWithDilutedUnitaryKraus : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a diluted random-unitary channel.
    ///
    /// @param channelArgs Normalized arguments `count|index` or
    ///        `count|index|theta`.
    /// @param noiseRange Configured physical noise-parameter range.
    ////////////////////////////////////////////////////////////
    NonunitaryWithDilutedUnitaryKraus(
        const std::string& channelArgs,
        const std::tuple<double, double, std::size_t>& noiseRange);

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes the channel argument string.
    ///
    /// The optional fixed angle accepts finite decimal radians or a
    /// case-insensitive PI expression such as `PI/2`, `0.5PI`, or
    /// `2PI/3`. The default angle @f$\pi/2@f$ is omitted from the
    /// canonical identifier.
    ///
    /// @param channelArgs Arguments inside the channel parentheses.
    /// @return Canonical argument string.
    /// @throws std::invalid_argument If the count is below two, the index is
    ///         invalid, or the angle lies outside @f$(0,\pi]@f$.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(
        const std::string& channelArgs);

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Generates Kraus operators at dilution probability
    ///        @p channelStrength.
    ///
    /// @param channelStrength Dilution probability @f$\gamma@f$ in
    ///        @f$[0,1]@f$.
    /// @param numQubits Channel arity; only one and two are supported.
    /// @return Finite CPTP Kraus representation.
    /// @throws std::invalid_argument If the dilution probability or arity is unsupported.
    /// @throws std::runtime_error If the persisted axis ensemble is unavailable.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(
        double channelStrength,
        std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a polymorphic copy of this channel.
    ///
    /// @return Deep copy of the channel implementation.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> Clone() const override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Parses an already normalized argument string.
    ///
    /// @param channelArgs Canonical argument string.
    ////////////////////////////////////////////////////////////
    void ParseArgs(
        const std::string& channelArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Parses a decimal-radian or PI-based angle token.
    ///
    /// @param token Angle token.
    /// @return Fixed angle in radians.
    ////////////////////////////////////////////////////////////
    static double ParseAngle(
        const std::string& token);

    ////////////////////////////////////////////////////////////
    /// @brief Formats an angle as a shortest round-trip decimal.
    ///
    /// @param angle Angle in radians.
    /// @return Canonical decimal representation.
    ////////////////////////////////////////////////////////////
    static std::string FormatAngle(
        double angle);

    ////////////////////////////////////////////////////////////
    /// @brief Loads or creates the indexed random-axis ensemble.
    ////////////////////////////////////////////////////////////
    void SetRandomAxes();

    ////////////////////////////////////////////////////////////
    /// @brief Generates independent normalized Bloch axes.
    ////////////////////////////////////////////////////////////
    void GenerateRandomAxes();

    ////////////////////////////////////////////////////////////
    /// @brief Writes the indexed axis ensemble to disk.
    ///
    /// Stores a native uint64 count followed by three native doubles (x, y,
    /// z) per axis. Opening and writing failures throw.
    ///
    /// @param filePath Destination binary file.
    ////////////////////////////////////////////////////////////
    void SaveRandomAxesToFile(
        const std::filesystem::path& filePath) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads and validates the indexed axis ensemble.
    ///
    /// Requires the configured count, finite unit vectors within tolerance,
    /// and no trailing bytes in the saved native format.
    ///
    /// @param filePath Source binary file.
    ////////////////////////////////////////////////////////////
    void LoadRandomAxesFromFile(
        const std::filesystem::path& filePath);

    ////////////////////////////////////////////////////////////
    /// @brief Attempts to clear channel-directory entries matching this class's
    ///        current `(count|index)` cache-name prefix.
    ////////////////////////////////////////////////////////////
    void InvalidateEnsembleCaches() const;

    ////////////////////////////////////////////////////////////
    /// @brief Number of uniformly weighted unitary error branches.
    ////////////////////////////////////////////////////////////
    std::size_t numUnitaryBranches = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Persisted random-axis ensemble index.
    ////////////////////////////////////////////////////////////
    std::size_t identifier = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Fixed unitary rotation angle in radians.
    ////////////////////////////////////////////////////////////
    double fixedAngle = M_PI / 2.0;

    ////////////////////////////////////////////////////////////
    /// @brief Independently normalized persisted Bloch axes.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::Vector3d> randomAxes;
};

#endif  // NONUNITARY_WITH_DILUTED_UNITARY_KRAUS_HPP
