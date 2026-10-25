////////////////////////////////////////////////////////////
/// @file Unitary.hpp
/// @brief Defines the Unitary class, implementing a customizable
///        unitary noise model as a derived class of ChannelBase.
///
/// The Unitary class introduces rotation noise along a specified axis
/// or a random rotation based on saved or generated angles.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef UNITARY_HPP
#define UNITARY_HPP

#include "ChannelBase.hpp"

////////////////////////////////////////////////////////////
/// @class Unitary
/// @brief Implements a customizable unitary noise model as a derived
///        class of ChannelBase.
///
/// The Unitary class allows for fixed or random rotations based on
/// specified arguments. If a random rotation is specified, it is saved
/// for future reuse to maintain consistency across simulations.
////////////////////////////////////////////////////////////
class Unitary : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructor for Unitary.
    ///
    /// @param channelArgs Normalized argument string inside the channel parentheses.
    /// @param noiseRange Configured physical noise-parameter range used by channel-strength solvers.
    ////////////////////////////////////////////////////////////
    Unitary(const std::string& channelArgs, const std::tuple<double, double, std::size_t>& noiseRange);

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes the argument format for the Unitary channel.
    ///
    /// Accepts an axis X/Y/Z or unsigned cache index, optionally followed by three nonnegative
    /// integer weights for A tensor I, I tensor A, and A tensor A. Weights are reduced by their
    /// greatest common divisor; the default 0|0|1 suffix is omitted. Numeric indices name cached
    /// random axes and do not seed the random engine.
    ///
    /// @param encodingArgs Channel arguments to normalize.
    /// @return The normalized channel arguments.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& encodingArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Returns true because this channel produces a single unitary Kraus operator.
    ///
    /// @return True.
    ////////////////////////////////////////////////////////////
    bool IsUnitary() const override;

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Calculates the rotation strength that produces a
    ///        requested WRST channel infidelity.
    ///
    /// Uses the exact spectral-diameter expression for supported
    /// one- and two-qubit unitary generators; other arities delegate to ChannelBase.
    ///
    /// @param targetInfidelity Requested WRST channel infidelity.
    /// @param numQubits Channel arity.
    /// @return Rotation strength in the supported interval.
    /// @throws std::invalid_argument If the target is outside @f$[0,1]@f$.
    /// @throws std::runtime_error If the target is unreachable.
    ////////////////////////////////////////////////////////////
    double ComputeChannelStrengthAtTargetInfidelity(double targetInfidelity, std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Calculates the rotation strength that produces a
    ///        requested average channel infidelity.
    ///
    /// Uses a closed inverse when the generator has the required
    /// two-level spectrum and otherwise applies safeguarded root
    /// finding to the exact spectral trace expression. Other arities delegate to ChannelBase.
    ///
    /// @param targetInfidelity Requested AVG channel infidelity.
    /// @param numQubits Channel arity.
    /// @return Rotation strength in the supported interval.
    /// @throws std::invalid_argument If the target is outside @f$[0,1]@f$.
    /// @throws std::runtime_error If the target is unreachable.
    ////////////////////////////////////////////////////////////
    double ComputeChannelStrengthAtTargetAverageInfidelity(double targetInfidelity, std::size_t numQubits)
        const override;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves a configured AVG or WRST metric value to
    ///        the exact WRST channel-infidelity cache coordinate.
    ///
    /// @param noiseParameter Configured physical-metric value.
    /// @param numQubits Channel arity.
    /// @param physicalMetric Configured AVG or WRST metric name.
    /// @return Corresponding WRST channel infidelity.
    /// @throws std::invalid_argument If the metric identifier or value is invalid.
    /// @throws std::runtime_error If the requested metric is unreachable.
    ////////////////////////////////////////////////////////////
    double ResolveChannelInfidelity(double noiseParameter, std::size_t numQubits, const std::string& physicalMetric)
        const override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Calculates the eigenvalues of the active unitary
    ///        generator for the requested arity.
    ///
    /// No value is cached. One- and two-qubit generators are
    /// calculated directly from their analytical spectra.
    ///
    /// @param numQubits Channel arity.
    /// @return Generator eigenvalues.
    /// @throws std::invalid_argument For unsupported arity.
    ////////////////////////////////////////////////////////////
    std::vector<double> CalculateGeneratorEigenvalues(std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Calculates exact WRST infidelity at a rotation
    ///        strength from the generator spectral diameter.
    ///
    /// @param channelStrength Rotation strength.
    /// @param numQubits Channel arity.
    /// @return Exact WRST channel infidelity.
    /// @throws std::invalid_argument If the arity is unsupported or strength
    ///         lies outside @f$[0,\pi]@f$.
    /// @throws std::runtime_error If the generator spectrum is invalid or
    ///         leaves the supported monotone unit-circle branch.
    ////////////////////////////////////////////////////////////
    double CalculateWrstInfidelityAtStrength(double channelStrength, std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Calculates exact AVG infidelity at a rotation
    ///        strength from the unitary trace formula.
    ///
    /// @param channelStrength Rotation strength.
    /// @param numQubits Channel arity.
    /// @return Exact average channel infidelity.
    /// @throws std::invalid_argument If the arity is unsupported or strength
    ///         lies outside @f$[0,\pi]@f$.
    ////////////////////////////////////////////////////////////
    double CalculateAverageInfidelityAtStrength(double channelStrength, std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Polar rotation angle for random unitary channels.
    ////////////////////////////////////////////////////////////
    double theta;

    ////////////////////////////////////////////////////////////
    /// @brief Azimuthal rotation angle for random unitary channels.
    ////////////////////////////////////////////////////////////
    double phi;

    ////////////////////////////////////////////////////////////
    /// @brief Base rotation argument used for random-axis seed files.
    ////////////////////////////////////////////////////////////
    std::string rotationSeedArgs;

    ////////////////////////////////////////////////////////////
    /// @brief Normalized weight for @f$A\otimes I@f$ generator terms.
    ////////////////////////////////////////////////////////////
    double twoQubitAIWeight = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Normalized weight for @f$I\otimes A@f$ generator terms.
    ////////////////////////////////////////////////////////////
    double twoQubitIAWeight = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Normalized weight for @f$A\otimes A@f$ generator terms.
    ////////////////////////////////////////////////////////////
    double twoQubitAAWeight = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Parses the `channelArgs` string to determine if a
    ///        fixed or random rotation axis is specified.
    ///
    /// @param args Normalized axis/cache index, optionally followed by AI|IA|AA integer weights.
    ////////////////////////////////////////////////////////////
    void ParseRotation(const std::string& args);

    ////////////////////////////////////////////////////////////
    /// @brief Loads or generates random angles for rotation,
    ///        ensuring angles are saved for future reuse.
    ///
    /// RandomRotationAngles.txt stores theta and phi as whitespace-separated decimal values
    /// under the unweighted rotation identifier. Weighted variants therefore share that axis.
    /// Regeneration also saves the current variant's one- and two-qubit stable regions.
    ////////////////////////////////////////////////////////////
    void SetRandomRotation();

    ////////////////////////////////////////////////////////////
    /// @brief Tries up to 200 random axes, retaining one with valid generators and stable decompositions.
    ///
    /// Proposes theta and phi from scaled normal samples, giving a nonuniform sphere distribution.
    /// Checks both arities and tests restricted-distribution normalization and nonzero negativity
    /// on a fixed infidelity grid. Successful stable regions are retained in memory.
    ///
    /// @throws std::runtime_error If no candidate passes within the attempt limit.
    ////////////////////////////////////////////////////////////
    void GenerateRandomRotation();

    ////////////////////////////////////////////////////////////
    /// @brief Generates Kraus operators for a unitary channel.
    ///
    /// Creates Kraus operators for a unitary rotation about the
    /// specified axis or random unitary axis. For two qubits, exponentiates the weighted
    /// AI + IA + AA generator; other arities tensor-extend the one-qubit rotation.
    ///
    /// @param channelStrength The rotation strength parameter, controlling
    ///                        the angle of rotation.
    /// @param numQubits The number of qubits in the channel.
    /// @return A vector of Kraus operators as complex matrices with dimension d x d.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(double channelStrength, std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a copy of the current Unitary object.
    ///
    /// This function overrides the Clone method in ChannelBase, enabling
    /// the creation of a deep copy of the current Unitary channel object.
    ///
    /// @return A unique pointer to the cloned Unitary object.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> Clone() const override;
};

#endif  // UNITARY_HPP
