////////////////////////////////////////////////////////////
/// @file AmplitudeDamping.hpp
/// @brief Defines the AmplitudeDamping class, implementing an amplitude
///        damping noise model as a derived class of ChannelBase.
///
/// The AmplitudeDamping class introduces amplitude damping noise with a specified
/// damping probability, which represents the probability of energy decay from the
/// excited state to the ground state.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef AMPLITUDE_DAMPING_HPP
#define AMPLITUDE_DAMPING_HPP

#include "ChannelBase.hpp"

/// Single-qubit lowering operator |0><1|.
inline const Eigen::MatrixXcd LOWER_01 =
    (Eigen::Matrix<std::complex<double>, 2, 2>() << 0, 1, 0, 0).finished();

/// Single-qubit projector |0><0|.
inline const Eigen::MatrixXcd PROJ_00 =
    (Eigen::Matrix<std::complex<double>, 2, 2>() << 1, 0, 0, 0).finished();

/// Two-qubit projector |00><00| (computational indices 0–3).
inline const Eigen::MatrixXcd PROJ_00_2Q =
    (Eigen::Matrix<std::complex<double>, 4, 4>() << 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0).finished();

/// Two-qubit projector |01><01|.
inline const Eigen::MatrixXcd PROJ_01_2Q =
    (Eigen::Matrix<std::complex<double>, 4, 4>() << 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0).finished();

/// Two-qubit projector |10><10|.
inline const Eigen::MatrixXcd PROJ_10_2Q =
    (Eigen::Matrix<std::complex<double>, 4, 4>() << 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0).finished();

/// Two-qubit projector |11><11|.
inline const Eigen::MatrixXcd PROJ_11_2Q =
    (Eigen::Matrix<std::complex<double>, 4, 4>() << 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1).finished();

/// Two-qubit jump |00><01|.
inline const Eigen::MatrixXcd JUMP_01_TO_00 =
    (Eigen::Matrix<std::complex<double>, 4, 4>() << 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0).finished();

/// Two-qubit jump |00><10|.
inline const Eigen::MatrixXcd JUMP_10_TO_00 =
    (Eigen::Matrix<std::complex<double>, 4, 4>() << 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0).finished();

/// Two-qubit jump |10><11|.
inline const Eigen::MatrixXcd JUMP_11_TO_10 =
    (Eigen::Matrix<std::complex<double>, 4, 4>() << 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0).finished();

/// Two-qubit jump |01><11|.
inline const Eigen::MatrixXcd JUMP_11_TO_01 =
    (Eigen::Matrix<std::complex<double>, 4, 4>() << 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0).finished();

/// Two-qubit jump |00><11|.
inline const Eigen::MatrixXcd JUMP_11_TO_00 =
    (Eigen::Matrix<std::complex<double>, 4, 4>() << 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0).finished();

////////////////////////////////////////////////////////////
/// @enum AmplitudeDampingArgMode
/// @brief Parsed argument form for the amplitude-damping channel.
////////////////////////////////////////////////////////////
enum class AmplitudeDampingArgMode {
  /// No optional arguments; use the default independently extended damping channel.
  none,
  /// One scalar modifies the second qubit's damping rate in the tensor two-qubit channel.
  tensorModifier,
  /// Five relative rates define the supported two-qubit transition probabilities.
  generalRates,
};

////////////////////////////////////////////////////////////
/// @class AmplitudeDamping
/// @brief Implements an amplitude damping noise model as a derived
///        class of ChannelBase.
///
/// The AmplitudeDamping class models the probability of decay from
/// the excited state to the ground state based on a specified
/// damping probability parameter.
///
/// Optional arguments:
/// - Single double @c a: two-qubit channel is @f$E_\gamma \otimes E_{a\gamma}@f$ (modifier on qubit 2).
/// - Five pipe-separated rates @f$a|b|c|d|e@f$: general two-qubit first-order damping with
///   @f$p=\gamma r@f$ for transitions @f$|01\rangle\to|00\rangle@f$, @f$|10\rangle\to|00\rangle@f$,
///   @f$|11\rangle\to|10\rangle@f$, @f$|11\rangle\to|01\rangle@f$, @f$|11\rangle\to|00\rangle@f$.
////////////////////////////////////////////////////////////
class AmplitudeDamping : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructor for AmplitudeDamping.
    ///
    /// @param channelArgs Normalized argument string inside the channel parentheses.
    /// @param noiseRange Configured physical noise-parameter range used by channel-strength solvers.
    ////////////////////////////////////////////////////////////
    AmplitudeDamping(
        const std::string& channelArgs,
        const std::tuple<double, double, int>& noiseRange);

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes the argument format for AmplitudeDamping encoding.
    ///
    /// @param encodingArgs The encoding arguments to normalize.
    /// @return The normalized encoding arguments.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& encodingArgs);

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Generates Kraus operators for an amplitude damping channel.
    ///
    /// Uses the parsed damping probability to determine the Kraus
    /// operators that model amplitude damping.
    ///
    /// @param dampingStrength The channel strength parameter, representing
    ///                        the strength of decay from the excited to ground state.
    /// @param numQubits The number of qubits in the channel.
    /// @return A vector of Kraus operators as complex matrices with dimension d x d.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(
        double dampingStrength,
        int numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a copy of the current AmplitudeDamping object.
    ///
    /// This function overrides the Clone method in ChannelBase, enabling
    /// the creation of a deep copy of the current AmplitudeDamping channel object.
    ///
    /// @return A unique pointer to the cloned AmplitudeDamping object.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> Clone() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Parses channel arguments and returns their canonical form.
    ///
    /// When @p channel is non-null, also assigns @c argMode, @c tensorModifier, and the
    /// five relative rates on that object.
    ///
    /// @param encodingArgs Raw argument string from the channel identifier.
    /// @param channel Optional channel instance to populate (may be null).
    /// @return Normalized argument string for cache keys.
    ////////////////////////////////////////////////////////////
    static std::string ParseAndFormatChannelArgs(
        const std::string& encodingArgs,
        AmplitudeDamping* channel = nullptr);

    ////////////////////////////////////////////////////////////
    /// @brief Formats a rate value as a minimal decimal string.
    ////////////////////////////////////////////////////////////
    static std::string FormatRate(double value);

    ////////////////////////////////////////////////////////////
    /// @brief Parses a non-negative floating-point token.
    ////////////////////////////////////////////////////////////
    static double ParseNonNegativeDouble(
        const std::string& token,
        const std::string& context);

    ////////////////////////////////////////////////////////////
    /// @brief Builds single-qubit amplitude-damping Kraus operators at strength @p gamma.
    ////////////////////////////////////////////////////////////
    static std::vector<Eigen::MatrixXcd> BuildSingleQubitAmplitudeDampingKraus(double gamma);

    ////////////////////////////////////////////////////////////
    /// @brief Builds two-qubit Kraus operators @f$E_\gamma \otimes E_{a\gamma}@f$.
    ////////////////////////////////////////////////////////////
    static std::vector<Eigen::MatrixXcd> BuildTensorTwoQubitAmplitudeDampingKraus(
        double gamma,
        double modifier);

    ////////////////////////////////////////////////////////////
    /// @brief Builds general first-order two-qubit amplitude-damping Kraus operators.
    ////////////////////////////////////////////////////////////
    static std::vector<Eigen::MatrixXcd> BuildGeneralTwoQubitAmplitudeDampingKraus(
        double gamma,
        double rate01to00,
        double rate10to00,
        double rate11to10,
        double rate11to01,
        double rate11to00);

    AmplitudeDampingArgMode argMode = AmplitudeDampingArgMode::none;
    double tensorModifier = 1.0;
    double r01to00 = 0.0;
    double r10to00 = 0.0;
    double r11to10 = 0.0;
    double r11to01 = 0.0;
    double r11to00 = 0.0;
};

#endif  // AMPLITUDE_DAMPING_HPP
