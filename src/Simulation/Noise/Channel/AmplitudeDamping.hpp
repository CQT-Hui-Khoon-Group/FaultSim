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

////////////////////////////////////////////////////////////
/// @brief Single-qubit lowering operator @f$|0\rangle\langle 1|@f$.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd LOWER_01 =
    (Eigen::Matrix<std::complex<double>, 2, 2>() << 0, 1, 0, 0).finished();

////////////////////////////////////////////////////////////
/// @brief Single-qubit projector @f$|0\rangle\langle 0|@f$.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd PROJ_00 =
    (Eigen::Matrix<std::complex<double>, 2, 2>() << 1, 0, 0, 0).finished();

////////////////////////////////////////////////////////////
/// @brief Two-qubit projector @f$|00\rangle\langle 00|@f$.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd PROJ_00_2Q =
    (Eigen::Matrix<std::complex<double>, 4, 4>() << 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0).finished();

////////////////////////////////////////////////////////////
/// @brief Two-qubit projector @f$|01\rangle\langle 01|@f$.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd PROJ_01_2Q =
    (Eigen::Matrix<std::complex<double>, 4, 4>() << 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0).finished();

////////////////////////////////////////////////////////////
/// @brief Two-qubit projector @f$|10\rangle\langle 10|@f$.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd PROJ_10_2Q =
    (Eigen::Matrix<std::complex<double>, 4, 4>() << 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0).finished();

////////////////////////////////////////////////////////////
/// @brief Two-qubit projector @f$|11\rangle\langle 11|@f$.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd PROJ_11_2Q =
    (Eigen::Matrix<std::complex<double>, 4, 4>() << 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1).finished();

////////////////////////////////////////////////////////////
/// @brief Two-qubit jump operator @f$|00\rangle\langle 01|@f$.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd JUMP_01_TO_00 =
    (Eigen::Matrix<std::complex<double>, 4, 4>() << 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0).finished();

////////////////////////////////////////////////////////////
/// @brief Two-qubit jump operator @f$|00\rangle\langle 10|@f$.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd JUMP_10_TO_00 =
    (Eigen::Matrix<std::complex<double>, 4, 4>() << 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0).finished();

////////////////////////////////////////////////////////////
/// @brief Two-qubit jump operator @f$|10\rangle\langle 11|@f$.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd JUMP_11_TO_10 =
    (Eigen::Matrix<std::complex<double>, 4, 4>() << 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0).finished();

////////////////////////////////////////////////////////////
/// @brief Two-qubit jump operator @f$|01\rangle\langle 11|@f$.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd JUMP_11_TO_01 =
    (Eigen::Matrix<std::complex<double>, 4, 4>() << 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0).finished();

////////////////////////////////////////////////////////////
/// @brief Two-qubit jump operator @f$|00\rangle\langle 11|@f$.
////////////////////////////////////////////////////////////
inline const Eigen::MatrixXcd JUMP_11_TO_00 =
    (Eigen::Matrix<std::complex<double>, 4, 4>() << 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0).finished();

////////////////////////////////////////////////////////////
/// @enum AmplitudeDampingArgMode
/// @brief Parsed argument form for the amplitude-damping channel.
////////////////////////////////////////////////////////////
enum class AmplitudeDampingArgMode {
  ////////////////////////////////////////////////////////////
  /// No optional arguments; use the default independently extended damping channel.
  ////////////////////////////////////////////////////////////
  none,
  ////////////////////////////////////////////////////////////
  /// One scalar modifies the second qubit's damping rate in the tensor two-qubit channel.
  ////////////////////////////////////////////////////////////
  tensorModifier,
  ////////////////////////////////////////////////////////////
  /// Five relative rates define the supported two-qubit transition probabilities.
  ////////////////////////////////////////////////////////////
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
///   The five rates are divided by their maximum before use. The strength must keep each
///   outgoing transition probability, including their sum from |11>, at most one.
/// Optional arguments affect only two-qubit channels; one-qubit damping is unchanged.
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
        const std::tuple<double, double, std::size_t>& noiseRange);

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes the argument format for the AmplitudeDamping channel.
    ///
    /// @param encodingArgs Channel arguments to normalize.
    /// @return The normalized channel arguments.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& encodingArgs);

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Generates Kraus operators for an amplitude damping channel.
    ///
    /// Uses dampingStrength and the parsed two-qubit mode. Arity above two is tensor-extended
    /// only without optional arguments; parameterized modes reject those arities.
    ///
    /// @param dampingStrength The channel strength parameter, representing
    ///                        the strength of decay from the excited to ground state.
    /// @param numQubits The number of qubits in the channel.
    /// @return A vector of Kraus operators as complex matrices with dimension d x d.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(
        double dampingStrength,
        std::size_t numQubits) const override;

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
    /// @brief Formats a rate with default stream precision, then removes trailing zeros when a decimal point is present.
    ///
    /// @param value Rate value to format.
    /// @return Stream-formatted identifier text after trailing-character trimming; not a lossless representation.
    ////////////////////////////////////////////////////////////
    static std::string FormatRate(double value);

    ////////////////////////////////////////////////////////////
    /// @brief Builds single-qubit amplitude-damping Kraus operators at strength @p gamma.
    ///
    /// @param gamma Amplitude-damping probability.
    /// @return Kraus operators for the single-qubit channel.
    ////////////////////////////////////////////////////////////
    static std::vector<Eigen::MatrixXcd> BuildSingleQubitAmplitudeDampingKraus(double gamma);

    ////////////////////////////////////////////////////////////
    /// @brief Builds two-qubit Kraus operators @f$E_\gamma \otimes E_{a\gamma}@f$.
    ///
    /// @param gamma Base amplitude-damping probability.
    /// @param modifier Multiplier applied to the second-qubit damping rate.
    /// @return Tensor-product two-qubit Kraus operators.
    ////////////////////////////////////////////////////////////
    static std::vector<Eigen::MatrixXcd> BuildTensorTwoQubitAmplitudeDampingKraus(
        double gamma,
        double modifier);

    ////////////////////////////////////////////////////////////
    /// @brief Builds general first-order two-qubit amplitude-damping Kraus operators.
    ///
    /// @param gamma Global channel-strength scale.
    /// @param rate01to00 Relative rate for @c |01> to @c |00>.
    /// @param rate10to00 Relative rate for @c |10> to @c |00>.
    /// @param rate11to10 Relative rate for @c |11> to @c |10>.
    /// @param rate11to01 Relative rate for @c |11> to @c |01>.
    /// @param rate11to00 Relative rate for @c |11> to @c |00>.
    /// @return General two-qubit amplitude-damping Kraus operators.
    ////////////////////////////////////////////////////////////
    static std::vector<Eigen::MatrixXcd> BuildGeneralTwoQubitAmplitudeDampingKraus(
        double gamma,
        double rate01to00,
        double rate10to00,
        double rate11to10,
        double rate11to01,
        double rate11to00);

    ////////////////////////////////////////////////////////////
    /// @brief Parsed optional-argument mode for this channel instance.
    ////////////////////////////////////////////////////////////
    AmplitudeDampingArgMode argMode = AmplitudeDampingArgMode::none;

    ////////////////////////////////////////////////////////////
    /// @brief Multiplier applied to the second-qubit rate in tensor mode.
    ////////////////////////////////////////////////////////////
    double tensorModifier = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Relative rate for @f$|01\rangle\to|00\rangle@f$ in general mode.
    ////////////////////////////////////////////////////////////
    double r01to00 = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Relative rate for @f$|10\rangle\to|00\rangle@f$ in general mode.
    ////////////////////////////////////////////////////////////
    double r10to00 = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Relative rate for @f$|11\rangle\to|10\rangle@f$ in general mode.
    ////////////////////////////////////////////////////////////
    double r11to10 = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Relative rate for @f$|11\rangle\to|01\rangle@f$ in general mode.
    ////////////////////////////////////////////////////////////
    double r11to01 = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Relative rate for @f$|11\rangle\to|00\rangle@f$ in general mode.
    ////////////////////////////////////////////////////////////
    double r11to00 = 0.0;
};

#endif  // AMPLITUDE_DAMPING_HPP
