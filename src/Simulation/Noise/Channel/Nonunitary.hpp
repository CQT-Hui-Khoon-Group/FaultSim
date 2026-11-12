////////////////////////////////////////////////////////////
/// @file Nonunitary.hpp
/// @brief Defines the Nonunitary class, implementing a customizable
///        non-unitary noise model as a derived class of ChannelBase.
///
/// The Nonunitary class generates a random non-unitary noise model with
/// a specified number of Kraus operators; the identifier determines the generated operators.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef NONUNITARY_HPP
#define NONUNITARY_HPP

#include "ChannelBase.hpp"

////////////////////////////////////////////////////////////
/// @class Nonunitary
/// @brief Implements a customizable non-unitary noise model as a derived
///        class of ChannelBase.
///
/// The Nonunitary class generates a non-unitary noise model with a random set of Kraus operators. The draws come
/// from a std::mt19937_64 engine seeded with DeriveSeed() of the base identifier `Nonunitary(count|index)`, so the
/// same identifier gives the same channel on every machine and in every process. The correlated two-qubit matrices
/// of each weight key use the identity text `Nonunitary(count|index)|TwoQubit:<key>`.
////////////////////////////////////////////////////////////
class Nonunitary : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructor for Nonunitary.
    ///
    /// @param channelArgs Normalized argument string inside the channel parentheses.
    /// @param noiseRange Configured physical noise-parameter range; stored for GetChannelInfidelityRange() only.
    /// @throws std::runtime_error If no candidate single-qubit matrices pass validation.
    ////////////////////////////////////////////////////////////
    Nonunitary(const std::string& channelArgs, const std::tuple<double, double, std::size_t>& noiseRange);

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes the Kraus count, index, and optional two-qubit weights.
    ///
    /// Accepts `count|index` or `count|index|alpha1|alpha2|alpha3`.
    /// The count must exceed one. Nonnegative integer weights are reduced by
    /// their greatest common divisor; equal weights are omitted. The count and index determine the generated
    /// operators.
    ///
    /// @param encodingArgs Channel arguments to normalize.
    /// @return The normalized channel arguments.
    /// @throws std::invalid_argument If the arguments are not two or five nonnegative integers, the count is at most
    ///         one, or every weight is zero.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& encodingArgs);

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Parses canonical arguments and scales two-qubit weights to unit mean.
    ///
    /// @param args Canonical count/index arguments with optional three weights.
    /// @throws std::invalid_argument If @p args does not hold two or five fields, a field is not a nonnegative
    ///         integer, or the count is at most one.
    ////////////////////////////////////////////////////////////
    void ParseArgs(const std::string& args);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the base identifier `Nonunitary(count|index)` that every weight variant shares.
    ///
    /// @return Canonical base identifier.
    ////////////////////////////////////////////////////////////
    std::string GetBaseIdentifier() const;

    ////////////////////////////////////////////////////////////
    /// @brief Generates the shared single-qubit matrices with bounded validation retries.
    ///
    /// Draws candidates from DeriveSeed() of GetBaseIdentifier(), so every weight variant gets the same matrices.
    /// Checks physicality, stable-region coverage, restricted reconstruction, and minimum negativity on a fixed
    /// infidelity grid, taking each candidate's stable regions from the region cache when they validate for it.
    /// The accepted candidate's regions are kept in memory and saved, after the candidate loop, when they were
    /// constructed. Only validation results reject a candidate. Throws after RANDOM_CHANNEL_MAXIMUM_ATTEMPTS
    /// unsuccessful candidates.
    ///
    /// @throws std::runtime_error If no candidate passes validation, or the accepted candidate's regions cannot be
    ///         saved.
    ////////////////////////////////////////////////////////////
    void GenerateBaseKrausMatrices();

    ////////////////////////////////////////////////////////////
    /// @brief Generates the correlated two-qubit matrices for this weight key unless they are already in memory.
    ///
    /// Draws candidates from DeriveSeed() of GetBaseIdentifier() followed by CHANNEL_TWO_QUBIT_IDENTITY_SUFFIX and
    /// the weight key. Checks completeness and target infidelity on a fixed grid, then takes the two-qubit stable
    /// regions from the region cache when they validate, or constructs them and saves them after the candidate loop.
    /// Only validation results reject a candidate. Throws after RANDOM_CHANNEL_MAXIMUM_ATTEMPTS unsuccessful
    /// candidates.
    ///
    /// @throws std::runtime_error If no candidate passes validation, or the accepted candidate's regions cannot be
    ///         saved.
    ////////////////////////////////////////////////////////////
    void EnsureCorrelatedKrausMatrices() const;

    ////////////////////////////////////////////////////////////
    /// @brief Generates Kraus operators for a non-unitary channel.
    ///
    /// Scales the generated matrices by the square root of the strength and appends a
    /// completeness operator. Two-qubit channels use weighted local and
    /// correlated families; higher arities extend the single-qubit channel.
    ///
    /// @param channelStrength The channel strength parameter.
    /// @param numQubits The number of qubits in the channel.
    /// @return A vector of Kraus operators as complex matrices with dimension d x d.
    /// @throws std::runtime_error If the correlated two-qubit matrices cannot be generated or the two-qubit
    ///         completion operator is not positive semidefinite.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(double channelStrength, std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Draws count-minus-one complex matrices with independent normal real and imaginary parts.
    ///
    /// Each part is DrawStandardNormal() scaled by MATRIX_ENTRY_STANDARD_DEVIATION, drawn in row order.
    ///
    /// @param engine Engine to draw from.
    /// @param dimension Matrix dimension.
    /// @return The drawn matrices.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> DrawKrausMatrices(std::mt19937_64& engine, Eigen::Index dimension) const;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a copy of the current Nonunitary object.
    ///
    /// This function overrides the Clone method in ChannelBase, enabling
    /// the creation of a deep copy of the current Nonunitary channel object.
    ///
    /// @return A unique pointer to the cloned Nonunitary object.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> Clone() const override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Dimension of single-qubit matrices.
    ////////////////////////////////////////////////////////////
    static constexpr Eigen::Index SINGLE_QUBIT_DIMENSION = 2;

    ////////////////////////////////////////////////////////////
    /// @brief Dimension of correlated two-qubit matrices.
    ////////////////////////////////////////////////////////////
    static constexpr Eigen::Index TWO_QUBIT_DIMENSION = 4;

    ////////////////////////////////////////////////////////////
    /// @brief Standard deviation of the real and imaginary parts of each drawn matrix entry.
    ////////////////////////////////////////////////////////////
    static constexpr double MATRIX_ENTRY_STANDARD_DEVIATION = 0.25;

    ////////////////////////////////////////////////////////////
    /// @brief Single-qubit Kraus count, including the appended completeness operator.
    ////////////////////////////////////////////////////////////
    std::size_t numKrausOperators;

    ////////////////////////////////////////////////////////////
    /// @brief Index that, with the Kraus count, determines the generated matrices.
    ////////////////////////////////////////////////////////////
    std::size_t identifier;

    ////////////////////////////////////////////////////////////
    /// @brief Relative multiplier for @f$K\otimes I@f$ terms.
    ////////////////////////////////////////////////////////////
    double alpha1 = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Relative multiplier for @f$I\otimes K@f$ terms.
    ////////////////////////////////////////////////////////////
    double alpha2 = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Relative multiplier for correlated two-qubit terms.
    ////////////////////////////////////////////////////////////
    double alpha3 = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Reduced integer-ratio key that names the correlated two-qubit matrices of this weight variant.
    ////////////////////////////////////////////////////////////
    std::string twoQubitWeightKey = "1_1_1";

    ////////////////////////////////////////////////////////////
    /// @brief Generated single-qubit matrices shared by every weight variant.
    ///
    /// Supplies local two-qubit families and the channel extended to higher arities.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> baseKrausMatrices;

    ////////////////////////////////////////////////////////////
    /// @brief Generated correlated two-qubit matrices; empty until a two-qubit channel needs them.
    ////////////////////////////////////////////////////////////
    mutable std::vector<Eigen::MatrixXcd> correlatedKrausMatrices;
};

#endif  // NONUNITARY_HPP
