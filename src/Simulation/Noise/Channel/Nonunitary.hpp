////////////////////////////////////////////////////////////
/// @file Nonunitary.hpp
/// @brief Defines the Nonunitary class, implementing a customizable
///        non-unitary noise model as a derived class of ChannelBase.
///
/// The Nonunitary class generates a random non-unitary noise model with
/// a specified number of Kraus operators and an identifier for loading/saving.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef NONUNITARY_HPP
#define NONUNITARY_HPP

#include <chrono>

#include "ChannelBase.hpp"

////////////////////////////////////////////////////////////
/// @class Nonunitary
/// @brief Implements a customizable non-unitary noise model as a derived
///        class of ChannelBase.
///
/// The Nonunitary class generates a non-unitary noise model with a random set
/// of Kraus operators based on the specified number and identifier.
////////////////////////////////////////////////////////////
class Nonunitary : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructor for Nonunitary.
    ///
    /// @param channelArgs Normalized argument string inside the channel parentheses.
    /// @param noiseRange Configured physical noise-parameter range used by channel-strength solvers.
    ////////////////////////////////////////////////////////////
    Nonunitary(const std::string& channelArgs, const std::tuple<double, double, std::size_t>& noiseRange);

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes the Kraus count, cache index, and optional two-qubit weights.
    ///
    /// Accepts `count|index` or `count|index|alpha1|alpha2|alpha3`.
    /// The count must exceed one. Nonnegative integer weights are reduced by
    /// their greatest common divisor; equal weights are omitted. The index
    /// identifies cached random seeds; reproducibility depends on retaining the cached data.
    ///
    /// @param encodingArgs Channel arguments to normalize.
    /// @return The normalized channel arguments.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& encodingArgs);

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Parses canonical arguments and scales two-qubit weights to unit mean.
    ///
    /// @param args Canonical count/index arguments with optional three weights.
    ////////////////////////////////////////////////////////////
    void ParseArgs(const std::string& args);

    ////////////////////////////////////////////////////////////
    /// @brief Loads or generates the shared single-qubit seed and loads any cached correlated seed.
    ///
    /// Single-qubit seeds are shared across weight variants. Correlated seeds
    /// are stored per reduced weight triple and generated lazily when needed.
    ////////////////////////////////////////////////////////////
    void SetKrausOperatorSeed();

    ////////////////////////////////////////////////////////////
    /// @brief Generates random single-qubit seeds with bounded validation retries.
    ///
    /// Checks physicality, stable-region coverage, restricted reconstruction,
    /// and minimum negativity on a fixed infidelity grid. Throws after 200
    /// unsuccessful candidates.
    ////////////////////////////////////////////////////////////
    void GenerateRandomKrausSeed();

    ////////////////////////////////////////////////////////////
    /// @brief Generates Kraus operators for a non-unitary channel.
    ///
    /// Scales seed matrices by the square root of the strength and appends a
    /// completeness operator. Two-qubit channels use weighted local and
    /// correlated families; higher arities extend the single-qubit channel.
    ///
    /// @param channelStrength The channel strength parameter.
    /// @param numQubits The number of qubits in the channel.
    /// @return A vector of Kraus operators as complex matrices with dimension d x d.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(double channelStrength, std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Saves the single-qubit seed matrices to a native binary file.
    ///
    /// Writes count-minus-one 2x2 matrices in row order, each entry as real
    /// then imaginary native double. Counts and dimensions are implicit;
    /// stream errors are not checked here.
    ///
    /// @param filePath The file path where the Kraus operators will be saved.
    ////////////////////////////////////////////////////////////
    void SaveKrausOperatorSeedToFile(const std::filesystem::path& filePath) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves the two-qubit correlated Kraus seed matrices.
    ///
    /// Uses the single-qubit seed format adapted to 4x4 matrices.
    ///
    /// @param filePath Destination path for the correlated seed data.
    ////////////////////////////////////////////////////////////
    void SaveCorrelatedKrausOperatorSeedToFile(const std::filesystem::path& filePath) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads count-minus-one single-qubit seed matrices from the native binary format.
    ///
    /// Requires a complete file matching the configured count; this reader
    /// does not validate stream state or matrix contents.
    ///
    /// @param filePath The file path where the Kraus operators are saved.
    ////////////////////////////////////////////////////////////
    void LoadKrausOperatorSeedFromFile(const std::filesystem::path& filePath);

    ////////////////////////////////////////////////////////////
    /// @brief Loads the two-qubit correlated Kraus seed matrices.
    ///
    /// Requires count-minus-one 4x4 matrices in the saved native format;
    /// stream state and matrix contents are not validated here.
    ///
    /// @param filePath Source path containing the correlated seed data.
    ////////////////////////////////////////////////////////////
    void LoadCorrelatedKrausOperatorSeedFromFile(const std::filesystem::path& filePath) const;

    ////////////////////////////////////////////////////////////
    /// @brief Generates correlated two-qubit seed matrices for an existing single-qubit seed.
    ///
    /// Checks completeness and target infidelity on a fixed grid, then builds
    /// stable distribution regions. Throws after 200 unsuccessful candidates.
    ////////////////////////////////////////////////////////////
    void GenerateRandomCorrelatedKrausSeed() const;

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
    /// @brief Single-qubit Kraus count, including the appended completeness operator.
    ////////////////////////////////////////////////////////////
    std::size_t numKrausOperators;

    ////////////////////////////////////////////////////////////
    /// @brief Identifier for saving/loading.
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
    /// @brief Reduced integer-ratio key for two-qubit correlated seed storage.
    ////////////////////////////////////////////////////////////
    std::string twoQubitSeedKey = "1_1_1";

    ////////////////////////////////////////////////////////////
    /// @brief Vector of random single-qubit matrices (Kraus seed).
    ///
    /// Supplies local two-qubit families and the channel extended to higher arities.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> krausSeed;

    ////////////////////////////////////////////////////////////
    /// @brief Vector of random two-qubit correlated matrices.
    ////////////////////////////////////////////////////////////
    mutable std::vector<Eigen::MatrixXcd> correlatedKrausSeed;
};

#endif  // NONUNITARY_HPP
