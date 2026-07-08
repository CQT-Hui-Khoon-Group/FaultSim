////////////////////////////////////////////////////////////
/// @file Nonunitary.hpp
/// @brief Defines the Nonunitary class, implementing a customizable
///        non-unitary noise model as a derived class of ChannelBase.
///
/// The Nonunitary class generates a random non-unitary noise model with
/// a specified number of Kraus operators and an identifier for loading/saving.
///
/// Author: Mark Myers II with the aid of Cursor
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
    Nonunitary(
        const std::string& channelArgs,
        const std::tuple<double, double, std::size_t>& noiseRange);

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes the argument format for Nonunitary encoding.
    ///
    /// @param encodingArgs The encoding arguments to normalize.
    /// @return The normalized encoding arguments.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& encodingArgs);

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Parses the `args` string to extract the number of Kraus
    ///        operators and a unique identifier.
    ///
    /// @param args The input argument string in the format "a|b".
    ////////////////////////////////////////////////////////////
    void ParseArgs(
        const std::string& args);

    ////////////////////////////////////////////////////////////
    /// @brief Generates or loads Kraus operator seed based on the identifier.
    ////////////////////////////////////////////////////////////
    void SetKrausOperatorSeed();

    ////////////////////////////////////////////////////////////
    /// @brief Generates random complex matrices as Kraus seeds.
    ////////////////////////////////////////////////////////////
    void GenerateRandomKrausSeed();

    ////////////////////////////////////////////////////////////
    /// @brief Generates Kraus operators for a non-unitary channel.
    ///
    /// Uses the Kraus seed to create Kraus operators with the given
    /// channel strength.
    ///
    /// @param channelStrength The channel strength parameter.
    /// @param numQubits The number of qubits in the channel.
    /// @return A vector of Kraus operators as complex matrices with dimension d x d.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(
        double channelStrength,
        std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Saves the Kraus operators to a binary file.
    ///
    /// @param filePath The file path where the Kraus operators will be saved.
    ////////////////////////////////////////////////////////////
    void SaveKrausOperatorSeedToFile(
        const std::filesystem::path& filePath) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves the two-qubit correlated Kraus seed matrices.
    ///
    /// @param filePath Destination path for the correlated seed data.
    ////////////////////////////////////////////////////////////
    void SaveCorrelatedKrausOperatorSeedToFile(
        const std::filesystem::path& filePath) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads the Kraus operators from a binary file.
    ///
    /// @param filePath The file path where the Kraus operators are saved.
    ////////////////////////////////////////////////////////////
    void LoadKrausOperatorSeedFromFile(
        const std::filesystem::path& filePath);

    ////////////////////////////////////////////////////////////
    /// @brief Loads the two-qubit correlated Kraus seed matrices.
    ///
    /// @param filePath Source path containing the correlated seed data.
    ////////////////////////////////////////////////////////////
    void LoadCorrelatedKrausOperatorSeedFromFile(
        const std::filesystem::path& filePath) const;

    ////////////////////////////////////////////////////////////
    /// @brief Generates correlated two-qubit seed matrices for an existing single-qubit seed.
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
    ///////////////////////////////////////////
    /// @brief Number of Kraus operators.
    ///////////////////////////////////////////
    std::size_t numKrausOperators;

    ///////////////////////////////////////////
    /// @brief Identifier for saving/loading.
    ///////////////////////////////////////////
    std::size_t identifier;

    ///////////////////////////////////////////
    /// @brief Relative multiplier for @f$K\otimes I@f$ terms.
    ///////////////////////////////////////////
    double alpha1 = 1.0;

    ///////////////////////////////////////////
    /// @brief Relative multiplier for @f$I\otimes K@f$ terms.
    ///////////////////////////////////////////
    double alpha2 = 1.0;

    ///////////////////////////////////////////
    /// @brief Relative multiplier for correlated two-qubit terms.
    ///////////////////////////////////////////
    double alpha3 = 1.0;

    ///////////////////////////////////////////
    /// @brief Reduced integer-ratio key for two-qubit correlated seed storage.
    ///////////////////////////////////////////
    std::string twoQubitSeedKey = "1_1_1";

    ///////////////////////////////////////////
    /// @brief Vector of random single-qubit matrices (Kraus seed).
    /// These are extended to multi-qubit channels using ExtendChannel.
    ///////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> krausSeed;

    ///////////////////////////////////////////
    /// @brief Vector of random two-qubit correlated matrices.
    ///////////////////////////////////////////
    mutable std::vector<Eigen::MatrixXcd> correlatedKrausSeed;
};

#endif  // NONUNITARY_HPP
