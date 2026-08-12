////////////////////////////////////////////////////////////
/// @file NonunitaryWithFixedRatios.hpp
/// @brief Defines the Nonunitary class, implementing a customizable
///        non-unitary noise model as a derived class of ChannelBase.
///
/// The Nonunitary class generates a random non-unitary noise model with
/// a specified number of Kraus operators and an identifier for loading/saving.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef NONUNITARY_WITH_FIXED_RATIOS_HPP
#define NONUNITARY_WITH_FIXED_RATIOS_HPP

#include <chrono>

#include "ChannelBase.hpp"

////////////////////////////////////////////////////////////
/// @class NonunitaryWithFixedRatios
/// @brief Implements a customizable non-unitary noise model as a derived
///        class of ChannelBase.
///
/// The NonunitaryWithFixedRatios class generates a non-unitary noise model who's non-identity
/// terms in the decomosition have a fixed ratio across differing channle infidelities.
////////////////////////////////////////////////////////////
class NonunitaryWithFixedRatios : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructor for NonunitaryWithFixedRatios.
    ///
    /// @param channelArgs Normalized argument string inside the channel parentheses.
    /// @param noiseRange Configured physical noise-parameter range used by channel-strength solvers.
    ////////////////////////////////////////////////////////////
    NonunitaryWithFixedRatios(
        const std::string& channelArgs,
        const std::tuple<double, double, std::size_t>& noiseRange);

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes the argument format for NonunitaryWithFixedRatios encoding.
    ///
    /// @param encodingArgs The encoding arguments to normalize.
    /// @return The normalized encoding arguments.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& encodingArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Generates the quasi-distribution for the canonical WRST channel infidelity.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity.
    /// @param numQubits The number of qubits in the channel.
    /// @param approximationTolerance Relative PTM reconstruction allowance.
    /// @return The quasi-distribution for the channel.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> GetQuasiDistribution(
        double channelInfidelity,
        std::size_t numQubits,
        double approximationTolerance = 0.0) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Reports that the normalized nonidentity ratios are fixed by construction.
    ////////////////////////////////////////////////////////////
    bool HasParameterIndependentConditionalDistribution(
        std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves WRST infidelity using the channel's linear strength scaling.
    ///
    /// @param targetInfidelity Target WRST channel infidelity.
    /// @param numQubits Channel arity.
    /// @return Channel strength that yields @p targetInfidelity.
    ////////////////////////////////////////////////////////////
    double ComputeChannelStrengthAtTargetInfidelity(
        double targetInfidelity,
        std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves average infidelity using the channel's linear strength scaling.
    ///
    /// @param targetInfidelity Target average channel infidelity.
    /// @param numQubits Channel arity.
    /// @return Channel strength that yields @p targetInfidelity.
    ////////////////////////////////////////////////////////////
    double ComputeChannelStrengthAtTargetAverageInfidelity(
        double targetInfidelity,
        std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Converts configured AVG values directly to canonical WRST infidelity.
    ///
    /// @param noiseParameter Value in the configured physical metric.
    /// @param numQubits Channel arity.
    /// @param physicalMetric Canonical physical metric identifier.
    /// @return Canonical WRST channel infidelity.
    ////////////////////////////////////////////////////////////
    double ResolveChannelInfidelity(
        double noiseParameter,
        std::size_t numQubits,
        const std::string& physicalMetric) const override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Returns the WRST and AVG infidelity per unit channel strength.
    ///
    /// @param numQubits Channel arity.
    /// @return Pair `(WRST per strength, AVG per strength)`.
    ////////////////////////////////////////////////////////////
    std::pair<double, double> GetInfidelityPerStrength(
        std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Parses the `args` string to extract the number of non-identity
    ///        terms and a unique identifier.
    ///
    /// @param args The input argument string in the format "a|b".
    ////////////////////////////////////////////////////////////
    void ParseArgs(
        const std::string& args);

    ////////////////////////////////////////////////////////////
    /// @brief Generates or loads ratios between non-identity terms based on the numNonidentityTerms and identifier.
    ////////////////////////////////////////////////////////////
    void SetNonidentityRatios();

    ////////////////////////////////////////////////////////////
    /// @brief Generates random non-identity ratios and validates the channel.
    ///
    /// This function randomly selects `numNonidentityTerms` stabilizer matrices
    /// and assigns them random weights `a_i`. It then constructs the PTM,
    /// converts it to the Choi matrix, and checks if the Choi matrix is
    /// positive semi-definite across multiple channel strengths.
    ///
    /// If any strength results in an invalid Choi matrix, it regenerates
    /// the `a_i` values and retries.
    ///
    /// For each test infidelity it also verifies two-qubit Kraus completeness
    /// @f$\sum_i K_i^\dagger K_i = I@f$ and agreement between the analytic
    /// and Kraus-derived PTMs.
    ///
    /// @note This check verifies that the generated channel satisfies the required quantum-channel constraints.
    ///
    /// @throws std::runtime_error If the function fails to generate a valid channel.
    ////////////////////////////////////////////////////////////
    void GenerateRandomNonidentityRatios();

    ////////////////////////////////////////////////////////////
    /// @brief Generates a set of Kraus operators for a quantum channel
    ///        from a given noise strength parameter.
    ///
    /// This function constructs the Pauli Transfer Matrix (PTM) representation of the channel:
    /// \f[
    ///   \mathrm{channelPTM} = (1 - \gamma) I + \gamma \sum_i a_i S_i
    /// \f]
    /// where:
    ///   - \f$\gamma\f$ is the noise strength (`channelStrength`).
    ///   - \f$ I \f$ is the identity matrix.
    ///   - \f$ S_i \f$ are the stabilizer channel matrices, mapped by `SINGLE_QUBIT_STABILIZER_CHANNEL_PTMS`.
    ///   - \f$ a_i \f$ are coefficients from `nonidentityRatios`.
    ///
    /// The function then:
    ///   1) Constructs the PTM matrix with dimension d^2 x d^2.
    ///   2) Converts the PTM to the corresponding Choi matrix.
    ///   3) Extracts the Kraus representation from the Choi matrix.
    ///
    /// @param channelStrength The noise strength parameter (\f$\gamma\f$) in the range [0,1].
    /// @param numQubits The number of qubits in the channel.
    /// @return A vector of Kraus operators with dimension d x d representing the quantum channel.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(
        double channelStrength,
        std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Saves the non-identity ratios to a binary file.
    ///
    /// @param filePath The file path where the non-identity ratios will be saved.
    ////////////////////////////////////////////////////////////
    void SaveNonidentityRatiosToFile(
        const std::filesystem::path& filePath) const;

    ////////////////////////////////////////////////////////////
    /// @brief Saves the chosen two-qubit correlated labels.
    ///
    /// @param filePath Destination path for the correlated labels.
    ////////////////////////////////////////////////////////////
    void SaveTwoQubitCorrelatedLabelsToFile(
        const std::filesystem::path& filePath) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads the non-identity ratios from a binary file.
    ///
    /// @param filePath The file path where the non-identity ratios are saved.
    ////////////////////////////////////////////////////////////
    void LoadNonidentityRatiosFromFile(
        const std::filesystem::path& filePath) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads the chosen two-qubit correlated labels.
    ///
    /// @param filePath Source path containing the correlated labels.
    ////////////////////////////////////////////////////////////
    void LoadTwoQubitCorrelatedLabelsFromFile(
        const std::filesystem::path& filePath) const;

    ////////////////////////////////////////////////////////////
    /// @brief Samples one allowed two-qubit stabilizer channel for each selected single-qubit label.
    ///
    /// @param gen Random generator used for label sampling.
    ////////////////////////////////////////////////////////////
    void GenerateTwoQubitCorrelatedLabels(
        std::mt19937& gen) const;

    ////////////////////////////////////////////////////////////
    /// @brief Loads or generates the ratio-keyed two-qubit correlated labels.
    ////////////////////////////////////////////////////////////
    void EnsureTwoQubitCorrelatedLabels() const;

    ////////////////////////////////////////////////////////////
    /// @brief Validates the current two-qubit correlated-label map across representative infidelities.
    ///
    /// @return True if the correlated labels match the requested ratio model.
    ////////////////////////////////////////////////////////////
    bool ValidateTwoQubitCorrelatedLabels() const;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a copy of the current NonunitaryWithFixedRatios object.
    ///
    /// This function overrides the Clone method in ChannelBase, enabling
    /// the creation of a deep copy of the current NonunitaryWithFixedRatios channel object.
    ///
    /// @return A unique pointer to the cloned NonunitaryWithFixedRatios object.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> Clone() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Generates the Pauli Transfer Matrix (PTM) for the channel.
    ///
    /// @param channelStrength The noise strength parameter (\f$\gamma\f$) in the range [0,1].
    /// @param numQubits The number of qubits in the channel.
    /// @return The Pauli Transfer Matrix (PTM) for the channel.
    ////////////////////////////////////////////////////////////
    Eigen::MatrixXd GenerateChannelPTM(
        double channelStrength,
        std::size_t numQubits) const;

    ///////////////////////////////////////////
    /// @brief Number of non-identity terms in the decomposition.
    ///////////////////////////////////////////
    std::size_t numNonidentityTerms;

    ///////////////////////////////////////////
    /// @brief Identifier for saving/loading.
    ///////////////////////////////////////////
    std::size_t identifier;

    ///////////////////////////////////////////
    /// @brief Normalized weight for @f$S_i\otimes I@f$ terms.
    ///////////////////////////////////////////
    double localLeftWeight = 1.0 / 3.0;

    ///////////////////////////////////////////
    /// @brief Normalized weight for @f$I\otimes S_i@f$ terms.
    ///////////////////////////////////////////
    double localRightWeight = 1.0 / 3.0;

    ///////////////////////////////////////////
    /// @brief Normalized weight for correlated @f$D_i@f$ terms.
    ///////////////////////////////////////////
    double correlatedWeight = 1.0 / 3.0;

    ///////////////////////////////////////////
    /// @brief Reduced integer-ratio key for two-qubit correlated label storage.
    ///////////////////////////////////////////
    std::string twoQubitSeedKey = "1_1_1";

    ///////////////////////////////////////////
    /// @brief Mapping between stabilizer channels and their weights in the ratios.
    ///////////////////////////////////////////
    mutable std::unordered_map<std::string, double> nonidentityRatios;

    ///////////////////////////////////////////
    /// @brief Mapping from each selected single-qubit label @f$S_i@f$ to a correlated two-qubit label @f$D_i@f$.
    ///////////////////////////////////////////
    mutable std::unordered_map<std::string, std::string> twoQubitCorrelatedLabels;

    ///////////////////////////////////////////
    /// @brief WRST and AVG infidelity per unit strength, keyed by channel arity.
    ///////////////////////////////////////////
    mutable std::unordered_map<std::size_t, std::pair<double, double>> infidelityPerStrengthByQubitCount;
};

#endif  // NONUNITARY_WITH_FIXED_RATIOS_HPP
