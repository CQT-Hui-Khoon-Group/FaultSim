////////////////////////////////////////////////////////////
/// @file StochasticStabilizer.hpp
/// @brief Defines an identifier-generated stochastic mixture of stabilizer channels.
///
/// WRST and AVG denote worst-case and average channel infidelity.
///
/// `StochasticStabilizer(n|index)` selects @f$n@f$ distinct nonidentity
/// one-qubit stabilizer channels, determined by @f$n@f$ and the index. The optional suffix `left|right|correlated`
/// controls the relative two-qubit local-left, local-right, and correlated
/// families and is reduced to a canonical integer ratio.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef STOCHASTIC_STABILIZER_HPP
#define STOCHASTIC_STABILIZER_HPP

#include <map>

#include "ChannelBase.hpp"

////////////////////////////////////////////////////////////
/// @class StochasticStabilizer
/// @brief Implements an identity-diluted stochastic mixture of indexed stabilizer channels.
///
/// The channel selects a set of distinct nonidentity single-qubit stabilizer channels and strictly positive
/// conditional weights, drawn from a std::mt19937_64 engine seeded with DeriveSeed() of
/// `StochasticStabilizer(n|index)`, so the identifier determines them on every machine and in every process. Its
/// exact stabilizer decomposition is nonnegative for every channel strength and therefore has zero quasiprobability
/// negativity. For selected probabilities
/// @f$a_i>0@f$ with @f$\sum_i a_i=1@f$,
/// @f[
///   \mathcal{E}_{\gamma}=
///   (1-\gamma)\mathcal{I}+\gamma\sum_i a_i\mathcal{S}_i.
/// @f]
/// On two-qubit locations, each @f$\mathcal{S}_i@f$ is replaced by the
/// configured normalized mixture of @f$\mathcal{S}_i\otimes\mathcal{I}@f$,
/// @f$\mathcal{I}\otimes\mathcal{S}_i@f$, and one compatible correlated stabilizer channel, drawn for each weight
/// key from the identity text `StochasticStabilizer(n|index)|TwoQubit:<key>`. For one and two qubits, WRST and AVG
/// conversions use linear identity-dilution scaling with slopes calculated at unit strength.
////////////////////////////////////////////////////////////
class StochasticStabilizer : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a stochastic stabilizer channel.
    ///
    /// @param channelArgs Normalized arguments `n|index` or
    ///        `n|index|left|right|correlated`.
    /// @param noiseRange Configured physical noise-parameter range.
    /// @throws std::invalid_argument If the count, index, or family ratios are invalid.
    ////////////////////////////////////////////////////////////
    StochasticStabilizer(const std::string& channelArgs, const std::tuple<double, double, std::size_t>& noiseRange);

    ////////////////////////////////////////////////////////////
    /// @brief Canonicalizes stochastic stabilizer channel arguments.
    ///
    /// Proportional two-qubit family ratios are reduced by their greatest
    /// common divisor, and the default `1|1|1` suffix is omitted.
    ///
    /// @param channelArgs Raw arguments inside the channel parentheses.
    /// @return Canonical argument string.
    /// @throws std::invalid_argument If the arguments are malformed or outside
    ///         their supported domains.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& channelArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the selected stabilizer-channel quasi-distribution.
    ///
    /// Zero tolerance uses the channel's direct nonnegative construction for one and two qubits;
    /// other cases use the ChannelBase workflow.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity.
    /// @param numQubits Channel arity.
    /// @param approximationTolerance Relative Pauli-transfer-matrix (PTM) reconstruction allowance.
    /// @return Signed quasi-probability coefficients keyed by operation.
    /// @throws std::invalid_argument If the approximation tolerance or arity is unsupported.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> GetQuasiDistribution(
        double channelInfidelity,
        std::size_t numQubits,
        double approximationTolerance = 0.0) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the selected nonnegative sampling distribution.
    ///
    /// At zero tolerance, the stochastic construction is used directly for one and two qubits.
    /// Positive tolerances sample the selected approximate quasi-distribution.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity.
    /// @param numQubits Channel arity.
    /// @param approximationTolerance Relative PTM reconstruction allowance.
    /// @return Cached stabilizer-channel probabilities.
    /// @throws std::invalid_argument If the approximation tolerance or arity is unsupported.
    ////////////////////////////////////////////////////////////
    const std::unordered_map<std::string, double>& GetSamplingDistribution(
        double channelInfidelity,
        std::size_t numQubits,
        double approximationTolerance = 0.0) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Reports fixed conditional stabilizer ratios for one and two qubits.
    ///
    /// @param numQubits Channel arity.
    /// @return True for the direct one- and two-qubit constructions.
    ////////////////////////////////////////////////////////////
    bool HasParameterIndependentConditionalDistribution(std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Reports the direct one- and two-qubit construction used at zero approximation tolerance.
    ///
    /// @param numQubits Channel arity.
    /// @return True for one and two qubits.
    ////////////////////////////////////////////////////////////
    bool ComputesQuasiDistributionDirectly(std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves WRST infidelity using exact linear strength scaling.
    ///
    /// @param targetInfidelity Target WRST channel infidelity.
    /// @param numQubits Channel arity.
    /// @return Identity-dilution strength producing the target.
    /// @throws std::invalid_argument If @p numQubits is one or two and @p targetInfidelity is outside `[0, 1]`.
    /// @throws std::runtime_error If the target exceeds the reachable WRST range or the calibration fails.
    ////////////////////////////////////////////////////////////
    double ComputeChannelStrengthAtTargetInfidelity(double targetInfidelity, std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves average infidelity using exact linear strength scaling.
    ///
    /// @param targetInfidelity Target average channel infidelity.
    /// @param numQubits Channel arity.
    /// @return Identity-dilution strength producing the target.
    /// @throws std::invalid_argument If @p numQubits is one or two and @p targetInfidelity is outside `[0, 1]`.
    /// @throws std::runtime_error If the target exceeds the reachable average-infidelity range or the calibration
    ///         fails.
    ////////////////////////////////////////////////////////////
    double ComputeChannelStrengthAtTargetAverageInfidelity(double targetInfidelity, std::size_t numQubits)
        const override;

    ////////////////////////////////////////////////////////////
    /// @brief Converts a configured physical metric to canonical WRST infidelity.
    ///
    /// @param noiseParameter Value in the configured physical metric.
    /// @param numQubits Channel arity.
    /// @param physicalMetric Canonical physical-metric identifier.
    /// @return Canonical WRST channel infidelity.
    ////////////////////////////////////////////////////////////
    double ResolveChannelInfidelity(double noiseParameter, std::size_t numQubits, const std::string& physicalMetric)
        const override;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a deep polymorphic copy of the channel.
    ///
    /// @return Owned clone of this channel.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> Clone() const override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Parses canonical arguments into channel state.
    ///
    /// @param channelArgs Canonical channel arguments.
    ////////////////////////////////////////////////////////////
    void ParseArgs(const std::string& channelArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the base identifier `StochasticStabilizer(n|index)` that every family-weight variant shares.
    ///
    /// @return Canonical base identifier.
    ////////////////////////////////////////////////////////////
    std::string GetBaseIdentifier() const;

    ////////////////////////////////////////////////////////////
    /// @brief Generates distinct labels and strictly positive simplex weights from the base identifier.
    ///
    /// Shuffles the sorted nonidentity labels with ChannelBaseShuffleLabels(), takes the first @f$n@f$, and draws
    /// their weights with ChannelBaseDrawSimplexWeights(). All draws come from DeriveSeed() of GetBaseIdentifier().
    ///
    /// @throws std::runtime_error If more channels are requested than are registered.
    ////////////////////////////////////////////////////////////
    void GenerateRandomStabilizerRatios();

    ////////////////////////////////////////////////////////////
    /// @brief Samples one compatible correlated two-qubit label for each selected label.
    ///
    /// Visits the selected labels in sorted order and picks among each label's sorted candidates with DrawIndex().
    ///
    /// @param engine Engine to draw from.
    /// @throws std::runtime_error If a selected label has no compatible two-qubit label.
    ////////////////////////////////////////////////////////////
    void GenerateTwoQubitCorrelatedLabels(std::mt19937_64& engine) const;

    ////////////////////////////////////////////////////////////
    /// @brief Generates the correlated-label map for this weight key unless it is already in memory.
    ///
    /// Draws from DeriveSeed() of GetBaseIdentifier() followed by CHANNEL_TWO_QUBIT_IDENTITY_SUFFIX and the weight
    /// key.
    ///
    /// @throws std::runtime_error If the generated map is invalid.
    ////////////////////////////////////////////////////////////
    void EnsureTwoQubitCorrelatedLabels() const;

    ////////////////////////////////////////////////////////////
    /// @brief Validates selected single-qubit labels while allowing identity, controlled-NOT (CNOT) and SWAP
    ///        primitives.
    ///
    /// @return True when every selected label has one compatible correlated label.
    ////////////////////////////////////////////////////////////
    bool ValidateTwoQubitCorrelatedLabels() const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds a local two-qubit stabilizer label.
    ///
    /// @param label Selected single-qubit stabilizer label.
    /// @param left True to place the label on the left qubit.
    /// @return Registered two-qubit stabilizer label.
    ////////////////////////////////////////////////////////////
    static std::string BuildLocalLabel(const std::string& label, bool left);

    ////////////////////////////////////////////////////////////
    /// @brief Builds the direct probability distribution at a raw strength.
    ///
    /// @param channelStrength Identity-dilution probability in `[0,1]`.
    /// @param numQubits Channel arity.
    /// @return Nonnegative stabilizer-channel probabilities.
    /// @throws std::invalid_argument If @p channelStrength is outside `[0,1]` or @p numQubits is not one or two.
    /// @throws std::runtime_error If the selected labels are not generated, the correlated-label map cannot be
    ///         generated, a probability is negative, or the probabilities do not sum to one within 1e-12.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> BuildStrengthDistribution(double channelStrength, std::size_t numQubits)
        const;

    ////////////////////////////////////////////////////////////
    /// @brief Generates the channel PTM at a raw strength.
    ///
    /// @param channelStrength Identity-dilution probability.
    /// @param numQubits Channel arity.
    /// @return Channel Pauli transfer matrix.
    /// @throws std::invalid_argument If @p numQubits is zero, or under the conditions of BuildStrengthDistribution().
    /// @throws std::runtime_error If a generated label has no stabilizer-channel PTM, or under the conditions of
    ///         BuildStrengthDistribution().
    ////////////////////////////////////////////////////////////
    Eigen::MatrixXd GenerateChannelPTM(double channelStrength, std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Generates a Kraus representation at a raw strength.
    ///
    /// @param channelStrength Identity-dilution probability.
    /// @param numQubits Channel arity.
    /// @return Complete Kraus representation.
    /// @throws std::runtime_error If the Choi conversion returns no Kraus operators, their dimensions differ, or they
    ///         are incomplete.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(double channelStrength, std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Returns WRST and AVG infidelity per unit strength.
    ///
    /// @param numQubits Channel arity.
    /// @return Pair `(WRST slope, AVG slope)`.
    /// @throws std::invalid_argument If @p numQubits is not one or two.
    /// @throws std::runtime_error If a unit-strength slope is not positive.
    ////////////////////////////////////////////////////////////
    std::pair<double, double> GetInfidelityPerStrength(std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Maximum supported number of selected nonidentity one-qubit channels.
    ////////////////////////////////////////////////////////////
    static constexpr std::size_t MAXIMUM_STABILIZER_COUNT = 29;

    ////////////////////////////////////////////////////////////
    /// @brief Number of selected nonidentity stabilizer channels.
    ////////////////////////////////////////////////////////////
    std::size_t stabilizerCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Ensemble index that, with the count, determines the selected labels and weights.
    ////////////////////////////////////////////////////////////
    std::size_t identifier = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Normalized weight of local-left two-qubit terms.
    ////////////////////////////////////////////////////////////
    double localLeftWeight = 1.0 / 3.0;

    ////////////////////////////////////////////////////////////
    /// @brief Normalized weight of local-right two-qubit terms.
    ////////////////////////////////////////////////////////////
    double localRightWeight = 1.0 / 3.0;

    ////////////////////////////////////////////////////////////
    /// @brief Normalized weight of correlated two-qubit terms.
    ////////////////////////////////////////////////////////////
    double correlatedWeight = 1.0 / 3.0;

    ////////////////////////////////////////////////////////////
    /// @brief Reduced two-qubit ratio key that names the correlated-label map of this variant.
    ////////////////////////////////////////////////////////////
    std::string twoQubitWeightKey = "1_1_1";

    ////////////////////////////////////////////////////////////
    /// @brief Selected nonidentity labels and positive conditional weights.
    ///
    /// Ordered by label, so sums over the weights take the same order on every platform.
    ////////////////////////////////////////////////////////////
    std::map<std::string, double> stabilizerRatios;

    ////////////////////////////////////////////////////////////
    /// @brief Selected single-qubit labels mapped to correlated two-qubit labels, ordered by label.
    ////////////////////////////////////////////////////////////
    mutable std::map<std::string, std::string> twoQubitCorrelatedLabels;

    ////////////////////////////////////////////////////////////
    /// @brief Cached WRST and AVG slopes keyed by channel arity.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<std::size_t, std::pair<double, double>> infidelityPerStrengthByQubitCount;
};

#endif  // STOCHASTIC_STABILIZER_HPP
