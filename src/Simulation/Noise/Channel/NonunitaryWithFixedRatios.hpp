////////////////////////////////////////////////////////////
/// @file NonunitaryWithFixedRatios.hpp
/// @brief Defines a random non-unitary channel with fixed signed nonidentity ratios.
///
/// WRST and AVG denote worst-case and average channel infidelity.
///
/// The configured count selects nonidentity stabilizer-channel terms, not
/// Kraus operators. The count and an index determine the generated coefficient ensemble.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef NONUNITARY_WITH_FIXED_RATIOS_HPP
#define NONUNITARY_WITH_FIXED_RATIOS_HPP

#include <map>

#include "ChannelBase.hpp"

////////////////////////////////////////////////////////////
/// @class NonunitaryWithFixedRatios
/// @brief Implements a customizable non-unitary noise model as a derived
///        class of ChannelBase.
///
/// One- and two-qubit decompositions scale fixed signed nonidentity coefficients
/// with channel strength. Two-qubit terms combine local and correlated families
/// using configurable nonnegative weights. The coefficients are drawn from a std::mt19937_64 engine seeded with
/// DeriveSeed() of `NonunitaryWithFixedRatios(count|index)`. The unweighted channel draws its correlated two-qubit
/// labels from the same engine right after the coefficients; a weighted variant draws them from
/// `NonunitaryWithFixedRatios(count|index)|TwoQubit:<key>`. The identifier therefore determines the channel on every
/// machine and in every process.
////////////////////////////////////////////////////////////
class NonunitaryWithFixedRatios : public ChannelBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructor for NonunitaryWithFixedRatios.
    ///
    /// @param channelArgs Normalized argument string inside the channel parentheses.
    /// @param noiseRange Configured physical noise-parameter range; stored for GetChannelInfidelityRange() only.
    ////////////////////////////////////////////////////////////
    NonunitaryWithFixedRatios(
        const std::string& channelArgs,
        const std::tuple<double, double, std::size_t>& noiseRange);

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes the argument format for the NonunitaryWithFixedRatios channel.
    ///
    /// Accepts `count|index` or `count|index|left|right|correlated`.
    /// Integer weights are reduced by their greatest common divisor; equal
    /// weights are omitted. The count must lie in [2, MAXIMUM_NONIDENTITY_TERM_COUNT], and weights cannot all
    /// be zero. The count and index determine the generated coefficients.
    ///
    /// @param encodingArgs Channel arguments to normalize.
    /// @return The normalized channel arguments.
    /// @throws std::invalid_argument If the arguments are not two or five nonnegative integers, the count is at most
    ///         one or above MAXIMUM_NONIDENTITY_TERM_COUNT, or every weight is zero.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& encodingArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Generates the quasi-distribution for the canonical WRST channel infidelity.
    ///
    /// At zero approximation tolerance, one- and two-qubit distributions use
    /// the stored ratios directly; other arities throw because the stabilizer dictionary
    /// covers only one and two qubits. Nonzero tolerance delegates to the base implementation.
    ///
    /// @param channelInfidelity Canonical WRST channel infidelity.
    /// @param numQubits The number of qubits in the channel.
    /// @param approximationTolerance Relative Pauli-transfer-matrix (PTM) reconstruction allowance.
    /// @return The quasi-distribution for the channel.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> GetQuasiDistribution(
        double channelInfidelity,
        std::size_t numQubits,
        double approximationTolerance = 0.0) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Declares parameter-independent conditional ratios without inspecting the arity.
    ///
    /// @param numQubits Channel arity; unused by this override.
    /// @return True for every arity.
    ////////////////////////////////////////////////////////////
    bool HasParameterIndependentConditionalDistribution(std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Reports the channel's own construction used at zero approximation tolerance.
    ///
    /// One- and two-qubit channels build the distribution from the fixed ratios.
    ///
    /// @param numQubits Channel arity; unused by this override.
    /// @return True for every arity.
    ////////////////////////////////////////////////////////////
    bool ComputesQuasiDistributionDirectly(std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves WRST infidelity using the channel's linear strength scaling.
    ///
    /// Uses calibrated slopes for one and two qubits and delegates other
    /// arities to the base solver. Rejects unreachable strengths and failures
    /// of Kraus completeness at the resulting strength.
    ///
    /// @param targetInfidelity Target WRST channel infidelity.
    /// @param numQubits Channel arity.
    /// @return Channel strength that yields @p targetInfidelity.
    /// @throws std::invalid_argument If @p numQubits is one or two and @p targetInfidelity is outside `[0, 1]`.
    /// @throws std::runtime_error If the strength calibration fails, or the resolved strength exceeds one or does not
    ///         give a complete Kraus representation.
    ////////////////////////////////////////////////////////////
    double ComputeChannelStrengthAtTargetInfidelity(double targetInfidelity, std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Resolves average infidelity using the channel's linear strength scaling.
    ///
    /// Uses calibrated slopes for one and two qubits and delegates other
    /// arities to the base solver, with the same strength/completeness checks
    /// as the WRST resolver.
    ///
    /// @param targetInfidelity Target average channel infidelity.
    /// @param numQubits Channel arity.
    /// @return Channel strength that yields @p targetInfidelity.
    /// @throws std::invalid_argument If @p numQubits is one or two and @p targetInfidelity is outside `[0, 1]`.
    /// @throws std::runtime_error If the strength calibration fails, or the resolved strength exceeds one or does not
    ///         give a complete Kraus representation.
    ////////////////////////////////////////////////////////////
    double ComputeChannelStrengthAtTargetAverageInfidelity(double targetInfidelity, std::size_t numQubits)
        const override;

    ////////////////////////////////////////////////////////////
    /// @brief Converts configured AVG values directly to canonical WRST infidelity.
    ///
    /// @param noiseParameter Value in the configured physical metric.
    /// @param numQubits Channel arity.
    /// @param physicalMetric Canonical physical metric identifier.
    /// @return Canonical WRST channel infidelity.
    ////////////////////////////////////////////////////////////
    double ResolveChannelInfidelity(double noiseParameter, std::size_t numQubits, const std::string& physicalMetric)
        const override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Largest supported term count: the number of nonidentity single-qubit stabilizer channels.
    ////////////////////////////////////////////////////////////
    static constexpr std::size_t MAXIMUM_NONIDENTITY_TERM_COUNT = 29;

    ////////////////////////////////////////////////////////////
    /// @brief Smallest total negativity, the summed magnitude of the negative ratios, that generation draws.
    ////////////////////////////////////////////////////////////
    static constexpr double MINIMUM_TOTAL_NEGATIVITY = 1e-2;

    ////////////////////////////////////////////////////////////
    /// @brief Largest total negativity that generation draws; the total is log-uniform between the two bounds.
    ////////////////////////////////////////////////////////////
    static constexpr double MAXIMUM_TOTAL_NEGATIVITY = 0.99;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the WRST and AVG infidelity per unit channel strength.
    ///
    /// Halves a calibration strength from one until its Kraus representation is complete,
    /// then caches the WRST and AVG metric-to-strength ratios at that strength.
    ///
    /// @param numQubits Channel arity.
    /// @return Pair `(WRST per strength, AVG per strength)`.
    /// @throws std::runtime_error If no strength halved from one down to 1e-6 gives a complete Kraus representation,
    ///         or a calibrated slope is not positive.
    ////////////////////////////////////////////////////////////
    std::pair<double, double> GetInfidelityPerStrength(std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Parses the `args` string to extract the number of non-identity
    ///        terms and a unique identifier.
    ///
    /// @param args Canonical count/index arguments with optional three family weights.
    /// @throws std::invalid_argument If @p args does not hold two or five fields, a field is not a nonnegative
    ///         integer, or the count is at most one.
    ////////////////////////////////////////////////////////////
    void ParseArgs(const std::string& args);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the base identifier `NonunitaryWithFixedRatios(count|index)` that every weight variant shares.
    ///
    /// @return Canonical base identifier.
    ////////////////////////////////////////////////////////////
    std::string GetBaseIdentifier() const;

    ////////////////////////////////////////////////////////////
    /// @brief Sets the nonidentity ratios determined by the count and index.
    ///
    /// The unweighted channel generates them with GenerateRandomNonidentityRatios(). A weighted variant constructs
    /// the unweighted channel of the same count and index and takes its ratios, so every variant shares them; its
    /// own correlated labels are generated when a two-qubit channel first needs them.
    ///
    /// @throws std::runtime_error If generation fails.
    ////////////////////////////////////////////////////////////
    void SetNonidentityRatios();

    ////////////////////////////////////////////////////////////
    /// @brief Generates random non-identity ratios and validates the channel.
    ///
    /// Draws, from DeriveSeed() of GetBaseIdentifier(), `numNonidentityTerms` distinct single-qubit stabilizer labels
    /// by shuffling the sorted labels with ChannelBaseShuffleLabels(), the number of negative terms with DrawIndex(),
    /// a log-uniform total negativity between MINIMUM_TOTAL_NEGATIVITY and MAXIMUM_TOTAL_NEGATIVITY, and the
    /// negative and positive weights with ChannelBaseDrawSimplexWeights(), giving signed weights `a_i`, plus the
    /// correlated two-qubit labels of the unweighted channel. On a nine-point infidelity grid from 1e-9 to 0.1 it
    /// checks that the one-qubit Choi eigenvalues are real and above -1% of the infidelity, the two-qubit Kraus map
    /// is complete and matches the analytic PTM, and the one-qubit decomposition sums to one within 1% of the
    /// infidelity with negativity of at least 1% of the infidelity. Failed or throwing candidates are redrawn from
    /// the same engine, up to RANDOM_CHANNEL_MAXIMUM_ATTEMPTS candidates.
    ///
    /// @throws std::runtime_error If the count exceeds the number of nonidentity single-qubit stabilizer channels, or
    ///         no candidate passes validation within RANDOM_CHANNEL_MAXIMUM_ATTEMPTS attempts.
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
    ///   - \f$ S_i \f$ are the selected single-qubit stabilizer channel matrices.
    ///   - \f$ a_i \f$ are coefficients from `nonidentityRatios`.
    ///
    /// The function then:
    ///   1) Constructs the PTM matrix with dimension d^2 x d^2.
    ///   2) Converts the PTM to the corresponding Choi matrix.
    ///   3) Extracts the Kraus representation from the Choi matrix.
    ///
    /// The displayed formula is the single-qubit model. Two qubits use a
    /// weighted sum of left-local, right-local, and correlated terms; higher
    /// arities extend the single-qubit PTM.
    ///
    /// @param channelStrength The noise strength parameter (\f$\gamma\f$) in the range [0,1].
    /// @param numQubits The number of qubits in the channel.
    /// @return A vector of Kraus operators with dimension d x d representing the quantum channel.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(double channelStrength, std::size_t numQubits) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Samples one allowed two-qubit stabilizer channel for each selected single-qubit label.
    ///
    /// Visits the selected labels in sorted order and picks among each label's sorted candidates with DrawIndex().
    ///
    /// @param engine Engine to draw from.
    /// @throws std::runtime_error If a selected label has no allowed two-qubit channel.
    ////////////////////////////////////////////////////////////
    void GenerateTwoQubitCorrelatedLabels(std::mt19937_64& engine) const;

    ////////////////////////////////////////////////////////////
    /// @brief Generates the two-qubit correlated labels of this weight key unless they are already in memory.
    ///
    /// Draws from DeriveSeed() of GetBaseIdentifier() followed by CHANNEL_TWO_QUBIT_IDENTITY_SUFFIX and the weight
    /// key, drawing up to RANDOM_CHANNEL_MAXIMUM_ATTEMPTS candidate maps from the same engine.
    ///
    /// @throws std::runtime_error If no candidate map passes ValidateTwoQubitCorrelatedLabels().
    ////////////////////////////////////////////////////////////
    void EnsureTwoQubitCorrelatedLabels() const;

    ////////////////////////////////////////////////////////////
    /// @brief Validates the current two-qubit correlated-label map across representative infidelities.
    ///
    /// @return True if Kraus completeness and analytic/Kraus PTM agreement pass
    ///         at every sampled infidelity; false on failure or exception.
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
    Eigen::MatrixXd GenerateChannelPTM(double channelStrength, std::size_t numQubits) const;

    ////////////////////////////////////////////////////////////
    /// @brief Number of non-identity terms in the decomposition.
    ////////////////////////////////////////////////////////////
    std::size_t numNonidentityTerms;

    ////////////////////////////////////////////////////////////
    /// @brief Index that, with the term count, determines the generated ratios.
    ////////////////////////////////////////////////////////////
    std::size_t identifier;

    ////////////////////////////////////////////////////////////
    /// @brief Normalized weight for @f$S_i\otimes I@f$ terms.
    ////////////////////////////////////////////////////////////
    double localLeftWeight = 1.0 / 3.0;

    ////////////////////////////////////////////////////////////
    /// @brief Normalized weight for @f$I\otimes S_i@f$ terms.
    ////////////////////////////////////////////////////////////
    double localRightWeight = 1.0 / 3.0;

    ////////////////////////////////////////////////////////////
    /// @brief Normalized weight for correlated @f$D_i@f$ terms.
    ////////////////////////////////////////////////////////////
    double correlatedWeight = 1.0 / 3.0;

    ////////////////////////////////////////////////////////////
    /// @brief Reduced integer-ratio key that names the correlated labels of this weight variant.
    ////////////////////////////////////////////////////////////
    std::string twoQubitWeightKey = "1_1_1";

    ////////////////////////////////////////////////////////////
    /// @brief Mapping between stabilizer channels and their weights in the ratios.
    ///
    /// Ordered by label, so sums over the ratios and label draws take the same order on every platform.
    ////////////////////////////////////////////////////////////
    std::map<std::string, double> nonidentityRatios;

    ////////////////////////////////////////////////////////////
    /// @brief Mapping from each selected single-qubit label @f$S_i@f$ to a correlated two-qubit label @f$D_i@f$.
    ///
    /// Ordered by label, so sums over the labels take the same order on every platform.
    ////////////////////////////////////////////////////////////
    mutable std::map<std::string, std::string> twoQubitCorrelatedLabels;

    ////////////////////////////////////////////////////////////
    /// @brief WRST and AVG infidelity per unit strength, keyed by channel arity.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<std::size_t, std::pair<double, double>> infidelityPerStrengthByQubitCount;
};

#endif  // NONUNITARY_WITH_FIXED_RATIOS_HPP
