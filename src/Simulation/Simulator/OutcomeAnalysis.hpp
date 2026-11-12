////////////////////////////////////////////////////////////
/// @file OutcomeAnalysis.hpp
/// @brief Affine measurement dependencies and exact binary postselection probabilities.
///
/// Represents measurement outcomes as affine expressions over fair binary
/// variables and solves their constraints by binary elimination. This computes
/// acceptance and conditional observable probabilities without enumerating branches.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef OUTCOME_ANALYSIS_HPP
#define OUTCOME_ANALYSIS_HPP

#include <cstdint>
#include <map>
#include <optional>
#include <vector>

////////////////////////////////////////////////////////////
/// @struct AffineBit
/// @brief A constant combined by exclusive-or (XOR) with a packed set of independent fair binary variables.
///
/// Reusing a variable preserves correlations between measurements. Coefficients
/// identify shared random decisions; they are not independently resampled outcomes.
////////////////////////////////////////////////////////////
struct AffineBit {
    ////////////////////////////////////////////////////////////
    /// @brief Constant term; true denotes a negative measurement eigenvalue.
    ////////////////////////////////////////////////////////////
    bool constant = false;

    ////////////////////////////////////////////////////////////
    /// @brief Variable coefficients, least-significant bit first in each word.
    ////////////////////////////////////////////////////////////
    std::vector<std::uint64_t> coefficients;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs one variable with the supplied zero-based index.
    ///
    /// @param index Independent binary-variable index.
    /// @return Affine expression containing that variable alone.
    ////////////////////////////////////////////////////////////
    static AffineBit Variable(std::size_t index);

    ////////////////////////////////////////////////////////////
    /// @brief XORs another expression into this value.
    ///
    /// @param other Affine expression to combine by exclusive-or.
    /// @return This expression after combination.
    ////////////////////////////////////////////////////////////
    AffineBit& operator^=(const AffineBit& other);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the XOR of two expressions.
    ///
    /// @param left Left affine expression, copied before combination.
    /// @param right Right affine expression.
    /// @return Exclusive-or of the two expressions.
    ////////////////////////////////////////////////////////////
    friend AffineBit operator^(AffineBit left, const AffineBit& right);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the highest nonzero coefficient, or none for a constant.
    ///
    /// @return Leading variable index, or no value for a constant expression.
    ////////////////////////////////////////////////////////////
    std::optional<std::size_t> Pivot() const;
};

////////////////////////////////////////////////////////////
/// @class BinaryConstraints
/// @brief Incremental binary elimination; dependent equations do not increase rank.
///
/// Consistent constraints have probability 2^-rank for the fair variables in AffineBit.
/// Contradictory equations instead give zero probability, regardless of the rank.
////////////////////////////////////////////////////////////
class BinaryConstraints {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Requires an expression to equal the specified binary value.
    ///
    /// @param expression Affine expression to constrain.
    /// @param requiredValue Required binary value.
    ////////////////////////////////////////////////////////////
    void Require(AffineBit expression, bool requiredValue);

    ////////////////////////////////////////////////////////////
    /// @brief Whether the equations admit at least one assignment.
    ///
    /// @return True when the constraint system has at least one solution.
    ////////////////////////////////////////////////////////////
    bool IsConsistent() const;

    ////////////////////////////////////////////////////////////
    /// @brief Number of independent equations; probability is 2^-rank when consistent.
    ///
    /// @return Number of independent binary constraints.
    ////////////////////////////////////////////////////////////
    std::size_t Rank() const;

    ////////////////////////////////////////////////////////////
    /// @brief Probability of this system conditional on a consistent subset system.
    ///
    /// @param subset Conditioning constraints already imposed.
    /// @return Probability of these constraints conditional on the supplied subset.
    /// @throws std::logic_error If the denominator is inconsistent or has a larger rank.
    ////////////////////////////////////////////////////////////
    double ProbabilityGiven(const BinaryConstraints& subset) const;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Echelon rows indexed by their highest variable.
    ////////////////////////////////////////////////////////////
    std::map<std::size_t, AffineBit> rows;

    ////////////////////////////////////////////////////////////
    /// @brief False after encountering an impossible constant equation.
    ////////////////////////////////////////////////////////////
    bool consistent = true;
};

////////////////////////////////////////////////////////////
/// @struct OutcomeAnalysis
/// @brief Simulator-owned relative Pauli frame, outcome expressions, and acceptance equations.
///
/// Copies own all their storage; zero branch differences reproduce the reference trajectory.
////////////////////////////////////////////////////////////
struct OutcomeAnalysis {
    ////////////////////////////////////////////////////////////
    /// @brief Relative X components indexed by simulator qubit identifier (ID).
    ////////////////////////////////////////////////////////////
    std::vector<AffineBit> x;

    ////////////////////////////////////////////////////////////
    /// @brief Relative Z components indexed by simulator qubit ID.
    ////////////////////////////////////////////////////////////
    std::vector<AffineBit> z;

    ////////////////////////////////////////////////////////////
    /// @brief Measurement expressions in occurrence order, including reset measurements.
    ////////////////////////////////////////////////////////////
    std::vector<AffineBit> outcomes;

    ////////////////////////////////////////////////////////////
    /// @brief Latest explicit measurement occurrence per target; resets do not overwrite it.
    ////////////////////////////////////////////////////////////
    std::vector<std::optional<std::size_t>> latest;

    ////////////////////////////////////////////////////////////
    /// @brief Outcome IDs committed to the ordinary register, indexed by cycle and numeric target.
    ///
    /// Later fault-internal measurements cannot replace these recorded readout occurrences.
    ////////////////////////////////////////////////////////////
    std::map<std::uint64_t, std::map<std::size_t, std::size_t>> registered;

    ////////////////////////////////////////////////////////////
    /// @brief Required CliNR check outcomes, excluding final-observable queries.
    ////////////////////////////////////////////////////////////
    BinaryConstraints acceptance;

    ////////////////////////////////////////////////////////////
    /// @brief Number of independent intrinsic measurement branches introduced so far.
    ////////////////////////////////////////////////////////////
    std::size_t variables = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Starts with an identity relative frame on the supplied register.
    ///
    /// @param qubits Initial number of tracked physical qubits.
    ////////////////////////////////////////////////////////////
    explicit OutcomeAnalysis(std::size_t qubits = 0);

    ////////////////////////////////////////////////////////////
    /// @brief Extends the register with identity-frame qubits.
    ///
    /// @param qubits Required number of tracked physical qubits.
    ////////////////////////////////////////////////////////////
    void Resize(std::size_t qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Allocates a fresh fair branch-difference variable.
    ///
    /// @return Fresh independent binary-variable expression.
    ////////////////////////////////////////////////////////////
    AffineBit NewVariable();

    ////////////////////////////////////////////////////////////
    /// @brief Relative sign flip of an X, Y, or Z measurement on one target.
    ///
    /// @param target Tracked physical qubit index.
    /// @param basis Pauli measurement basis.
    /// @return Affine expression for anticommutation with the tracked frame.
    /// @throws std::invalid_argument If @p basis is not X, Y or Z.
    ////////////////////////////////////////////////////////////
    AffineBit Anticommutes(std::size_t target, char basis) const;

    ////////////////////////////////////////////////////////////
    /// @brief Looks up the last explicit measurement on a target; absence is an error.
    ///
    /// @param target Tracked physical qubit index.
    /// @return Most recently recorded symbolic outcome for that qubit.
    /// @throws std::logic_error If no explicit measurement on @p target has been recorded.
    ////////////////////////////////////////////////////////////
    const AffineBit& Latest(std::size_t target) const;
};

#endif  // OUTCOME_ANALYSIS_HPP
