////////////////////////////////////////////////////////////
/// @file Memory.hpp
/// @brief Quantum memory circuit implementation for state preparation and measurement simulation.
///
/// This file contains the definition of the Memory class, which implements quantum memory
/// circuits for simulating state preparation, storage, and measurement operations. The class
/// supports various quantum states (eigenstates of X, Y, Z operators) and provides functionality
/// for reset operations, identity evolution, and measurement in specified bases within the
/// FaultSim quantum error correction framework.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef MEMORY_HPP
#define MEMORY_HPP

#include <Eigen/Dense>

#include <cstddef>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <utility>

#include "CircuitBase.hpp"

////////////////////////////////////////////////////////////
/// @brief Memory composite mode that selects one worst-case state for the full curve.
////////////////////////////////////////////////////////////
const std::string MEMORY_WRST = "WRST";

////////////////////////////////////////////////////////////
/// @brief Memory composite mode that averages component curves.
////////////////////////////////////////////////////////////
const std::string MEMORY_AVG = "AVG";

////////////////////////////////////////////////////////////
/// @class Memory
/// @brief Represents a quantum error correction circuit with memory for simulation.
///
/// The Memory class represents a quantum error correction circuit with memory
/// that can be used for simulation in the FaultSim program. It inherits from the
/// CircuitBase class and sets the specific member variables for memory-based circuits.
////////////////////////////////////////////////////////////
class Memory : public CircuitBase {
  public:
    ////////////////////////////////////////////////////////////////
    /// @brief Constructs a Memory object.
    ///
    /// This constructor initializes a Memory object with the provided configuration.
    ///
    /// @param circuitIdentifier The identifier of the circuit being constructed.
    /// @param noiseScheme The noise to be applied in the simulation.
    /// @param noiseRange A tuple containing the min, max, and resolution of the configured physical noise parameter.
    /// @param physicalMetric Physical metric represented by values in @p noiseRange.
    /// @param encodingScheme The encoding scheme for the logical qubits.
    /// @param decoderNames The list of decoderNames to be used in the simulation.
    /// @param simulatorIdentifier Quantum simulator backend identifier.
    /// @param quickSimulation Whether to use decoding/encoding shortcuts that preserve the expected results.
    /// @param noisePlacement Placement used for ordinary noisy operations.
    /// @param decompositionApproximationTolerance Relative PTM allowance for
    ///        stabilizer-channel quasi-distribution approximation.
    /// @throws std::invalid_argument If circuitIdentifier contains invalid input states.
    ////////////////////////////////////////////////////////////
    Memory(
        const std::string& circuitIdentifier,
        const std::string& noiseScheme,
        const std::tuple<double, double, std::size_t>& noiseRange,
        const std::string& physicalMetric,
        const std::string& encodingScheme,
        const std::vector<std::string>& decoderNames,
        const std::string& simulatorIdentifier,
        const bool quickSimulation,
        NoisePlacement noisePlacement = NoisePlacement::after,
        double decompositionApproximationTolerance = 0.0);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Normalizes a Memory circuit argument into canonical form.
    ///
    /// Preserves the exact composite tokens WRST and AVG. Other arguments specify
    /// rho or rho|phi using Pauli axes (case-insensitive) and optional signs, defaulting
    /// to positive. An omitted projection uses rho; equal states collapse to one token.
    ///
    /// @param circuitArgs The string inside Memory(...), expected to be a state preparation and
    ///        measurement specification.
    /// @return A normalized canonical string, e.g., "+X|-Z".
    /// @throws std::invalid_argument if the input is not in the correct format or invalid states.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(
        const std::string& circuitArgs);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Returns the component configurations for a Memory composite configuration.
    ///
    /// If the argument is "WRST", this function returns all 36 @f$\rho|\phi@f$ combinations where
    /// @f$\rho@f$ and @f$\phi@f$ are in {+X, -X, +Y, -Y, +Z, -Z}. If it's "AVG", it returns the six @f$\rho@f$
    /// configurations. Otherwise, the input is normalized as one state or state pair.
    /// Returned strings include Memory(...); component order is unspecified.
    ///
    /// @param circuitArgs Argument string passed to the Memory circuit config.
    /// @return A vector of Memory circuit configurations.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::vector<std::string> GetComponentCircuitConfigurations(
        const std::string& circuitArgs);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Returns metadata for the one-qubit identity memory body.
    ///
    /// @param circuitArgs Memory arguments, validated using the normal identifier rules.
    /// @return `{1, 0}`: one logical qubit and no nonidentity body gates.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::pair<std::size_t, std::size_t> GetLogicalQubitAndGateCount(
        const std::string& circuitArgs);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief True if logical preparation (cycle 0) or terminal measurement (cycle 2) is noisy for this Memory row.
    ///
    /// Parses `inputState` / `projectionState` from the inner Memory arguments, maps them through
    /// `INITIALIZATION_OPERATIONS` / `OBSERVABLE_OPERATIONS`, and queries `IsNoisyOperation` at cycle 0 and cycle 2
    /// on logical coordinate `{0, 0}` for the single-qubit Memory template layout.
    ///
    /// @param circuitArgs Argument string inside `Memory(...)`.
    /// @param noise Noise model for localization queries.
    /// @return True if logical initialization or terminal measurement is noisy.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static bool HasSPAMErrors(
        const std::string& circuitArgs,
        Noise& noise);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Merge hint for Memory composites: current implementation always returns true.
    ///
    /// @param circuitArgs String inside `Memory(...)`.
    /// @param noise Unused by the current implementation; kept for a uniform API with other circuit types.
    /// @return Always `true` so multi-component Memory configs may remain merged when SPAM checks pass.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static bool ComponentsShareCircuitBody(
        const std::string& circuitArgs,
        Noise& noise);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Aggregates Memory component result matrices into one result series.
    ///
    /// This function combines component result matrices corresponding to different
    /// Memory circuit configurations, producing a single series. Inputs may be raw collated data
    /// or fitted data; this function does not itself perform interpolation or fitting. Aggregation depends
    /// on the specified behavior:
    ///   - "WRST": Selects a worst-case state at one reference point. The state is fixed
    ///     across the curve, but its equivalent Pauli decomposition may be optimized at
    ///     each point to reduce variance.
    ///   - "AVG": Uniformly averages across all components.
    ///
    /// Restricts the inputs to their exactly shared x-values before combining them.
    /// Column 1 is logical infidelity. Uncertainty propagation assumes independent
    /// component estimates and fixed selected weights. CI-only inputs use their
    /// half-width to infer variance; output intervals are symmetric normal intervals
    /// clipped to [0,1]. Uncertainty in selecting the worst-case state is not included.
    ///
    /// @param circuitArgs Argument string indicating composite behavior ("WRST", "AVG").
    /// @param componentResults A map from circuit config strings to matrices
    ///                         (columns begin with x and mean; uncertainty columns are explicit).
    /// @param uncertaintyColumns Tuple of {variance column, lower-CI column, upper-CI column};
    ///        use -1 for absent columns. Variance is propagated with squared aggregation weights.
    /// @param confidenceLevel Confidence level used to decompose CI-only inputs and reconstruct CIs.
    /// @return A single aggregated result matrix.
    /// @throws std::runtime_error If optimization fails for worst-case weighting.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::vector<std::vector<double>> AggregateData(
        const std::string& circuitArgs,
        const std::unordered_map<std::string, std::vector<std::vector<double>>>& componentResults,
        std::tuple<int, int, int> uncertaintyColumns = std::tuple<int, int, int>{-1, -1, -1},
        double confidenceLevel = 95.0);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Selects the physical metric point used to define the Memory(WRST) state.
    ///
    /// Scans from the largest physical metric value downward and returns the first index where
    /// the spread of component logical infidelities exceeds @p relativeTolerance. If no point
    /// exceeds the tolerance, the largest physical metric point is returned.
    ///
    /// @param alignedComponentResults Component result matrices already restricted to a common x-grid.
    /// @param relativeTolerance Minimum relative spread required to select a nontrivial reference point.
    /// @return Index of the selected physical metric row.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::size_t SelectWorstCaseReferencePhysicalMetricIndex(
        const std::unordered_map<std::string, std::vector<std::vector<double>>>& alignedComponentResults,
        double relativeTolerance);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Builds a 6x6 Memory pair matrix at one physical metric index from a fixed data column.
    ///
    /// @param alignedComponentResults Component result matrices keyed by Memory state-pair configuration.
    /// @param physicalMetricIndex Row index in each aligned component matrix.
    /// @param valueColumn Column containing the value to place in the matrix. Columns
    ///        other than 1 are treated as nonnegative: values below -1e-10 are rejected
    ///        and smaller roundoff negatives are clamped to zero.
    /// @return Matrix indexed by input-state row and projection-state column.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static Eigen::MatrixXd BuildMemoryPairMatrixAtPhysicalMetricIndex(
        const std::unordered_map<std::string, std::vector<std::vector<double>>>& alignedComponentResults,
        std::size_t physicalMetricIndex,
        std::size_t valueColumn);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Computes finite signed decomposition coefficient bounds for variance minimization.
    ///
    /// @param feasibleCoefficients Coefficients of a feasible signed decomposition.
    /// @param varianceMatrix Pairwise variance matrix used by the quadratic objective.
    /// @return Per-coefficient finite bounds large enough to contain the feasible point.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static Eigen::VectorXd ComputeVarianceCoefficientBounds(
        const Eigen::VectorXd& feasibleCoefficients,
        const Eigen::MatrixXd& varianceMatrix);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Solves for the pure state with worst logical infidelity at a reference point.
    ///
    /// @param infidelityMatrix Memory pair matrix of logical infidelities.
    /// @return Six signed projector coefficients in +X,-X,+Y,-Y,+Z,-Z order.
    ///         Each opposite-state pair sums to 1/3; its difference is a Bloch coordinate.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static Eigen::VectorXd SolveWorstInfidelityStateWithScip(
        const Eigen::MatrixXd& infidelityMatrix);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Chooses the minimum-variance state among all states preserving the worst infidelity.
    ///
    /// @param referenceInfidelityMatrix Memory pair infidelity matrix at the reference point.
    /// @param referenceVarianceMatrix Memory pair variance matrix at the reference point.
    /// @param worstInfidelity Target worst-case infidelity that must be preserved.
    /// @return Six signed projector coefficients in +X,-X,+Y,-Y,+Z,-Z order,
    ///         with each opposite-state pair summing to 1/3.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static Eigen::VectorXd SolveLowestVarianceWorstStateWithScip(
        const Eigen::MatrixXd& referenceInfidelityMatrix,
        const Eigen::MatrixXd& referenceVarianceMatrix,
        double worstInfidelity);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Chooses the minimum-variance decomposition of an already selected pure state.
    ///
    /// @param selectedStateCoefficients Six signed projector coefficients of the chosen
    ///        state, ordered +X,-X,+Y,-Y,+Z,-Z. Pair differences fix its Bloch vector.
    /// @param varianceMatrix Memory pair variance matrix used by the decomposition objective.
    /// @return Signed decomposition coefficients over the six Pauli eigenstate projectors.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static Eigen::VectorXd SolveMinimumVarianceDecompositionWithScip(
        const Eigen::VectorXd& selectedStateCoefficients,
        const Eigen::MatrixXd& varianceMatrix);

    /////////////////////////////////////////////////////////////////
    /// @brief Creates a clone of the CircuitBase object.
    ///
    /// It returns a unique pointer to a new instance of the Memory class.
    ///
    /// @return A unique pointer to a copy of the Memory object.
    /////////////////////////////////////////////////////////////////
    std::unique_ptr<CircuitBase> Clone() const override;
};

#endif  // MEMORY_HPP
