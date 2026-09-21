////////////////////////////////////////////////////////////
/// @file StabilizerState.hpp
/// @brief Quantum state representation and stabilizer formalism implementation for quantum simulation.
///
/// This file contains the definition of the StabilizerState class, which implements quantum
/// state representation using the stabilizer formalism for efficient quantum simulation.
/// The class implements Clifford group operations, measurement
/// operations, and quantum state manipulation, enabling scalable simulation of quantum
/// circuits and error correction protocols within the FaultSim framework.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef STABILIZER_STATE_HPP
#define STABILIZER_STATE_HPP

#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Channel/ChannelCalculations.hpp>
#include <Simulation/Simulator/SimulatorBase.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <chrono>
#include <cstdint>
#include <functional>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <stim/gates/gates.h>
#include <stim/mem/simd_word.h>
#include <stim/simulators/tableau_simulator.h>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

class Noise;

////////////////////////////////////////////////////////////
/// @brief Stim tableau simulator type used throughout `StabilizerState`.
///
/// Fixed to `stim::MAX_BITWORD_WIDTH` so the Clifford backend matches Stim's default SIMD
/// word size. All gates, measurements, and resets are applied through this type.
////////////////////////////////////////////////////////////
using StimTableauSimulator = stim::TableauSimulator<stim::MAX_BITWORD_WIDTH>;

////////////////////////////////////////////////////////////
/// @brief Stim Pauli string type matching `StimTableauSimulator` bit width.
////////////////////////////////////////////////////////////
using StimPauliString = stim::PauliString<stim::MAX_BITWORD_WIDTH>;

////////////////////////////////////////////////////////////
/// @brief Stim tableau type matching `StimTableauSimulator` bit width.
////////////////////////////////////////////////////////////
using StimTableau = stim::Tableau<stim::MAX_BITWORD_WIDTH>;

////////////////////////////////////////////////////////////
/// @class StabilizerState
/// @brief Class representation of an n-qubit quantum state using stabilizer formalism.
///
/// Wraps Stim's tableau simulator behind the FaultSim simulator interface,
/// including coordinate mapping, Clifford gates, resets, measurements, and
/// sampled-fault evolution.
////////////////////////////////////////////////////////////
class StabilizerState : public SimulatorBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs an n-qubit stabilizer state.
    ///
    /// @param numQubits Number of qubits in the quantum state.
    /// @param rng Random number generator (defaults to seeded with random_device).
    ////////////////////////////////////////////////////////////
    StabilizerState(uint64_t numQubits = 1, std::mt19937 rng = std::mt19937(std::random_device{}()));

    ////////////////////////////////////////////////////////////
    /// @brief Copy constructor: duplicates the state, bookkeeping, and current RNG state.
    ///
    /// The copied engine is independent but begins at the same point in its stream. Call
    /// @c ReseedMeasurementRNG when the copy represents a statistically independent trial.
    ///
    /// @param other State to copy from.
    ////////////////////////////////////////////////////////////
    StabilizerState(const StabilizerState& other);

    ////////////////////////////////////////////////////////////
    /// @brief Returns an owning copy of this stabilizer backend.
    ///
    /// @return New stabilizer backend with copied state and bookkeeping.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<SimulatorBase> Clone() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Reseeds both FaultSim and Stim measurement-randomness engines.
    ///
    /// @param seed Optional explicit seed; omit it to use fresh entropy.
    ////////////////////////////////////////////////////////////
    void ReseedMeasurementRNG(std::optional<std::uint64_t> seed = std::nullopt) override;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the number of qubits in the Stim tableau state.
    ///
    /// @return Same as `state.inv_state.num_qubits` after construction and any `AddQubits` calls.
    ////////////////////////////////////////////////////////////
    uint64_t GetNumQubits() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Starts symbolic analysis before stochastic execution, or disables it.
    ///
    /// Existing measurement sessions must be closed before changing analysis mode.
    ///
    /// @param enabled Whether to enable symbolic outcome analysis.
    ////////////////////////////////////////////////////////////
    void EnableOutcomeAnalysis(bool enabled = true);

    ////////////////////////////////////////////////////////////
    /// @brief Returns instance-owned analysis, or null when disabled.
    ///
    /// @return Active symbolic analysis, or null when it is disabled.
    ////////////////////////////////////////////////////////////
    OutcomeAnalysis* GetOutcomeAnalysis();

    ////////////////////////////////////////////////////////////
    /// @brief Returns read-only analysis, or null when disabled.
    ///
    /// @return Active symbolic analysis, or null when it is disabled.
    ////////////////////////////////////////////////////////////
    const OutcomeAnalysis* GetOutcomeAnalysis() const;

    ////////////////////////////////////////////////////////////
    /// @brief Last explicit symbolic outcome on a registered physical coordinate.
    ///
    /// @param qubit Physical qubit coordinates.
    /// @return Latest symbolic measurement outcome for the physical qubit.
    ////////////////////////////////////////////////////////////
    const AffineBit& SymbolicOutcome(const QubitCoordinates& qubit) const;

    ////////////////////////////////////////////////////////////
    /// @brief Symbolic result for the explicit readout recorded at the specified cycle.
    ///
    /// @param cycle Recorded measurement cycle.
    /// @param qubit Physical qubit coordinates.
    /// @return Symbolic outcome registered for the specified cycle and qubit.
    ////////////////////////////////////////////////////////////
    const AffineBit& RegisteredSymbolicOutcome(std::uint64_t cycle, const QubitCoordinates& qubit) const;

    ////////////////////////////////////////////////////////////
    /// @brief Adds the difference between symbolic and reference Pauli feed-forward.
    ///
    /// Call for every prescribed correction, including positive reference outcomes.
    ///
    /// @param pauli Pauli operator whose symbolic action or expectation is requested.
    /// @param difference Symbolic condition controlling application of the Pauli correction.
    ////////////////////////////////////////////////////////////
    void TrackPauliCorrection(const PauliOperator& pauli, const AffineBit& difference);

    ////////////////////////////////////////////////////////////
    /// @brief Signed Pauli expectation marginalized over accepted measurement histories.
    ///
    /// Does not measure, change the reference RNG, or modify acceptance constraints.
    ///
    /// @param pauli Pauli operator whose symbolic action or expectation is requested.
    /// @return Pauli expectation conditioned on the accepted symbolic constraints.
    ////////////////////////////////////////////////////////////
    double ConditionalPauliExpectation(const PauliOperator& pauli) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns stabilizer generators for the current state.
    ///
    /// Filters Stim's canonical generators individually; it does not search their
    /// products for additional generators supported on the requested subset.
    ///
    /// @param qubits Allowed support; empty selects all registered coordinates.
    /// @return Nonempty canonical generators whose entire support lies in that set.
    ////////////////////////////////////////////////////////////
    std::vector<PauliOperator> GetStabilizerGenerators(const std::set<QubitCoordinates>& qubits = {}) const;

    ////////////////////////////////////////////////////////////
    /// @brief Conjugate Pauli operators through a Clifford circuit layout.
    ///
    /// Builds a scratch stabilizer state, evolves it forward by @p circuitLayout, then
    /// conjugates each input Pauli by the resulting Clifford tableau.
    ///
    /// @param pauliOperators Pauli strings in logical coordinates. Their support is
    ///        registered alongside circuit support, including untouched qubits.
    /// @param circuitLayout Clifford circuit defining @f$C@f$.
    /// @param useInverseConjugation If false, uses `inv_state.inverse()` and returns
    ///        @f$P' = C P C^\dagger @f$; if true, uses `inv_state` and returns
    ///        @f$P' = C^\dagger P C@f$.
    /// @return Conjugated Pauli operators in the same order as @p pauliOperators.
    ////////////////////////////////////////////////////////////
    static std::vector<PauliOperator> ConjugatePauliOperators(
        const std::vector<PauliOperator>& pauliOperators,
        const CircuitLayout& circuitLayout,
        bool useInverseConjugation = false);

    ////////////////////////////////////////////////////////////
    /// @brief Conjugate Pauli operators by this state's evolved Clifford tableau.
    ///
    /// Call after evolving a Clifford-only circuit. Uses the same convention as
    /// `ConjugatePauliOperators` for @p useInverseConjugation.
    ///
    /// @param pauliOperators Input Pauli operators.
    /// @param useInverseConjugation Forward vs inverse tableau conjugation.
    /// @return Conjugated Pauli operators.
    ////////////////////////////////////////////////////////////
    std::vector<PauliOperator> ConjugatePauliOperatorsByTableau(
        const std::vector<PauliOperator>& pauliOperators,
        bool useInverseConjugation = false) const;

    // Expose inherited overloads; their contracts are documented in SimulatorBase.
    using SimulatorBase::Evolve;

    ////////////////////////////////////////////////////////////
    /// @brief Executes prepared cycles with sampled faults at their scheduled pre/post positions.
    ///
    /// @param circuit Prepared instructions with a compatible backend and mapping.
    /// @param faultConfiguration Sampled pre- and post-cycle faults.
    /// @param noise Schedule resolving sampled faults.
    ////////////////////////////////////////////////////////////
    void Evolve(const PreparedCircuit& circuit, const SampledFaultConfiguration& faultConfiguration, const Noise& noise)
        override;

    ////////////////////////////////////////////////////////////
    /// @brief Evolve the quantum state according to backend-wide simulator interface.
    ///
    /// @param instructionCycleCircuits The set of circuit layouts to evolve together.
    /// @param faultConfiguration The fault configuration to evolve the state according to.
    /// @param noise Supplies the localization schedule that resolves sampled fault
    ///        indices to physical qubits; channel strengths are not resampled here.
    ////////////////////////////////////////////////////////////
    void Evolve(
        const std::vector<CircuitLayout>& instructionCycleCircuits,
        const SampledFaultConfiguration& faultConfiguration,
        const Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Evolves one layout with sampled faults before and after each cycle.
    ///
    /// Each cycle advances both the execution and noise-schedule indices once.
    ///
    /// @param circuitLayout Layout read synchronously without copying or retaining it.
    /// @param faultConfiguration Sampled pre- and post-cycle fault operations.
    /// @param noise Supplies the localization schedule used to resolve sampled faults.
    ////////////////////////////////////////////////////////////
    void Evolve(
        const CircuitLayout& circuitLayout,
        const SampledFaultConfiguration& faultConfiguration,
        const Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Computes a canonical-generator overlap estimate with another state.
    ///
    /// Returns zero for different widths or opposite signs on an aligned identical
    /// generator, otherwise 2^(-m/2), where m counts differing aligned generators.
    /// This comparison is not a general stabilizer-state inner-product algorithm
    /// and does not recover a complex overlap phase.
    ///
    /// @param other The other state to compute the inner product with.
    /// @return Nonnegative value from the canonical-generator comparison.
    ////////////////////////////////////////////////////////////
    double InnerProduct(const StabilizerState& other) const;

    ////////////////////////////////////////////////////////////
    /// @brief Apply a template instruction cycle to the state.
    ///
    /// @param circuitLocation The circuit location to apply the template instruction cycle to.
    /// @param operation The operation to apply the corresponding circuit layout for.
    ////////////////////////////////////////////////////////////
    void ApplyTemplateInstructionCycles(const CircuitLocation& circuitLocation, const std::string& operation);

    ////////////////////////////////////////////////////////////
    /// @brief Apply the Hadamard (H) gate to the specified qubits in the state.
    ///
    /// @param qubits Vector of qubit labels (indices) to apply the H gate on.
    ////////////////////////////////////////////////////////////
    void H(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply the S-Phase (S) gate to the specified qubits in the state.
    ///
    /// @param qubits Vector of qubit labels (indices) to apply the S gate on.
    ////////////////////////////////////////////////////////////
    void S(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply the Controlled NOT (CNOT) gate to the specified control and target qubits in the state.
    ///
    /// @param controlTargets Vector containing control/target indices in pairs; every two entries are treated as a control-target pair.
    ////////////////////////////////////////////////////////////
    void CNOT(const std::vector<std::uint64_t>& controlTargets) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply the SWAP gate to the specified qubits in the state.
    ///
    /// @param qubits Vector of qubit labels (indices) to apply the SWAP gate on.
    ////////////////////////////////////////////////////////////
    void SWAP(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply the Pauli-Z (Z) gate to the specified qubits in the state.
    ///
    /// @param qubits Vector of qubit labels (indices) to apply the Z gate on.
    ////////////////////////////////////////////////////////////
    void Z(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply the Pauli-X (X) gate to the specified qubits in the state.
    ///
    /// @param qubits Vector of qubit labels (indices) to apply the X gate on.
    ////////////////////////////////////////////////////////////
    void X(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply the Pauli-Y (Y) gate to the specified qubits in the state.
    ///
    /// @param qubits Vector of qubit labels (indices) to apply the Y gate on.
    ////////////////////////////////////////////////////////////
    void Y(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Perform a Z measurement on the specified qubits in the state.
    ///
    /// @param qubits Vector of qubit labels (indices) to measure.
    /// @return Outcomes in FaultSim convention (`+/-1` deterministic, `+/-2` random).
    ////////////////////////////////////////////////////////////
    std::vector<std::int8_t> MZ(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Perform an X measurement on the specified qubits in the state.
    ///
    /// @param qubits Vector of qubit labels (indices) to measure.
    /// @return Outcomes in FaultSim convention (`+/-1` deterministic, `+/-2` random).
    ////////////////////////////////////////////////////////////
    std::vector<std::int8_t> MX(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Perform a Y measurement on the specified qubits in the state.
    ///
    /// @param qubits Vector of qubit labels (indices) to measure.
    /// @return Outcomes in FaultSim convention (`+/-1` deterministic, `+/-2` random).
    ////////////////////////////////////////////////////////////
    std::vector<std::int8_t> MY(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Non-demolition Pauli eigenvalue probe via Stim peek APIs.
    ///
    /// @param pauli Pauli on registered coordinates; the stored sign is ignored.
    /// @return @c +1, @c -1, or @c 0 (random), cast to double.
    ////////////////////////////////////////////////////////////
    double PeekPauliExpectation(const PauliOperator& pauli) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply the RZ gate (+Z reset) to the specified qubits in the state.
    ///
    /// @param qubits Vector of qubit labels (indices) to apply the RZ operation on.
    ////////////////////////////////////////////////////////////
    void RZ(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply the RX gate (+X reset) to the specified qubits in the state.
    ///
    /// @param qubits Vector of qubit labels (indices) to apply the RX operation on.
    ////////////////////////////////////////////////////////////
    void RX(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply the RY gate (+Y reset) to the specified qubits in the state.
    ///
    /// @param qubits Vector of qubit labels (indices) to apply the RY operation on.
    ////////////////////////////////////////////////////////////
    void RY(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply the inverse S-Phase (St) gate to the specified qubits in the state.
    ///
    /// @param qubits Vector of qubit labels (indices) to apply the St gate on.
    ////////////////////////////////////////////////////////////
    void St(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply the square-root X operator to the specified qubits in the state.
    ///
    /// @param qubits Vector of qubit labels (indices) to apply the SqrtX gate on.
    ////////////////////////////////////////////////////////////
    void SqrtX(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply the inverse square-root X operator to the specified qubits in the state.
    ///
    /// @param qubits Vector of qubit labels (indices) to apply the SqrtXt gate on.
    ////////////////////////////////////////////////////////////
    void SqrtXt(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply controlled-Z (CZ) via native Stim gate.
    ///
    /// @param controlTargets Control-target pairs (even-length qubit list).
    ////////////////////////////////////////////////////////////
    void CZ(const std::vector<std::uint64_t>& controlTargets) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply controlled-Y (CY) via native Stim gate.
    ///
    /// @param controlTargets Control-target pairs (even-length qubit list).
    ////////////////////////////////////////////////////////////
    void CY(const std::vector<std::uint64_t>& controlTargets) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply X-controlled-Y (XCY) via native Stim gate.
    ///
    /// @param controlTargets Control-target pairs (even-length qubit list).
    ////////////////////////////////////////////////////////////
    void XCY(const std::vector<std::uint64_t>& controlTargets) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply the V Clifford gate via native Stim @c C_ZNYX.
    ///
    /// @param qubits Qubit indices.
    ////////////////////////////////////////////////////////////
    void V(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply the W Clifford gate via native Stim @c C_XNYZ.
    ///
    /// @param qubits Qubit indices.
    ////////////////////////////////////////////////////////////
    void W(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply VX via native Stim @c C_ZYX.
    ///
    /// @param qubits Qubit indices.
    ////////////////////////////////////////////////////////////
    void VX(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply VY via native Stim @c C_ZYNX.
    ///
    /// @param qubits Qubit indices.
    ////////////////////////////////////////////////////////////
    void VY(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply VZ via native Stim @c C_NZYX.
    ///
    /// @param qubits Qubit indices.
    ////////////////////////////////////////////////////////////
    void VZ(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply WX via native Stim @c C_NXYZ.
    ///
    /// @param qubits Qubit indices.
    ////////////////////////////////////////////////////////////
    void WX(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply WY via native Stim @c C_XYNZ.
    ///
    /// @param qubits Qubit indices.
    ////////////////////////////////////////////////////////////
    void WY(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply WZ via native Stim @c C_XYZ.
    ///
    /// @param qubits Qubit indices.
    ////////////////////////////////////////////////////////////
    void WZ(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply HX via native Stim @c SQRT_Y_DAG.
    ///
    /// @param qubits Qubit indices.
    ////////////////////////////////////////////////////////////
    void HX(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply HY via native Stim @c H_NXZ.
    ///
    /// @param qubits Qubit indices.
    ////////////////////////////////////////////////////////////
    void HY(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply HZ via native Stim @c SQRT_Y.
    ///
    /// @param qubits Qubit indices.
    ////////////////////////////////////////////////////////////
    void HZ(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply HV via native Stim @c SQRT_X_DAG.
    ///
    /// @param qubits Qubit indices.
    ////////////////////////////////////////////////////////////
    void HV(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply HVX via native Stim @c SQRT_X.
    ///
    /// @param qubits Qubit indices.
    ////////////////////////////////////////////////////////////
    void HVX(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply HVY via native Stim @c H_NYZ.
    ///
    /// @param qubits Qubit indices.
    ////////////////////////////////////////////////////////////
    void HVY(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply HVZ via native Stim @c H_YZ.
    ///
    /// @param qubits Qubit indices.
    ////////////////////////////////////////////////////////////
    void HVZ(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply HW via native Stim @c S.
    ///
    /// @param qubits Qubit indices.
    ////////////////////////////////////////////////////////////
    void HW(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply HWX via native Stim @c H_XY.
    ///
    /// @param qubits Qubit indices.
    ////////////////////////////////////////////////////////////
    void HWX(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply HWY via native Stim @c H_NXY.
    ///
    /// @param qubits Qubit indices.
    ////////////////////////////////////////////////////////////
    void HWY(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Apply HWZ via native Stim @c S_DAG.
    ///
    /// @param qubits Qubit indices.
    ////////////////////////////////////////////////////////////
    void HWZ(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Adds additional qubits to the Stim tableau state.
    ///
    /// This method is used to add additional qubits to the state. It expands the tableau and adds the new qubits to the state.
    ///
    /// @param additionalQubits Number of additional qubits to add.
    ////////////////////////////////////////////////////////////
    void AddQubits(std::uint64_t additionalQubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Bring into scope the AddQubits method from the base class.
    ///
    /// @param qubits Logical coordinates that should be available in the backend.
    ////////////////////////////////////////////////////////////
    using SimulatorBase::AddQubits;

    ////////////////////////////////////////////////////////////
    /// @brief Overloaded stream insertion operator for
    ///        printing the stabilizer tableau.
    ///
    /// @param os The output stream (e.g., std::cout).
    /// @param stab The `StabilizerState` object to print.
    /// @return Reference to the output stream to support chaining.
    ///
    /// Implemented as streaming the result of `operator std::string()` (Aaronson-style
    /// tableau grid; one `inv_state.inverse()` per conversion).
    ////////////////////////////////////////////////////////////
    friend std::ostream& operator<<(std::ostream& os, const StabilizerState& stab);

    ////////////////////////////////////////////////////////////
    /// @brief Text snapshot of the stabilizer tableau (X block | Z block | phase per row).
    ///
    /// Same layout as printed by `operator<<`. Tableau rows are derived from
    /// `state.inv_state.inverse()` in the implementation (not cached on the object).
    ///
    /// @return Multi-line string representation of the tableau.
    ////////////////////////////////////////////////////////////
    operator std::string() const;

  private:
    ////////////////////////////////////////////////////////////
    /// @struct PreparedStimOperation
    /// @brief Native Stim gate and owned targets for one prepared operation.
    ////////////////////////////////////////////////////////////
    struct PreparedStimOperation {
        ////////////////////////////////////////////////////////////
        /// @brief Native gate, or no value when common dispatch is required.
        ////////////////////////////////////////////////////////////
        std::optional<stim::GateType> gate;

        ////////////////////////////////////////////////////////////
        /// @brief Ordered native targets retained across executions.
        ////////////////////////////////////////////////////////////
        std::vector<stim::GateTarget> targets;
    };

    ////////////////////////////////////////////////////////////
    /// @struct PreparedStabilizerCircuit
    /// @brief Prepared circuit with native Stim operations indexed in preparation order.
    ////////////////////////////////////////////////////////////
    struct PreparedStabilizerCircuit final : PreparedCircuit {
        ////////////////////////////////////////////////////////////
        /// @brief Native operation data aligned with common operation indices.
        ////////////////////////////////////////////////////////////
        std::vector<PreparedStimOperation> operations;
    };

    ////////////////////////////////////////////////////////////
    /// @brief Creates common and native Stim instruction storage.
    ///
    /// @return Mutable preparation container.
    ////////////////////////////////////////////////////////////
    std::shared_ptr<PreparedCircuit> CreatePreparedCircuit() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Converts supported gate targets to native Stim targets once.
    ///
    /// @param circuit Container under construction.
    /// @param operation Common resolved instruction.
    ////////////////////////////////////////////////////////////
    void PrepareBackendOperation(PreparedCircuit& circuit, const PreparedOperation& operation) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Applies native prepared gates or delegates to common dispatch.
    ///
    /// @param circuit Validated prepared circuit.
    /// @param operation Resolved instruction.
    /// @param measurements Receives generic measurement outcomes.
    ////////////////////////////////////////////////////////////
    void ApplyPreparedOperation(
        const PreparedCircuit& circuit,
        const PreparedOperation& operation,
        std::unordered_map<std::uint64_t, std::int8_t>& measurements) override;

    ////////////////////////////////////////////////////////////
    /// @brief Random number generator kept for API compatibility.
    ///
    /// Stim uses a derived `mt19937_64` internally for tableau measurements.
    ////////////////////////////////////////////////////////////
    mutable std::mt19937 rng;

    ////////////////////////////////////////////////////////////
    /// @brief Stim `TableauSimulator` holding the Clifford state.
    ///
    /// All unitary and Clifford operations update this object.
    ////////////////////////////////////////////////////////////
    StimTableauSimulator state;

    ////////////////////////////////////////////////////////////
    /// @brief Number of noisy evolution cycles applied so far.
    ////////////////////////////////////////////////////////////
    std::uint64_t noisyCycleIndex = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Applies a single-qubit gate or reset using one Stim instruction.
    ///
    /// @param gate Stim single-qubit gate or reset type.
    /// @param qubits Backend qubit indices, preserving order and repetitions.
    ///               An empty list leaves the state unchanged.
    ////////////////////////////////////////////////////////////
    void ApplyStimSingleQubitGate(stim::GateType gate, const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Conjugates the relative frame using the native gate's symplectic tableau.
    ///
    /// Nonunitary gates must instead use explicit measurement/reset tracking.
    ///
    /// @param gate Clifford gate applied to the symbolic Pauli frame.
    /// @param qubits Qubit indices or coordinates in execution order.
    ////////////////////////////////////////////////////////////
    void ConjugateOutcomeFrame(stim::GateType gate, const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Measures and resets targets while retaining remote kickback dependencies.
    ///
    /// @param measurement Reset measurement gate defining the prepared basis.
    /// @param qubits Qubit indices or coordinates in execution order.
    ////////////////////////////////////////////////////////////
    void ApplyAnalyzedReset(stim::GateType measurement, const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Observes reset-collapse outcomes on a diagnostic copy sharing the current RNG state.
    ///
    /// The original backend still executes its unchanged batched native reset. The copy is
    /// used only for enabled diagnostics because native reset instructions discard outcomes.
    ///
    /// @param basis Measurement gate corresponding to the reset basis.
    /// @param qubits Qubit indices or coordinates in execution order.
    ////////////////////////////////////////////////////////////
    void RecordResetMeasurements(stim::GateType basis, const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies a two-qubit gate using one Stim instruction.
    ///
    /// @param gate Stim two-qubit Clifford gate type.
    /// @param qubits Even-length list of consecutive target pairs, preserving
    ///               pair order and repetitions. An empty list leaves the state unchanged.
    /// @param operationLabel Name used in validation errors.
    ////////////////////////////////////////////////////////////
    void ApplyStimTwoQubitGate(
        stim::GateType gate,
        const std::vector<std::uint64_t>& qubits,
        const char* operationLabel);

    ////////////////////////////////////////////////////////////
    /// @brief Applies native Stim measurements and returns outcomes.
    ///
    /// Each qubit is collapsed and recorded in list order so entanglement and repeated
    /// targets retain sequential semantics. Ordinary Z batches share one tableau transpose
    /// when collapse is needed; each collapse determines its own random/deterministic status.
    /// Other unforced measurements use native measurement gates; requested random branches
    /// use kickback to select the required collapsed state. Conditioned sessions retain
    /// per-target peeking and branch records rather than sharing the ordinary Z batch path.
    ///
    /// @param gate Stim measurement gate (@c M, @c MX, or @c MY).
    /// @param qubits Backend qubit indices in circuit order.
    /// @return Outcomes in FaultSim convention (@c +/-1 deterministic, @c +/-2 random).
    ////////////////////////////////////////////////////////////
    std::vector<std::int8_t> ApplyStimMeasurement(stim::GateType gate, const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Converts a FaultSim `PauliOperator` to a Stim Pauli string.
    ///
    /// @param pauli Signed Pauli on registered `QubitCoordinates`.
    /// @return Stim Pauli string over `GetNumQubits()` indices.
    ////////////////////////////////////////////////////////////
    StimPauliString ToStimPauliString(const PauliOperator& pauli) const;

    ////////////////////////////////////////////////////////////
    /// @brief Converts a Stim Pauli string to a FaultSim `PauliOperator`.
    ///
    /// @param pauliString Stim Pauli on backend qubit indices.
    /// @return Signed Pauli on registered coordinates (identity factors omitted).
    ////////////////////////////////////////////////////////////
    PauliOperator FromStimPauliString(const StimPauliString& pauliString) const;
};

#endif  // STABILIZER_STATE_HPP
