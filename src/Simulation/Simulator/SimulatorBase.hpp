////////////////////////////////////////////////////////////
/// @file SimulatorBase.hpp
/// @brief Shared simulator application programming interface (API) and Clifford gate composition logic.
///
/// Defines common gate dispatch, measurement bookkeeping and execution tracing
/// for all backends. Composite operations expand through the same ordered execution
/// path so batch behavior, seeded replay and recorded operations remain consistent.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef SIMULATOR_BASE_HPP
#define SIMULATOR_BASE_HPP

#include <Simulation/Simulator/OutcomeAnalysis.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <typeindex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Roundoff allowed when sampled channel branch probabilities exceed one or fail to sum to one.
////////////////////////////////////////////////////////////
inline constexpr double SIMULATOR_KRAUS_PROBABILITY_TOLERANCE = 1e-10;

class Noise;
class ChannelBase;

////////////////////////////////////////////////////////////
/// @class SimulatorBase
/// @brief Canonical simulator interface shared by all simulation backends.
///
/// Provides common coordinate bookkeeping, instruction-cycle evolution, gate dispatch,
/// reusable prepared instructions, and Clifford gate compositions. Backend-specific
/// primitives remain pure virtual.
/// Composite gate names denote operator products, applied right to left; shared
/// implementations reproduce their action up to global phase.
/// Target lists are ordered occurrences (consecutive pairs for two-qubit gates).
/// Overlapping occurrences execute sequentially; targets within one pair must be distinct.
////////////////////////////////////////////////////////////
class SimulatorBase {
  protected:
    ////////////////////////////////////////////////////////////
    /// @struct LocalizedChannel
    /// @brief One resolved direct-channel application in canonical tensor order.
    ////////////////////////////////////////////////////////////
    struct LocalizedChannel {
        ////////////////////////////////////////////////////////////
        /// @brief Borrowed channel; the supplied Noise object owns its lifetime.
        ////////////////////////////////////////////////////////////
        const ChannelBase* channel;

        ////////////////////////////////////////////////////////////
        /// @brief Physical targets, leftmost tensor factor first.
        ////////////////////////////////////////////////////////////
        std::vector<std::uint64_t> targets;

        ////////////////////////////////////////////////////////////
        /// @brief Canonical worst-case (WRST) channel strength after physical-metric conversion.
        ////////////////////////////////////////////////////////////
        double infidelity;
    };

    ////////////////////////////////////////////////////////////
    /// @brief Resolves one scheduled direct channel and registers its targets.
    ///
    /// Applies the configured relative/absolute multiplier and physical-metric
    /// conversion. Target order is retained for each backend's tensor convention.
    ///
    /// @param noise Channel and localization configuration.
    /// @param strength Configured physical noise parameter.
    /// @param index Entry in the encoded localization schedule.
    /// @return Borrowed channel, canonical target order, and resolved strength.
    ////////////////////////////////////////////////////////////
    LocalizedChannel ResolveLocalizedChannel(const Noise& noise, double strength, std::size_t index);

    ////////////////////////////////////////////////////////////
    /// @brief Gate function resolved during circuit preparation.
    ///
    /// Accepts ordered numeric target identifiers (IDs) and acts on the executing simulator.
    ////////////////////////////////////////////////////////////
    using PreparedGateFunction = void (SimulatorBase::*)(const std::vector<std::uint64_t>&);

    ////////////////////////////////////////////////////////////
    /// @struct PreparedOperation
    /// @brief One operation with resolved targets and optional direct gate dispatch.
    ///
    /// Target IDs belong to the prepared circuit's register mapping. The retained
    /// label permits generic execution when no direct backend gate is available.
    ////////////////////////////////////////////////////////////
    struct PreparedOperation {
        ////////////////////////////////////////////////////////////
        /// @brief Original label used for generic dispatch and diagnostics.
        ////////////////////////////////////////////////////////////
        std::string operation;

        ////////////////////////////////////////////////////////////
        /// @brief Ordered simulator target IDs, including repetitions.
        ////////////////////////////////////////////////////////////
        std::vector<std::uint64_t> qubits;

        ////////////////////////////////////////////////////////////
        /// @brief Direct gate function; null selects generic dispatch.
        ////////////////////////////////////////////////////////////
        PreparedGateFunction gate = nullptr;

        ////////////////////////////////////////////////////////////
        /// @brief Zero-based operation index, unique within the owning prepared circuit.
        ////////////////////////////////////////////////////////////
        std::size_t index = 0;
    };

  public:
    ////////////////////////////////////////////////////////////
    /// @struct ExecutionOperation
    /// @brief Gate, sampled fault, or direct channel at a physical execution cycle.
    ///
    /// The record preserves execution order and placement without adding circuit cycles
    /// for noise. Rendering may group operations visually but must retain that order.
    ////////////////////////////////////////////////////////////
    struct ExecutionOperation {
        ////////////////////////////////////////////////////////////
        /// @brief Execution cycle, including ideal operations.
        ////////////////////////////////////////////////////////////
        std::uint64_t cycle = 0;

        ////////////////////////////////////////////////////////////
        /// @brief Original operation label.
        ////////////////////////////////////////////////////////////
        std::string label;

        ////////////////////////////////////////////////////////////
        /// @brief Ordered physical targets; control first for controlled gates.
        ////////////////////////////////////////////////////////////
        std::vector<QubitCoordinates> qubits;

        ////////////////////////////////////////////////////////////
        /// @brief Whether the operation belongs to ideal evolution.
        ////////////////////////////////////////////////////////////
        bool ideal = false;

        ////////////////////////////////////////////////////////////
        /// @brief Noise placement: -1 before, +1 after, or zero for an ordinary gate.
        ////////////////////////////////////////////////////////////
        int faultSlot = 0;
    };

    ////////////////////////////////////////////////////////////
    /// @struct ExecutionMeasurement
    /// @brief Measurement occurrence with its pre-collapse outcome probability.
    ///
    /// Probability describes this occurrence conditional on the preceding history,
    /// not the probability of the complete trial or its final acceptance.
    ////////////////////////////////////////////////////////////
    struct ExecutionMeasurement {
        ////////////////////////////////////////////////////////////
        /// @brief Execution cycle of the measurement.
        ////////////////////////////////////////////////////////////
        std::uint64_t cycle = 0;

        ////////////////////////////////////////////////////////////
        /// @brief Physical coordinate measured.
        ////////////////////////////////////////////////////////////
        QubitCoordinates qubit;

        ////////////////////////////////////////////////////////////
        /// @brief Measured Pauli basis.
        ////////////////////////////////////////////////////////////
        char basis = 'Z';

        ////////////////////////////////////////////////////////////
        /// @brief Selected eigenvalue, +1 or -1.
        ////////////////////////////////////////////////////////////
        std::int8_t eigenvalue = 1;

        ////////////////////////////////////////////////////////////
        /// @brief Conditional probability of this eigenvalue before collapse.
        ////////////////////////////////////////////////////////////
        double probability = 1.0;

        ////////////////////////////////////////////////////////////
        /// @brief Whether the protocol explicitly selected a random branch.
        ////////////////////////////////////////////////////////////
        bool conditioned = false;

        ////////////////////////////////////////////////////////////
        /// @brief Whether the measurement implements a reset.
        ////////////////////////////////////////////////////////////
        bool reset = false;
    };

    ////////////////////////////////////////////////////////////
    /// @struct ExecutionRecord
    /// @brief Borrowed diagnostic sink independent of measurement conditioning.
    ///
    /// Attaching a sink records ordinary execution; it does not select branches.
    /// The owner must keep it alive until every simulator using it has finished.
    ////////////////////////////////////////////////////////////
    struct ExecutionRecord {
        ////////////////////////////////////////////////////////////
        /// @brief First execution cycle after attaching this record, excluding cached preparation history.
        ////////////////////////////////////////////////////////////
        std::uint64_t firstCycle = 0;

        ////////////////////////////////////////////////////////////
        /// @brief Gates and sampled faults or direct channels in execution order.
        ////////////////////////////////////////////////////////////
        std::vector<ExecutionOperation> operations;

        ////////////////////////////////////////////////////////////
        /// @brief Completed measurement occurrences in execution order.
        ////////////////////////////////////////////////////////////
        std::vector<ExecutionMeasurement> measurements;

        ////////////////////////////////////////////////////////////
        /// @brief Exclusive end of recorded evolution, including cycles without operations.
        ////////////////////////////////////////////////////////////
        std::uint64_t endCycle = 0;
    };

    ////////////////////////////////////////////////////////////
    /// @brief Attaches a borrowed sink; null disables diagnostic recording.
    ///
    /// The sink must outlive all executing simulator copies that reference it.
    ///
    /// @param record Execution sink; null disables recording.
    ////////////////////////////////////////////////////////////
    void SetExecutionRecord(ExecutionRecord* record);

    ////////////////////////////////////////////////////////////
    /// @brief Returns whether execution recording is enabled.
    ///
    /// @return True when execution recording has an attached sink.
    ////////////////////////////////////////////////////////////
    bool ExecutionRecordingActive() const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the registered physical coordinates in simulator-ID order.
    ///
    /// @return Registered physical coordinates in simulator index order.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> GetRegisteredQubits() const;

    ////////////////////////////////////////////////////////////
    /// @class PreparedCircuit
    /// @brief Executable circuit shared as immutable data after preparation.
    ///
    /// Created by PrepareCircuit and shared across compatible simulators. Owns all
    /// instruction storage independently of the source layouts and preparation simulator;
    /// contains no quantum state, random number generator (RNG), or sampled faults.
    ////////////////////////////////////////////////////////////
    class PreparedCircuit {
      public:
        ////////////////////////////////////////////////////////////
        /// @brief Releases common and backend-specific instruction storage.
        ////////////////////////////////////////////////////////////
        virtual ~PreparedCircuit() = default;

      private:
        ////////////////////////////////////////////////////////////
        /// @brief Allows the simulator to prepare and execute the private instruction storage.
        ////////////////////////////////////////////////////////////
        friend class SimulatorBase;

        ////////////////////////////////////////////////////////////
        /// @brief Execution cycle, then participating layout group, then ordered operations.
        ///
        /// Groups retain input layout order; layouts ending before a cycle contribute no group.
        ////////////////////////////////////////////////////////////
        std::vector<std::vector<std::vector<PreparedOperation>>> cycles;

        ////////////////////////////////////////////////////////////
        /// @brief Required (coordinate, simulator ID) pairs, ordered by numeric ID.
        ////////////////////////////////////////////////////////////
        std::vector<std::pair<QubitCoordinates, std::uint64_t>> mapping;

        ////////////////////////////////////////////////////////////
        /// @brief Concrete backend type that prepared this circuit.
        ////////////////////////////////////////////////////////////
        std::type_index backend{typeid(void)};
    };

    ////////////////////////////////////////////////////////////
    /// @brief Registers coordinates in order without allocating or resetting qubits.
    ///
    /// @param qubits Coordinates to register; existing IDs are preserved.
    /// @throws std::invalid_argument If the existing register lacks capacity.
    ////////////////////////////////////////////////////////////
    void RegisterQubits(const std::vector<QubitCoordinates>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Prepares one layout against the current registered qubit mapping.
    ///
    /// Does not change state, measurements, RNG, or cycle counters. Generic labels
    /// retain ordinary dispatch, with validation deferred until execution.
    ///
    /// @param circuitLayout Readable circuit; its storage need not outlive this call.
    /// @return Immutable instructions reusable by compatible simulators.
    /// @throws std::invalid_argument If a coordinate is unregistered or out of range,
    ///         or a built-in paired gate has an odd target count or an identical target pair.
    ////////////////////////////////////////////////////////////
    std::shared_ptr<const PreparedCircuit> PrepareCircuit(const CircuitLayout& circuitLayout) const;

    ////////////////////////////////////////////////////////////
    /// @brief Prepares layouts in the same cycle-interleaved order as vector Evolve.
    ///
    /// Visits participating layouts in input order at each cycle, up to the maximum
    /// layout depth. Has the same state-preservation and validation contract as single-layout preparation.
    ///
    /// @param circuitLayouts Ordered layouts with already registered coordinates.
    /// @return Immutable instructions owning all required target storage.
    /// @throws std::invalid_argument If a coordinate is unregistered or out of range,
    ///         or a built-in paired gate has an odd target count or an identical target pair.
    ////////////////////////////////////////////////////////////
    std::shared_ptr<const PreparedCircuit> PrepareCircuit(const std::vector<CircuitLayout>& circuitLayouts) const;

    ////////////////////////////////////////////////////////////
    /// @brief Executes prepared instructions after checking backend and mapping compatibility.
    ///
    /// Checks required coordinates once per call; additional registered coordinates are allowed.
    /// Each execution cycle advances the cycle index once, including empty cycles.
    /// Does not advance the noise-schedule index.
    ///
    /// @param circuit Instructions whose required coordinates retain their prepared IDs.
    /// @throws std::invalid_argument If backend, mapping, or register size is incompatible.
    ////////////////////////////////////////////////////////////
    virtual void Evolve(const PreparedCircuit& circuit);

    ////////////////////////////////////////////////////////////
    /// @brief Executes prepared instructions with backend-specific localized noise.
    ///
    /// Applies scheduled noise around each prepared cycle and advances both execution
    /// and noise-schedule indices. Instruction data remains independent of the sampled faults.
    ///
    /// @param circuit Instructions compatible with this backend and qubit mapping.
    /// @param faultConfiguration Sampled faults interpreted according to the backend.
    /// @param noise Localized channels or schedule resolving sampled faults.
    /// @throws std::invalid_argument If backend, mapping, or register size is incompatible.
    ////////////////////////////////////////////////////////////
    virtual void Evolve(
        const PreparedCircuit& circuit,
        const SampledFaultConfiguration& faultConfiguration,
        const Noise& noise) = 0;

    ////////////////////////////////////////////////////////////
    /// @struct MeasurementResult
    /// @brief One conditioned or sampled Pauli-measurement result.
    ///
    /// The probabilities describe the state immediately before this measurement. Random
    /// measurements made while a conditioned-measurement session is active receive a zero-based
    /// branch-decision index; deterministic measurements have no branch index.
    ////////////////////////////////////////////////////////////
    struct MeasurementResult {
        ////////////////////////////////////////////////////////////
        /// @brief Selected Pauli-measurement eigenvalue, either +1 or -1.
        ////////////////////////////////////////////////////////////
        std::int8_t measurementEigenvalue = 1;

        ////////////////////////////////////////////////////////////
        /// @brief Probability of the +1 Pauli eigenvalue before collapse.
        ////////////////////////////////////////////////////////////
        double plusProbability = 1.0;

        ////////////////////////////////////////////////////////////
        /// @brief Probability of the -1 Pauli eigenvalue before collapse.
        ////////////////////////////////////////////////////////////
        double minusProbability = 0.0;

        ////////////////////////////////////////////////////////////
        /// @brief Random-branch decision consumed by this measurement, when applicable.
        ////////////////////////////////////////////////////////////
        std::optional<std::size_t> branchDecisionIndex;

        ////////////////////////////////////////////////////////////
        /// @brief Whether this measurement was performed internally to implement a reset.
        ////////////////////////////////////////////////////////////
        bool resetMeasurement = false;

        ////////////////////////////////////////////////////////////
        /// @brief Symbolic occurrence when outcome analysis is active, including deterministic results.
        ////////////////////////////////////////////////////////////
        std::optional<std::size_t> symbolicOutcomeId;

        ////////////////////////////////////////////////////////////
        /// @brief Returns whether this recorded result has a random-branch index.
        ///
        /// @return True when an active recording session assigned a random branch decision.
        ////////////////////////////////////////////////////////////
        bool IsRandom() const;
    };

    ////////////////////////////////////////////////////////////
    /// @brief Virtual destructor for simulator backends.
    ////////////////////////////////////////////////////////////
    virtual ~SimulatorBase() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Returns an owning copy of this backend for polymorphic duplication.
    ///
    /// @return New backend instance with the same logical simulator state.
    ////////////////////////////////////////////////////////////
    virtual std::unique_ptr<SimulatorBase> Clone() const = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Replaces the backend's stochastic-evolution random stream.
    ///
    /// This does not modify the represented quantum state or simulator bookkeeping.
    /// Supplying a seed creates a reproducible backend-local stream; omitting it uses
    /// fresh entropy from @c std::random_device.
    ///
    /// StateVector and FrameFactoredStateVector also draw Kraus trajectories from this stream.
    ///
    /// @param seed Optional explicit 64-bit seed.
    ////////////////////////////////////////////////////////////
    virtual void ReseedMeasurementRNG(std::optional<std::uint64_t> seed = std::nullopt) = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the number of backend-allocated qubits.
    ///
    /// @return Number of qubits currently allocated in the backend.
    ////////////////////////////////////////////////////////////
    virtual uint64_t GetNumQubits() const = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the current instruction-cycle index.
    ///
    /// @return Current instruction-cycle index used for measurement bookkeeping.
    ////////////////////////////////////////////////////////////
    virtual std::uint64_t GetCycleIndex() const;

    ////////////////////////////////////////////////////////////
    /// @brief Sets the current instruction-cycle index.
    ///
    /// @param cycleIndex New instruction-cycle index.
    ////////////////////////////////////////////////////////////
    virtual void SetCycleIndex(std::uint64_t cycleIndex);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the measurement register keyed by cycle and qubit coordinate.
    ///
    /// @return Recorded measurement outcomes by cycle and logical qubit coordinate.
    ////////////////////////////////////////////////////////////
    virtual const std::map<std::uint64_t, QubitOutcomes>& GetMeasurementRegister() const;

    ////////////////////////////////////////////////////////////
    /// @brief Starts recording measurement probabilities and optionally conditioning branches.
    ///
    /// Entries in @p measurementEigenvalues are consumed only by measurements for which both
    /// Pauli eigenvalues are available beyond numerical roundoff. Each entry must be +1 or -1.
    /// If the sequence is exhausted, later random measurements retain their sampled outcomes.
    ///
    /// @param measurementEigenvalues Ordered requested eigenvalues for random measurements.
    /// @throws std::logic_error If a conditioned-measurement or postselection session is already active.
    /// @throws std::invalid_argument If an entry of @p measurementEigenvalues is neither +1 nor -1.
    ////////////////////////////////////////////////////////////
    void BeginConditionedMeasurements(std::vector<std::int8_t> measurementEigenvalues = {});

    ////////////////////////////////////////////////////////////
    /// @brief Ends conditioned-measurement recording and returns the recorded results.
    ///
    /// Every measurement made during the session is returned in circuit order, including
    /// deterministic measurements. Calling this method without an active session is an error.
    ///
    /// @return Measurement results accumulated since @c BeginConditionedMeasurements.
    /// @throws std::logic_error If no conditioned-measurement session is active.
    ////////////////////////////////////////////////////////////
    std::vector<MeasurementResult> EndConditionedMeasurements();

    ////////////////////////////////////////////////////////////
    /// @brief Conditions non-reset measurements on selected qubits to required eigenvalues.
    ///
    /// Unselected measurements and reset branches remain stochastic. An impossible selected
    /// outcome makes the session probability zero without forcing an invalid collapse.
    /// Sessions cannot overlap with other postselection or conditioned-measurement sessions.
    ///
    /// @param requiredEigenvalues Check coordinates mapped to required +1 or -1 outcomes.
    /// @throws std::logic_error If a conditioned-measurement or postselection session is already active.
    /// @throws std::invalid_argument If a required eigenvalue is neither +1 nor -1.
    ////////////////////////////////////////////////////////////
    void BeginPostselectedMeasurements(const QubitOutcomes& requiredEigenvalues);

    ////////////////////////////////////////////////////////////
    /// @brief Ends postselection and returns the product of conditional check probabilities.
    ///
    /// A positive result accompanies a state conditioned on the selected outcomes. A zero
    /// result means that state must be discarded. Ending a session also clears its controls.
    ///
    /// @return Acceptance probability for the selected checks along this trajectory.
    /// @throws std::logic_error If no postselection session is active.
    ////////////////////////////////////////////////////////////
    double EndPostselectedMeasurements();

    ////////////////////////////////////////////////////////////
    /// @brief Evolves under parallel instruction cycles without backend-specific noise.
    ///
    /// @param instructionCycleCircuits Ordered logical instruction-cycle layouts to apply.
    ////////////////////////////////////////////////////////////
    virtual void Evolve(const std::vector<CircuitLayout>& instructionCycleCircuits);

    ////////////////////////////////////////////////////////////
    /// @brief Evolves one layout directly without copying its instruction cycles.
    ///
    /// @param circuitLayout Layout read synchronously; each cycle advances the cycle index once.
    ////////////////////////////////////////////////////////////
    virtual void Evolve(const CircuitLayout& circuitLayout);

    ////////////////////////////////////////////////////////////
    /// @brief Evolves one layout with backend-specific pre- and post-cycle noise.
    ///
    /// @param circuitLayout Layout read synchronously without retaining a reference.
    /// @param faultConfiguration Sampled faults interpreted according to the backend.
    /// @param noise Noise model supplying localized channels or the fault schedule.
    ////////////////////////////////////////////////////////////
    virtual void Evolve(
        const CircuitLayout& circuitLayout,
        const SampledFaultConfiguration& faultConfiguration,
        const Noise& noise) = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Evolves under backend-specific noisy semantics.
    ///
    /// @param instructionCycleCircuits Ordered logical instruction-cycle layouts to apply.
    /// @param faultConfiguration Sampled faults to inject during evolution.
    /// @param noise Noise model used to convert sampled faults into backend operations.
    ////////////////////////////////////////////////////////////
    virtual void Evolve(
        const std::vector<CircuitLayout>& instructionCycleCircuits,
        const SampledFaultConfiguration& faultConfiguration,
        const Noise& noise) = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Applies one instruction cycle to the simulator.
    ///
    /// @param instructionCycle Logical operations grouped by operation name for one cycle.
    ////////////////////////////////////////////////////////////
    virtual void ApplyInstructionCycle(const InstructionCycle& instructionCycle);

    ////////////////////////////////////////////////////////////
    /// @brief Applies one operation to backend qubit IDs.
    ///
    /// @param operation Internal operation name to dispatch.
    /// @param qubits Backend qubit IDs used by the operation.
    /// @param measurementRegister Receives measurement outcomes keyed by backend qubit ID.
    /// @throws std::invalid_argument If a qubit ID is outside the register or @p operation is not a known gate name.
    ////////////////////////////////////////////////////////////
    virtual void ApplyOperation(
        const std::string& operation,
        const std::vector<std::uint64_t>& qubits,
        std::unordered_map<std::uint64_t, std::int8_t>& measurementRegister);

    ////////////////////////////////////////////////////////////
    /// @brief Applies a cached circuit template to consecutive groups of qubits.
    ///
    /// Template layouts use relative indices `{0}`..`{numQubits-1}`. The qubit list
    /// must have length divisible by `numQubits`; each group is evolved independently.
    ///
    /// @param templateCircuit Instruction-cycle layout with relative qubit indices.
    /// @param numQubits Number of qubits per template instance.
    /// @param qubits Backend qubit IDs (flattened groups).
    /// @param localMeasurementRegister Per-cycle measurement outcomes for this application.
    /// @throws std::invalid_argument If @p numQubits is zero or the size of @p qubits is not a multiple of it.
    ////////////////////////////////////////////////////////////
    void ApplyTemplatedOperation(
        const CircuitLayout& templateCircuit,
        std::uint16_t numQubits,
        const std::vector<std::uint64_t>& qubits,
        std::unordered_map<std::uint64_t, std::int8_t>& localMeasurementRegister);

    ////////////////////////////////////////////////////////////
    /// @brief Applies Hadamard to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void H(const std::vector<std::uint64_t>& qubits) = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Applies phase S to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void S(const std::vector<std::uint64_t>& qubits) = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Applies CNOT/CX (controlled-NOT) to backend control-target pairs.
    ///
    /// @param controlTargets Flattened backend control-target qubit pairs.
    ////////////////////////////////////////////////////////////
    virtual void CNOT(const std::vector<std::uint64_t>& controlTargets) = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Applies controlled-Z to backend control-target pairs.
    ///
    /// @param controlTargets Flattened backend control-target qubit pairs.
    ////////////////////////////////////////////////////////////
    virtual void CZ(const std::vector<std::uint64_t>& controlTargets);

    ////////////////////////////////////////////////////////////
    /// @brief Applies controlled-Y to backend control-target pairs.
    ///
    /// @param controlTargets Flattened backend control-target qubit pairs.
    ////////////////////////////////////////////////////////////
    virtual void CY(const std::vector<std::uint64_t>& controlTargets);

    ////////////////////////////////////////////////////////////
    /// @brief Applies X-controlled-Y to backend control-target pairs.
    ///
    /// @param controlTargets Flattened backend control-target qubit pairs.
    ////////////////////////////////////////////////////////////
    virtual void XCY(const std::vector<std::uint64_t>& controlTargets);

    ////////////////////////////////////////////////////////////
    /// @brief Applies SWAP to backend qubit pairs.
    ///
    /// @param qubits Flattened backend qubit pairs to swap.
    ////////////////////////////////////////////////////////////
    virtual void SWAP(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies Pauli-Z to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void Z(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies Pauli-X to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void X(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies Pauli-Y to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void Y(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Non-demolition probe of a Pauli observable on the current state.
    ///
    /// Returns the real expectation value @f$\langle P\rangle@f$ of the unsigned Pauli; callers apply the
    /// stored sign. Stabilizer backends return only @c +1, @c -1, or @c 0 because Stim exposes
    /// deterministic/random peek semantics.
    ///
    /// @param pauli Pauli on registered @c QubitCoordinates; its stored sign is ignored.
    /// @return Real Pauli expectation in @f$[-1, 1]@f$.
    ////////////////////////////////////////////////////////////
    virtual double PeekPauliExpectation(const PauliOperator& pauli) const = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Measures backend qubit IDs in the Z basis.
    ///
    /// @param qubits Backend qubit IDs to measure.
    /// @return Measurement outcomes in the same order as @p qubits.
    ////////////////////////////////////////////////////////////
    virtual std::vector<std::int8_t> MZ(const std::vector<std::uint64_t>& qubits) = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Measures backend qubit IDs in the X basis.
    ///
    /// @param qubits Backend qubit IDs to measure.
    /// @return Measurement outcomes in the same order as @p qubits.
    ////////////////////////////////////////////////////////////
    virtual std::vector<std::int8_t> MX(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Measures backend qubit IDs in the Y basis.
    ///
    /// @param qubits Backend qubit IDs to measure.
    /// @return Measurement outcomes in the same order as @p qubits.
    ////////////////////////////////////////////////////////////
    virtual std::vector<std::int8_t> MY(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Resets backend qubit IDs to the +Z eigenstate.
    ///
    /// @param qubits Backend qubit IDs to reset.
    ////////////////////////////////////////////////////////////
    virtual void RZ(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Resets backend qubit IDs to the -Z eigenstate.
    ///
    /// @param qubits Backend qubit IDs to reset.
    ////////////////////////////////////////////////////////////
    virtual void R_Z(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Resets backend qubit IDs to the +X eigenstate.
    ///
    /// @param qubits Backend qubit IDs to reset.
    ////////////////////////////////////////////////////////////
    virtual void RX(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Resets backend qubit IDs to the -X eigenstate.
    ///
    /// @param qubits Backend qubit IDs to reset.
    ////////////////////////////////////////////////////////////
    virtual void R_X(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Resets backend qubit IDs to the +Y eigenstate.
    ///
    /// @param qubits Backend qubit IDs to reset.
    ////////////////////////////////////////////////////////////
    virtual void RY(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Resets backend qubit IDs to the -Y eigenstate.
    ///
    /// @param qubits Backend qubit IDs to reset.
    ////////////////////////////////////////////////////////////
    virtual void R_Y(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies inverse phase S dagger to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void St(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies square-root X to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void SqrtX(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies inverse square-root X to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void SqrtXt(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies V = S-dagger H to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void V(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies W = V squared to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void W(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies VX to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void VX(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies VY to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void VY(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies VZ to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void VZ(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies WX to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void WX(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies WY to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void WY(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies WZ to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void WZ(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HX to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void HX(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HY to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void HY(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HZ to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void HZ(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HV to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void HV(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HVX to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void HVX(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HVY to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void HVY(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HVZ to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void HVZ(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HW to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void HW(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HWX to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void HWX(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HWY to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void HWY(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HWZ to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void HWZ(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies identity to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to leave unchanged.
    ////////////////////////////////////////////////////////////
    virtual void I(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Appends @p additionalQubits zero-initialized backend qubits.
    ///
    /// @param additionalQubits Number of backend qubits to append.
    ////////////////////////////////////////////////////////////
    virtual void AddQubits(std::uint64_t additionalQubits) = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Registers new coordinates and grows the backend register only as far as they exceed its size.
    ///
    /// @param qubits Logical coordinates that should be available in the backend.
    ////////////////////////////////////////////////////////////
    virtual void AddQubits(const QubitSet& qubits);

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Optional per-instance symbolic state; only stabilizer execution enables it.
    ////////////////////////////////////////////////////////////
    std::optional<OutcomeAnalysis> outcomeAnalysis;

    ////////////////////////////////////////////////////////////
    /// @brief Optional borrowed diagnostic sink, null during normal simulation.
    ////////////////////////////////////////////////////////////
    ExecutionRecord* executionRecord = nullptr;

    ////////////////////////////////////////////////////////////
    /// @brief Records prepared instructions and their sampled faults or direct channels.
    ///
    /// Called at evolution boundaries only when recording is active.
    ///
    /// @param circuit Prepared instructions being executed.
    /// @param faults Fixed faults; null selects direct channels when noise is supplied.
    /// @param noise Localized noise model; null marks ideal evolution.
    /// @param firstNoiseCycle Starting index in the localized noisy schedule.
    ////////////////////////////////////////////////////////////
    void RecordExecution(
        const PreparedCircuit& circuit,
        const SampledFaultConfiguration* faults = nullptr,
        const Noise* noise = nullptr,
        std::uint64_t firstNoiseCycle = 0);

    ////////////////////////////////////////////////////////////
    /// @brief Appends readable ideal instructions at the current execution position.
    ///
    /// @param circuit Operation layout to append to the active execution record.
    ////////////////////////////////////////////////////////////
    void RecordExecution(const CircuitLayout& circuit);

    ////////////////////////////////////////////////////////////
    /// @brief Records readable layouts with their sampled faults or direct channels.
    ///
    /// Called before noisy readable-layout evolution when recording is active. Coordinates are recorded as
    /// written, so they need not be registered yet; the record matches the one for the prepared layouts.
    ///
    /// @param layouts Layouts sharing one instruction-cycle clock, visited in order at each cycle.
    /// @param faults Fixed faults; null selects direct channels.
    /// @param noise Localized noise model.
    /// @param firstNoiseCycle Starting index in the localized noisy schedule.
    ////////////////////////////////////////////////////////////
    void RecordExecution(
        std::span<const CircuitLayout> layouts,
        const SampledFaultConfiguration* faults,
        const Noise& noise,
        std::uint64_t firstNoiseCycle);

    ////////////////////////////////////////////////////////////
    /// @brief Records the sampled faults or direct channels scheduled on one side of one cycle.
    ///
    /// @param cycle Execution cycle the noise belongs to.
    /// @param faults Fixed faults; null selects the direct channels scheduled at @p noiseCycle.
    /// @param noise Localized noise model.
    /// @param noiseCycle Index in the localized noisy schedule.
    /// @param after Whether to record the post-cycle slot instead of the pre-cycle slot.
    ////////////////////////////////////////////////////////////
    void RecordCycleNoise(
        std::uint64_t cycle,
        const SampledFaultConfiguration* faults,
        const Noise& noise,
        std::uint64_t noiseCycle,
        bool after);

    ////////////////////////////////////////////////////////////
    /// @brief Prepares borrowed layouts without constructing copies of their cycles.
    ///
    /// @param layouts Layout pointers valid for this synchronous call.
    /// @return Immutable prepared circuit.
    /// @throws std::invalid_argument If a coordinate is unregistered or out of range, or a built-in paired gate has an
    ///         odd target count or an identical target pair.
    ////////////////////////////////////////////////////////////
    std::shared_ptr<const PreparedCircuit> PrepareCircuitLayouts(
        const std::vector<const CircuitLayout*>& layouts) const;

    ////////////////////////////////////////////////////////////
    /// @brief Allocates the backend's prepared circuit container.
    ///
    /// @return Mutable container used only while preparing instructions.
    ////////////////////////////////////////////////////////////
    virtual std::shared_ptr<PreparedCircuit> CreatePreparedCircuit() const;

    ////////////////////////////////////////////////////////////
    /// @brief Adds backend-specific targets for a resolved operation.
    ///
    /// The base implementation stores no additional data.
    ///
    /// @param circuit Container under construction.
    /// @param operation Resolved operation with a unique storage index.
    ////////////////////////////////////////////////////////////
    virtual void PrepareBackendOperation(PreparedCircuit& circuit, const PreparedOperation& operation) const;

    ////////////////////////////////////////////////////////////
    /// @brief Executes a resolved operation through direct or generic dispatch.
    ///
    /// @param circuit Owning prepared circuit.
    /// @param operation Operation to execute.
    /// @param measurements Receives outcomes for the original instruction cycle.
    ////////////////////////////////////////////////////////////
    virtual void ApplyPreparedOperation(
        const PreparedCircuit& circuit,
        const PreparedOperation& operation,
        std::unordered_map<std::uint64_t, std::int8_t>& measurements);

    ////////////////////////////////////////////////////////////
    /// @brief Checks prepared backend, coordinate IDs, and register capacity before execution.
    ///
    /// @param circuit Prepared instructions to validate.
    /// @throws std::invalid_argument If the concrete backend or any required coordinate/ID differs.
    ////////////////////////////////////////////////////////////
    void ValidatePreparedCircuit(const PreparedCircuit& circuit) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the number of interleaved execution cycles.
    ///
    /// @param circuit Prepared instructions.
    /// @return Execution depth.
    ////////////////////////////////////////////////////////////
    static std::size_t PreparedCircuitDepth(const PreparedCircuit& circuit);

    ////////////////////////////////////////////////////////////
    /// @brief Executes one prepared cycle while retaining per-layout measurement handling.
    ///
    /// Records outcomes at the current cycle index without advancing either cycle counter.
    ///
    /// @param circuit Prepared instructions.
    /// @param index Execution cycle index within the prepared circuit.
    ////////////////////////////////////////////////////////////
    void ApplyPreparedCycle(const PreparedCircuit& circuit, std::size_t index);

    ////////////////////////////////////////////////////////////
    /// @brief Resolves built-in nonmeasurement, nonreset operations.
    ///
    /// @param operation Operation label.
    /// @return Gate function, or null for generic dispatch.
    ////////////////////////////////////////////////////////////
    static PreparedGateFunction ResolvePreparedGate(const std::string& operation);

    ////////////////////////////////////////////////////////////
    /// @brief Resolves a 64-bit seed and applies it to a 32-bit Mersenne Twister.
    ///
    /// Both 32-bit halves seed @p engine through @c std::seed_seq. Backends with an
    /// additional random engine can use the returned resolved seed for that engine.
    ///
    /// @param engine Random engine to reseed.
    /// @param requestedSeed Explicit seed, or no value to obtain fresh entropy.
    /// @return Resolved 64-bit seed.
    ////////////////////////////////////////////////////////////
    static std::uint64_t ReseedRandomEngine(
        std::mt19937& engine,
        std::optional<std::uint64_t> requestedSeed = std::nullopt);

    ////////////////////////////////////////////////////////////
    /// @struct MeasurementControl
    /// @brief Backend-independent decision prepared for one pending measurement.
    ////////////////////////////////////////////////////////////
    struct MeasurementControl {
        ////////////////////////////////////////////////////////////
        /// @brief Requested eigenvalue, or no value when this measurement should be sampled.
        ////////////////////////////////////////////////////////////
        std::optional<std::int8_t> forcedMeasurementEigenvalue;

        ////////////////////////////////////////////////////////////
        /// @brief Whether the measurement is internal to a reset operation.
        ////////////////////////////////////////////////////////////
        bool resetMeasurement = false;

        ////////////////////////////////////////////////////////////
        /// @brief Random-branch index, present only while a session is active.
        ////////////////////////////////////////////////////////////
        std::optional<std::size_t> branchDecisionIndex;
    };

    ////////////////////////////////////////////////////////////
    /// @brief Whether a conditioned-measurement or postselection session is active.
    ///
    /// @return True while reset operations must expose their internal measurement branches.
    ////////////////////////////////////////////////////////////
    bool ConditionedMeasurementsActive() const;

    ////////////////////////////////////////////////////////////
    /// @brief Validates probabilities and prepares the optional requested outcome.
    ///
    /// @param plusProbability Probability of the +1 Pauli eigenvalue.
    /// @param minusProbability Probability of the -1 Pauli eigenvalue.
    /// @param qubitID Backend qubit ID being measured.
    /// @return Control information for the backend measurement primitive.
    /// @throws std::runtime_error If either probability is non-finite or outside [0, 1], or their sum is not one,
    ///         allowing MEASUREMENT_PROBABILITY_TOLERANCE of roundoff.
    ////////////////////////////////////////////////////////////
    MeasurementControl PrepareMeasurement(double plusProbability, double minusProbability, std::uint64_t qubitID);

    ////////////////////////////////////////////////////////////
    /// @brief Records a completed measurement and returns its FaultSim sign encoding.
    ///
    /// @param control Control information returned by @c PrepareMeasurement.
    /// @param measurementEigenvalue Eigenvalue selected by the backend, either +1 or -1.
    /// @param plusProbability Probability of the +1 eigenvalue before collapse.
    /// @param minusProbability Probability of the -1 eigenvalue before collapse.
    /// @param target Numeric measured qubit ID, resolved only when diagnostics are active.
    /// @param basis Measured Pauli basis for diagnostic labelling.
    /// @return @c +/-1 for deterministic results or @c +/-2 for random results.
    /// @throws std::invalid_argument If @p measurementEigenvalue is neither +1 nor -1.
    /// @throws std::logic_error If the backend selected an eigenvalue other than the one @p control requested.
    ////////////////////////////////////////////////////////////
    std::int8_t CompleteMeasurement(
        const MeasurementControl& control,
        std::int8_t measurementEigenvalue,
        double plusProbability,
        double minusProbability,
        std::uint64_t target,
        char basis = 'Z');

    ////////////////////////////////////////////////////////////
    /// @brief Roundoff tolerance used when validating backend measurement probabilities.
    ////////////////////////////////////////////////////////////
    static constexpr double MEASUREMENT_PROBABILITY_TOLERANCE = 1e-10;

    ////////////////////////////////////////////////////////////
    /// @brief Machine-scale cutoff separating numerical residue from an available branch.
    ////////////////////////////////////////////////////////////
    static constexpr double MEASUREMENT_BRANCH_TOLERANCE = 64.0 * std::numeric_limits<double>::epsilon();

    ////////////////////////////////////////////////////////////
    /// @brief Resolves a coordinate to a backend qubit ID, registering it if needed.
    ///
    /// A new coordinate that does not fit grows the register by exactly the missing qubit.
    ///
    /// @param qubit Logical coordinate to resolve.
    /// @return Backend qubit ID assigned to @p qubit.
    ////////////////////////////////////////////////////////////
    virtual std::uint64_t GetQubitID(const QubitCoordinates& qubit);

    ////////////////////////////////////////////////////////////
    /// @brief Maps lattice coordinates to backend qubit IDs.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<QubitCoordinates, std::uint64_t, ProjectHash<QubitCoordinates>> qubitCoordinateToID;

    ////////////////////////////////////////////////////////////
    /// @brief Maps backend qubit IDs back to lattice coordinates.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<std::uint64_t, QubitCoordinates> qubitIDToCoordinate;

    ////////////////////////////////////////////////////////////
    /// @brief Measurement outcomes recorded per cycle and qubit coordinate.
    ////////////////////////////////////////////////////////////
    std::map<std::uint64_t, QubitOutcomes> measurementRegister;

    ////////////////////////////////////////////////////////////
    /// @brief Current instruction-cycle index.
    ////////////////////////////////////////////////////////////
    std::uint64_t cycleIndex = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Current noisy instruction-cycle index.
    ////////////////////////////////////////////////////////////
    std::uint64_t noisyCycleIndex = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Whether a conditioned-measurement session is active.
    ////////////////////////////////////////////////////////////
    bool conditionedMeasurementsActive = false;

    ////////////////////////////////////////////////////////////
    /// @brief Whether selective postselection is active.
    ////////////////////////////////////////////////////////////
    bool postselectedMeasurementsActive = false;

    ////////////////////////////////////////////////////////////
    /// @brief Required non-reset outcomes keyed by circuit qubit coordinates.
    ////////////////////////////////////////////////////////////
    QubitOutcomes postselectedMeasurementEigenvalues;

    ////////////////////////////////////////////////////////////
    /// @brief Product of selected outcome probabilities in the active session.
    ////////////////////////////////////////////////////////////
    double postselectedMeasurementProbability = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Requested outcomes consumed by successive random measurements.
    ////////////////////////////////////////////////////////////
    std::vector<std::int8_t> conditionedMeasurementOutcomes;

    ////////////////////////////////////////////////////////////
    /// @brief Next random-branch request index in the active session.
    ////////////////////////////////////////////////////////////
    std::size_t conditionedMeasurementIndex = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Measurement statistics recorded during the active session.
    ////////////////////////////////////////////////////////////
    std::vector<MeasurementResult> conditionedMeasurementResults;

    ////////////////////////////////////////////////////////////
    /// @brief Nesting depth of reset operations implemented through measurement and feedback.
    ////////////////////////////////////////////////////////////
    std::size_t resetMeasurementDepth = 0;
};

////////////////////////////////////////////////////////////
/// @brief Whether any physical target occurs more than once in an ordered batch.
///
/// Small batches avoid allocation; larger batches use a linear-time hash lookup.
///
/// @param targets Flattened physical target indices in batch order.
/// @return True when a target occurs more than once.
////////////////////////////////////////////////////////////
bool HasRepeatedOperationTargets(const std::vector<std::uint64_t>& targets);

////////////////////////////////////////////////////////////
/// @brief Validates complete, non-self pairs before execution; different pairs may overlap.
///
/// @param targets Flattened pairs of physical target indices to validate.
/// @throws std::invalid_argument If a pair is incomplete or uses the same target twice.
////////////////////////////////////////////////////////////
void ValidateOperationPairs(const std::vector<std::uint64_t>& targets);

////////////////////////////////////////////////////////////
/// @brief Runs complete one- or two-qubit occurrences in order when their supports overlap.
///
/// Returns false without executing disjoint batches, leaving their existing fast path intact.
///
/// @tparam Apply Callable taking one occurrence's targets as a @c std::vector<std::uint64_t>.
/// @param targets Ordered physical targets, grouped into consecutive occurrences.
/// @param width One for single-qubit operations or two for paired operations.
/// @param apply Callback applying all primitives of one complete occurrence.
/// @return Whether the overlapping batch was executed.
/// @throws std::invalid_argument If @p width is neither one nor two, or, for width two, a pair is incomplete or uses
///         the same target twice.
////////////////////////////////////////////////////////////
template <typename Apply>
bool ApplySequentiallyIfOverlapping(const std::vector<std::uint64_t>& targets, std::size_t width, Apply apply) {
  if (width == 2) {
    ValidateOperationPairs(targets);
  } else if (width != 1) {
    throw std::invalid_argument("Unsupported operation batch width.");
  }
  if (!HasRepeatedOperationTargets(targets)) {
    return false;
  }
  for (std::size_t i = 0; i < targets.size(); i += width) {
    apply(std::vector<std::uint64_t>(targets.begin() + i, targets.begin() + i + width));
  }
  return true;
}

#endif  // SIMULATOR_BASE_HPP
