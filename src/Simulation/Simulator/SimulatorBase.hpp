////////////////////////////////////////////////////////////
/// @file SimulatorBase.hpp
/// @brief Shared simulator API and Clifford gate composition logic.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef SIMULATOR_BASE_HPP
#define SIMULATOR_BASE_HPP

#include <Simulation/Utility/Utility.hpp>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

class Noise;

////////////////////////////////////////////////////////////
/// @class SimulatorBase
/// @brief Canonical simulator interface shared by all simulation backends.
///
/// Provides common coordinate bookkeeping, instruction-cycle evolution, gate dispatch,
/// and Clifford gate compositions. Backend-specific primitives remain pure virtual.
////////////////////////////////////////////////////////////
class SimulatorBase {
  public:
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
    virtual const std::map<std::uint64_t, std::unordered_map<QubitCoordinates, std::int8_t>>& GetMeasurementRegister() const;

    ////////////////////////////////////////////////////////////
    /// @brief Evolves under parallel instruction cycles without backend-specific noise.
    ///
    /// @param instructionCycleCircuits Ordered logical instruction-cycle layouts to apply.
    ////////////////////////////////////////////////////////////
    virtual void Evolve(const std::vector<CircuitLayout>& instructionCycleCircuits);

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
    /// @brief Applies CNOT/CX to backend control-target pairs.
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
    /// Returns the real expectation value @f$\langle P\rangle@f$. Stabilizer backends still
    /// return @c +1, @c -1, or @c 0 because Stim exposes deterministic/random peek semantics.
    ///
    /// @param pauli Signed Pauli on registered @c QubitCoordinates.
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
    /// @brief Applies the V Clifford to backend qubit IDs.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    virtual void V(const std::vector<std::uint64_t>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies the W Clifford to backend qubit IDs.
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
    /// @brief Grows the backend register by a backend-specific count.
    ///
    /// @param additionalQubits Number of backend qubits to append.
    ////////////////////////////////////////////////////////////
    virtual void AddQubits(std::uint64_t additionalQubits) = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Registers qubit coordinates and grows the backend as needed.
    ///
    /// @param qubits Logical coordinates that should be available in the backend.
    ////////////////////////////////////////////////////////////
    virtual void AddQubits(const std::unordered_set<QubitCoordinates>& qubits);

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Resolves a coordinate to a backend qubit ID, registering it if needed.
    ///
    /// @param qubit Logical coordinate to resolve.
    /// @return Backend qubit ID assigned to @p qubit.
    ////////////////////////////////////////////////////////////
    virtual std::uint64_t GetQubitID(const QubitCoordinates& qubit);

    ////////////////////////////////////////////////////////////
    /// @brief Maps lattice coordinates to backend qubit IDs.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<QubitCoordinates, std::uint64_t> qubitCoordinateToID;

    ////////////////////////////////////////////////////////////
    /// @brief Maps backend qubit IDs back to lattice coordinates.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<std::uint64_t, QubitCoordinates> qubitIDToCoordinate;

    ////////////////////////////////////////////////////////////
    /// @brief Measurement outcomes recorded per cycle and qubit coordinate.
    ////////////////////////////////////////////////////////////
    std::map<std::uint64_t, std::unordered_map<QubitCoordinates, std::int8_t>> measurementRegister;

    ////////////////////////////////////////////////////////////
    /// @brief Current instruction-cycle index.
    ////////////////////////////////////////////////////////////
    std::uint64_t cycleIndex = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Current noisy instruction-cycle index.
    ////////////////////////////////////////////////////////////
    std::uint64_t noisyCycleIndex = 0;
};

#endif // SIMULATOR_BASE_HPP
