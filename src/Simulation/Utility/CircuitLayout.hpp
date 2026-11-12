////////////////////////////////////////////////////////////
/// @file CircuitLayout.hpp
/// @brief Circuit layout transformation and inspection helpers.
///
/// Transforms and inspects the shared cycle/operation/target representation.
/// Helpers shift coordinates, compose or invert layouts, and expand circuit
/// structure for simulation, localization and visualization.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CIRCUIT_LAYOUT_HPP
#define CIRCUIT_LAYOUT_HPP

#include <Simulation/Utility/Types.hpp>

#include <cstdint>
#include <set>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Rejects repeated targets within a circuit cycle.
///
/// @param cycle Parallel operations whose target sets must be disjoint.
/// @param cycleIndex Cycle index included in error messages.
/// @throws std::invalid_argument If targets overlap or a two-qubit batch has an odd target count.
////////////////////////////////////////////////////////////
void ValidateDisjointTargets(const InstructionCycle& cycle, std::uint64_t cycleIndex);

////////////////////////////////////////////////////////////
/// @brief Validates target disjointness across simultaneous encoded subcircuits.
///
/// @param circuit Encoded subcircuits grouped by logical cycle.
/// @throws std::invalid_argument If a physical cycle has conflicting or malformed targets.
////////////////////////////////////////////////////////////
void ValidateDisjointTargets(const std::vector<std::vector<CircuitLayout>>& circuit);

////////////////////////////////////////////////////////////
/// @brief Constructs the inverse circuit layout.
///
/// Reverses cycle order and substitutes registered inverse gate labels. Operations
/// within a cycle must have disjoint support; their target order is not reversed.
///
/// @param circuitLayout The circuit layout to invert.
/// @return Inverse circuit layout.
/// @throws std::invalid_argument If an operation has no registered Clifford inverse.
////////////////////////////////////////////////////////////
CircuitLayout ConstructInverseCircuit(const CircuitLayout& circuitLayout);

////////////////////////////////////////////////////////////
/// @brief Expands a supported Clifford label into primitive execution-order cycles.
///
/// Compound Clifford labels are product names, while @c CircuitLayout cycles execute in time order.
/// For example, @c HX represents @f$H X@f$ but expands to execution cycles @c X then @c H,
/// matching @c SimulatorBase::HX.
///
/// @param operation Clifford operation label.
/// @param qubits Logical qubits targeted by the operation.
/// @return Primitive Clifford execution layout using @c X/Y/Z/H/S/St/CNOT.
/// @throws std::invalid_argument If @p operation is not a supported Clifford label, or a two-qubit label has an
///         odd number of @p qubits.
////////////////////////////////////////////////////////////
CircuitLayout ExpandCliffordOperationToPrimitiveExecutionLayout(
    const std::string& operation,
    const std::vector<QubitCoordinates>& qubits);

////////////////////////////////////////////////////////////
/// @brief Expands a Clifford circuit into primitive execution-order cycles.
///
/// Serializes each operation entry's expansion within a cycle in operation-token
/// order; same-cycle supports must be disjoint. This does
/// not preserve the original parallel depth or timing of idle locations.
///
/// @param circuitLayout Circuit containing supported Clifford operations.
/// @return Primitive Clifford execution layout.
////////////////////////////////////////////////////////////
CircuitLayout ExpandCliffordCircuitToPrimitiveExecutionLayout(const CircuitLayout& circuitLayout);

////////////////////////////////////////////////////////////
/// @brief Counts leading cycles that are uniform reset operations on the full register.
///
/// A matching cycle contains one reset label and exactly orderedQubits in the same
/// order. Mixed reset bases within a cycle do not match.
///
/// @param layout Logical layout.
/// @param orderedQubits Logical register ordering.
/// @return Number of leading reset-style cycles matching the register.
////////////////////////////////////////////////////////////
std::size_t CountLeadingRegisterWidePauliResets(
    const CircuitLayout& layout,
    const std::vector<QubitCoordinates>& orderedQubits);

////////////////////////////////////////////////////////////
/// @brief Constructs an interleaved circuit from multiple circuits.
///
/// Appends targets sharing a label at each cycle; does not check overlapping supports.
///
/// @param circuits The circuits to interleave by cycle index.
/// @return The interleaved circuit.
////////////////////////////////////////////////////////////
CircuitLayout ConstructInterleavedCircuit(const std::vector<CircuitLayout>& circuits);

////////////////////////////////////////////////////////////
/// @brief Extracts all unique qubit coordinates from a circuit layout.
///
/// @param circuitLayout The circuit layout to inspect.
/// @return Unique qubit coordinates present in the circuit.
////////////////////////////////////////////////////////////
std::set<QubitCoordinates> GetQubitCoordinates(const CircuitLayout& circuitLayout);

////////////////////////////////////////////////////////////
/// @brief Counts circuit gates, optionally including explicit and implicit idle slots.
///
/// By default, each nonidentity one-qubit target and each two-qubit target pair counts once.
/// When @p includeIdleQubits is true, each circuit qubit not used by a nonidentity operation in
/// a cycle contributes one additional idle gate for that cycle.
/// Register support is inferred from the layout. Labels in TWO_QUBIT_OPERATIONS
/// count per pair; every other nonempty, nonidentity label counts per target.
///
/// @param circuitLayout Circuit layout to inspect.
/// @param includeIdleQubits Whether to count inactive qubits in every cycle.
/// @return Number of active gates and, when requested, idle-qubit slots.
/// @throws std::invalid_argument If a two-qubit operation has an odd target count.
////////////////////////////////////////////////////////////
std::size_t CountCircuitGates(const CircuitLayout& circuitLayout, bool includeIdleQubits = false);

////////////////////////////////////////////////////////////
/// @brief Splits a circuit layout into equal gate-count or cycle-count subcircuits.
///
/// In gate-count mode, for @c s gates and @c t subcircuits, the first @c s%t subcircuits receive
/// @c floor(s/t)+1 gates and the remainder receive @c floor(s/t). Cycles remain chronological, but
/// a boundary may divide a parallel cycle. Operations within a cycle are processed deterministically
/// by operation name and stored target order.
/// Gate-count mode discards explicit identities and cycles with no active gates.
/// Depth mode preserves them. Always returns t layouts, including empty chunks
/// when t exceeds the number of gates or cycles.
///
/// @param circuitLayout The circuit layout to split.
/// @param numSubcircuits The number of subcircuits to create.
/// @param splitByDepth If true, preserves whole cycles and balances by depth. Otherwise, balances
///        exactly by nonidentity gate count and allows a boundary to divide a parallel cycle.
/// @return Subcircuit layouts.
/// @throws std::invalid_argument If @p numSubcircuits is zero, or a two-qubit operation has an odd
///         target count in gate-count mode.
/// @throws std::logic_error If gate-count mode assigns more gates than the computed subcircuit sizes hold.
////////////////////////////////////////////////////////////
std::vector<CircuitLayout> SplitCircuitIntoSubcircuits(
    const CircuitLayout& circuitLayout,
    std::size_t numSubcircuits,
    bool splitByDepth = false);

////////////////////////////////////////////////////////////
/// @brief Returns a new circuit layout with a value appended to all qubit coordinates.
///
/// @param circuitLayout The circuit layout to read.
/// @param value The value to append to all qubit coordinates.
/// @return A new circuit layout with remapped coordinates.
////////////////////////////////////////////////////////////
CircuitLayout AppendQubitCoordinate(const CircuitLayout& circuitLayout, std::uint16_t value);

#endif  // CIRCUIT_LAYOUT_HPP
