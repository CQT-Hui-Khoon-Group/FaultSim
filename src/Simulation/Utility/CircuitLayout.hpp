////////////////////////////////////////////////////////////
/// @file CircuitLayout.hpp
/// @brief Circuit layout transformation and inspection helpers.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CIRCUIT_LAYOUT_HPP
#define CIRCUIT_LAYOUT_HPP

#include <Simulation/Utility/Types.hpp>

#include <cstdint>
#include <set>
#include <vector>

////////////////////////////////////////////
/// @brief Constructs the inverse circuit layout.
///
/// @param circuitLayout The circuit layout to invert.
/// @return Inverse circuit layout.
////////////////////////////////////////////
CircuitLayout ConstructInverseCircuit(const CircuitLayout& circuitLayout);

////////////////////////////////////////////
/// @brief Expands a supported Clifford label into primitive execution-order cycles.
///
/// Compound Clifford labels are product names, while @c CircuitLayout cycles execute in time order.
/// For example, @c HX represents @f$H X@f$ but expands to execution cycles @c X then @c H,
/// matching @c SimulatorBase::HX.
///
/// @param operation Clifford operation label.
/// @param qubits Logical qubits targeted by the operation.
/// @return Primitive Clifford execution layout using @c X/Y/Z/H/S/St/CNOT.
////////////////////////////////////////////
CircuitLayout ExpandCliffordOperationToPrimitiveExecutionLayout(
    const std::string& operation,
    const std::vector<QubitCoordinates>& qubits);

////////////////////////////////////////////
/// @brief Expands a Clifford circuit into primitive execution-order cycles.
///
/// @param circuitLayout Circuit containing supported Clifford operations.
/// @return Primitive Clifford execution layout.
////////////////////////////////////////////
CircuitLayout ExpandCliffordCircuitToPrimitiveExecutionLayout(
    const CircuitLayout& circuitLayout);

////////////////////////////////////////////////////////////
/// @brief Count leading cycles that are uniform reset operations on the full register.
///
/// @param layout Logical layout.
/// @param orderedQubits Logical register ordering.
/// @return Number of leading reset-style cycles matching the register.
////////////////////////////////////////////////////////////
std::size_t CountLeadingRegisterWidePauliResets(
    const CircuitLayout& layout,
    const std::vector<QubitCoordinates>& orderedQubits);

////////////////////////////////////////////////////////////
/// @brief Construct an interleaved circuit from multiple circuits.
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
/// @brief Splits a circuit layout into approximately equal subcircuits.
///
/// @param circuitLayout The circuit layout to split.
/// @param numSubcircuits The number of subcircuits to create.
/// @param splitByDepth If true, split by depth instead of non-identity operation count.
/// @return Subcircuit layouts.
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
CircuitLayout AppendQubitCoordinate(
    const CircuitLayout& circuitLayout,
    std::uint16_t value);

#endif  // CIRCUIT_LAYOUT_HPP
