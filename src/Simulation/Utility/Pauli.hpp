////////////////////////////////////////////////////////////
/// @file Pauli.hpp
/// @brief Pauli operator algebra and stabilizer sampling helpers.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef PAULI_HPP
#define PAULI_HPP

#include <Simulation/Utility/Types.hpp>

#include <random>
#include <vector>

////////////////////////////////////////////
/// @brief Multiplies two Pauli operators and returns the result.
///
/// @param pauli1 The first Pauli operator.
/// @param pauli2 The second Pauli operator.
/// @return The resulting Pauli operator.
////////////////////////////////////////////
PauliOperator MultiplyPauliOperators(
    const PauliOperator& pauli1,
    const PauliOperator& pauli2);

////////////////////////////////////////////////////////////
/// @brief Uniformly samples stabilizers from a pool without replacement.
///
/// @param stabilizers Pool of Pauli operators to draw from.
/// @param count Number of stabilizers to pick.
/// @param rng Random engine for reproducible draws.
/// @return Selected stabilizers.
////////////////////////////////////////////////////////////
std::vector<PauliOperator> PickRandomStabilizers(
    const std::vector<PauliOperator>& stabilizers,
    std::size_t count,
    std::mt19937& rng);

#endif  // PAULI_HPP
