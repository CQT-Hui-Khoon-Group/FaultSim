////////////////////////////////////////////////////////////
/// @file Pauli.hpp
/// @brief Pauli operator algebra and stabilizer sampling helpers.
///
/// Provides phase-aware Pauli multiplication and random stabilizer selection.
/// The shared sign and coordinate conventions keep products and sampled checks
/// consistent with encoding initialization and logical-observable evaluation.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef PAULI_HPP
#define PAULI_HPP

#include <Simulation/Utility/Types.hpp>

#include <cstddef>
#include <random>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Multiplies two Pauli operators and returns the result.
///
/// The signed result is valid for commuting Hermitian Pauli products. The representation
/// has no imaginary phase, so callers must not use this helper to retain the full phase
/// of an anticommuting product; commutation is not checked here.
///
/// @param pauli1 The first Pauli operator.
/// @param pauli2 The second Pauli operator.
/// @return The resulting Pauli operator.
/// @throws std::runtime_error If a qubit both operators act on holds a pair of characters that is not a Pauli product.
////////////////////////////////////////////////////////////
PauliOperator MultiplyPauliOperators(const PauliOperator& pauli1, const PauliOperator& pauli2);

////////////////////////////////////////////////////////////
/// @brief Uniformly samples stabilizers from a pool without replacement.
///
/// Samples pool indices, allowing repeated operator values; independence is unchecked. Runs the first @p count
/// steps of a forward Fisher-Yates shuffle of the pool indices, each step drawing with DrawIndex(), so the same
/// engine state gives the same selection, in the same order, with every standard library.
///
/// @param stabilizers Pool of Pauli operators to draw from.
/// @param count Number of stabilizers to pick.
/// @param engine Engine to draw from; advanced by @p count DrawIndex() calls.
/// @return Selected stabilizers, in draw order.
/// @throws std::invalid_argument If count exceeds the pool size.
////////////////////////////////////////////////////////////
std::vector<PauliOperator> PickRandomStabilizers(
    const std::vector<PauliOperator>& stabilizers,
    std::size_t count,
    std::mt19937_64& engine);

#endif  // PAULI_HPP
