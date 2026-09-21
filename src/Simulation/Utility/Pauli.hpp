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
////////////////////////////////////////////////////////////
PauliOperator MultiplyPauliOperators(const PauliOperator& pauli1, const PauliOperator& pauli2);

////////////////////////////////////////////////////////////
/// @brief Uniformly samples stabilizers from a pool without replacement.
///
/// Samples pool indices, not distinct operator values, and performs no independence check.
///
/// @param stabilizers Pool of Pauli operators to draw from.
/// @param count Number of stabilizers to pick.
/// @param rng Random engine for reproducible draws.
/// @return Selected stabilizers.
/// @throws std::invalid_argument If count exceeds the pool size.
////////////////////////////////////////////////////////////
std::vector<PauliOperator> PickRandomStabilizers(
    const std::vector<PauliOperator>& stabilizers,
    std::size_t count,
    std::mt19937& rng);

#endif  // PAULI_HPP
