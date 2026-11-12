////////////////////////////////////////////////////////////
/// @file Pauli.cpp
/// @brief Pauli operator algebra and stabilizer sampling helpers.
///
/// Provides phase-aware Pauli multiplication and random stabilizer selection.
/// The shared sign and coordinate conventions keep products and sampled checks
/// consistent with encoding initialization and logical-observable evaluation.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Pauli.hpp"

#include <Simulation/Utility/Numeric.hpp>

#include <algorithm>
#include <map>
#include <numeric>
#include <stdexcept>
#include <utility>

PauliOperator MultiplyPauliOperators(const PauliOperator& pauli1, const PauliOperator& pauli2) {
  auto MultiplySinglePauli = [](char a, char b) -> std::pair<char, int> {
    if (a == b) {
      return {'I', 0};
    }
    if (a == 'X' && b == 'Y') {
      return {'Z', 1};  // +i
    }
    if (a == 'Y' && b == 'X') {
      return {'Z', 3};  // -i
    }
    if (a == 'Y' && b == 'Z') {
      return {'X', 1};  // +i
    }
    if (a == 'Z' && b == 'Y') {
      return {'X', 3};  // -i
    }
    if (a == 'Z' && b == 'X') {
      return {'Y', 1};  // +i
    }
    if (a == 'X' && b == 'Z') {
      return {'Y', 3};  // -i
    }
    if (a == 'I') {
      return {b, 0};  // +1
    }
    if (b == 'I') {
      return {a, 0};  // +1
    }
    throw std::runtime_error("Invalid Pauli character");
  };

  std::map<QubitCoordinates, char> resultMap = pauli1.second;
  bool resultSign = (pauli1.first ^ pauli2.first);

  int phaseSign = 0;
  for (const auto& [qubit, pauli2] : pauli2.second) {
    if (!resultMap.contains(qubit)) {
      resultMap[qubit] = pauli2;
    } else {
      char pauli1 = resultMap.at(qubit);
      auto [pauliProduct, phaseFactor] = MultiplySinglePauli(pauli1, pauli2);

      phaseSign += phaseFactor;
      phaseSign %= 4;

      if (pauliProduct == 'I') {
        resultMap.erase(qubit);
      } else {
        resultMap[qubit] = pauliProduct;
      }
    }
  }
  resultSign ^= (phaseSign / 2 == 1);

  return {resultSign, resultMap};
}

std::vector<PauliOperator> PickRandomStabilizers(
    const std::vector<PauliOperator>& stabilizers,
    std::size_t count,
    std::mt19937_64& engine) {
  if (count == 0) {
    return {};
  }
  if (count > stabilizers.size()) {
    throw std::invalid_argument("PickRandomStabilizers: count exceeds stabilizer pool size");
  }
  std::vector<std::size_t> indices(stabilizers.size());
  std::iota(indices.begin(), indices.end(), std::size_t{0});
  std::vector<PauliOperator> pickedStabilizers;
  pickedStabilizers.reserve(count);
  // Portable Fisher-Yates steps; std::shuffle's algorithm differs between standard libraries.
  for (std::size_t position = 0; position < count; ++position) {
    std::swap(indices[position], indices[position + DrawIndex(engine, indices.size() - position)]);
    pickedStabilizers.push_back(stabilizers[indices[position]]);
  }
  return pickedStabilizers;
}
