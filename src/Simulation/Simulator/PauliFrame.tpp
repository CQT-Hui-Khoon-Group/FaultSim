////////////////////////////////////////////////////////////
/// @file PauliFrame.tpp
/// @brief Template implementations for `PauliFrame` member functions.
///
/// This file contains the templated overload of `AddQubits` for containers
/// parameterized by `QubitCoordinates` followed by type arguments. It is included at the end of
/// `PauliFrame.hpp` to ensure templates are visible to translation units.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

template <template <class...> class Container, class... Args>
void PauliFrame::AddQubits(
    const Container<QubitCoordinates, Args...>& qubits) {
  std::uint64_t additionalQubits = 0;
  for (const auto& qubit : qubits) {
    if (!qubitCoordinateToID.contains(qubit)) {
      const std::uint64_t id = qubitCoordinateToID.size();
      qubitCoordinateToID[qubit] = id;
      qubitIDToCoordinate[id] = qubit;
      additionalQubits++;
    }
  }
  AddQubits(additionalQubits);
}

