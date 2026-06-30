////////////////////////////////////////////////////////////
/// @file DecoderBase.cpp
/// @brief Shared decoder-base hooks and cache-key helper implementations.
///
/// Implements the default no-op decoder weight refresh and common helper
/// routines used by graph-based decoder caches and fault-outcome handling.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/DecoderBase.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Operations.hpp>

#include <sstream>

void DecoderBase::RefreshDecoderWeights(
    const Noise& noise) {
  (void)noise;
}

std::string DecoderCircuitLocationKey(
    const CircuitLocation& circuitLocation) {
  std::ostringstream key;
  key << circuitLocation.cycleIndex << '|' << circuitLocation.operationType << '|';
  for (const QubitCoordinates& qubit : circuitLocation.qubits) {
    key << '(';
    for (const std::uint16_t coordinate : qubit) {
      key << coordinate << ',';
    }
    key << ')';
  }
  return key.str();
}

std::string DecoderFaultEventKey(
    const CircuitLocation& circuitLocation,
    const std::string& operationLabel) {
  return DecoderCircuitLocationKey(circuitLocation) + "|" + operationLabel;
}

int DecoderFaultChannelArity(
    const Noise& noise,
    const CircuitLocation& circuitLocation) {
  if (circuitLocation.qubits.size() == 2 &&
      noise.UseTwoQubitChannels() &&
      TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
    return 2;
  }
  return 1;
}

bool DecoderIsSyntheticBoundaryOutcome(
    const FaultOutcome& outcome) {
  return outcome.probability > 0.0 &&
      outcome.probability <= 1e-12 &&
      outcome.detectors.size() == 1 &&
      outcome.observables.empty();
}
