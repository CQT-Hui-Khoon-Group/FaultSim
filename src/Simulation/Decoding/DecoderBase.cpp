////////////////////////////////////////////////////////////
/// @file DecoderBase.cpp
/// @brief Shared decoder-base hooks and cache-key helper implementations.
///
/// Implements the default no-op decoder weight refresh and common helper
/// routines used by graph-based decoder caches and fault-outcome handling.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/DecoderBase.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Operations.hpp>

#include <sstream>

void DecoderBase::RefreshDecoderWeights(const Noise& noise) {
  (void)noise;
}

std::string DecoderCircuitLocationKey(const CircuitLocation& circuitLocation) {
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

std::string DecoderFaultEventKey(const CircuitLocation& circuitLocation, const std::string& operationLabel) {
  return DecoderCircuitLocationKey(circuitLocation) + "|" + operationLabel;
}

int DecoderFaultChannelArity(const Noise& noise, const CircuitLocation& circuitLocation) {
  if (circuitLocation.qubits.size() == 2 && noise.UseTwoQubitChannels() &&
      TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
    return 2;
  }
  return 1;
}

bool DecoderIsSyntheticBoundaryOutcome(const FaultOutcome& outcome) {
  return outcome.probability > 0.0 && outcome.probability <= 1e-12 && outcome.detectors.size() == 1 &&
      outcome.observables.empty();
}

std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> DecoderBase::DecodeWithDiagnostics(
    const std::vector<Detector>& defects,
    DecoderDiagnostic& diagnostic) {
  diagnostic = {};
  diagnostic.detectors = defects;
  diagnostic.flips.resize(defects.size());
  std::iota(diagnostic.flips.begin(), diagnostic.flips.end(), std::uint64_t{0});
  const auto corrections = Decode(defects);
  diagnostic.predictedFlips.insert(corrections.begin(), corrections.end());
  return corrections;
}
