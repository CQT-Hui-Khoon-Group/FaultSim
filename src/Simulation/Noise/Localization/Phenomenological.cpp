////////////////////////////////////////////////////////////
/// @file Phenomenological.cpp
/// @brief Implementation of the Phenomenological class for noise localization in a phenomenological error model.
///
/// This file contains the implementation of the Phenomenological class methods,
/// which implements the Phenomenological localization strategy where noise
/// is applied at the measurement level in each round of error correction.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Phenomenological.hpp"

#include <Simulation/Noise/Noise.hpp>

Phenomenological::Phenomenological(
    const std::string& localizationArgs)
    : LocalizationBase(ConstructParameterizedIdentifier("Phenomenological", NormalizeArgumentFormat(localizationArgs))) {
  requiresFaultTolerance = true;

  const std::string normalizedArgs = NormalizeArgumentFormat(localizationArgs);
  const auto [useTwoQubitChannelsFlag, singleQubitMultiplier, twoQubitMultiplier] = ParseTwoQubitChannelArguments(normalizedArgs);
  useTwoQubitChannels = useTwoQubitChannelsFlag;
  singleQubitPhysicalMetricMultiplier = singleQubitMultiplier;
  twoQubitPhysicalMetricMultiplier = twoQubitMultiplier;
}

std::string Phenomenological::NormalizeArgumentFormat(const std::string& localizationArgs) {
  return NormalizeTwoQubitChannelArgumentFormat(localizationArgs);
}

void Phenomenological::Initialize(
    const Encoding& encoding,
    const Noise& noise) {
  encodedLocalizedInfo.clear();
  encodedLocalizedMultipliers.clear();
  encodedLocalizedFaultProbabilities.clear();

  if (noise.GetChannelCount() != 1) {
    throw std::invalid_argument(
        "Phenomenological::Initialize: built-in localization requires exactly one configured channel; use LocalizationFile for heterogeneous channel assignment.");
  }
  constexpr uint8_t channelIndex = 0;

  const auto& encodedCircuit = encoding().GetEncodedCircuit();
  if (encodedCircuit.empty()) {
    throw std::runtime_error("Phenomenological::Initialize: encoded circuit is empty.");
  }
  std::uint64_t encodedCycleOffset = 0;

  std::unordered_set<QubitCoordinates> allEncodedQubits = {};
  for (const auto& encodedInstructionCycle : encodedCircuit) {
    for (const auto& encodedSubcircuit : encodedInstructionCycle) {
      auto qubits = GetQubitCoordinates(encodedSubcircuit);
      allEncodedQubits.insert(qubits.begin(), qubits.end());
    }
  }

  for (const auto& encodedInstructionCycle : encodedCircuit) {
    std::unordered_set<QubitCoordinates> measuredQubits;
    for (const auto& encodedSubcircuit : encodedInstructionCycle) {
      for (const auto& instructionCycle : encodedSubcircuit) {
        for (const auto& [operation, qubits] : instructionCycle) {
          for (const auto& qubit : qubits) {
            if (!operation.empty() && operation[0] == 'M') {
              measuredQubits.insert(qubit);
            }
          }
        }
      }
    }

    std::size_t maxSubcircuitDepth = 0;
    for (const auto& encodedSubcircuit : encodedInstructionCycle) {
      maxSubcircuitDepth = std::max(maxSubcircuitDepth, encodedSubcircuit.size());
    }

    for (std::size_t cycle = 0; cycle < maxSubcircuitDepth; cycle++) {
      std::unordered_set<QubitCoordinates> idleQubits = allEncodedQubits;

      for (const auto& encodedSubcircuit : encodedInstructionCycle) {
        if (cycle >= encodedSubcircuit.size()) {
          continue;
        }

        // Skip this subcircuit cycle unless it is cycle zero or contains a
        // non-reset operation on a qubit measured somewhere in the segment.
        bool skipCycle = true;
        if (cycle == 0) {
          skipCycle = false;
        }
        if (skipCycle) {
          for (const auto& [operation, qubits] : encodedSubcircuit[cycle]) {
            for (const auto& qubit : qubits) {
              if (measuredQubits.contains(qubit) &&
                  operation[0] != 'R') {
                skipCycle = false;
                break;
              }
            }
          }
        }
        if (skipCycle) {
          continue;
        }

        for (const auto& [operation, qubits] : encodedSubcircuit[cycle]) {
          CircuitLocation circuitLocation;
          circuitLocation.cycleIndex = cycle + encodedCycleOffset;
          circuitLocation.operationType = operation;

          for (const auto& qubit : qubits) {
            idleQubits.erase(qubit);
          }

          // Do not apply noise to measured qubits unless it is the first cycle of the subcircuit.
          if (cycle != 0) {
            bool invalid = false;
            for (const auto& qubit : qubits) {
              if (measuredQubits.contains(qubit)) {
                invalid = true;
                break;
              }
            }
            if (invalid) {
              continue;
            }
          }

          for (std::size_t i = 0; i < qubits.size(); i++) {
            circuitLocation.qubits.clear();

            if (useTwoQubitChannels &&
                TWO_QUBIT_OPERATIONS.contains(operation)) {
              circuitLocation.qubits.push_back(qubits[i]);
              circuitLocation.qubits.push_back(qubits[i + 1]);
              i++;
            } else {
              circuitLocation.qubits.push_back(qubits[i]);
            }

            if (IsNoisyOperation(circuitLocation)) {
              const double physicalMetricMultiplier = GetLocalizedPhysicalMetricMultiplier(circuitLocation);
              if (physicalMetricMultiplier > 0.0) {
                encodedLocalizedInfo.push_back({circuitLocation, channelIndex});
                encodedLocalizedMultipliers.push_back(physicalMetricMultiplier);
                encodedLocalizedFaultProbabilities.push_back(1.0);
              }
            }
          }
        }
      }

      // Handle noise on idle qubits
      for (const auto& qubit : idleQubits) {
        CircuitLocation circuitLocation;
        circuitLocation.cycleIndex = cycle + encodedCycleOffset;
        circuitLocation.operationType = "I";
        circuitLocation.qubits.push_back(qubit);
        if (IsNoisyOperation(circuitLocation)) {
          const double physicalMetricMultiplier = GetLocalizedPhysicalMetricMultiplier(circuitLocation);
          if (physicalMetricMultiplier > 0.0) {
            encodedLocalizedInfo.push_back({circuitLocation, channelIndex});
            encodedLocalizedMultipliers.push_back(physicalMetricMultiplier);
            encodedLocalizedFaultProbabilities.push_back(1.0);
          }
        }
      }
    }

    encodedCycleOffset += maxSubcircuitDepth;
  }

  ConstructNoisePlacementMap(noise);
}

bool Phenomenological::IsNoisyOperation(
    const CircuitLocation circuitLocation,
    const std::string& operationLevel) const {
  if (operationLevel == "Logical") {
    if (circuitLocation.operationType[0] == 'M' ||
        circuitLocation.operationType[0] == 'R') {
      return false;
    }
  } else if (operationLevel == "Encoded") {
    if (circuitLocation.cycleIndex == 0) {
      return true;
    } else {
      return false;
    }
  }
  return true;
}

std::unique_ptr<LocalizationBase> Phenomenological::Clone() const {
  return std::make_unique<Phenomenological>(*this);
}
