////////////////////////////////////////////////////////////
/// @file CircuitLevel.cpp
/// @brief Implementation of the CircuitLevel class for noise localization at the circuit level.
///
/// This file contains the implementation of the CircuitLevel class methods,
/// which implements the CircuitLevel localization strategy that applies
/// noise at the granularity of each circuit operation, qubit, and cycle.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "CircuitLevel.hpp"

#include <Simulation/Noise/Noise.hpp>

CircuitLevel::CircuitLevel(
    const std::string& localizationArgs)
    : LocalizationBase(ConstructParameterizedIdentifier("CircuitLevel", NormalizeArgumentFormat(localizationArgs))) {
  requiresFaultTolerance = true;
  homogeneous = true;

  const std::string normalizedArgs = NormalizeArgumentFormat(localizationArgs);
  const auto [useTwoQubitChannelsFlag, singleQubitMultiplier, twoQubitMultiplier] = ParseTwoQubitChannelArguments(normalizedArgs);
  useTwoQubitChannels = useTwoQubitChannelsFlag;
  singleQubitPhysicalMetricMultiplier = singleQubitMultiplier;
  twoQubitPhysicalMetricMultiplier = twoQubitMultiplier;
}

std::string CircuitLevel::NormalizeArgumentFormat(const std::string& localizationArgs) {
  return NormalizeTwoQubitChannelArgumentFormat(localizationArgs);
}

void CircuitLevel::Initialize(
    const Encoding& encoding,
    const Noise& noise) {
  encodedLocalizedInfo.clear();
  encodedLocalizedMultipliers.clear();
  encodedLocalizedFaultProbabilities.clear();

  if (noise.GetChannelCount() != 1) {
    throw std::invalid_argument(
        "CircuitLevel::Initialize: built-in localization requires exactly one configured channel; use LocalizationFile for heterogeneous channel assignment.");
  }
  constexpr uint8_t channelIndex = 0;

  const auto& encodedCircuit = encoding().GetEncodedCircuit();
  if (encodedCircuit.empty()) {
    throw std::runtime_error("CircuitLevel::Initialize: encoded circuit is empty.");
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
        for (const auto& [operation, qubits] : encodedSubcircuit[cycle]) {
          CircuitLocation circuitLocation;
          circuitLocation.cycleIndex = cycle + encodedCycleOffset;
          circuitLocation.operationType = operation;

          for (const auto& qubit : qubits) {
            idleQubits.erase(qubit);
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

bool CircuitLevel::IsNoisyOperation(
    const CircuitLocation circuitLocation,
    const std::string& operationLevel) const {
  if (operationLevel == "Logical") {
    if (circuitLocation.operationType[0] == 'M' ||
        circuitLocation.operationType[0] == 'R') {
      return false;
    }
  }
  return true;
}

std::unique_ptr<LocalizationBase> CircuitLevel::Clone() const {
  return std::make_unique<CircuitLevel>(*this);
}
