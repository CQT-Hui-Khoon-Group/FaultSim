////////////////////////////////////////////////////////////
/// @file Phenomenological.cpp
/// @brief Implementation of the Phenomenological class for noise localization in a phenomenological error model.
///
/// Builds active and idle locations for absolute circuit cycle zero only, the one
/// encoded cycle the encoded-operation filter keeps.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Phenomenological.hpp"

#include <Simulation/Noise/Noise.hpp>

#include <algorithm>
#include <set>

Phenomenological::Phenomenological(const std::string& localizationArgs)
    : LocalizationBase(
          ConstructParameterizedIdentifier("Phenomenological", NormalizeArgumentFormat(localizationArgs))) {
  requiresFaultTolerance = true;

  const std::string normalizedArgs = NormalizeArgumentFormat(localizationArgs);
  const auto [useTwoQubitChannelsFlag, singleQubitMultiplier, twoQubitMultiplier] =
      ParseTwoQubitChannelArguments(normalizedArgs);
  useTwoQubitChannels = useTwoQubitChannelsFlag;
  singleQubitPhysicalMetricMultiplier = singleQubitMultiplier;
  twoQubitPhysicalMetricMultiplier = twoQubitMultiplier;
}

std::string Phenomenological::NormalizeArgumentFormat(const std::string& localizationArgs) {
  return NormalizeTwoQubitChannelArgumentFormat(localizationArgs);
}

void Phenomenological::Initialize(const Encoding& encoding, const Noise& noise) {
  encodedLocalizedInfo.clear();
  encodedLocalizedMultipliers.clear();
  encodedLocalizedFaultProbabilities.clear();

  if (noise.GetChannelCount() != 1) {
    throw std::invalid_argument(
        "Phenomenological::Initialize: built-in localization requires exactly one configured channel; use "
        "LocalizationFile for heterogeneous channel assignment.");
  }
  constexpr uint8_t channelIndex = 0;

  const auto& encodedCircuit = encoding().GetEncodedCircuit();
  if (encodedCircuit.empty()) {
    throw std::runtime_error("Phenomenological::Initialize: encoded circuit is empty.");
  }

  std::set<QubitCoordinates> allEncodedQubits = {};
  for (const auto& encodedInstructionCycle : encodedCircuit) {
    for (const auto& encodedSubcircuit : encodedInstructionCycle) {
      auto qubits = GetQubitCoordinates(encodedSubcircuit);
      allEncodedQubits.insert(qubits.begin(), qubits.end());
    }
  }

  // Absolute cycle zero, the only encoded cycle IsNoisyOperation keeps, is the first subcircuit cycle of the
  // first instruction cycle that holds any subcircuit cycles.
  const auto firstOccupiedInstructionCycle =
      std::find_if(encodedCircuit.begin(), encodedCircuit.end(), [](const auto& encodedInstructionCycle) {
        return std::any_of(
            encodedInstructionCycle.begin(), encodedInstructionCycle.end(), [](const auto& encodedSubcircuit) {
              return !encodedSubcircuit.empty();
            });
      });
  if (firstOccupiedInstructionCycle != encodedCircuit.end()) {
    constexpr std::uint64_t cycleIndex = 0;
    std::set<QubitCoordinates> idleQubits = allEncodedQubits;

    for (const auto& encodedSubcircuit : *firstOccupiedInstructionCycle) {
      if (encodedSubcircuit.empty()) {
        continue;
      }

      for (const auto& [operation, qubits] : encodedSubcircuit.front()) {
        CircuitLocation circuitLocation;
        circuitLocation.cycleIndex = cycleIndex;
        circuitLocation.operationType = operation;

        for (const auto& qubit : qubits) {
          idleQubits.erase(qubit);
        }

        for (std::size_t i = 0; i < qubits.size(); i++) {
          circuitLocation.qubits.clear();

          if (useTwoQubitChannels && TWO_QUBIT_OPERATIONS.contains(operation)) {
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
            }
          }
        }
      }
    }

    for (const auto& qubit : idleQubits) {
      CircuitLocation circuitLocation;
      circuitLocation.cycleIndex = cycleIndex;
      circuitLocation.operationType = "I";
      circuitLocation.qubits.push_back(qubit);
      if (IsNoisyOperation(circuitLocation)) {
        const double physicalMetricMultiplier = GetLocalizedPhysicalMetricMultiplier(circuitLocation);
        if (physicalMetricMultiplier > 0.0) {
          encodedLocalizedInfo.push_back({circuitLocation, channelIndex});
          encodedLocalizedMultipliers.push_back(physicalMetricMultiplier);
        }
      }
    }
  }

  ConstructNoisePlacementMap(noise);
}

bool Phenomenological::IsNoisyOperation(const CircuitLocation circuitLocation, const std::string& operationLevel)
    const {
  if (operationLevel == "Logical") {
    if (circuitLocation.operationType[0] == 'M' || circuitLocation.operationType[0] == 'R') {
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
