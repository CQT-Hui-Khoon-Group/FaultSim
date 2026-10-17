////////////////////////////////////////////////////////////
/// @file CodeCapacity.cpp
/// @brief Implementation of the CodeCapacity class for noise localization in a code capacity model.
///
/// Localizes noise to the first cycle of each top-level encoded segment,
/// excluding measured sites first prepared or read out within that segment.
/// Unmeasured prepared data remain eligible, as do input data measured later
/// during deformation after participating in a unitary operation.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "CodeCapacity.hpp"

#include <Simulation/Noise/Noise.hpp>

#include <set>

CodeCapacity::CodeCapacity(const std::string& localizationArgs)
    : LocalizationBase(ConstructParameterizedIdentifier("CodeCapacity", NormalizeArgumentFormat(localizationArgs))) {
  requiresFaultTolerance = false;
}

std::string CodeCapacity::NormalizeArgumentFormat(const std::string& localizationArgs) {
  std::string normalizedArgs = localizationArgs;

  if (!normalizedArgs.empty()) {
    throw std::invalid_argument("CodeCapacity::NormalizeArgumentFormat : does not accept any arguments.");
  }
  // Optional: Normalize/format new localization scheme args here.
  return normalizedArgs;
}

void CodeCapacity::Initialize(const Encoding& encoding, const Noise& noise) {
  encodedLocalizedInfo.clear();
  encodedLocalizedMultipliers.clear();
  encodedLocalizedFaultProbabilities.clear();

  if (noise.GetChannelCount() != 1) {
    throw std::invalid_argument(
        "CodeCapacity::Initialize: built-in localization requires exactly one configured channel; use LocalizationFile "
        "for heterogeneous channel assignment.");
  }
  constexpr uint8_t channelIndex = 0;

  const auto& encodedCircuit = encoding().GetEncodedCircuit();
  if (encodedCircuit.empty()) {
    throw std::runtime_error("CodeCapacity::Initialize: encoded circuit is empty.");
  }
  std::uint64_t encodedCycleOffset = 0;

  std::set<QubitCoordinates> allEncodedQubits = {};
  for (const auto& encodedInstructionCycle : encodedCircuit) {
    for (const auto& encodedSubcircuit : encodedInstructionCycle) {
      auto qubits = GetQubitCoordinates(encodedSubcircuit);
      allEncodedQubits.insert(qubits.begin(), qubits.end());
    }
  }

  for (const auto& encodedInstructionCycle : encodedCircuit) {
    std::unordered_set<QubitCoordinates, ProjectHash<QubitCoordinates>> excludedQubits;
    std::unordered_set<QubitCoordinates, ProjectHash<QubitCoordinates>> encounteredQubits;
    std::unordered_set<QubitCoordinates, ProjectHash<QubitCoordinates>> measuredQubits;
    for (const auto& encodedSubcircuit : encodedInstructionCycle) {
      for (const auto& instructionCycle : encodedSubcircuit) {
        for (const auto& [operation, qubits] : instructionCycle) {
          if (operation.empty() || operation == "I") continue;
          for (const auto& qubit : qubits) {
            if (operation[0] == 'M') measuredQubits.insert(qubit);
            if (encounteredQubits.insert(qubit).second && (operation[0] == 'R' || operation[0] == 'M'))
              excludedQubits.insert(qubit);
          }
        }
      }
    }
    // A prepared data qubit that survives the segment is not a readout
    // ancilla: retain its first-cycle noise, including noisy initialization.
    std::erase_if(excludedQubits, [&](const auto& q) { return !measuredQubits.contains(q); });

    std::size_t maxSubcircuitDepth = 0;
    for (const auto& encodedSubcircuit : encodedInstructionCycle) {
      maxSubcircuitDepth = std::max(maxSubcircuitDepth, encodedSubcircuit.size());
    }

    for (std::size_t cycle = 0; cycle < 1; cycle++) {
      std::set<QubitCoordinates> idleQubits = allEncodedQubits;
      for (const auto& qubit : excludedQubits) {
        idleQubits.erase(qubit);
      }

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

            if (useTwoQubitChannels && TWO_QUBIT_OPERATIONS.contains(operation)) {
              circuitLocation.qubits.push_back(qubits[i]);
              circuitLocation.qubits.push_back(qubits[i + 1]);
              i++;
            } else {
              circuitLocation.qubits.push_back(qubits[i]);
            }

            // Filter each operation instance separately, including disjoint targets sharing
            // its label; a reset/ancilla site must not suppress unrelated data.
            if (std::any_of(circuitLocation.qubits.begin(), circuitLocation.qubits.end(),
                [&](const auto& q) { return excludedQubits.contains(q); })) continue;

            if (IsNoisyOperation(circuitLocation)) {
              encodedLocalizedInfo.push_back({circuitLocation, channelIndex});
              encodedLocalizedMultipliers.push_back(GetLocalizedPhysicalMetricMultiplier(circuitLocation));
              encodedLocalizedFaultProbabilities.push_back(1.0);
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
          encodedLocalizedInfo.push_back({circuitLocation, channelIndex});
          encodedLocalizedMultipliers.push_back(GetLocalizedPhysicalMetricMultiplier(circuitLocation));
          encodedLocalizedFaultProbabilities.push_back(1.0);
        }
      }
    }

    encodedCycleOffset += maxSubcircuitDepth;
  }

  ConstructNoisePlacementMap(noise);
}

bool CodeCapacity::IsNoisyOperation(const CircuitLocation circuitLocation, const std::string& operationLevel) const {
  if (operationLevel == "Logical") {
    if (circuitLocation.operationType[0] == 'M' || circuitLocation.operationType[0] == 'R') {
      return false;
    }
  }
  return true;
}

std::unique_ptr<LocalizationBase> CodeCapacity::Clone() const {
  return std::make_unique<CodeCapacity>(*this);
}
