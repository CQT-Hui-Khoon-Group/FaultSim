////////////////////////////////////////////////////////////
/// @file GateLevel.cpp
/// @brief Implementation of the GateLevel class for gate-level noise localization.
///
/// This file contains the implementation of the GateLevel class methods,
/// which apply noise to explicit gates and identities, with optional encoded
/// preparation/readout noise and no implicit waiting-idle locations.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "GateLevel.hpp"

#include <Simulation/Noise/Noise.hpp>

GateLevel::GateLevel(
    const std::string& localizationArgs)
    : LocalizationBase(ConstructParameterizedIdentifier("GateLevel", NormalizeArgumentFormat(localizationArgs))) {
  requiresFaultTolerance = true;

  std::string normalizedArgs = NormalizeArgumentFormat(localizationArgs);
  const std::string spamSuffix = "|SPAM";
  includeSPAM = normalizedArgs.ends_with(spamSuffix);

  if (includeSPAM) {
    normalizedArgs.resize(normalizedArgs.size() - spamSuffix.size());
  }

  const auto [useTwoQubitChannelsFlag, singleQubitMultiplier, twoQubitMultiplier] = ParseTwoQubitChannelArguments(normalizedArgs);
  useTwoQubitChannels = useTwoQubitChannelsFlag;
  singleQubitPhysicalMetricMultiplier = singleQubitMultiplier;
  twoQubitPhysicalMetricMultiplier = twoQubitMultiplier;
}

std::string GateLevel::NormalizeArgumentFormat(
    const std::string& localizationArgs) {
  std::string multiplierArgs = RemoveWhitespace(localizationArgs);
  const std::string spamSuffix = "|SPAM";
  const bool hasSPAM = multiplierArgs.ends_with(spamSuffix);

  if (hasSPAM) {
    multiplierArgs.resize(multiplierArgs.size() - spamSuffix.size());
  }

  return NormalizeTwoQubitChannelArgumentFormat(multiplierArgs) + (hasSPAM ? spamSuffix : "");
}

void GateLevel::Initialize(
    const Encoding& encoding,
    const Noise& noise) {
  encodedLocalizedInfo.clear();
  encodedLocalizedMultipliers.clear();
  encodedLocalizedFaultProbabilities.clear();

  if (noise.GetChannelCount() != 1) {
    throw std::invalid_argument(
        "GateLevel::Initialize: built-in localization requires exactly one configured channel; use LocalizationFile for heterogeneous channel assignment.");
  }
  constexpr uint8_t channelIndex = 0;

  const auto& encodedCircuit = encoding().GetEncodedCircuit();
  if (encodedCircuit.empty()) {
    throw std::runtime_error("GateLevel::Initialize: encoded circuit is empty.");
  }
  std::uint64_t encodedCycleOffset = 0;

  for (const auto& encodedInstructionCycle : encodedCircuit) {
    std::size_t maxSubcircuitDepth = 0;
    for (const auto& encodedSubcircuit : encodedInstructionCycle) {
      maxSubcircuitDepth = std::max(maxSubcircuitDepth, encodedSubcircuit.size());
    }

    for (std::size_t cycle = 0; cycle < maxSubcircuitDepth; cycle++) {
      for (const auto& encodedSubcircuit : encodedInstructionCycle) {
        if (cycle >= encodedSubcircuit.size()) {
          continue;
        }
        for (const auto& [operation, qubits] : encodedSubcircuit[cycle]) {
          CircuitLocation circuitLocation;
          circuitLocation.cycleIndex = cycle + encodedCycleOffset;
          circuitLocation.operationType = operation;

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
    }

    encodedCycleOffset += maxSubcircuitDepth;
  }

  ConstructNoisePlacementMap(noise);
}

bool GateLevel::IsNoisyOperation(
    const CircuitLocation circuitLocation,
    const std::string& operationLevel) const {
  if (!circuitLocation.operationType.empty()) {
    const char operationPrefix = circuitLocation.operationType[0];
    if (operationPrefix == 'M' || operationPrefix == 'R') {
      return includeSPAM && operationLevel == "Encoded";
    }
  }
  return true;
}

std::unique_ptr<LocalizationBase> GateLevel::Clone() const {
  return std::make_unique<GateLevel>(*this);
}
