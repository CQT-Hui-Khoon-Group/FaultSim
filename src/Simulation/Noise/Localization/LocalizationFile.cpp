////////////////////////////////////////////////////////////
/// @file LocalizationFile.cpp
/// @brief Implementation of the LocalizationFile class for file-driven noise localization.
///
/// This file contains the implementation of the LocalizationFile class methods,
/// which parse structured noise files and apply logical and physical noisy-gate
/// rules to encoded circuit locations.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "LocalizationFile.hpp"

#include <Simulation/Noise/Channel/Channel.hpp>
#include <Simulation/Noise/Noise.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>

bool LocalizationFile::IsInitializationOperation(const std::string& operationType) {
  return !operationType.empty() && operationType[0] == 'R';
}

bool LocalizationFile::IsMeasurementOperation(const std::string& operationType) {
  return !operationType.empty() && operationType[0] == 'M';
}

const std::unordered_set<std::string>& LocalizationFile::GetValidPhysicalGateTypes() {
  ////////////////////////////////////////////////////////////
  /// @brief Supported single- and two-qubit operation labels for physical-noise rules.
  ////////////////////////////////////////////////////////////
  static const std::unordered_set<std::string> validGateTypes = []() {
    std::unordered_set<std::string> gateTypes = SINGLE_QUBIT_OPERATIONS;
    gateTypes.insert(TWO_QUBIT_OPERATIONS.begin(), TWO_QUBIT_OPERATIONS.end());
    return gateTypes;
  }();
  return validGateTypes;
}

const std::unordered_set<std::string>& LocalizationFile::GetValidLogicalGateTypes() {
  ////////////////////////////////////////////////////////////
  /// @brief Supported logical gate labels, excluding preparation and measurement operations.
  ////////////////////////////////////////////////////////////
  static const std::unordered_set<std::string> validGateTypes = []() {
    std::unordered_set<std::string> gateTypes;
    for (const auto& gateType : GetValidPhysicalGateTypes()) {
      if (!IsInitializationOperation(gateType) && !IsMeasurementOperation(gateType)) {
        gateTypes.insert(gateType);
      }
    }
    return gateTypes;
  }();
  return validGateTypes;
}

LocalizationFile::LocalizationFile(const std::string& localizationArgs)
    : LocalizationBase(
          ConstructParameterizedIdentifier("LocalizationFile", NormalizeArgumentFormat(localizationArgs))) {
  configPath = NOISE_CONFIG_DIR / NormalizeArgumentFormat(localizationArgs);
  ParseConfigurationFile();
}

std::string LocalizationFile::NormalizeArgumentFormat(const std::string& localizationArgs) {
  if (localizationArgs.empty()) {
    throw std::invalid_argument("LocalizationFile::NormalizeArgumentFormat: missing configuration filename.");
  }
  return localizationArgs;
}

void LocalizationFile::Initialize(const Encoding& encoding, const Noise& noise) {
  encodedLocalizedInfo.clear();
  encodedLocalizedMultipliers.clear();
  encodedLocalizedFaultProbabilities.clear();

  if (noise.GetChannelCount() == 0) {
    throw std::runtime_error("LocalizationFile::Initialize: no channels available.");
  }

  const auto& encodedCircuit = encoding().GetEncodedCircuit();
  ValidateDisjointTargets(encodedCircuit);
  if (encodedCircuit.empty()) {
    throw std::runtime_error("LocalizationFile::Initialize: encoded circuit is empty.");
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
    std::size_t maxSubcircuitDepth = 0;
    for (const auto& encodedSubcircuit : encodedInstructionCycle) {
      maxSubcircuitDepth = std::max(maxSubcircuitDepth, encodedSubcircuit.size());
    }

    for (std::size_t cycle = 0; cycle < maxSubcircuitDepth; cycle++) {
      std::set<QubitCoordinates> idleQubits = allEncodedQubits;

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

            if (!IsNoisyOperation(circuitLocation)) {
              continue;
            }
            const auto& [channelIdentifier, strength] = physicalNoiseRules.at(operation);
            encodedLocalizedInfo.push_back({circuitLocation, noise.GetChannelIndex(channelIdentifier)});
            encodedLocalizedMultipliers.push_back(strength);
          }
        }
      }

      for (const auto& qubit : idleQubits) {
        CircuitLocation circuitLocation;
        circuitLocation.cycleIndex = cycle + encodedCycleOffset;
        circuitLocation.operationType = "I";
        circuitLocation.qubits.push_back(qubit);
        if (!IsNoisyOperation(circuitLocation)) {
          continue;
        }
        const auto& [channelIdentifier, strength] = physicalNoiseRules.at("I");
        encodedLocalizedInfo.push_back({circuitLocation, noise.GetChannelIndex(channelIdentifier)});
        encodedLocalizedMultipliers.push_back(strength);
      }
    }

    encodedCycleOffset += maxSubcircuitDepth;
  }

  ConstructNoisePlacementMap(noise);
}

bool LocalizationFile::IsNoisyOperation(const CircuitLocation circuitLocation, const std::string& operationLevel)
    const {
  const std::string& operationType = circuitLocation.operationType;
  if (operationLevel == "Logical") {
    if (IsInitializationOperation(operationType)) {
      return noisyLogicalInitialization;
    }
    if (IsMeasurementOperation(operationType)) {
      return noisyLogicalMeasurement;
    }
    return MatchesLogicalSelector(operationType, allLogicalGates, logicalGateOperations);
  }
  if (operationLevel == "Encoded") {
    return physicalNoiseRules.contains(operationType);
  }
  throw std::invalid_argument("LocalizationFile::IsNoisyOperation: unknown operation level '" + operationLevel + "'.");
}

std::vector<std::string> LocalizationFile::GetRequiredChannelIdentifiers() const {
  std::unordered_set<std::string> uniqueChannels;
  for (const auto& [gateType, channelRule] : physicalNoiseRules) {
    (void)(gateType);
    uniqueChannels.insert(channelRule.first);
  }
  std::vector<std::string> channelIdentifiers(uniqueChannels.begin(), uniqueChannels.end());
  std::sort(channelIdentifiers.begin(), channelIdentifiers.end());
  return channelIdentifiers;
}

std::string LocalizationFile::GetConfigurationFingerprint() const {
  nlohmann::json model;
  model["twoQubit"] = useTwoQubitChannels;
  model["relative"] = relativePhysicalMetricValues;
  model["allLogicalGates"] = allLogicalGates;
  model["initialization"] = noisyLogicalInitialization;
  model["measurement"] = noisyLogicalMeasurement;
  model["gates"] = std::set<std::string>(logicalGateOperations.begin(), logicalGateOperations.end());
  for (const auto& [gate, rules] : physicalNoiseRules) {
    model["rules"][gate] = rules;
  }
  // The compiled channel identifier includes ordered children and exact multipliers.
  std::uint64_t hash = 14695981039346656037ULL;
  for (const unsigned char byte : model.dump()) {
    hash = (hash ^ byte) * 1099511628211ULL;
  }
  std::ostringstream out;
  out << std::hex << hash;
  return out.str();
}

std::unique_ptr<LocalizationBase> LocalizationFile::Clone() const {
  return std::make_unique<LocalizationFile>(*this);
}

void LocalizationFile::ParseConfigurationFile() {
  std::ifstream configFile(configPath);
  if (!configFile.is_open()) {
    throw std::runtime_error("LocalizationFile::ParseConfigurationFile: failed to open " + configPath.string());
  }

  nlohmann::json configJson;
  try {
    configFile >> configJson;
  } catch (const nlohmann::json::exception&) {
    throw std::invalid_argument(
        "LocalizationFile::ParseConfigurationFile: invalid JSON in " + configPath.string() + ".");
  }

  if (configJson.contains("useTwoQubitChannels ") && !configJson.at(" useTwoQubitChannels ").is_boolean()) {
    throw std::invalid_argument("LocalizationFile::ParseConfigurationFile: useTwoQubitChannels must be a boolean.");
  }
  if (configJson.contains("relativePhysicalMetricValues") &&
      !configJson.at("relativePhysicalMetricValues").is_boolean()) {
    throw std::invalid_argument(
        "LocalizationFile::ParseConfigurationFile: relativePhysicalMetricValues must be a boolean.");
  }
  useTwoQubitChannels = configJson.value("useTwoQubitChannels", USE_TWO_QUBIT_CHANNELS);
  relativePhysicalMetricValues = configJson.value("relativePhysicalMetricValues", true);

  if (!configJson.contains("logicalNoise") || !configJson.at("logicalNoise").is_object()) {
    throw std::invalid_argument("LocalizationFile::ParseConfigurationFile: missing logicalNoise object.");
  }
  const auto& logicalNoise = configJson.at("logicalNoise");
  if (!logicalNoise.contains("gates")) {
    throw std::invalid_argument("LocalizationFile::ParseConfigurationFile: logicalNoise.gates is required.");
  }
  if (!logicalNoise.contains("initialization")) {
    throw std::invalid_argument("LocalizationFile::ParseConfigurationFile: logicalNoise.initialization is required.");
  }
  if (!logicalNoise.contains("measurement")) {
    throw std::invalid_argument("LocalizationFile::ParseConfigurationFile: logicalNoise.measurement is required.");
  }
  ParseGateSelector(logicalNoise.at("gates"), allLogicalGates, logicalGateOperations, "logicalNoise.gates");
  noisyLogicalInitialization = ParseBooleanSelector(logicalNoise.at("initialization"), "logicalNoise.initialization");
  noisyLogicalMeasurement = ParseBooleanSelector(logicalNoise.at("measurement"), "logicalNoise.measurement");

  if (!configJson.contains("physicalNoise") || !configJson.at("physicalNoise").is_array()) {
    throw std::invalid_argument("LocalizationFile::ParseConfigurationFile: missing physicalNoise array.");
  }
  if (configJson.at("physicalNoise").empty()) {
    throw std::invalid_argument("LocalizationFile::ParseConfigurationFile: physicalNoise must not be empty.");
  }

  physicalNoiseRules.clear();

  ////////////////////////////////////////////////////////////
  /// @brief Rules grouped by gate; each tuple stores sequence, channel identifier, and configured value.
  ///
  /// Values are relative infidelity multipliers or absolute targets according to the file setting.
  ////////////////////////////////////////////////////////////
  std::unordered_map<std::string, std::vector<std::tuple<std::uint32_t, std::string, double>>> orderedRules;

  ////////////////////////////////////////////////////////////
  /// @brief Gate types with an omitted sequence; valid only when that gate has one rule.
  ////////////////////////////////////////////////////////////
  std::unordered_set<std::string> implicitSequences;
  for (const auto& physicalRule : configJson.at("physicalNoise")) {
    if (!physicalRule.is_object()) {
      throw std::invalid_argument(
          "LocalizationFile::ParseConfigurationFile: each physicalNoise entry must be an object.");
    }
    if (!physicalRule.contains("gateType") || !physicalRule.at("gateType").is_string()) {
      throw std::invalid_argument("LocalizationFile::ParseConfigurationFile: physicalNoise.gateType must be a string.");
    }
    if (!physicalRule.contains("channel") || !physicalRule.at("channel").is_string()) {
      throw std::invalid_argument("LocalizationFile::ParseConfigurationFile: physicalNoise.channel must be a string.");
    }
    if (!physicalRule.contains("channelInfidelity") || !physicalRule.at("channelInfidelity").is_number()) {
      throw std::invalid_argument(
          "LocalizationFile::ParseConfigurationFile: physicalNoise.channelInfidelity must be a number.");
    }

    const std::string gateType = physicalRule.at("gateType").get<std::string>();
    if (!IsValidPhysicalGateType(gateType)) {
      throw std::invalid_argument(
          "LocalizationFile::ParseConfigurationFile: unknown physical gate type '" + gateType + "'.");
    }
    std::uint32_t sequence = 0;
    if (physicalRule.contains("sequence")) {
      const auto& value = physicalRule.at("sequence");
      if (!value.is_number_integer() || value.get<double>() < 0.0 ||
          value.get<double>() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("LocalizationFile: sequence must be a non-negative 32-bit integer.");
      }
      sequence = value.get<std::uint32_t>();
    } else {
      implicitSequences.insert(gateType);
    }

    const std::string channelIdentifier =
        Channel::ConstructChannelIdentifier(physicalRule.at("channel").get<std::string>());
    const double channelInfidelity = physicalRule.at("channelInfidelity").get<double>();
    if (!std::isfinite(channelInfidelity) || channelInfidelity < 0.0) {
      throw std::invalid_argument("LocalizationFile::ParseConfigurationFile: channelInfidelity must be non-negative.");
    }
    orderedRules[gateType].emplace_back(sequence, channelIdentifier, channelInfidelity);
  }
  for (auto& [gate, rules] : orderedRules) {
    if (rules.size() > 1 && implicitSequences.contains(gate)) {
      throw std::invalid_argument(
          "LocalizationFile: multiple rules for '" + gate + "' require explicit sequence values.");
    }
    std::sort(rules.begin(), rules.end());
    std::ostringstream composition;
    composition << std::setprecision(std::numeric_limits<double>::max_digits10);
    bool anyPositive = false;
    for (std::size_t i = 0; i < rules.size(); ++i) {
      const auto& [sequence, channel, strength] = rules[i];
      if (i > 0 && sequence == std::get<0>(rules[i - 1])) {
        throw std::invalid_argument("LocalizationFile: duplicate sequence for gate '" + gate + "'.");
      }
      if (i) {
        composition << '|';
      }
      composition << strength << '|' << channel;
      anyPositive |= (strength > 0);
    }
    if (rules.size() == 1 || !anyPositive) {
      physicalNoiseRules[gate] = {std::get<1>(rules.front()), std::get<2>(rules.front())};
    } else {
      physicalNoiseRules[gate] = {
          Channel::ConstructChannelIdentifier("ScaledComposition(" + composition.str() + ")"), 1.0};
    }
  }
}

void LocalizationFile::ParseGateSelector(
    const nlohmann::json& selector,
    bool& allOperations,
    std::unordered_set<std::string>& operations,
    const std::string& fieldName) {
  allOperations = false;
  operations.clear();

  if (selector.is_string()) {
    const auto selectorValue = selector.get<std::string>();
    if (selectorValue == "ALL") {
      allOperations = true;
      return;
    }
    if (selectorValue == "NONE") {
      return;
    }
    if (!IsValidLogicalGateType(selectorValue)) {
      throw std::invalid_argument(
          "LocalizationFile::ParseGateSelector: unknown logical gate type '" + selectorValue + "' for " + fieldName +
          ".");
    }
    operations.insert(selectorValue);
    return;
  }

  if (selector.is_array()) {
    if (selector.empty()) {
      throw std::invalid_argument("LocalizationFile::ParseGateSelector: " + fieldName + " must not be an empty array.");
    }
    for (const auto& operation : selector) {
      if (!operation.is_string()) {
        throw std::invalid_argument(
            "LocalizationFile::ParseGateSelector: " + fieldName + " must contain only strings.");
      }
      const auto operationType = operation.get<std::string>();
      if (operationType == "ALL" || operationType == "NONE") {
        throw std::invalid_argument(
            "LocalizationFile::ParseGateSelector: " + fieldName +
            " lists must contain gate names, not selector keywords.");
      }
      if (!IsValidLogicalGateType(operationType)) {
        throw std::invalid_argument(
            "LocalizationFile::ParseGateSelector: unknown logical gate type '" + operationType + "' for " + fieldName +
            ".");
      }
      operations.insert(operationType);
    }
    return;
  }

  throw std::invalid_argument("LocalizationFile::ParseGateSelector: invalid selector for " + fieldName + ".");
}

bool LocalizationFile::ParseBooleanSelector(const nlohmann::json& selector, const std::string& fieldName) const {
  if (!selector.is_boolean()) {
    throw std::invalid_argument("LocalizationFile::ParseBooleanSelector: " + fieldName + " must be a boolean.");
  }
  return selector.get<bool>();
}

bool LocalizationFile::MatchesLogicalSelector(
    const std::string& operationType,
    bool allOperations,
    const std::unordered_set<std::string>& operations) const {
  return allOperations || operations.contains(operationType);
}

bool LocalizationFile::IsValidLogicalGateType(const std::string& operationType) const {
  return GetValidLogicalGateTypes().contains(operationType);
}

bool LocalizationFile::IsValidPhysicalGateType(const std::string& operationType) const {
  return GetValidPhysicalGateTypes().contains(operationType);
}
