////////////////////////////////////////////////////////////
/// @file Random.cpp
/// @brief Implementation of the Random class for random Clifford quantum circuit generation.
///
/// This file contains the implementation of the Random class methods,
/// which implements random Clifford quantum circuit generation for FaultSim simulations.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Random.hpp"

#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>

#include "CliffordUnitaryCircuitGeneration.hpp"

Random::Random(
    const std::string& circuitIdentifier,
    const std::string& noiseScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& physicalMetric,
    const std::string& encodingScheme,
    const std::vector<std::string>& decoderNames,
    const std::string& simulatorIdentifier,
    const bool quickSimulation,
    const NoisePlacement noisePlacement,
    const double decompositionApproximationTolerance)
    : CircuitBase(
          circuitIdentifier,
          noiseScheme,
          noiseRange,
          physicalMetric,
          encodingScheme,
          decoderNames,
          quickSimulation,
          noisePlacement,
          decompositionApproximationTolerance) {
  auto [_, randomConfig] = ParseParameterizedIdentifier(circuitIdentifier);

  const auto componentCircuitConfigs = GetComponentCircuitConfigurations(randomConfig);

  std::unordered_map<std::string, CircuitLayout> componentCircuitLayouts;
  std::optional<std::uint64_t> declaredLogicalQubitCount;
  for (const auto& componentCircuitConfig : componentCircuitConfigs) {
    const std::string componentRandomConfig = ParseParameterizedIdentifier(componentCircuitConfig).second;
    auto [circuitLayout, numQubits, depth] = GetRandomCircuit(ParseAttributes(componentRandomConfig));
    if (declaredLogicalQubitCount && *declaredLogicalQubitCount != numQubits) {
      throw std::invalid_argument("Random: resolve different register widths into separate runs.");
    }
    declaredLogicalQubitCount = numQubits;
    (void)(depth);
    componentCircuitLayouts[componentCircuitConfig] = std::move(circuitLayout);
  }

  bool anyNoisyInitializations = false;
  bool anyNoisyObservables = false;
  CircuitConfigurationMap initalStateObservableConfigs;
  for (const auto& componentCircuitConfig : componentCircuitConfigs) {
    auto& circuitLayout = componentCircuitLayouts.at(componentCircuitConfig);
    const PauliEigenstate initializationEigen{};
    PauliOperator observableOp{};

    bool noisyInitializations = false;
    bool noisyObservables = false;
    std::vector<QubitCoordinates> logicalQubits;
    logicalQubits.reserve(declaredLogicalQubitCount.value());
    for (std::uint64_t q = 0; q < declaredLogicalQubitCount.value(); ++q) {
      logicalQubits.push_back(EncodeFlatQubitIndex(q));
    }
    for (const auto& logicalQubit : logicalQubits) {
      for (const auto& [initializationPauli, initializationOperation] : INITIALIZATION_OPERATIONS) {
        CircuitLocation initializationLocation = {0, initializationOperation, {logicalQubit}};
        if (noise.localization().IsNoisyOperation(initializationLocation, "Logical")) {
          anyNoisyInitializations = true;
          noisyInitializations = true;
        }
      }
      for (const auto& [measurementPauli, measurementOperation] : OBSERVABLE_OPERATIONS) {
        CircuitLocation measurementLocation = {circuitLayout.size() + 1, measurementOperation, {logicalQubit}};
        if (noise.localization().IsNoisyOperation(measurementLocation, "Logical")) {
          noisyObservables = true;
          anyNoisyObservables = true;
        }
      }
    }

    if (noisyObservables) {
      auto inverseCircuitLayout = ConstructInverseCircuit(circuitLayout);
      circuitLayout.insert(circuitLayout.end(), inverseCircuitLayout.begin(), inverseCircuitLayout.end());

      InstructionCycle measurementCycle;
      for (const auto& logicalQubit : logicalQubits) {
        measurementCycle["MZ"].push_back(logicalQubit);
      }
      circuitLayout.push_back(std::move(measurementCycle));
    }

    if (noisyInitializations) {
      const auto initOperation = INITIALIZATION_OPERATIONS.at("+Z");
      InstructionCycle initializationCycle;
      initializationCycle[initOperation].insert(
          initializationCycle[initOperation].end(), logicalQubits.begin(), logicalQubits.end());
      circuitLayout.insert(circuitLayout.begin(), std::move(initializationCycle));
    }

    initalStateObservableConfigs[initializationEigen].emplace_back(observableOp, componentCircuitConfig);
  }

  if (anyNoisyInitializations || anyNoisyObservables) {
    if (componentCircuitLayouts.size() != 1) {
      throw std::invalid_argument(
          "Random: Invalid circuit configuration when noisy initializations or observables are "
          " present: " +
          circuitIdentifier + " with " + noiseScheme + " noise scheme");
    }
  }

  Setup(
      componentCircuitLayouts,
      initalStateObservableConfigs,
      anyNoisyInitializations,
      anyNoisyObservables,
      simulatorIdentifier,
      declaredLogicalQubitCount);
}

std::string Random::NormalizeArgumentFormat(const std::string& randomConfig) {
  auto configArgs = SplitStringEveryDelimiter(randomConfig, '|');
  if (configArgs.empty()) {
    throw std::invalid_argument("Random: Invalid circuit configuration : " + randomConfig);
  }

  const std::string& randomType = configArgs[0];
  std::size_t qubitCountIndex = 0;
  std::size_t circuitIDIndex = 0;
  if (randomType == "Uniform") {
    if (configArgs.size() != 5) {
      throw std::invalid_argument("Random: Invalid circuit configuration : " + randomConfig);
    }
    qubitCountIndex = 1;
    circuitIDIndex = 4;
  } else if (randomType == "Brickwork") {
    if (configArgs.size() != 4) {
      throw std::invalid_argument("Random: Invalid circuit configuration : " + randomConfig);
    }
    qubitCountIndex = 1;
    circuitIDIndex = 3;
  } else if (randomType == "Unitary") {
    if (configArgs.size() != 3) {
      throw std::invalid_argument("Random: Invalid circuit configuration : " + randomConfig);
    }
    qubitCountIndex = 1;
    circuitIDIndex = 2;
  } else {
    throw std::invalid_argument("Random: Invalid circuit configuration : " + randomConfig);
  }

  configArgs[qubitCountIndex] = NormalizeIntegerField(configArgs[qubitCountIndex], "QubitCount", true);
  configArgs[circuitIDIndex] = NormalizeIntegerField(configArgs[circuitIDIndex], "CircuitID", false);

  return JoinStrings(configArgs, "|");
}

std::vector<std::string> Random::GetComponentCircuitConfigurations(const std::string& randomConfig) {
  std::vector<std::string> componentCircuitConfigs;
  auto configArgs = SplitStringEveryDelimiter(randomConfig, '|');
  if (configArgs.empty()) {
    throw std::invalid_argument("Random: Invalid circuit configuration : " + randomConfig);
  }

  const std::string& randomType = configArgs[0];
  std::size_t qubitCountIndex = 0;
  std::size_t circuitIDIndex = 0;
  if (randomType == "Uniform") {
    if (configArgs.size() != 5) {
      throw std::invalid_argument("Random: Invalid circuit configuration : " + randomConfig);
    }
    qubitCountIndex = 1;
    circuitIDIndex = 4;
  } else if (randomType == "Brickwork") {
    if (configArgs.size() != 4) {
      throw std::invalid_argument("Random: Invalid circuit configuration : " + randomConfig);
    }
    qubitCountIndex = 1;
    circuitIDIndex = 3;
  } else if (randomType == "Unitary") {
    if (configArgs.size() != 3) {
      throw std::invalid_argument("Random: Invalid circuit configuration : " + randomConfig);
    }
    qubitCountIndex = 1;
    circuitIDIndex = 2;
  } else {
    throw std::invalid_argument("Random: Invalid circuit configuration : " + randomConfig);
  }

  const auto qubitCounts = ExpandIntegerField(configArgs[qubitCountIndex], "QubitCount", true);
  const auto circuitIDs = ExpandIntegerField(configArgs[circuitIDIndex], "CircuitID", false);

  for (const std::uint64_t qubitCount : qubitCounts) {
    for (const std::uint64_t circuitID : circuitIDs) {
      auto componentConfigArgs = configArgs;
      componentConfigArgs[qubitCountIndex] = std::to_string(qubitCount);
      componentConfigArgs[circuitIDIndex] = std::to_string(circuitID);
      componentCircuitConfigs.emplace_back("Random(" + JoinStrings(componentConfigArgs, "|") + ")");
    }
  }

  return componentCircuitConfigs;
}

std::pair<std::size_t, std::size_t> Random::GetLogicalQubitAndGateCount(const std::string& randomConfig) {
  const auto [circuitLayout, numQubits, depth] = GetRandomCircuit(ParseAttributes(randomConfig));
  (void)depth;
  return {numQubits, CountCircuitGates(circuitLayout)};
}

bool Random::HasSPAMErrors(const std::string& randomArgs, Noise& noise) {
  auto [circuitLayout, numQubits, depth] = GetRandomCircuit(ParseAttributes(randomArgs));

  (void)depth;
  for (std::uint64_t q = 0; q < numQubits; ++q) {
    const auto logicalQubit = EncodeFlatQubitIndex(q);
    for (const auto& [initializationPauli, initializationOperation] : INITIALIZATION_OPERATIONS) {
      CircuitLocation initialLocation = {0, initializationOperation, {logicalQubit}};
      if (noise.localization().IsNoisyOperation(initialLocation, "Logical")) {
        return true;
      }
    }
    for (const auto& [measurementPauli, measurementOperation] : OBSERVABLE_OPERATIONS) {
      CircuitLocation measurementLocation = {circuitLayout.size() + 1, measurementOperation, {logicalQubit}};
      if (noise.localization().IsNoisyOperation(measurementLocation, "Logical")) {
        return true;
      }
    }
  }
  return false;
}

bool Random::ComponentsShareCircuitBody(const std::string& randomConfig, Noise& noise) {
  (void)(randomConfig);
  (void)(noise);
  return false;
}

std::pair<std::string, std::uint64_t> Random::ExtractAttribute(
    const std::string& randomConfig,
    const std::string& attributeName) {
  if (attributeName != "QubitCount" && attributeName != "Depth") {
    throw std::invalid_argument(
        "Random::ExtractAttribute: unsupported sweep attribute '" + attributeName +
        "'; supported attributes are QubitCount and Depth.");
  }
  std::string circuitIdentifierWithoutAttribute;

  const auto attributes = ParseAttributes(randomConfig);
  auto [randomLayout, numQubits, depth] = GetRandomCircuit(attributes);
  (void)randomLayout;
  (void)numQubits;

  std::uint64_t attributeValue = depth;
  for (const auto& [type, value] : attributes) {
    const bool skipAttribute = (attributeName == type);
    const bool skipCircuitIDForQubitSweep = (attributeName == "QubitCount" && type == "CircuitID");
    if (!skipAttribute && !skipCircuitIDForQubitSweep) {
      if (!circuitIdentifierWithoutAttribute.empty()) {
        circuitIdentifierWithoutAttribute += "|";
      }
      circuitIdentifierWithoutAttribute += value;
    } else if (skipAttribute) {
      attributeValue = ParseUInt64(value, "Random::ExtractAttribute attribute value");
    }
  }

  return std::make_pair(circuitIdentifierWithoutAttribute, attributeValue);
}

std::vector<std::vector<double>> Random::AggregateData(
    const std::string& randomConfig,
    const std::unordered_map<std::string, std::vector<std::vector<double>>>& componentResults,
    std::tuple<int, int, int> uncertaintyColumns,
    double confidenceLevel) {
  (void)(randomConfig);
  return UniformAverageKeyedDataVectors(componentResults, uncertaintyColumns, confidenceLevel);
}

CircuitLayout Random::GenerateRandomCliffordUnitaryCircuit(
    std::uint64_t numQubits,
    unsigned int optimizationLevel,
    std::uint64_t seed) {
  return GenerateCliffordUnitaryCircuit(numQubits, optimizationLevel, seed);
}

std::vector<std::string> Random::SortedSingleQubitCliffordGates() {
  std::vector<std::string> gates(SQ_CLIFFORD_OPERATIONS.begin(), SQ_CLIFFORD_OPERATIONS.end());
  std::sort(gates.begin(), gates.end());
  return gates;
}

CircuitLayout Random::GenerateRandomUniformCliffordCircuit(
    std::uint64_t numQubits,
    std::uint64_t circuitDepth,
    bool enforceNearestNeighbor,
    std::uint64_t seed) {
  if (numQubits == 0U) {
    throw std::invalid_argument("Random(Uniform): numQubits must be >0\n");
  }
  if (circuitDepth == 0U) {
    throw std::invalid_argument("Random(Uniform): circuitDepth must be >0\n");
  }
  std::mt19937_64 engine(seed);
  const std::vector<std::string> sqGates = SortedSingleQubitCliffordGates();
  const auto FairCoin = [&engine]() { return DrawIndex(engine, 2) == 0; };

  CircuitLayout circuitLayout;

  for (std::uint64_t depth = 0; depth < circuitDepth; ++depth) {
    InstructionCycle cycle;
    std::vector<bool> occupied(numQubits, false);

    std::vector<std::uint64_t> qubitOrder(numQubits);
    std::iota(qubitOrder.begin(), qubitOrder.end(), std::uint64_t{0});
    // Fisher-Yates shuffle with portable draws; std::shuffle's algorithm differs between standard libraries.
    for (std::size_t position = qubitOrder.size() - 1; position > 0; --position) {
      std::swap(qubitOrder[position], qubitOrder[DrawIndex(engine, position + 1)]);
    }
    for (const std::uint64_t q : qubitOrder) {
      if (occupied[q]) {
        continue;
      }

      bool chooseTwoQubit = FairCoin();
      if (numQubits == 1U) {
        chooseTwoQubit = false;
      }
      if (chooseTwoQubit && enforceNearestNeighbor) {
        const std::uint64_t qi = q;
        if (occupied[(qi + numQubits - 1U) % numQubits] && occupied[(qi + 1U) % numQubits]) {
          chooseTwoQubit = false;
        }
      }

      if (!chooseTwoQubit) {
        const std::string& gate = sqGates[DrawIndex(engine, sqGates.size())];
        cycle[gate].push_back(EncodeFlatQubitIndex(q));
        occupied[q] = true;
      } else {
        std::set<std::uint64_t> candidates;
        if (enforceNearestNeighbor) {
          const std::uint64_t qi = q;
          const std::uint64_t left = (qi + numQubits - 1U) % numQubits;
          const std::uint64_t right = (qi + 1U) % numQubits;
          if (!occupied[left]) {
            candidates.insert(left);
          }
          if (!occupied[right]) {
            candidates.insert(right);
          }
        } else {
          for (std::uint64_t k = 0; k < numQubits; ++k) {
            if (k != q && !occupied[k]) {
              candidates.insert(k);
            }
          }
        }
        if (candidates.empty()) {
          const std::string& gate = sqGates[DrawIndex(engine, sqGates.size())];
          cycle[gate].push_back(EncodeFlatQubitIndex(q));
          occupied[q] = true;
        } else {
          std::vector<std::uint64_t> vectorizedCandidates(candidates.begin(), candidates.end());
          const std::uint64_t r = vectorizedCandidates[DrawIndex(engine, vectorizedCandidates.size())];
          const bool qIsControl = FairCoin();
          if (qIsControl) {
            cycle["CNOT"].push_back(EncodeFlatQubitIndex(q));
            cycle["CNOT"].push_back(EncodeFlatQubitIndex(r));
          } else {
            cycle["CNOT"].push_back(EncodeFlatQubitIndex(r));
            cycle["CNOT"].push_back(EncodeFlatQubitIndex(q));
          }
          occupied[q] = true;
          occupied[r] = true;
        }
      }
    }
    circuitLayout.push_back(std::move(cycle));
  }

  return circuitLayout;
}

CircuitLayout Random::GenerateBrickworkCliffordCircuit(
    std::uint64_t numQubits,
    std::uint64_t circuitDepth,
    std::uint64_t seed) {
  if (numQubits == 0U) {
    throw std::invalid_argument("Random(Brickwork): numQubits must be >0\n");
  }
  if (circuitDepth == 0U) {
    throw std::invalid_argument("Random(Brickwork): circuitDepth must be >0\n");
  }
  std::mt19937_64 engine(seed);
  const std::vector<std::string> sqGates = SortedSingleQubitCliffordGates();

  CircuitLayout circuitLayout;

  for (std::uint64_t layer = 0; layer < circuitDepth; ++layer) {
    if (layer % 2U == 0U) {
      InstructionCycle sqCycle;
      for (std::uint64_t q = 0; q < numQubits; ++q) {
        sqCycle[sqGates[DrawIndex(engine, sqGates.size())]].push_back(EncodeFlatQubitIndex(q));
      }
      circuitLayout.push_back(std::move(sqCycle));
    } else {
      InstructionCycle cxCycle;
      const std::uint64_t start = (((layer / 2U) % 2U == 0U) ? 0U : 1U);
      for (std::uint64_t qi = start; qi < numQubits; qi += 2U) {
        if (start == 0U && (numQubits % 2U == 1U) && qi == numQubits - 1U) {
          continue;
        }
        const std::uint64_t ctl = qi;
        const std::uint64_t tgt = (qi + 1U) % numQubits;
        cxCycle["CNOT"].push_back(EncodeFlatQubitIndex(ctl));
        cxCycle["CNOT"].push_back(EncodeFlatQubitIndex(tgt));
      }
      circuitLayout.push_back(std::move(cxCycle));
    }
  }

  return circuitLayout;
}

std::vector<std::pair<std::string, std::string>> Random::ParseAttributes(const std::string& randomConfig) {
  std::vector<std::pair<std::string, std::string>> attributes;
  std::vector<std::string> fields = SplitStringEveryDelimiter(randomConfig, '|');
  if (fields.empty()) {
    throw std::invalid_argument("Random: Config string is empty");
  }

  const std::string& type = fields[0];
  attributes.emplace_back("Type", type);

  if (type == "Uniform") {
    if (fields.size() != 5) {
      throw std::invalid_argument("Uniform: needs 5 fields");
    }
    attributes.emplace_back("QubitCount", fields[1]);
    attributes.emplace_back("Depth", fields[2]);
    attributes.emplace_back("NearestNeighbor", fields[3]);
    attributes.emplace_back("CircuitID", fields[4]);
  } else if (type == "Brickwork") {
    if (fields.size() != 4) {
      throw std::invalid_argument("Brickwork: needs 4 fields");
    }
    attributes.emplace_back("QubitCount", fields[1]);
    attributes.emplace_back("Depth", fields[2]);
    attributes.emplace_back("CircuitID", fields[3]);
  } else if (type == "Unitary") {
    if (fields.size() != 3) {
      throw std::invalid_argument("Unitary: needs 3 fields");
    }
    attributes.emplace_back("QubitCount", fields[1]);
    attributes.emplace_back("CircuitID", fields[2]);
  } else {
    throw std::invalid_argument("Unknown random circuit type: " + type);
  }
  return attributes;
}

std::tuple<CircuitLayout, std::uint64_t, std::uint64_t> Random::GetRandomCircuit(
    const std::vector<std::pair<std::string, std::string>>& attributes) {
  const std::string& genType = attributes.at(0).second;
  std::size_t expectedFieldCount = 0;
  if (genType == "Uniform") {
    expectedFieldCount = 5;
  } else if (genType == "Brickwork") {
    expectedFieldCount = 4;
  } else if (genType == "Unitary") {
    expectedFieldCount = 3;
  } else {
    throw std::invalid_argument("Unknown random circuit type: " + genType);
  }
  if (attributes.size() != expectedFieldCount) {
    throw std::invalid_argument(genType + ": needs " + std::to_string(expectedFieldCount) + " fields");
  }

  const std::uint64_t numQubits = ParseUInt64(attributes[1].second, "Random::GetRandomCircuit qubit count");
  const std::uint64_t circuitID =
      ParseUInt64(attributes[expectedFieldCount - 1].second, "Random::GetRandomCircuit circuit ID");
  std::uint64_t depth = 0;
  bool restrictNN = false;
  std::vector<std::string> canonicalFields = {genType, std::to_string(numQubits)};
  if (genType != "Unitary") {
    depth = ParseUInt64(attributes[2].second, "Random::GetRandomCircuit depth");
    canonicalFields.push_back(std::to_string(depth));
  }
  if (genType == "Uniform") {
    if (attributes[3].second != "0" && attributes[3].second != "1") {
      throw std::invalid_argument("Random::GetRandomCircuit: Uniform nearest-neighbor flag must be 0 or 1");
    }
    restrictNN = (attributes[3].second == "1");
    canonicalFields.push_back(restrictNN ? "1" : "0");
  }
  canonicalFields.push_back(std::to_string(circuitID));

  const std::string randomCircuitIdentifier =
      ConstructParameterizedIdentifier("Random", JoinStrings(canonicalFields, "|"));
  const std::filesystem::path cacheFile = GetRandomCircuitDir() / (JoinStrings(canonicalFields, "_") + ".bin");
  if (ShouldInvalidateDataCache("Circuit", randomCircuitIdentifier)) {
    ClearCachePath(cacheFile);
  }

  std::optional<CircuitLayout> randomLayout;
  if (std::filesystem::exists(cacheFile)) {
    try {
      randomLayout = LoadCircuitLayout(cacheFile);
    } catch (const std::runtime_error&) {
      std::filesystem::remove(cacheFile);
    }
  }
  if (!randomLayout) {
    const std::uint64_t seed = DeriveSeed(randomCircuitIdentifier);
    if (genType == "Uniform") {
      randomLayout = GenerateRandomUniformCliffordCircuit(numQubits, depth, restrictNN, seed);
    } else if (genType == "Brickwork") {
      randomLayout = GenerateBrickworkCliffordCircuit(numQubits, depth, seed);
    } else {
      randomLayout = GenerateRandomCliffordUnitaryCircuit(numQubits, 1, seed);
    }
    SaveCircuitLayout(*randomLayout, cacheFile);
  }
  if (genType == "Unitary") {
    depth = randomLayout->size();
  }

  return {std::move(*randomLayout), numQubits, depth};
}

std::unique_ptr<CircuitBase> Random::Clone() const {
  return std::make_unique<Random>(*this);
}

std::vector<std::uint64_t> Random::ExpandIntegerField(
    const std::string& field,
    const std::string& fieldName,
    bool allowStep) {
  const auto parts = SplitStringEveryDelimiter(field, ':');
  if (parts.size() == 1) {
    return {ParseUInt64(parts[0], "Random " + fieldName + " value")};
  }

  if (parts.size() != 2 && parts.size() != 3) {
    throw std::invalid_argument("Random: Invalid " + fieldName + " range: " + field);
  }
  if (!allowStep && parts.size() == 3) {
    throw std::invalid_argument("Random: Invalid " + fieldName + " range (step not supported): " + field);
  }

  const std::uint64_t start = ParseUInt64(parts[0], "Random " + fieldName + " range start");
  const std::uint64_t end = ParseUInt64(parts[1], "Random " + fieldName + " range end");
  const std::uint64_t step = ((parts.size() == 3) ? ParseUInt64(parts[2], "Random " + fieldName + " range step") : 1);

  if (step == 0 || start > end) {
    throw std::invalid_argument("Random: Invalid " + fieldName + " range: " + field);
  }

  std::vector<std::uint64_t> values;
  for (std::uint64_t value = start; value <= end;) {
    values.push_back(value);
    if (end - value < step) {
      break;
    }
    value += step;
  }
  return values;
}

std::string Random::NormalizeIntegerField(const std::string& field, const std::string& fieldName, bool allowStep) {
  const auto parts = SplitStringEveryDelimiter(field, ':');
  if (parts.size() == 1) {
    return std::to_string(ExpandIntegerField(field, fieldName, allowStep).front());
  }

  const auto values = ExpandIntegerField(field, fieldName, allowStep);
  if (parts.size() == 2) {
    return std::to_string(values.front()) + ":" + std::to_string(values.back());
  }
  return std::to_string(values.front()) + ":" + std::to_string(values.back()) + ":" + parts[2];
}

std::filesystem::path GetRandomCircuitDir() {
  return GetCircuitsPath() / "Random";
}
