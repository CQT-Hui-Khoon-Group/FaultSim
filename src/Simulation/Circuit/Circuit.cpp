////////////////////////////////////////////////////////////
/// @file Circuit.cpp
/// @brief Implementation of the Circuit class for dynamic quantum circuit simulation.
///
/// This file contains the implementation of the Circuit class methods,
/// which provides a dynamic interface for constructing and simulating
/// arbitrary quantum circuits in the FaultSim program.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Circuit.hpp"

Circuit::Circuit(
    const std::string& circuitConfig,
    const std::string& noiseScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& physicalMetric,
    const std::string& encodingScheme,
    const std::vector<std::string>& decoderNames,
    const std::string& simulatorIdentifier,
    const bool quickSimulation,
    const NoisePlacement noisePlacement,
    const double decompositionApproximationTolerance) {
  auto circuitIdentifier = ConstructCircuitIdentifier(circuitConfig);
  auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(circuitIdentifier);

  // Create the corresponding CircuitBase object based on circuitType
  if (circuitType == "BellPair") {
    circuitBase = std::make_unique<BellPair>(
        circuitIdentifier, noiseScheme, noiseRange, physicalMetric, encodingScheme,
        decoderNames, simulatorIdentifier, quickSimulation, noisePlacement, decompositionApproximationTolerance);
  } else if (circuitType == "Memory") {
    circuitBase = std::make_unique<Memory>(
        circuitIdentifier,
        noiseScheme,
        noiseRange,
        physicalMetric,
        encodingScheme,
        decoderNames,
        simulatorIdentifier,
        quickSimulation,
        noisePlacement,
        decompositionApproximationTolerance);
  } else if (circuitType == "Random") {
    circuitBase = std::make_unique<Random>(
        circuitIdentifier,
        noiseScheme,
        noiseRange,
        physicalMetric,
        encodingScheme,
        decoderNames,
        simulatorIdentifier,
        quickSimulation,
        noisePlacement,
        decompositionApproximationTolerance);
  } else if (circuitType == "CircuitFile") {
    circuitBase = std::make_unique<CircuitFile>(
        circuitIdentifier,
        noiseScheme,
        noiseRange,
        physicalMetric,
        encodingScheme,
        decoderNames,
        simulatorIdentifier,
        quickSimulation,
        noisePlacement,
        decompositionApproximationTolerance);
  }

  ////////////////////////////////////////////////////////////
  /// Add additional circuit types here.
  ///
  /// Example:
  /// else if (circuitType == "OtherCircuit") {
  ///   circuitBase = std::make_unique<OtherCircuit>(...);
  /// }
  ////////////////////////////////////////////////////////////
  else {
    throw std::invalid_argument(
        "The specified circuit '" + circuitType +
        "' has not been implemented or registered in the circuit factory. \n"
        "Please check src/Simulation/Circuit/ for the circuit implementation. And check \n"
        "src/Simulation/Circuit/Circuit.hpp to confirm the specified circuit is registered.\n");
  }
}

std::string Circuit::ConstructCircuitIdentifier(const std::string& circuitConfig, bool filesystemSafe) {
  auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(circuitConfig);

  std::string circuitIdentifier = circuitType;

  if (circuitType == "Memory") {
    circuitArgs = Memory::NormalizeArgumentFormat(circuitArgs);
  } else if (circuitType == "BellPair") {
    circuitArgs = BellPair::NormalizeArgumentFormat(circuitArgs);
  } else if (circuitType == "Random") {
    circuitArgs = Random::NormalizeArgumentFormat(circuitArgs);
  } else if (circuitType == "CircuitFile") {
    circuitArgs = CircuitFile::NormalizeArgumentFormat(circuitArgs);
    if (filesystemSafe) {
      return CircuitFile::GetFilesystemIdentifier(
          ConstructParameterizedIdentifier(circuitIdentifier, circuitArgs, "()", false),
          CircuitFile::LoadCircuitFile(CircuitFile::ResolveCircuitFilePath(circuitArgs)));
    }
  }

  return ConstructParameterizedIdentifier(circuitIdentifier, circuitArgs, "()", filesystemSafe);
}

std::vector<std::string> Circuit::GetComponentCircuitConfigurations(const std::string& compositeConfig) {
  auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(compositeConfig);

  if (circuitType == "Memory") {
    return Memory::GetComponentCircuitConfigurations(circuitArgs);
  } else if (circuitType == "BellPair") {
    return BellPair::GetComponentCircuitConfigurations(circuitArgs);
  } else if (circuitType == "Random") {
    return Random::GetComponentCircuitConfigurations(circuitArgs);
  } else if (circuitType == "CircuitFile") {
    return CircuitFile::GetComponentCircuitConfigurations(circuitArgs);
  }

  ////////////////////////////////////////////////////////////
  /// Add additional circuit types here if they support composite configurations.
  ///
  /// Example:
  /// else if (circuitType == "YourCircuitType") {
  ///   return YourCircuitClass::GetComponentCircuitConfigurations(circuitArgs);
  /// }
  ////////////////////////////////////////////////////////////
  else {
    throw std::invalid_argument(
        "Unknown composite circuit configuration '" + circuitType + "' in configuration string: " + compositeConfig);
  }
}

std::pair<std::size_t, std::size_t> Circuit::GetLogicalQubitAndGateCount(const std::string& circuitConfig) {
  const auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(ConstructCircuitIdentifier(circuitConfig));

  if (circuitType == "Memory") {
    return Memory::GetLogicalQubitAndGateCount(circuitArgs);
  } else if (circuitType == "BellPair") {
    return BellPair::GetLogicalQubitAndGateCount(circuitArgs);
  } else if (circuitType == "Random") {
    return Random::GetLogicalQubitAndGateCount(circuitArgs);
  } else if (circuitType == "CircuitFile") {
    return CircuitFile::GetLogicalQubitAndGateCount(circuitArgs);
  }
  throw std::invalid_argument("Circuit::GetLogicalQubitAndGateCount: unknown circuit type: " + circuitType);
}

std::vector<std::vector<double>> Circuit::AggregateData(
    const std::string& circuitConfig,
    const std::unordered_map<std::string, std::vector<std::vector<double>>>& componentResults,
    std::tuple<int, int, int> uncertaintyColumns,
    double confidenceLevel,
    const ComponentCovariances* componentCovariances) {
  auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(circuitConfig);

  if (circuitType == "Memory") {
    return Memory::AggregateData(circuitArgs, componentResults, uncertaintyColumns, confidenceLevel, componentCovariances);
  } else if (circuitType == "BellPair") {
    const auto component = BellPair::GetComponentCircuitConfigurations(circuitArgs).front();
    if (componentResults.size() != 1 || !componentResults.contains(component))
      throw std::invalid_argument("BellPair aggregation requires its single matching component: " + component);
    return componentResults.at(component);
  } else if (circuitType == "Random") {
    return Random::AggregateData(circuitArgs, componentResults, uncertaintyColumns, confidenceLevel);
  } else if (circuitType == "CircuitFile") {
    return CircuitFile::AggregateData(circuitArgs, componentResults, uncertaintyColumns, confidenceLevel);
  }

  ////////////////////////////////////////////////////////////
  /// Add additional circuit types here if they implement custom aggregation logic.
  ///
  /// Example:
  /// else if (circuitType == "YourCircuitType") {
  ///   return YourCircuitClass::AggregateData(circuitArgs, componentResults);
  /// }
  ////////////////////////////////////////////////////////////
  else {
    throw std::invalid_argument(
        "Unknown circuit type '" + circuitType + "' in AggregateData call for configuration: " + circuitConfig);
  }
}

std::pair<std::string, std::unordered_map<std::string, std::unordered_map<std::string, double>>> Circuit::GetRelevantCircuitInfo(
    const std::vector<std::string>& circuitConfigs,
    const std::string& circuitAttribute) {
  std::string formattedCircuitAttribute;
  std::unordered_map<std::string, std::unordered_map<std::string, double>> relevantCircuitInfo;

  if (circuitAttribute == "QubitCount") {
    formattedCircuitAttribute = "Qubit Count";
  }

  for (const auto& circuitConfig : circuitConfigs) {
    const auto componentCircuitConfigs = GetComponentCircuitConfigurations(circuitConfig);
    for (const auto& componentCircuitConfig : componentCircuitConfigs) {
      const auto circuitIdentifier = ConstructCircuitIdentifier(componentCircuitConfig);
      const auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(circuitIdentifier);

      std::string circuitIdentifierWithoutAttribute = circuitType;
      double extractedAttributeValue = 1;
      if (circuitType == "Random") {
        std::uint64_t extractedAttributeUint = 0;
        std::tie(circuitIdentifierWithoutAttribute, extractedAttributeUint) =
            Random::ExtractAttribute(circuitArgs, circuitAttribute);
        extractedAttributeValue = extractedAttributeUint;
      } else {
        throw std::invalid_argument(
            "Unknown circuit configuration '" + circuitType + "' in configuration string: " + componentCircuitConfig);
      }

      relevantCircuitInfo[circuitIdentifierWithoutAttribute][circuitIdentifier] = extractedAttributeValue;
    }
  }

  return std::make_pair(formattedCircuitAttribute, relevantCircuitInfo);
}

Circuit::Circuit(const Circuit& other) {
  circuitBase = nullptr;
  if (other.circuitBase) {
    circuitBase = other.circuitBase->Clone();
  }
}

Circuit& Circuit::operator=(const Circuit& other) {
  if (this != &other) {
    circuitBase.reset();
    if (other.circuitBase) {
      circuitBase = other.circuitBase->Clone();
    }
  }
  return *this;
}

CircuitBase& Circuit::operator()() {
  if (!circuitBase) {
    throw std::runtime_error("Circuit is not initialized.");
  }
  return *circuitBase;
}

const CircuitBase& Circuit::operator()() const {
  if (!circuitBase) {
    throw std::runtime_error("Circuit is not initialized.");
  }
  return *circuitBase;
}

bool Circuit::HasSPAMErrors(const std::string& componentCircuitConfig, Noise& noise) {
  const std::string identifier = ConstructCircuitIdentifier(componentCircuitConfig);
  const auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(identifier);
  if (circuitType == "Memory") {
    return Memory::HasSPAMErrors(circuitArgs, noise);
  }
  if (circuitType == "BellPair") {
    return BellPair::HasSPAMErrors(circuitArgs, noise);
  }
  if (circuitType == "Random") {
    return Random::HasSPAMErrors(circuitArgs, noise);
  }
  if (circuitType == "CircuitFile") {
    return CircuitFile::HasSPAMErrors(circuitArgs, noise);
  }
  throw std::invalid_argument(
      "Circuit::HasSPAMErrors: unsupported circuit type '" + circuitType + "' in '" + componentCircuitConfig + "'");
}

bool Circuit::ComponentsShareCircuitBody(const std::string& circuitConfig, Noise& noise) {
  const std::string circuitIdentifier = ConstructCircuitIdentifier(circuitConfig);
  const auto [circuitType, circuitArgs] = ParseParameterizedIdentifier(circuitIdentifier);
  if (circuitType == "Memory") {
    return Memory::ComponentsShareCircuitBody(circuitArgs, noise);
  }
  if (circuitType == "BellPair") {
    return true;  // Exactly one component; there are no distinct bodies to merge.
  }
  if (circuitType == "Random") {
    return Random::ComponentsShareCircuitBody(circuitArgs, noise);
  }
  if (circuitType == "CircuitFile") {
    return CircuitFile::ComponentsShareCircuitBody(circuitArgs, noise);
  }
  throw std::invalid_argument(
      "Circuit::ComponentsShareCircuitBody: unsupported circuit type '" + circuitType + "' in '" + circuitConfig + "'");
}

std::vector<std::string> Circuit::ResolveCompositeCircuitConfigurations(
    const std::string& circuitConfig,
    Noise& noise) {
  const auto componentCircuitConfigs = GetComponentCircuitConfigurations(circuitConfig);
  if (componentCircuitConfigs.size() <= 1) {
    return {circuitConfig};
  }

  for (const auto& componentCircuitConfig : componentCircuitConfigs) {
    if (HasSPAMErrors(componentCircuitConfig, noise)) {
      return componentCircuitConfigs;
    }
  }

  if (!ComponentsShareCircuitBody(circuitConfig, noise)) {
    return componentCircuitConfigs;
  }

  return {circuitConfig};
}
