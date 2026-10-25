////////////////////////////////////////////////////////////
/// @file CircuitBase.cpp
/// @brief Implementation of the CircuitBase class for quantum circuit simulation.
///
/// This file contains the implementation of the CircuitBase class methods,
/// which serves as the foundational abstract base class for arbitrary quantum
/// circuit simulation in FaultSim.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "CircuitBase.hpp"

#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Simulation/Visualization/CircuitVisualization.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <unordered_set>

CircuitBase::CircuitBase(
    const std::string& circuitConfig,
    const std::string& noiseScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& physicalMetric,
    const std::string& encodingScheme,
    const std::vector<std::string>& decoderNames,
    const std::string& simulatorIdentifier,
    const bool quickSimulation,
    const NoisePlacement noisePlacement,
    const double decompositionApproximationTolerance)
    : circuitIdentifier(circuitConfig),
      filesystemCircuitIdentifier(FilesystemPathSanitizer(circuitConfig)),
      quickSimulation(quickSimulation),
      noise(noiseScheme, noiseRange, physicalMetric, noisePlacement, decompositionApproximationTolerance),
      encoding(encodingScheme, simulatorIdentifier),
      decoding(decoderNames) {
}

void CircuitBase::Setup(
    const std::unordered_map<std::string, CircuitLayout>& circuitLayouts,
    const CircuitConfigurationMap& initalStateObservableConfigs,
    bool noisyLogicalInitialization,
    bool noisyLogicalObservables,
    const std::string& simulatorIdentifier,
    std::optional<std::uint64_t> declaredLogicalQubitCount) {
  encoding().Initialize(
      circuitLayouts,
      initalStateObservableConfigs,
      noise,
      noisyLogicalInitialization,
      noisyLogicalObservables,
      simulatorIdentifier,
      declaredLogicalQubitCount);
  noise.localization().Initialize(encoding, noise);
  if (const auto [minimum, maximum, resolution] = noise.GetChannelInfidelityRange();
      resolution > 1 && !noise.localization().IsStrengthReachable(noise, maximum)) {
    const auto targets = GenerateRange(minimum, maximum, resolution);
    std::size_t kept = 0;
    while (kept < targets.size() && noise.localization().IsStrengthReachable(noise, targets[kept])) {
      ++kept;
    }
    if (kept == 0) {
      throw std::runtime_error(
          noise.GetNoiseIdentifier() + ": no configured channel infidelity is reachable (minimum " +
          ToScientificString(minimum) + ").");
    }
    const double reachable = noise.localization().GetMaximumReachableStrength(noise, targets[kept - 1], targets[kept]);
    if (!Quiet()) {
      std::cout << noise.GetNoiseIdentifier() << ": channel infidelity above " << ToScientificString(reachable)
                << " is unreachable; using " << kept << " of " << resolution << " target points ("
                << ToScientificString(minimum) << " to " << ToScientificString(targets[kept - 1]) << ").\n";
    }
    noise.SetChannelInfidelityRange({minimum, targets[kept - 1], kept});
  }
  if (encoding().CheckDecoderSupport(decoding.GetDecoderIdentifiers())) {
    decoding.Initialize(encoding, noise, circuitIdentifier);
  }
  idealCircuitObservableExpectation = CalculateIdealCircuitObservableExpectation();
}

EncodingRunResult CircuitBase::Run(const std::string& simulatorIdentifier) {
  return encoding().Run(noise, decoding, simulatorIdentifier);
}

std::string CircuitBase::GetCircuitIdentifier(bool filesystemSafe) const {
  if (!filesystemSafe) {
    return circuitIdentifier;
  }
  return filesystemCircuitIdentifier;
}

const std::unordered_map<std::string, double>& CircuitBase::GetIdealCircuitObservableExpectation() const {
  return idealCircuitObservableExpectation;
}

bool CircuitBase::CheckQuickSimulation() const {
  return quickSimulation;
}

std::unordered_map<std::string, double> CircuitBase::CalculateIdealCircuitObservableExpectation() const {
  const std::size_t logicalQubitCount = encoding().GetLogicalQubitCount();
  auto logicalCircuit = encoding().GetLogicalCircuit();
  if (encoding().HasNoisyInitalization()) {
    logicalCircuit.erase(logicalCircuit.begin());
  }
  if (encoding().HasNoisyObservables()) {
    logicalCircuit.erase(logicalCircuit.end() - 1);
  }

  std::unordered_map<std::string, double> expectationValues;
  for (const auto& [initialization, observableConfigs] : encoding().GetCircuitConfigurations()) {
    for (const auto& [observable, circuitConfig] : observableConfigs) {
      double rowExpectation = 1.0;
      if (!observable.second.empty()) {
        Simulator state("StabilizerState", logicalQubitCount);
        CircuitLayout resetCircuit(1);
        for (const auto& [qubit, pauliSign] : initialization) {
          const auto& [pauli, sign] = pauliSign;
          std::string resetOperation = INITIALIZATION_OPERATIONS.at(std::string(sign ? "+" : "-") + pauli);
          resetCircuit.back()[resetOperation].push_back(qubit);
        }
        state().Evolve(resetCircuit);
        state().Evolve(logicalCircuit);
        const int eigenspaceSign = (observable.first ? -1 : 1);
        const double pauliExpectation = state().PeekPauliExpectation(observable);
        rowExpectation = std::abs(1.0 + eigenspaceSign * pauliExpectation) / 2.0;
      }
      expectationValues[circuitConfig] = rowExpectation;
    }
  }
  return expectationValues;
}
