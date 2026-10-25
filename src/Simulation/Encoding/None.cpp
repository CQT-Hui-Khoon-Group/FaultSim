////////////////////////////////////////////////////////////
/// @file None.cpp
/// @brief Trivial pass-through encoding implementation.
///
/// Executes logical circuits without an error-correcting encoding. Preparation,
/// noise application and observable evaluation still use the common simulator
/// interfaces so unencoded results can be compared with encoded experiments.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "None.hpp"

#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Simulation/Visualization/CircuitVisualization.hpp>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <set>
#include <stdexcept>

None::None(const std::string& encodingArgs, const std::string& simulatorIdentifier)
    : EncodingBase("None", simulatorIdentifier) {
  supportedDecoderIdentifiers = {NATIVE_DECODER_IDENTIFIER};
  (void)None::NormalizeArgumentFormat(encodingArgs);
}

EncodingRunResult None::Run(Noise& noise, Decoding& decoding, const std::string& simulatorIdentifier) {
  return RunImpl<false>(noise, decoding, simulatorIdentifier, nullptr);
}

CircuitExecutionTrace None::TraceFaultConfiguration(
    const std::string& circuitConfig,
    const SampledFaultConfiguration& faults,
    Noise& noise,
    Decoding& decoding,
    const std::string& simulatorIdentifier,
    std::optional<std::uint64_t> seed) {
  auto trace = InitializeCircuitTrace(circuitConfig, faults, simulatorIdentifier, seed);
  decoding.SetDiagnosticOutput(&trace.decoders);
  EncodingRunResult result;
  try {
    result = RunImpl<true>(noise, decoding, simulatorIdentifier, &trace);
  } catch (...) {
    decoding.SetDiagnosticOutput(nullptr);
    throw;
  }
  decoding.SetDiagnosticOutput(nullptr);
  for (const auto& [decoder, circuits] : result.acceptedTrials) {
    const auto found = circuits.find(circuitConfig);
    if (found != circuits.end()) {
      trace.accepted = true;
      trace.expectations[decoder] = found->second.at(0).trialExpectation;
    }
  }
  return trace;
}

template <bool recordExecution>
EncodingRunResult None::RunImpl(
    Noise& noise,
    Decoding& decoding,
    const std::string& simulatorIdentifier,
    CircuitExecutionTrace* trace) {
  (void)(decoding);
  if (uninitialized) {
    throw std::runtime_error("None must be initialized before running");
  }

  EncodingRunResult results;

  const auto& encodedCircuitRef = encodedCircuit;
  const bool isStabilizerSimulation = (simulatorIdentifier == "StabilizerState");
  SampledFaultConfiguration faultConfiguration;
  double trialWeight = 1.0;
  if constexpr (recordExecution) {
    faultConfiguration = trace->faults;
  } else if (isStabilizerSimulation) {
    std::tie(faultConfiguration, trialWeight) = noise.localization().SampleCircuit();
  }

  TrialData trialData;
  trialData.trialWeight = trialWeight;
  trialData.SetFaultConfiguration(faultConfiguration);
  results.proposalSeeds.emplace_back();

  for (const auto& [initialization, observableConfigs] : circuitConfigurations) {
    if constexpr (recordExecution) {
      if (std::none_of(observableConfigs.begin(), observableConfigs.end(), [&](const auto& item) {
            return item.second == trace->circuitConfig;
          })) {
        continue;
      }
    }
    const auto& prepared = *preparedEncodedCircuits.at(initialization);
    const std::uint64_t numEncodedQubits = encodedQubitCount;
    const auto attemptSeed = (recordExecution ? *trace->seed : GenerateTrialSeed());
    for (const auto& [observable, circuitConfig] : observableConfigs) {
      results.proposalSeeds.back()[circuitConfig] = attemptSeed;
    }
    trialData.randomSeed = attemptSeed;
    Simulator state;

    std::size_t startingIndex = 0;
    std::size_t endingIndex = encodedCircuitRef.size();
    if (!noisyInitalization) {
      state = encodedIdealInitalizationStates.at(initialization);
      state.ReseedMeasurementRNG(attemptSeed);
      if constexpr (recordExecution) {
        state().SetExecutionRecord(&trace->execution);
      }
    } else {
      state = Simulator(simulatorIdentifier, numEncodedQubits);
      state().RegisterQubits(prepared.coordinates);
      state.ReseedMeasurementRNG(attemptSeed);
      if constexpr (recordExecution) {
        state().SetExecutionRecord(&trace->execution);
      }
      state().Evolve(*prepared.batches[0], faultConfiguration, noise);
      startingIndex++;
    }

    if (noisyObservables) {
      endingIndex--;
    }

    for (std::size_t subcircuitIndex = startingIndex; subcircuitIndex < endingIndex; subcircuitIndex++) {
      const auto& mainCircuitLayout = prepared.batches[subcircuitIndex];
      state().Evolve(*mainCircuitLayout, faultConfiguration, noise);
    }

    for (const auto& [observable, circuitConfig] : observableConfigs) {
      double trialSample = 1.0;

      if (noisyObservables) {
        const auto& measurmentCircuit = prepared.batches.back();
        state().Evolve(*measurmentCircuit, faultConfiguration, noise);
        const auto& measurementRegister = state().GetMeasurementRegister().rbegin()->second;
        if (observable.second.empty()) {
          trialSample = ComputeSampleFidelity(initialization, logicalQubits, measurementRegister);
        } else {
          trialSample = ComputeSampleObservableExpectation(observable, measurementRegister);
          const int eigenspaceSign = (observable.first ? -1 : 1);
          trialSample = std::abs(1.0 + (eigenspaceSign * trialSample)) / 2.0;
        }
      } else if (observable.second.empty()) {
        const auto& encodedObservableCircuit = encodedIdealObservableCircuits.at({initialization, observable});
        Simulator idealObservableState = state;
        idealObservableState().Evolve(encodedObservableCircuit[0]);
        const auto& measurementRegister = idealObservableState().GetMeasurementRegister().rbegin()->second;
        trialSample = ComputeSampleFidelity(initialization, logicalQubits, measurementRegister);
      } else {
        const double pauliExpectation = state().PeekPauliExpectation(observable);
        const int eigenspaceSign = (observable.first ? -1 : 1);
        trialSample = std::abs(1.0 + eigenspaceSign * pauliExpectation) / 2.0;
      }

      trialData.trialExpectation = trialSample;
      results.acceptedTrials[NATIVE_DECODER_IDENTIFIER][circuitConfig].push_back(trialData);
      if constexpr (recordExecution) {
        if (circuitConfig == trace->circuitConfig) {
          return results;
        }
      }
    }
  }

  return results;
}

void None::EncodeCircuit(Noise& noise) {
  (void)(noise);
  const auto& logicalCircuitRef = logicalCircuit;
  const auto& logicalQubitsRef = logicalQubits;

  CircuitLayout bodyCircuitLayout = logicalCircuitRef;
  CircuitLayout initializationCircuitLayout;
  CircuitLayout observableCircuitLayout;
  if (noisyInitalization) {
    initializationCircuitLayout = {logicalCircuitRef.front()};
    bodyCircuitLayout.erase(bodyCircuitLayout.begin());
  }
  if (noisyObservables) {
    observableCircuitLayout = {logicalCircuitRef.back()};
    bodyCircuitLayout.pop_back();
  }

  std::vector<std::vector<CircuitLayout>> encodedCircuitLocal;
  if (noisyInitalization) {
    std::vector<CircuitLayout> initializationSubcircuit = {initializationCircuitLayout};
    encodedCircuitLocal.push_back(initializationSubcircuit);
  }

  for (auto& cycle : bodyCircuitLayout) {
    std::set<QubitCoordinates> inactive(logicalQubitsRef.begin(), logicalQubitsRef.end());

    for (const auto& [operation, qubits] : cycle) {
      (void)operation;
      for (const auto& qubit : qubits) {
        inactive.erase(qubit);
      }
    }

    if (!inactive.empty()) {
      auto& identities = cycle["I"];
      identities.insert(identities.end(), inactive.begin(), inactive.end());
    }
  }

  std::vector<CircuitLayout> bodySubcircuits = {bodyCircuitLayout};
  encodedCircuitLocal.push_back(bodySubcircuits);

  if (noisyObservables) {
    std::vector<CircuitLayout> observableSubcircuit = {observableCircuitLayout};
    encodedCircuitLocal.push_back(observableSubcircuit);
  } else {
    for (const auto& [initialization, observableConfigs] : circuitConfigurations) {
      for (const auto& [observable, circuitConfig] : observableConfigs) {
        (void)(circuitConfig);
        if (encodedIdealObservableCircuits.contains({initialization, observable})) {
          continue;
        }

        CircuitLayout observableLayout;
        if (observable.second.empty()) {
          observableLayout = ConstructInverseCircuit(bodyCircuitLayout);
          InstructionCycle measurementCycle;
          for (const auto& logicalQubit : logicalQubitsRef) {
            char axis = 'Z';
            const auto initIt = initialization.find(logicalQubit);
            if (initIt != initialization.end()) {
              axis = initIt->second.first;
            }
            const std::string measurementOperation = SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE.at(axis);
            measurementCycle[measurementOperation].push_back(logicalQubit);
          }
          observableLayout.push_back(measurementCycle);
        }

        encodedIdealObservableCircuits[{initialization, observable}] = {{observableLayout}};
      }
    }
  }

  encodedCircuit = std::move(encodedCircuitLocal);
  encodedQubitCount = logicalQubits.size();
}

Simulator None::EncodeState(
    const PauliEigenstate& initializationState,
    Noise& noise,
    const std::string& simulatorIdentifier) {
  (void)(noise);
  const std::size_t numLogicalQubits = logicalQubits.size();
  Simulator encodedState(simulatorIdentifier, numLogicalQubits);
  if (preparationRecord) {
    encodedState().SetExecutionRecord(preparationRecord);
  }

  for (const auto& logicalQubit : logicalQubits) {
    char axis = 'Z';
    bool plusEigen = true;
    const auto initIt = initializationState.find(logicalQubit);
    if (initIt != initializationState.end()) {
      axis = initIt->second.first;
      plusEigen = initIt->second.second;
    }
    if (axis == 'Z' && plusEigen) {
      continue;
    }
    const std::string label = (plusEigen ? std::string("+") : std::string("-")) + std::string(1, axis);
    const std::string resetOperation = INITIALIZATION_OPERATIONS.at(label);
    const CircuitLayout initializationCircuit = {{{resetOperation, std::vector<QubitCoordinates>{logicalQubit}}}};
    encodedState().Evolve(initializationCircuit);
  }

  encodedState().SetCycleIndex(0);

  return encodedState;
}

std::unique_ptr<EncodingBase> None::Clone() const {
  return std::make_unique<None>(*this);
}

std::string None::NormalizeArgumentFormat(const std::string& encodingArgs) {
  if (!encodingArgs.empty()) {
    throw std::invalid_argument("None: Invalid encoding arguments : " + encodingArgs);
  }
  return encodingArgs;
}

FidelityPredictor None::GetFidelityPredictor(const std::string& args, const FidelityFitRequest& request) {
  (void)args;
  FidelityFitRequest bounded = request;
  bounded.tailFidelity = 0.0;
  return GetBoundedStretchedFidelityPredictor(bounded);
}
