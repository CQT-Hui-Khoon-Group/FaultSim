////////////////////////////////////////////////////////////
/// @file CliNR.cpp
/// @brief Implementation of the CliNR (Clifford Noise Reduction) encoding scheme.
///
/// This file implements the CliNR protocol as described in the paper
/// "Low-cost noise reduction for Clifford circuits" by Delfosse and Tham.
/// CliNR provides noise reduction for Clifford circuits using gate teleportation
/// and random stabilizer measurements with lower overhead than full error correction.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Circuit.hpp>

#include <cstdlib>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Simulation/Visualization/CircuitVisualization.hpp>

#include "CliNR.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <stdexcept>

CliNR::CliNR(
    const std::string& encodingArgs,
    const std::string& simulatorIdentifier)
    : EncodingBase(ConstructParameterizedIdentifier("CliNR", encodingArgs), simulatorIdentifier) {
  const auto [gateOverheadArg, stabilizerSetArg] = ParseAttributes(encodingArgs);
  gateOverheadThreshold = gateOverheadArg;
  if (stabilizerSetArg.size() == 1) {
    stabilizerSetIndex = stabilizerSetArg[0];
  } else {
    throw std::invalid_argument("CliNR::CliNR: cannot initalize CliNR with multiple stabilizer sets: " + encodingArgs);
  }
}

std::string CliNR::NormalizeArgumentFormat(
    const std::string& encodingArgs) {
  const auto [gateOverheadArg, stabilizerSetArg] = ParseAttributes(encodingArgs);
  std::string normalizedArgs = ToFixedPrecisionString(gateOverheadArg);
  normalizedArgs += "|" + std::to_string(stabilizerSetArg[0]);
  if (stabilizerSetArg.size() > 1) {
    normalizedArgs += ":" + std::to_string(stabilizerSetArg.back());
  }
  return normalizedArgs;
}

std::vector<std::string> CliNR::GetComponentEncodingSchemes(
    const std::string& encodingArgs) {
  const auto [gateOverheadArg, stabilizerSetArg] = ParseAttributes(encodingArgs);
  std::vector<std::string> componentEncodingSchemes;
  for (const auto& stabilizerSet : stabilizerSetArg) {
    componentEncodingSchemes.push_back(ConstructParameterizedIdentifier("CliNR", ToFixedPrecisionString(gateOverheadArg) + "|" + std::to_string(stabilizerSet)));
  }
  return componentEncodingSchemes;
}

bool CliNR::CheckRejectionSupport() {
  return true;
}

std::pair<double, std::vector<std::size_t>> CliNR::ParseAttributes(
    const std::string& encodingArgs) {
  const auto [left, right] = SplitStringFirstDelimiter(encodingArgs, '|');
  if (left.empty() && right.empty()) {
    throw std::invalid_argument("CliNR::ParseAttributes: empty configuration");
  }
  const double g = ParsePositiveFloatingPoint(
      left,
      "CliNR::ParseAttributes gate overhead");

  std::vector<std::size_t> sets;
  if (right.empty()) {
    sets.reserve(NUM_RAND_STABILIZER_SETS);
    for (std::size_t k = 1; k <= NUM_RAND_STABILIZER_SETS; k++) {
      sets.push_back(k);
    }
    return {g, std::move(sets)};
  }

  if (right.find(':') == std::string::npos) {
    const std::size_t k = ParsePositiveSize(
        right,
        "CliNR::ParseAttributes stabilizer set index");
    return {g, {k}};
  }

  const auto [aStr, bStr] = SplitStringFirstDelimiter(right, ':');
  if (aStr.empty() || bStr.empty() || bStr.find(':') != std::string::npos) {
    throw std::invalid_argument("CliNR::ParseAttributes: invalid stabilizer set range: " + encodingArgs);
  }
  const std::size_t a = ParsePositiveSize(
      aStr,
      "CliNR::ParseAttributes stabilizer set range start");
  const std::size_t b = ParsePositiveSize(
      bStr,
      "CliNR::ParseAttributes stabilizer set range end");
  if (a > b) {
    throw std::invalid_argument("CliNR::ParseAttributes: empty stabilizer set range: " + encodingArgs);
  }
  sets.reserve(b - a + 1);
  for (std::size_t k = a;; k++) {
    sets.push_back(k);
    if (k == b) {
      break;
    }
  }
  return {g, std::move(sets)};
}

std::unordered_map<QubitCoordinates, std::int8_t> CliNR::DecodeLogicalRegister(
    const std::vector<QubitCoordinates>& logicalQubits,
    const std::unordered_map<QubitCoordinates, std::int8_t>& measurementRegister) {
  std::unordered_map<QubitCoordinates, std::int8_t> logicalMeasurementRegister;
  logicalMeasurementRegister.reserve(logicalQubits.size());
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    QubitCoordinates block0Qubit = logicalQubit;
    block0Qubit.push_back(0);
    const auto outcomeIt = measurementRegister.find(block0Qubit);
    if (outcomeIt != measurementRegister.end()) {
      logicalMeasurementRegister.emplace(logicalQubit, outcomeIt->second);
    }
  }
  return logicalMeasurementRegister;
}

PauliOperator CliNR::EncodeObservable(
    const PauliOperator& observable) const {
  PauliOperator encodedPauli{false, {}};
  for (const auto& [logicalQubit, letter] : observable.second) {
    QubitCoordinates block0Qubit = logicalQubit;
    block0Qubit.push_back(0);
    encodedPauli = MultiplyPauliOperators(encodedPauli, PauliOperator{false, {{block0Qubit, letter}}});
  }
  return encodedPauli;
}

std::vector<std::vector<double>> CliNR::AggregateData(
    const std::string& encodingArgs,
    const std::unordered_map<std::string, std::vector<std::vector<double>>>& componentEncodingResults,
    std::tuple<int, int, int> uncertaintyColumns,
    double confidenceLevel) {
  (void)(encodingArgs);
  return UniformAverageKeyedDataVectors(componentEncodingResults, uncertaintyColumns, confidenceLevel);
}

std::unordered_map<std::string, std::unordered_map<std::string, TrialData>> CliNR::Run(
    Noise& noise,
    Decoding& decoding,
    const std::string& simulatorIdentifier) {
  (void)(decoding);
  if (uninitialized) {
    throw std::runtime_error("CliNR must be initialized before running");
  }

  const QubitCoordinates checkQubit = {0};
  std::unordered_map<std::string, std::unordered_map<std::string, TrialData>> results;

  const auto& encodedCircuitRef = encodedCircuit;
  const bool isStabilizerSimulation = (simulatorIdentifier == "StabilizerState");
  TrialData trialData;
  SampledFaultConfiguration faultConfiguration;
  double trialWeight = 1.0;

  bool reject = false;
  std::size_t numRejections = 0;
  do {
    if (isStabilizerSimulation) {
      std::tie(faultConfiguration, trialWeight) = noise.localization().SampleCircuit();
    }

    reject = false;
    for (const auto& [initialization, observableConfigs] : circuitConfigurations) {
      const std::uint64_t numEncodedQubits = encodedQubitCount;
      Simulator state(simulatorIdentifier, numEncodedQubits);

      std::size_t currentIndex = 0;
      if (!noisyInitalization) {
        state = encodedIdealInitalizationStates.at(initialization);
        state.ReseedMeasurementRNG();
      } else {
        const auto& initializationCircuit = encodedCircuitRef[currentIndex++][0];
        state().Evolve({initializationCircuit}, faultConfiguration, noise);
      }

      const std::size_t numSubcircuitsForCircuit = numSubcircuits;
      for (std::size_t subcircuitIndex = 0; subcircuitIndex < numSubcircuitsForCircuit; subcircuitIndex++) {
        const auto& bellPairPrepCircuit = encodedCircuitRef[currentIndex++][0];
        state().Evolve({bellPairPrepCircuit}, faultConfiguration, noise);

        const auto& cliffordSubcircuit = encodedCircuitRef[currentIndex++][0];
        state().Evolve({cliffordSubcircuit}, faultConfiguration, noise);

        const auto& stabilizerCheckCircuit = encodedCircuitRef[currentIndex++][0];
        state().Evolve({stabilizerCheckCircuit}, faultConfiguration, noise);

        const auto& checkRoundRegister = state().GetMeasurementRegister();
        if (checkRoundRegister.empty()) {
          throw std::runtime_error("CliNR::Run: Stabilizer check produced no measurement outcomes");
        }
        const auto& randomStabilizers = postEntangledRandomStabilizers.at(subcircuitIndex);

        std::size_t randomStabilizerIndex = randomStabilizers.size();
        for (auto iter = checkRoundRegister.rbegin();
             iter != checkRoundRegister.rend() && randomStabilizerIndex > 0;
             iter++) {
          --randomStabilizerIndex;
          const std::int8_t measurementOutcome = iter->second.at(checkQubit);
          const std::int8_t measurementSign = measurementOutcome < 0 ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1);
          const int randomStabilizerSign = (randomStabilizers[randomStabilizerIndex].first ? -1 : 1);
          if (measurementSign != randomStabilizerSign) {
            reject = true;
            numRejections++;
            break;
          } else if (std::abs(measurementOutcome) == 2) {
            numRejections++; // If the measurement was random; then the exists a shot where the measurement doesn't align and would have been rejected.
          }
        }
        if (reject) {
          break;
        }

        const auto& teleportationCircuit = encodedCircuitRef[currentIndex++][0];
        state().Evolve({teleportationCircuit}, faultConfiguration, noise);

        const auto& teleportRoundRegister = state().GetMeasurementRegister();
        if (teleportRoundRegister.empty()) {
          throw std::runtime_error("CliNR::Run: Teleportation round produced no measurement outcomes");
        }
        const auto correctionCircuit = ConstructCorrectionCircuit(subcircuitIndex, teleportRoundRegister.rbegin()->second);
        if (!correctionCircuit.empty()) {
          state().Evolve({correctionCircuit});
        }

        state().Evolve({encodedSwapCircuit});
      }
      if (reject) {
        break;
      }

      trialData.trialWeight = trialWeight;
      trialData.SetFaultConfiguration(faultConfiguration);
      trialData.numRejections = numRejections;
      for (const auto& [observable, circuitConfig] : observableConfigs) {
        double trialSample = 1.0;

        if (noisyObservables) {
          const auto& measurmentCircuit = encodedCircuitRef.back()[0];
          state().Evolve({measurmentCircuit}, faultConfiguration, noise);
          const auto& measurementRegister = state().GetMeasurementRegister().crbegin()->second;
          const auto logicalMeasurementRegister = DecodeLogicalRegister(logicalQubits, measurementRegister);
          if (observable.second.empty()) {
            trialSample = ComputeSampleFidelity(initialization, logicalQubits, logicalMeasurementRegister);
          } else {
            trialSample = ComputeSampleObservableExpectation(observable, logicalMeasurementRegister);
            const int eigenspaceSign = observable.first ? -1 : 1;
            trialSample = std::abs(1.0 + (eigenspaceSign * trialSample)) / 2.0;
          }
        } else if (observable.second.empty()) {
          const auto& encodedObservableCircuit = encodedIdealObservableCircuits.at({initialization, observable});
          Simulator idealObservableState = state;
          idealObservableState().Evolve(encodedObservableCircuit[0]);
          const auto& measurementRegister = idealObservableState().GetMeasurementRegister().crbegin()->second;
          const auto logicalMeasurementRegister = DecodeLogicalRegister(logicalQubits, measurementRegister);
          trialSample = ComputeSampleFidelity(initialization, logicalQubits, logicalMeasurementRegister);
        } else {
          const double pauliExpectation = state().PeekPauliExpectation(EncodeObservable(observable));
          const int eigenspaceSign = observable.first ? -1 : 1;
          trialSample = std::abs(1.0 + (eigenspaceSign * pauliExpectation)) / 2.0;
        }

        trialData.trialExpectation = trialSample;
        results[NATIVE_DECODER_IDENTIFIER][circuitConfig] = trialData;
      }
    }
  } while (reject);

  if (Verbose() && isStabilizerSimulation) {
    std::filesystem::path faultTex = LOGGING_PATH / "CircuitDiagrams" / GetEncodingIdentifier(true) /
        noise.GetNoiseCacheIdentifier(true) /
        noise.GetPhysicalMetric(true) / "NoisePlacement" / noise.GetNoisePlacementIdentifier() /
        ("fault_trial_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".tex");
    std::filesystem::create_directories(faultTex.parent_path());
    CircuitDiagramExportParams faultParams;
    faultParams.outputTex = std::move(faultTex);
    faultParams.mode = CircuitDiagramMode::FaultTrial;
    faultParams.encodedCircuit = &encodedCircuitRef;
    faultParams.evolveBatches = BuildEvolveBatchesCliNR(
        encodedCircuitRef,
        noisyInitalization,
        numSubcircuits,
        encodedSwapCircuit);
    faultParams.faultConfiguration = &faultConfiguration;
    faultParams.encodedLocalizedSchedule = &noise.localization().GetEncodedLocalizedSchedule();
    ExportCircuitDiagram(faultParams);
  }

  return results;
}

void CliNR::Setup(
    Noise& noise) {
  std::tie(numSubcircuits, numRandomStabilizers, encodedQubitCount) = CalculateCliNRParameters(logicalCircuit, noise);
}

void CliNR::EncodeCircuit(
    Noise& noise) {
  (void)(noise);
  inverseCliffordSubcircuits.clear();
  postEntangledStabilizerGenerators.clear();
  postEntangledRandomStabilizers.clear();
  propagatedTeleportCorrectionPaulis.clear();
  encodedIdealObservableCircuits.clear();

  const auto& logicalCircuitRef = logicalCircuit;
  const auto& logicalQubitsRef = logicalQubits;

  const std::size_t numSubcircuitsForCircuit = numSubcircuits;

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
    std::vector<CircuitLayout> initializationSubcircuit = {AppendQubitCoordinate(initializationCircuitLayout, 0)};
    encodedCircuitLocal.push_back(initializationSubcircuit);
  }

  std::set<QubitCoordinates> block2Qubits;
  for (const auto& qubit : logicalQubitsRef) {
    auto block2Qubit = qubit;
    block2Qubit.push_back(2);
    block2Qubits.insert(block2Qubit);
  }
  
  auto bodySubcircuits = SplitCircuitIntoSubcircuits(bodyCircuitLayout, numSubcircuitsForCircuit);
  std::size_t subcircuitIndex = 0;
  for (auto& bodySubcircuit : bodySubcircuits) {
    std::vector<std::vector<CircuitLayout>> encodedSubcircuit;

    std::vector<CircuitLayout> bellStatePrepSubcircuit = {ConstructBellStatePreparationCircuit(logicalQubitsRef)};
    encodedSubcircuit.push_back(bellStatePrepSubcircuit);

    CircuitLayout cliffordSubcircuitLayout = AppendQubitCoordinate(bodySubcircuit, 2);
    for (auto& instructionCycle : cliffordSubcircuitLayout) {
      std::set<QubitCoordinates> identityQubits = block2Qubits;
      for (const auto& [operation, qubits] : instructionCycle) {
        for (const auto& qubit : qubits) {
          identityQubits.erase(qubit);
        }
      }
      for (const auto& qubit : identityQubits) {
        instructionCycle["I"].push_back(qubit);
      }
    }
    std::vector<CircuitLayout> cliffordSubcircuit = {cliffordSubcircuitLayout};
    encodedSubcircuit.push_back(cliffordSubcircuit);

    inverseCliffordSubcircuits[subcircuitIndex] = ConstructInverseCircuit(cliffordSubcircuit[0]);

    postEntangledStabilizerGenerators[subcircuitIndex] = ComputePostEntangledStabilizerGenerators(
        logicalQubitsRef,
        cliffordSubcircuit[0],
        encodedQubitCount);

    propagatedTeleportCorrectionPaulis[subcircuitIndex] = ComputePropagatedTeleportCorrectionPaulis(logicalQubitsRef, cliffordSubcircuit[0]);

    std::vector<CircuitLayout> stabilizerCheckSubcircuit = {ConstructStabilizerCheckCircuit(subcircuitIndex)};
    encodedSubcircuit.push_back(stabilizerCheckSubcircuit);

    std::vector<CircuitLayout> teleportationSubcircuit = {ConstructTeleportationCircuit(logicalQubitsRef)};
    encodedSubcircuit.push_back(teleportationSubcircuit);

    encodedCircuitLocal.insert(encodedCircuitLocal.end(), encodedSubcircuit.begin(), encodedSubcircuit.end());
    subcircuitIndex++;
  }

  if (noisyObservables) {
    std::vector<CircuitLayout> observableSubcircuit = {AppendQubitCoordinate(observableCircuitLayout, 0)};
    encodedCircuitLocal.push_back(observableSubcircuit);
  } else {
    for (const auto& [initialization, observableConfigs] : circuitConfigurations) {
      (void)(initialization);
      for (const auto& [observable, circuitConfig] : observableConfigs) {
        (void)(circuitConfig);
        if (encodedIdealObservableCircuits.contains({initialization, observable})) {
          continue;
        }
        encodedIdealObservableCircuits[{initialization, observable}] = ConstructEncodedObservableCircuit(initialization, observable);
      }
    }
  }

  encodedCircuit = std::move(encodedCircuitLocal);

  encodedSwapCircuit = ConstructEncodedSwapCircuit(logicalQubitsRef);
}

Simulator CliNR::EncodeState(
    const PauliEigenstate& initializationState,
    Noise& noise,
    const std::string& simulatorIdentifier) {
  (void)(noise);
  Simulator encodedState(simulatorIdentifier, encodedQubitCount);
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
    QubitCoordinates encodedQubit = logicalQubit;
    encodedQubit.push_back(0);
    const std::vector<QubitCoordinates> encodedQubits = {encodedQubit};
    const std::string resetOperation = INITIALIZATION_OPERATIONS.at(label);
    const CircuitLayout initializationCircuit = {{{resetOperation, encodedQubits}}};
    encodedState().Evolve({initializationCircuit});
  }
  encodedState().SetCycleIndex(0);
  return encodedState;
}

std::unique_ptr<EncodingBase> CliNR::Clone() const {
  return std::make_unique<CliNR>(*this);
}

std::tuple<std::size_t, std::size_t, std::uint64_t> CliNR::CalculateCliNRParameters(
    const CircuitLayout& circuitLayout,
    const Noise& noise) {
  CircuitLayout bodyCircuitLayout = circuitLayout;

  if (noisyInitalization) {
    bodyCircuitLayout.erase(bodyCircuitLayout.begin());
  }
  if (noisyObservables) {
    bodyCircuitLayout.pop_back();
  }

  // CliNR protocol core parameters derived from the finite expected-cost bound in Appendix B.
  constexpr std::size_t CLI_NR_COMPLETION_OVERHEAD = 5;   // 5n operations after successful verification.
  constexpr std::size_t CLI_NR_ENCODING_OVERHEAD = 3;     // 3n qubits for encoding
  
  // Extract noise range parameters from the noise object
  auto [minNoiseRange, maxNoiseRange, resolution] = noise.GetChannelInfidelityRange();
  
  // Extract circuit parameters from the layout
  auto qubitCoordinates = GetQubitCoordinates(bodyCircuitLayout);
  const std::size_t numLogicalQubits = qubitCoordinates.size();
  if (numLogicalQubits == 0) {
    throw std::runtime_error("CliNR::CalculateCliNRParameters: logical circuit has no qubits.");
  }
  std::size_t gateCount = 0;
  std::size_t identityGateCount = 0;
  for (const auto& instructionCycle : bodyCircuitLayout) {
    std::set<QubitCoordinates> usedQubits;
    for (const auto& [operation, qubits] : instructionCycle) {
      if (operation == "I" || operation.empty()) {
        continue;
      }
      if (TWO_QUBIT_OPERATIONS.contains(operation)) {
        gateCount += qubits.size() / 2;
      } else {
        gateCount += qubits.size();
      }
      for (const auto& qubit : qubits) {
        usedQubits.insert(qubit);
      }
    }
    identityGateCount += numLogicalQubits - usedQubits.size();
  }
  gateCount += identityGateCount;
  
  // Calculate fault locations and random stabilizers using CliNR formula
  std::size_t numRandomStabilizers = 1;
  const double randomStabilizerEstimate =
      std::log2(static_cast<double>(gateCount) / numLogicalQubits);
  if (randomStabilizerEstimate > 1.0) {
    numRandomStabilizers = std::floor(randomStabilizerEstimate);
  }
  std::size_t numSubcircuits = 1;
  
  // CliNR algorithm: find optimal number of subcircuits that satisfies gate overhead condition
  for (std::size_t t = 1; t < bodyCircuitLayout.size(); t++) {
    const std::size_t splitGateCount = (gateCount + t - 1) / t;
    
    // CliNR base cost formula: 3n + split_faults + (n+4)*r.
    // The numerical CliNR construction samples propagated Bell stabilizer generators,
    // whose support is bounded by n+1 rather than the theorem's worst-case 2n.
    const std::size_t stabilizerMeasurementCost = numLogicalQubits + 4;
    const std::size_t cliNRBaseCost = (CLI_NR_ENCODING_OVERHEAD * numLogicalQubits) +
                                      splitGateCount +
                                      (stabilizerMeasurementCost * numRandomStabilizers);
    
    // Expected gate overhead for t subcircuits:
    // t * (5n + m0 / (1 - p)^m0) / s.
    double gateOverheadUpper = t *
                               ((CLI_NR_COMPLETION_OVERHEAD * numLogicalQubits) +
                                (cliNRBaseCost / std::pow(1.0 - maxNoiseRange, cliNRBaseCost))) /
                               gateCount;
    
    double gateOverheadLower = t *
                               ((CLI_NR_COMPLETION_OVERHEAD * numLogicalQubits) +
                                (cliNRBaseCost / std::pow(1.0 - minNoiseRange, cliNRBaseCost))) /
                               gateCount;

    // Check if both noise bounds satisfy the CliNR gate overhead condition
    if (gateOverheadUpper <= gateOverheadThreshold) {
      if (gateOverheadLower > gateOverheadThreshold) {
        throw std::runtime_error("CliNR::CalculateCliNRParameters: Gate overhead condition not satisfied. Noise range too large.");
      }
      numSubcircuits = t;
      break;  // Found optimal number of subcircuits
    }
  }

  // Calculate total encoded qubits using CliNR formula: 3n + 1
  const std::uint64_t numEncodedQubits = (CLI_NR_ENCODING_OVERHEAD * numLogicalQubits) + 1;
  
  return {numSubcircuits, numRandomStabilizers, numEncodedQubits};
}

std::vector<std::vector<CircuitLayout>> CliNR::ConstructEncodedObservableCircuit(
    const PauliEigenstate& initialization,
    const PauliOperator& observable) {
  std::vector<std::vector<CircuitLayout>> observableCircuit;
  if (observable.second.empty()) {
    observableCircuit.emplace_back();
    observableCircuit[0].emplace_back();
    CircuitLayout bodyLogical = logicalCircuit;
    if (noisyInitalization) {
      bodyLogical.erase(bodyLogical.begin());
    }
    if (noisyObservables) {
      bodyLogical.pop_back();
    }
    observableCircuit[0][0] = ConstructInverseCircuit(AppendQubitCoordinate(bodyLogical, 0));
    observableCircuit[0][0].emplace_back();
    for (const auto& logicalQubit : logicalQubits) {
      char axis = 'Z';
      const auto initIt = initialization.find(logicalQubit);
      if (initIt != initialization.end()) {
        axis = initIt->second.first;
      }
      const std::string measurmentOperation = SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE.at(axis);
      QubitCoordinates block0Qubit = logicalQubit;
      block0Qubit.push_back(0);
      observableCircuit[0][0].back()[measurmentOperation].push_back(block0Qubit);
    }
  }

  return observableCircuit;
}

CircuitLayout CliNR::ConstructBellStatePreparationCircuit(
    const std::vector<QubitCoordinates>& logicalQubits) {
  CircuitLayout bellstatePrepCircuit(2);

  for (const auto& logicalQubit : logicalQubits) {
    QubitCoordinates encodedQubit1 = logicalQubit;
    QubitCoordinates encodedQubit2 = logicalQubit;
    encodedQubit1.push_back(1);  // Block 1
    encodedQubit2.push_back(2);  // Block 2

    // Reset all resource preparation qubits to |0>
    bellstatePrepCircuit[0]["RX"].push_back(encodedQubit1);
    bellstatePrepCircuit[0]["RZ"].push_back(encodedQubit2);

    // Prepare the entangled states
    bellstatePrepCircuit[1]["CNOT"].push_back(encodedQubit1);
    bellstatePrepCircuit[1]["CNOT"].push_back(encodedQubit2);
  }

  return bellstatePrepCircuit;
}

std::vector<PauliOperator> CliNR::ComputePostEntangledStabilizerGenerators(
    const std::vector<QubitCoordinates>& logicalQubits,
    const CircuitLayout& cliffordOnBlock2,
    std::uint64_t numEncodedQubits) {
  const CircuitLayout bellPrep = ConstructBellStatePreparationCircuit(logicalQubits);
  StabilizerState state(numEncodedQubits);
  state.Evolve({bellPrep});
  const auto& bellStatePrepStabilizerGenerators = state.GetStabilizerGenerators();
  for (const auto& stabilizer : bellStatePrepStabilizerGenerators) {
    if (stabilizer.second.size() != 2) {
      throw std::runtime_error("CliNR::ComputePostEntangledStabilizerGenerators: Stabilizer generator of bell state preparation has wrong number of qubits");
    }
  }

  const auto propagatedStabilizers = StabilizerState::ConjugatePauliOperators(
      bellStatePrepStabilizerGenerators,
      cliffordOnBlock2,
      false);
  for (const auto& stabilizer : propagatedStabilizers) {
    if (stabilizer.second.size() > logicalQubits.size() + 1) {
      throw std::runtime_error("CliNR::ComputePostEntangledStabilizerGenerators: Propagated stabilizer has wrong number of qubits");
    }
  }

  return propagatedStabilizers;
}

const std::vector<PauliOperator>& CliNR::GetPostEntangledRandomStabilizers(
    std::size_t subcircuitIndex) const {
  const auto stabilizerIt = postEntangledRandomStabilizers.find(subcircuitIndex);
  if (stabilizerIt == postEntangledRandomStabilizers.end()) {
    throw std::runtime_error(
        "CliNR::GetPostEntangledRandomStabilizers: unknown subcircuit index " +
        std::to_string(subcircuitIndex));
  }
  return stabilizerIt->second;
}

CircuitLayout CliNR::ConstructTeleportationCircuit(
    const std::vector<QubitCoordinates>& logicalQubits) {
  CircuitLayout teleportationCircuit(3);
  
  for (const auto& logicalQubit : logicalQubits) {
    QubitCoordinates encodedQubit0 = logicalQubit;
    QubitCoordinates encodedQubit1 = logicalQubit;
    encodedQubit0.push_back(0);  // Block 0
    encodedQubit1.push_back(1);  // Block 1
    
    // CNOT gates
    teleportationCircuit[0]["CNOT"].push_back(encodedQubit0);
    teleportationCircuit[0]["CNOT"].push_back(encodedQubit1);

    // Hadamard gate
    teleportationCircuit[1]["H"].push_back(encodedQubit0);

    // Measurements
    teleportationCircuit[2]["MZ"].push_back(encodedQubit0);
    teleportationCircuit[2]["MZ"].push_back(encodedQubit1);
  }
  
  return teleportationCircuit;
}

CircuitLayout CliNR::ConstructEncodedSwapCircuit(
    const std::vector<QubitCoordinates>& qubits) {
  CircuitLayout swapCircuit(1);
  
  for (const auto& logicalQubit : qubits) {
    QubitCoordinates encodedQubit0 = logicalQubit;
    QubitCoordinates encodedQubit2 = logicalQubit;
    encodedQubit0.push_back(0);  // Block 0
    encodedQubit2.push_back(2);  // Block 2
    
    swapCircuit[0]["SWAP"].push_back(encodedQubit0);
    swapCircuit[0]["SWAP"].push_back(encodedQubit2);
  }
  
  return swapCircuit;
}

std::vector<std::pair<PauliOperator, PauliOperator>> CliNR::ComputePropagatedTeleportCorrectionPaulis(
    const std::vector<QubitCoordinates>& logicalQubits,
    const CircuitLayout& cliffordCircuitLayout) const {
  std::vector<std::pair<PauliOperator, PauliOperator>> propagatedPaulisPerQubit;
  propagatedPaulisPerQubit.reserve(logicalQubits.size());

  for (const auto& logicalQubit : logicalQubits) {
    QubitCoordinates block2Qubit = logicalQubit;
    block2Qubit.push_back(2);
    
    const PauliOperator bareZ{false, {{block2Qubit, 'Z'}}};
    const PauliOperator bareX{false, {{block2Qubit, 'X'}}};

    const PauliOperator zConjugated = StabilizerState::ConjugatePauliOperators({bareZ}, cliffordCircuitLayout, false)[0];
    const PauliOperator xConjugated = StabilizerState::ConjugatePauliOperators({bareX}, cliffordCircuitLayout, false)[0];
    propagatedPaulisPerQubit.push_back({zConjugated, xConjugated});
  }
  return propagatedPaulisPerQubit;
}

CircuitLayout CliNR::ConstructCorrectionCircuit(
    std::size_t subcircuitIndex,
    const std::unordered_map<QubitCoordinates, std::int8_t>& teleportRoundRegister) {
  CircuitLayout correctionCircuit;
  const auto& propagatedPaulis = propagatedTeleportCorrectionPaulis.at(subcircuitIndex);

  for (std::size_t qubitIndex = 0; qubitIndex < logicalQubits.size(); ++qubitIndex) {
    const auto& qubit = logicalQubits[qubitIndex];
    auto block0Qubit = qubit;
    auto block1Qubit = qubit;
    block0Qubit.push_back(0);
    block1Qubit.push_back(1);

    const auto block0MeasurementOutcome = teleportRoundRegister.at(block0Qubit);
    const auto block1MeasurementOutcome = teleportRoundRegister.at(block1Qubit);
    const auto& [propagatedZ, propagatedX] = propagatedPaulis[qubitIndex];

    const bool block0MeasuredOne = block0MeasurementOutcome < 0;
    const bool block1MeasuredOne = block1MeasurementOutcome < 0;
    if (block0MeasuredOne || block1MeasuredOne) {
      correctionCircuit.emplace_back();
    }
    if (block0MeasuredOne) {
      for (const auto& [coord, pauliLetter] : propagatedZ.second) {
        correctionCircuit.back()[std::string(1, pauliLetter)].push_back(coord);
      }
    }
    if (block1MeasuredOne) {
      for (const auto& [coord, pauliLetter] : propagatedX.second) {
        correctionCircuit.back()[std::string(1, pauliLetter)].push_back(coord);
      }
    }
  }

  return correctionCircuit;
}

CircuitLayout CliNR::ConstructStabilizerCheckCircuit(
    const std::vector<PauliOperator>& stabilizers) {
  std::size_t totalScheduleDepth = 0;
  for (const auto& randomStabilizer : stabilizers) {
    totalScheduleDepth += randomStabilizer.second.size();
    totalScheduleDepth += 3;
  }

  CircuitLayout stabilizerCheckCircuit(totalScheduleDepth);
  std::size_t scheduleCycle = 0;
  const QubitCoordinates checkQubit = {0};
  for (const auto& randomStabilizer : stabilizers) {
    stabilizerCheckCircuit[scheduleCycle++]["RX"].push_back(checkQubit);

    for (const auto& [qubit, pauli] : randomStabilizer.second) {
      if (pauli == 'X') {
        stabilizerCheckCircuit[scheduleCycle]["CX"].push_back(checkQubit);
        stabilizerCheckCircuit[scheduleCycle]["CX"].push_back(qubit);
      } else if (pauli == 'Y') {
        stabilizerCheckCircuit[scheduleCycle]["CY"].push_back(checkQubit);
        stabilizerCheckCircuit[scheduleCycle]["CY"].push_back(qubit);
      } else if (pauli == 'Z') {
        stabilizerCheckCircuit[scheduleCycle]["CZ"].push_back(checkQubit);
        stabilizerCheckCircuit[scheduleCycle]["CZ"].push_back(qubit);
      }
      scheduleCycle++;
    }

    stabilizerCheckCircuit[scheduleCycle++]["H"].push_back(checkQubit);
    stabilizerCheckCircuit[scheduleCycle++]["MZ"].push_back(checkQubit);
  }
  return stabilizerCheckCircuit;
}

CircuitLayout CliNR::ConstructStabilizerCheckCircuit(
    std::size_t subcircuitIndex) {
  std::vector<PauliOperator> randomSubcircuitStabilizers = GetRandomStabilizers(subcircuitIndex);
  postEntangledRandomStabilizers[subcircuitIndex] = randomSubcircuitStabilizers;
  return ConstructStabilizerCheckCircuit(randomSubcircuitStabilizers);
}

std::vector<PauliOperator> CliNR::GetRandomStabilizers(
    std::size_t subcircuitIndex) {
  if (postEntangledRandomStabilizers.contains(subcircuitIndex)) {
    return postEntangledRandomStabilizers.at(subcircuitIndex);
  }

  std::string circuitIdentifier = circuitConfigurations.begin()->second[0].second;
  std::filesystem::path stabilizerFilePath = GetEncodingsPath() / GetEncodingIdentifier(true) /
      FilesystemPathSanitizer(circuitIdentifier) / std::to_string(subcircuitIndex) /
      ("Random_Stabilizer_Set_" + std::to_string(stabilizerSetIndex) + ".bin");

  try {
    if (ShouldInvalidateDataCache("Encoding", GetEncodingIdentifier(false))) {
      ClearCachePath(stabilizerFilePath);
    }
    if (std::filesystem::exists(stabilizerFilePath)) {
      const auto randomStabilizers = ReadStabilizersFromFile(stabilizerFilePath);
      postEntangledRandomStabilizers[subcircuitIndex] = std::move(randomStabilizers);
      return postEntangledRandomStabilizers.at(subcircuitIndex);
    }
  } catch (const std::exception& e) {
    // Corrupt cache; fall through to regenerate.
  }
  const auto randomStabilizers = GenerateRandomStabilizers(subcircuitIndex);
  WriteStabilizersToFile(stabilizerFilePath, randomStabilizers);
  postEntangledRandomStabilizers[subcircuitIndex] = std::move(randomStabilizers);
  return postEntangledRandomStabilizers.at(subcircuitIndex);
}

std::vector<PauliOperator> CliNR::ReadStabilizersFromFile(
    const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return {};
  }
  uint32_t n = 0;
  in.read(reinterpret_cast<char*>(&n), sizeof(n));
  std::vector<PauliOperator> out;
  out.resize(n);
  for (uint32_t i = 0; i < n; i++) {
    PauliOperator& p = out[i];
    std::uint8_t signByte = 0;
    in.read(reinterpret_cast<char*>(&signByte), sizeof(signByte));
    p.first = (signByte != 0);
    uint32_t m = 0;
    in.read(reinterpret_cast<char*>(&m), sizeof(m));
    for (uint32_t j = 0; j < m; j++) {
      uint32_t d = 0;
      in.read(reinterpret_cast<char*>(&d), sizeof(d));
      QubitCoordinates q;
      q.resize(d);
      for (uint32_t k = 0; k < d; k++) {
        in.read(reinterpret_cast<char*>(&q[k]), sizeof(std::uint16_t));
      }
      char ch = 0;
      in.read(&ch, 1);
      p.second[std::move(q)] = ch;
    }
  }
  if (!in.good()) {
    throw std::runtime_error("CliNR::ReadStabilizersFromFile: truncated or corrupt: " + path.string());
  }
  return out;
}

void CliNR::WriteStabilizersToFile(
    const std::filesystem::path& path,
    const std::vector<PauliOperator>& data) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    throw std::runtime_error("CliNR::WriteStabilizersToFile: could not open " + path.string());
  }
  const std::uint32_t n = CheckedIntegerCast<std::uint32_t>(
      data.size(),
      "CliNR::WriteStabilizersToFile stabilizer count");
  out.write(reinterpret_cast<const char*>(&n), sizeof(n));
  for (const auto& p : data) {
    const std::uint8_t signByte = p.first ? 1 : 0;
    out.write(reinterpret_cast<const char*>(&signByte), sizeof(signByte));
    const std::uint32_t m = CheckedIntegerCast<std::uint32_t>(
        p.second.size(),
        "CliNR::WriteStabilizersToFile Pauli term count");
    out.write(reinterpret_cast<const char*>(&m), sizeof(m));
    for (const auto& [coord, ch] : p.second) {
      const std::uint32_t d = CheckedIntegerCast<std::uint32_t>(
          coord.size(),
          "CliNR::WriteStabilizersToFile coordinate dimension");
      out.write(reinterpret_cast<const char*>(&d), sizeof(d));
      for (std::uint16_t c : coord) {
        out.write(reinterpret_cast<const char*>(&c), sizeof(c));
      }
      out.write(&ch, 1);
    }
  }
}

std::vector<PauliOperator> CliNR::GenerateRandomStabilizers(
    std::size_t subcircuitIndex) {
  if (!postEntangledStabilizerGenerators.contains(subcircuitIndex)) {
    throw std::runtime_error("CliNR::GenerateRandomStabilizers: Stabilizer generators not found");
  }
  const auto& stabilizerGenerators = postEntangledStabilizerGenerators.at(subcircuitIndex);
  const std::size_t numR = numRandomStabilizers;
  if (numR > 0 && stabilizerGenerators.empty()) {
    throw std::runtime_error("CliNR::GenerateRandomStabilizers: empty stabilizer generator list");
  }
  std::mt19937 gen(std::random_device{}());
  return PickRandomStabilizers(stabilizerGenerators, numR, gen);
}
