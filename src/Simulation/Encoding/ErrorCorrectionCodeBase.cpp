////////////////////////////////////////////////////////////
/// @file ErrorCorrectionCodeBase.cpp
/// @brief Implementation for the ErrorCorrectionCodeBase class.
///
/// Connects encoded state preparation, syndrome extraction and logical readout
/// to decoder training. Shared helpers enumerate fault outcomes, validate persisted
/// calibration models, and expose execution metadata for replay and rendering.
/// Structural operator support certifies error sectors for eligible independent-wire
/// circuits, while explicit synthetic flags preserve decoder-only event identity.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "ErrorCorrectionCodeBase.hpp"

#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Channel/ChannelCalculations.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Progress/ProgressBar.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Simulation/Visualization/CircuitVisualization.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <exception>
#include <execution>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

////////////////////////////////////////////////////////////
/// @brief Largest trace overlap of a two-qubit Pauli with a two-qubit Clifford matrix that counts as zero when the
///        structural support analysis follows fault parts through that gate.
////////////////////////////////////////////////////////////
static constexpr double STRUCTURAL_SUPPORT_PAULI_OVERLAP_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Probability given to each artificial boundary outcome that AddMissingDetectorBoundaryFaultEvents() adds.
////////////////////////////////////////////////////////////
static constexpr double ARTIFICIAL_BOUNDARY_OUTCOME_PROBABILITY = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Constant mixed into an attempt seed to seed that attempt's acceptance draw, so the draw does not reuse the
///        measurement stream that the attempt seed itself seeds; the 64-bit golden-ratio constant (2^64 divided by
///        the golden ratio).
////////////////////////////////////////////////////////////
static constexpr std::uint64_t ACCEPTANCE_SEED_MIX = 0x9e3779b97f4a7c15ULL;

ErrorCorrectionCodeBase::ErrorCorrectionCodeBase(const std::string& encodingIdentifier)
    : EncodingBase(encodingIdentifier) {
}

std::unordered_map<std::string, QubitPauliCorrections> ErrorCorrectionCodeBase::DecodeReadoutContext(
    Decoding& decoding,
    const std::vector<Detector>& defects,
    const PauliEigenstate& initialization,
    const PauliOperator& observable) {
  if (readoutNoise != nullptr) {
    const auto init = circuitConfigurations.find(initialization);
    if (init != circuitConfigurations.end()) {
      for (const auto& [configuredObservable, circuitConfig] : init->second) {
        if (configuredObservable == observable) {
          return decoding.DecodeWithContext(*this, *readoutNoise, circuitConfig, defects);
        }
      }
    }
    throw std::runtime_error("Decoder readout has no matching circuit configuration");
  }
  return decoding.Decode(defects);
}

EncodingRunResult ErrorCorrectionCodeBase::Run(
    Noise& noise,
    Decoding& decoding,
    const std::string& simulatorIdentifier) {
  return RunImpl<false>(noise, decoding, simulatorIdentifier, nullptr);
}

CircuitExecutionTrace ErrorCorrectionCodeBase::TraceFaultConfiguration(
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
  const auto requestedDecoders = decoding.GetDecoderIdentifiers();
  std::erase_if(trace.decoders, [&](const auto& entry) {
    return std::find(requestedDecoders.begin(), requestedDecoders.end(), entry.first) == requestedDecoders.end();
  });
  CompleteCircuitTrace(trace);
  return trace;
}

template <bool recordExecution>
EncodingRunResult ErrorCorrectionCodeBase::RunImpl(
    Noise& noise,
    Decoding& decoding,
    const std::string& simulatorIdentifier,
    CircuitExecutionTrace* trace) {
  if (uninitialized) {
    throw std::runtime_error("ErrorCorrectionCodeBase must be initialized before running");
  }
  (void)CheckDecoderSupport(decoding.GetDecoderIdentifiers());

  EncodingRunResult results;

  struct ReadoutContextGuard {
      const Noise*& slot;
      const Noise* previous;
      ~ReadoutContextGuard() {
        slot = previous;
      }
  } readoutContextGuard{readoutNoise, readoutNoise};
  readoutNoise = &noise;

  const auto& encodedCircuitRef = encodedCircuit;
  std::unordered_set<PauliEigenstate, ProjectHash<PauliEigenstate>> acceptedInitializations;
  const std::size_t attemptLimit = GetMaximumAttemptsPerTrial();
  for (std::size_t attempt = 0; acceptedInitializations.size() < circuitConfigurations.size() && attempt < attemptLimit;
       ++attempt) {
    SampledFaultConfiguration faultConfiguration;
    double trialWeight = 1.0;
    if constexpr (recordExecution) {
      faultConfiguration = trace->faults;
    } else if (simulatorIdentifier == "StabilizerState") {
      std::tie(faultConfiguration, trialWeight) = noise.localization().SampleCircuit();
    }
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
      const auto attemptSeed = (recordExecution ? *trace->seed : GenerateTrialSeed());
      for (const auto& [observable, circuitConfig] : observableConfigs) {
        results.proposalSeeds.back()[circuitConfig] = attemptSeed;
      }
      std::mt19937_64 acceptanceRng(attemptSeed ^ ACCEPTANCE_SEED_MIX);
      Simulator bodyState;
      std::size_t endingCycleIndex = encodedCircuitRef.size();
      if (!noisyInitalization) {
        bodyState = encodedIdealInitalizationStates.at(initialization);
      } else {
        bodyState = Simulator(simulatorIdentifier, encodedQubitCount);
        bodyState().RegisterQubits(prepared.coordinates);
      }
      bodyState.ReseedMeasurementRNG(attemptSeed);
      if constexpr (recordExecution) {
        bodyState().SetExecutionRecord(&trace->execution);
      }
      if (noisyObservables) {
        --endingCycleIndex;
      }

      const double configurationAcceptanceProbability =
          EvolveAttemptAndConditionOnAcceptance(bodyState, initialization, faultConfiguration, noise, endingCycleIndex);
      if (!std::isfinite(configurationAcceptanceProbability) || configurationAcceptanceProbability < 0.0 ||
          configurationAcceptanceProbability > 1.0) {
        throw std::runtime_error("ErrorCorrectionCodeBase::Run: invalid configuration acceptance probability");
      }
      const bool accepted = std::bernoulli_distribution(configurationAcceptanceProbability)(acceptanceRng);
      if (!accepted) {
        for (const auto& [observable, circuitConfig] : observableConfigs) {
          (void)(observable);
          for (const auto& decoderIdentifier : decoding.GetDecoderIdentifiers()) {
            results.rejectedConfigurations[decoderIdentifier][circuitConfig].push_back(
                {faultConfiguration, attemptSeed});
          }
        }
        if constexpr (recordExecution) {
          return results;
        }
        continue;
      }
      acceptedInitializations.insert(initialization);

      for (const auto& [observable, circuitConfig] : observableConfigs) {
        if constexpr (recordExecution) {
          if (circuitConfig != trace->circuitConfig) {
            continue;
          }
        }
        Simulator readoutState = bodyState;
        TrialData trialData;
        trialData.trialWeight = trialWeight;
        trialData.randomSeed = attemptSeed;
        trialData.configurationAcceptanceProbability = configurationAcceptanceProbability;
        trialData.SetFaultConfiguration(faultConfiguration);

        if (noisyObservables) {
          const auto& observableMeasurmentCircuits = prepared.batches.back();
          readoutState().Evolve(*observableMeasurmentCircuits, faultConfiguration, noise);
          const auto& decoderLogicalRegister =
              DecodeLogicalRegisters(decoding, readoutState, observable, initialization);
          for (const auto& decoderIdentifier : decoding.GetDecoderIdentifiers()) {
            const auto& logicalRegister = decoderLogicalRegister.at(decoderIdentifier);
            double trialSample = 0.0;
            if (observable.second.empty()) {
              trialSample = ComputeSampleFidelity(initialization, logicalQubits, logicalRegister);
            } else {
              trialSample = ComputeSampleObservableExpectation(observable, logicalRegister);
              const int eigenspaceSign = (observable.first ? -1 : 1);
              trialSample = std::abs(1.0 + (eigenspaceSign * trialSample)) / 2.0;
            }
            TrialData decoderTrialData = trialData;
            decoderTrialData.trialExpectation = trialSample;
            results.acceptedTrials[decoderIdentifier][circuitConfig].push_back(std::move(decoderTrialData));
          }
        } else if (observable.second.empty()) {
          const auto& observableMeasurmentCircuits = encodedIdealObservableCircuits.at({initialization, observable});
          for (const auto& observableMeasurmentCircuit : observableMeasurmentCircuits) {
            readoutState().Evolve(observableMeasurmentCircuit);
          }
          const auto& decoderLogicalRegister =
              DecodeLogicalRegisters(decoding, readoutState, observable, initialization);
          for (const auto& decoderIdentifier : decoding.GetDecoderIdentifiers()) {
            const auto& logicalRegister = decoderLogicalRegister.at(decoderIdentifier);
            TrialData decoderTrialData = trialData;
            decoderTrialData.trialExpectation = ComputeSampleFidelity(initialization, logicalQubits, logicalRegister);
            results.acceptedTrials[decoderIdentifier][circuitConfig].push_back(std::move(decoderTrialData));
          }
        } else {
          const auto& decoderLogicalExpectations =
              DecodeObservableExpectations(decoding, readoutState, initialization, observable);
          for (const auto& decoderIdentifier : decoding.GetDecoderIdentifiers()) {
            const double logicalExpectation = decoderLogicalExpectations.at(decoderIdentifier);
            const int eigenspaceSign = (observable.first ? -1 : 1);
            TrialData decoderTrialData = trialData;
            decoderTrialData.trialExpectation = std::abs(1.0 + (eigenspaceSign * logicalExpectation)) / 2.0;
            results.acceptedTrials[decoderIdentifier][circuitConfig].push_back(std::move(decoderTrialData));
          }
        }
      }
      if constexpr (recordExecution) {
        return results;
      }
    }
  }
  return results;
}

double ErrorCorrectionCodeBase::EvolveAttemptAndConditionOnAcceptance(
    Simulator& state,
    const PauliEigenstate& initialization,
    const SampledFaultConfiguration& faultConfiguration,
    Noise& noise,
    const std::size_t endingCycleIndex) const {
  const auto& prepared = *preparedEncodedCircuits.at(initialization);
  for (std::size_t cycle = 0; cycle < endingCycleIndex; ++cycle) {
    state().Evolve(*prepared.batches[cycle], faultConfiguration, noise);
  }
  return 1.0;
}

PauliOperator ErrorCorrectionCodeBase::EncodeObservable(const PauliOperator& observable) const {
  return observable;
}

void ErrorCorrectionCodeBase::ResolveFaultOutcomeLogicalMeasurements(
    Simulator& state,
    const PauliEigenstate& initialization) const {
  for (const auto& logicalQubit : logicalQubits) {
    if (UsesReadoutParityFaultModel() && activeFaultOutcomeReadout != nullptr &&
        !activeFaultOutcomeReadout->second.second.empty() &&
        !activeFaultOutcomeReadout->second.second.contains(logicalQubit)) {
      continue;
    }
    const auto it = initialization.find(logicalQubit);
    const char axis = ((it == initialization.end()) ? 'Z' : it->second.first);
    const auto pauli = EncodeObservable({false, {{logicalQubit, axis}}});
    ResolveFaultOutcomePauliMeasurement(state, pauli);
  }
}

void ErrorCorrectionCodeBase::ResolveFaultOutcomePauliMeasurement(Simulator& state, const PauliOperator& pauli) {
  if (std::abs(state().PeekPauliExpectation(pauli)) > 1.0 - DETERMINISTIC_EXPECTATION_TOLERANCE) {
    return;
  }
  const std::map<QubitCoordinates, char> support(pauli.second.begin(), pauli.second.end());
  CircuitLayout basis;
  CircuitLayout inverse;
  std::vector<QubitCoordinates> qubits;
  for (const auto& [qubit, letter] : support) {
    if (letter == 'I') {
      continue;
    }
    qubits.push_back(qubit);
    if (letter == 'Y') {
      basis.push_back({{"St", {qubit}}});
    }
    if (letter == 'X' || letter == 'Y') {
      basis.push_back({{"H", {qubit}}});
    }
    if (letter == 'X' || letter == 'Y') {
      inverse.insert(inverse.begin(), {{"H", {qubit}}});
    }
    if (letter == 'Y') {
      inverse.insert(inverse.begin() + 1, {{"S", {qubit}}});
    }
  }
  if (qubits.empty()) {
    throw std::logic_error("Fault-outcome logical readout has empty nondeterministic support.");
  }
  CircuitLayout readout = basis;
  for (std::size_t index = 1; index < qubits.size(); ++index) {
    readout.push_back({{"CNOT", {qubits[index], qubits.front()}}});
  }
  readout.push_back({{"MZ", {qubits.front()}}});
  for (std::size_t index = qubits.size(); index > 1; --index) {
    readout.push_back({{"CNOT", {qubits[index - 1], qubits.front()}}});
  }
  readout.insert(readout.end(), inverse.begin(), inverse.end());
  state().Evolve(readout);
}

const Simulator* ErrorCorrectionCodeBase::GetDetectorReferenceState(const PauliEigenstate& initialization) const {
  if (activeFaultOutcomeReferenceState != nullptr) {
    return activeFaultOutcomeReferenceState;
  }
  const auto cached = encodedIdealInitalizationStates.find(initialization);
  return (cached == encodedIdealInitalizationStates.end()) ? nullptr : &cached->second;
}

std::vector<Detector> ErrorCorrectionCodeBase::ExtractDecoderDetectorFlips(
    const Simulator& state,
    const PauliEigenstate& referenceInitialization) const {
  (void)(referenceInitialization);
  return ExtractDetectorFlips(state);
}

std::string ErrorCorrectionCodeBase::BuildInitializationCacheKey(const PauliEigenstate& initialization) {
  std::ostringstream keyStream;
  std::vector<QubitCoordinates> sortedQubits;
  sortedQubits.reserve(initialization.size());
  for (const auto& [logicalQubit, axisPlus] : initialization) {
    sortedQubits.push_back(logicalQubit);
  }
  std::sort(sortedQubits.begin(), sortedQubits.end());
  for (const QubitCoordinates& logicalQubit : sortedQubits) {
    const auto& [axis, plusEigen] = initialization.at(logicalQubit);
    keyStream << "(";
    for (std::uint16_t coordinate : logicalQubit) {
      keyStream << coordinate << ",";
    }
    keyStream << axis << (plusEigen ? '+' : '-') << ")";
  }
  if (sortedQubits.empty()) {
    keyStream << "default";
  }
  return SanitizeFilenameToken(keyStream.str());
}

const std::unordered_map<char, std::uint16_t>& ErrorCorrectionCodeBase::GetCodeDistances() const {
  return codeDistances;
}

std::set<char> ErrorCorrectionCodeBase::GetRelevantErrorTypes(const Noise& noise, const std::string& circuitIdentifier)
    const {
  const std::set<char> conservative = {'X', 'Z'};
  // Equal distances cannot benefit from sector narrowing. More complicated circuit
  // schedules require a circuit-fault guarantee beyond their advertised code distance.
  if (noisyInitalization || noisyObservables || encodedCircuit.size() != 1 || encodedCircuit.front().size() != 1 ||
      (codeDistances.contains('X') && codeDistances.contains('Z') && codeDistances.at('X') == codeDistances.at('Z'))) {
    return conservative;
  }
  // Separate from fault-outcome construction: with no initializations, the identity below never builds a
  // calibration reference.
  static std::mutex supportMutex;
  const std::lock_guard lock(supportMutex);
  const std::string identity = GetFaultCalibrationIdentity(noise, {}) + circuitIdentifier +
      nlohmann::json(noise.GetChannelInfidelityRange()).dump();
  if (const auto found = relevantErrorTypesByIdentity.find(identity); found != relevantErrorTypesByIdentity.end()) {
    return found->second;
  }
  const auto AnalyzeSupport = [&]() -> std::set<char> {
    const auto& layout = encodedCircuit.front().front();
    const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
    const auto& multipliers = noise.localization().GetEncodedLocalizedMultipliers();
    const auto [lower, upper, resolution] = noise.GetChannelInfidelityRange();
    const auto targets = GenerateRange(lower, upper, resolution);
    const auto paulis = GetPauliOperators(1);
    // Omit Hadamard normalization: these Gaussian-integer representatives have
    // exactly the same support, without cancellation residuals in nominal zeros.
    // This algebraic classification is independent of active fault probabilities.
    const Eigen::Matrix2cd hadamard = (Eigen::Matrix2cd() << 1, 1, 1, -1).finished();
    const std::map<char, Eigen::Matrix2cd> primitives = {
        {'I', I},
        {'X', X},
        {'Y', Y},
        {'Z', Z},
        {'H', hadamard},
        {'V', hadamard * S * hadamard * S},
        {'W', hadamard * S}};
    std::map<std::string, Eigen::Matrix2cd> cliffords;
    for (const auto& [label, matrix] : GetCliffordOperators(1)) {
      Eigen::Matrix2cd exact = Eigen::Matrix2cd::Identity();
      for (const char primitive : label) {
        exact = (exact * primitives.at(primitive)).eval();
      }
      cliffords.emplace(label, std::move(exact));
    }
    cliffords.emplace("S", S);
    cliffords.emplace("St", S.adjoint());
    cliffords.emplace("SqrtX", hadamard * S * hadamard);
    cliffords.emplace("SqrtXt", hadamard * S.adjoint() * hadamard);
    const auto& twoQubitCliffords = GetCliffordOperators(2);
    std::vector<std::pair<char, Eigen::Matrix2cd>> pauliFactors = {{'I', I}, {'X', X}, {'Y', Y}, {'Z', Z}};
    std::set<QubitCoordinates> reusedQubits;
    for (const auto& cycle : layout) {
      for (const auto& [operation, qubits] : cycle) {
        if (SINGLE_QUBIT_RESET_PRIMITIVE_TO_PAULI_EIGENSTATE.contains(operation)) {
          reusedQubits.insert(qubits.begin(), qubits.end());
        }
      }
    }
    using Parts = std::pair<bool, bool>;
    const auto AddAxis = [](Parts& parts, char axis) {
      parts.first = (parts.first || axis == 'X' || axis == 'Y');
      parts.second = (parts.second || axis == 'Z' || axis == 'Y');
    };
    std::set<char> relevant;
    const auto Record = [&](const Parts& parts) {
      if (parts.first) {
        relevant.insert('X');
      }
      if (parts.second) {
        relevant.insert('Z');
      }
    };
    for (std::size_t index = 0; index < schedule.size(); ++index) {
      const auto& [location, channelIndex] = schedule[index];
      const std::size_t arity = location.qubits.size();
      if ((arity != 1 && arity != 2) || location.cycleIndex >= layout.size()) {
        return conservative;
      }
      std::map<QubitCoordinates, Parts> tracked;
      for (const double target : targets) {
        const double physical =
            (noise.RelativePhysicalMetricValues() ? multipliers.at(index) * target : multipliers.at(index));
        const auto& channel = noise.GetChannel(channelIndex)();
        const double infidelity = channel.ResolveChannelInfidelity(physical, arity, noise.GetPhysicalMetric());
        const auto& distribution =
            channel.GetSamplingDistribution(infidelity, arity, noise.GetDecompositionApproximationTolerance());
        for (const auto& [operation, probability] : distribution) {
          if (probability == 0.0 || operation == "I") {
            continue;
          }
          if (arity == 1) {
            const auto found = cliffords.find(operation);
            if (found == cliffords.end()) {
              return conservative;
            }
            for (const char axis : {'X', 'Y', 'Z'}) {
              if ((paulis.at(std::string(1, axis)) * found->second).trace() != std::complex<double>(0.0, 0.0)) {
                AddAxis(tracked[location.qubits.front()], axis);
              }
            }
            continue;
          }
          const auto found = twoQubitCliffords.find(operation);
          if (found == twoQubitCliffords.end()) {
            return conservative;
          }
          for (const auto& [first, firstMatrix] : pauliFactors) {
            for (const auto& [second, secondMatrix] : pauliFactors) {
              const Eigen::Matrix4cd pauli = Eigen::kroneckerProduct(firstMatrix, secondMatrix).eval();
              if (std::abs((pauli.adjoint() * found->second).trace()) <= STRUCTURAL_SUPPORT_PAULI_OVERLAP_TOLERANCE) {
                continue;
              }
              if (first != 'I') {
                AddAxis(tracked[location.qubits[0]], first);
              }
              if (second != 'I') {
                AddAxis(tracked[location.qubits[1]], second);
              }
            }
          }
        }
      }
      const std::size_t firstCycle = location.cycleIndex +
          ((noise.localization().GetEncodedLocalizedNoisePlacement(index) == NoisePlacement::AFTER) ? 1U : 0U);
      for (std::size_t cycle = firstCycle; cycle < layout.size() && !tracked.empty(); ++cycle) {
        for (const auto& [operation, qubits] : layout[cycle]) {
          if (TWO_QUBIT_OPERATIONS.contains(operation)) {
            for (std::size_t pair = 0; pair + 1 < qubits.size(); pair += 2) {
              const auto& control = qubits[pair];
              const auto& targetQubit = qubits[pair + 1];
              if (!tracked.contains(control) && !tracked.contains(targetQubit)) {
                continue;
              }
              Parts first = (tracked.contains(control) ? tracked.at(control) : Parts{false, false});
              Parts second = (tracked.contains(targetQubit) ? tracked.at(targetQubit) : Parts{false, false});
              if (operation == "CNOT" || operation == "CX") {
                second.first = (second.first || first.first);
                first.second = (first.second || second.second);
              } else if (operation == "CZ") {
                const Parts before = first;
                first.second = (first.second || second.first);
                second.second = (second.second || before.first);
              } else if (operation == "SWAP") {
                std::swap(first, second);
              } else {
                const bool any = (first.first || first.second || second.first || second.second);
                first = second = Parts{any, any};
              }
              tracked[control] = first;
              tracked[targetQubit] = second;
            }
            continue;
          }
          for (const auto& qubit : qubits) {
            const auto it = tracked.find(qubit);
            if (it == tracked.end()) {
              continue;
            }
            if (SINGLE_QUBIT_MEASUREMENT_PRIMITIVE_TO_BASIS.contains(operation)) {
              if (!reusedQubits.contains(qubit)) {
                Record(it->second);
              }
              tracked.erase(it);
              continue;
            }
            if (SINGLE_QUBIT_RESET_PRIMITIVE_TO_PAULI_EIGENSTATE.contains(operation)) {
              tracked.erase(it);
              continue;
            }
            const auto gate = cliffords.find(operation);
            if (gate == cliffords.end()) {
              return conservative;
            }
            Parts propagated{false, false};
            for (const char input : {'X', 'Z'}) {
              if ((input == 'X' && !it->second.first) || (input == 'Z' && !it->second.second)) {
                continue;
              }
              const Eigen::MatrixXcd output = gate->second * paulis.at(std::string(1, input)) * gate->second.adjoint();
              for (const char axis : {'X', 'Y', 'Z'}) {
                if ((paulis.at(std::string(1, axis)) * output).trace() != std::complex<double>(0.0, 0.0)) {
                  AddAxis(propagated, axis);
                }
              }
            }
            it->second = propagated;
          }
        }
      }
      for (const auto& [qubit, parts] : tracked) {
        Record(parts);
      }
    }
    return relevant;
  };
  const auto result = AnalyzeSupport();
  relevantErrorTypesByIdentity.emplace(identity, result);
  return result;
}

////////////////////////////////////////////////////////////
/// @brief Describes an ideal encoded preparation for decoder cache identities.
///
/// @param initialization Logical initialization the state prepares.
/// @param state Prepared stabilizer state.
/// @return JavaScript Object Notation (JSON) text with the initialization, the state, its registered coordinates and
///         its measurement record.
////////////////////////////////////////////////////////////
static std::string DescribeCalibrationPreparation(const PauliEigenstate& initialization, const StabilizerState& state) {
  return nlohmann::json{
      {"initialization", initialization},
      {"state", static_cast<std::string>(state)},
      {"coordinates", state.GetRegisteredQubits()},
      {"measurements", state.GetMeasurementRegister()},
      {"cycle", state.GetCycleIndex()}}
      .dump();
}

const std::vector<Detector>& ErrorCorrectionCodeBase::GetRegisteredDetectors() const {
  return detectors;
}

std::string ErrorCorrectionCodeBase::GetDecoderCacheIdentity() const {
  nlohmann::json model = {
      {"encoding", GetEncodingIdentifier(true)},
      {"circuit", encodedCircuit},
      {"logicalCircuit", logicalCircuit},
      {"logicalQubits", logicalQubits},
      {"width", encodedQubitCount},
      {"initializationNoisy", noisyInitalization},
      {"readoutNoisy", noisyObservables},
      {"readouts", std::map(encodedIdealObservableCircuits.begin(), encodedIdealObservableCircuits.end())},
      {"contexts", std::map(circuitConfigurations.begin(), circuitConfigurations.end())}};
  std::vector<std::string> detectorKeys;
  for (const auto& detector : detectors) {
    detectorKeys.push_back(FaultOutcomeDetectorKey(detector));
  }
  model["detectors"] = detectorKeys;
  std::vector<std::string> preparations;
  for (const auto& [initialization, simulator] : encodedIdealInitalizationStates) {
    const auto* state = dynamic_cast<const StabilizerState*>(&simulator());
    if (!state) {
      return {};
    }
    preparations.push_back(DescribeCalibrationPreparation(initialization, *state));
  }
  std::sort(preparations.begin(), preparations.end());
  model["preparations"] = preparations;
  return model.dump();
}

std::string ErrorCorrectionCodeBase::GetFaultCalibrationIdentity(
    const Noise& noise,
    const std::vector<PauliEigenstate>& initializations,
    DecoderFaultModelMode mode) const {
  std::set<std::string> preparations;
  for (const PauliEigenstate& initialization : initializations) {
    const auto found = encodedIdealInitalizationStates.find(initialization);
    if (found == encodedIdealInitalizationStates.end()) {
      continue;
    }
    if (const auto* state = dynamic_cast<const StabilizerState*>(&found->second())) {
      preparations.insert(DescribeCalibrationPreparation(initialization, *state));
      continue;
    }
    auto copy = Clone();
    const Simulator reference =
        dynamic_cast<ErrorCorrectionCodeBase&>(*copy).MakeFaultCalibrationReference(noise, initialization);
    preparations.insert(
        DescribeCalibrationPreparation(initialization, dynamic_cast<const StabilizerState&>(reference())));
  }
  const nlohmann::json model = {
      {"encoding", GetEncodingIdentifier(true)},
      {"circuit", encodedCircuit},
      {"logicalCircuit", logicalCircuit},
      {"logicalQubits", logicalQubits},
      {"width", encodedQubitCount},
      {"initializationNoisy", noisyInitalization},
      {"readoutNoisy", noisyObservables},
      {"preparations", preparations}};
  const std::string modelIdentity = model.dump();
  nlohmann::json sites = nlohmann::json::array();
  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& multipliers = noise.localization().GetEncodedLocalizedMultipliers();
  double reference = std::get<0>(noise.localization().GetNoiseParameter());
  if (reference <= 0) {
    reference = std::get<1>(noise.GetChannelInfidelityRange());
  }
  for (std::size_t i = 0; i < schedule.size(); ++i) {
    const auto& [location, channel] = schedule[i];
    sites.push_back(
        nlohmann::json{
            {"cycle", location.cycleIndex},
            {"gate", location.operationType},
            {"targets", location.qubits},
            {"placement", NoisePlacementToString(noise.localization().GetEncodedLocalizedNoisePlacement(i))},
            {"operations", FaultOutcomeOperationLabels(noise, location, channel, multipliers.at(i), reference, mode)}});
  }
  if (mode == DecoderFaultModelMode::ADAPTIVE) {
    return nlohmann::json{{"model", modelIdentity}, {"sites", sites}}.dump();
  }
  return nlohmann::json{
      {"model", modelIdentity},
      {"sites", sites},
      {"policy", DecoderFaultModelIdentifier(mode)},
      {"oneQubitEndpoint", DecoderUniformEndpoint(mode, 1)},
      {"twoQubitEndpoint", DecoderUniformEndpoint(mode, 2)}}
      .dump();
}

const std::vector<FaultEvent>& ErrorCorrectionCodeBase::GetFaultOutcomes(
    const Noise& noise,
    const std::string& circuitIdentifier,
    DecoderFaultModelMode mode) const {
  const auto tables = GetFaultOutcomeContextTables(noise, circuitIdentifier, mode);
  if (tables.size() == 1) {
    faultOutcomes = std::get<3>(tables.front());
    return faultOutcomes;
  }
  std::vector<FaultEvent> combined;
  using EventKey = std::tuple<std::uint64_t, std::string, std::vector<QubitCoordinates>, std::string, bool>;
  std::map<EventKey, std::size_t> physicalEvents;
  for (const auto& [initialization, observable, identifier, events] : tables) {
    for (const auto& event : events) {
      const EventKey key{
          event.circuitLocation.cycleIndex,
          event.circuitLocation.operationType,
          event.circuitLocation.qubits,
          event.faultOperationType,
          event.synthetic};
      const auto [position, inserted] = physicalEvents.emplace(key, combined.size());
      if (inserted) {
        combined.push_back(event);
        continue;
      }
      const auto& previous = combined.at(position->second).outcomes;
      // Branch indices are local to a probe. Compare physical outcome distributions directly.
      const bool same =
          (previous.size() == event.outcomes.size() &&
           std::is_permutation(
               previous.begin(), previous.end(), event.outcomes.begin(), [](const auto& a, const auto& b) {
                 return a.probability == b.probability && a.detectors == b.detectors && a.observables == b.observables;
               }));
      if (!same) {
        throw std::invalid_argument(
            "Calibration contexts have different fault effects; request a constituent context or "
            "GetFaultOutcomeContextTables().");
      }
    }
  }
  faultOutcomes = std::move(combined);
  return faultOutcomes;
}

std::vector<ErrorCorrectionCodeBase::FaultOutcomeContextTable> ErrorCorrectionCodeBase::GetFaultOutcomeContextTables(
    const Noise& noise,
    const std::string& circuitIdentifier,
    DecoderFaultModelMode mode) const {
  std::vector<FaultOutcomeContextTable> tables;
  for (const auto& [initialization, observable, identifier] :
       ResolveFaultOutcomeCacheContexts(*this, circuitIdentifier, false)) {
    auto events = GetFaultOutcomesForContext(noise, identifier, initialization, observable, mode);
    tables.emplace_back(initialization, observable, identifier, std::move(events));
  }
  return tables;
}

const std::vector<FaultEvent>& ErrorCorrectionCodeBase::GetFaultOutcomesForInit(
    const Noise& noise,
    const std::string& circuitIdentifier,
    const PauliEigenstate& initialization,
    DecoderFaultModelMode mode) const {
  const auto contexts = ResolveFaultOutcomeCacheContexts(*this, circuitIdentifier);
  for (const auto& [contextInitialization, observable, configuredCircuitIdentifier] : contexts) {
    if (contextInitialization == initialization) {
      return GetFaultOutcomesForContext(noise, configuredCircuitIdentifier, contextInitialization, observable, mode);
    }
  }

  const PauliOperator fidelityObservable{false, {}};
  return GetFaultOutcomesForContext(noise, circuitIdentifier, initialization, fidelityObservable, mode);
}

const std::vector<FaultEvent>& ErrorCorrectionCodeBase::GetFaultOutcomesForContext(
    const Noise& noise,
    const std::string& circuitIdentifier,
    const PauliEigenstate& initialization,
    const PauliOperator& observable,
    DecoderFaultModelMode mode) const {
  ////////////////////////////////////////////////////////////
  /// @brief Serializes fault-outcome cache access and construction of shared decoder-training state.
  ////////////////////////////////////////////////////////////
  static std::mutex faultOutcomesCacheMutex;
  const std::lock_guard cacheLock(faultOutcomesCacheMutex);

  const std::filesystem::path faultOutcomesPath =
      BuildFaultOutcomeCachePath(*this, noise, circuitIdentifier, initialization, observable, mode);
  const std::string contextKey =
      BuildFaultOutcomeContextCacheKey(*this, noise, circuitIdentifier, initialization, observable, mode);
  const std::string modelIdentity = GetFaultCalibrationIdentity(noise, {initialization}, mode);
  const auto validationPath = std::filesystem::path(faultOutcomesPath.string() + ".model");
  const auto [channelIdentifier, localizationIdentifier] =
      ParseParameterizedIdentifier(noise.GetNoiseIdentifier(false), "[]");
  const bool shouldClearFaultOutcomes =
      (ShouldInvalidateCache() || ShouldInvalidateDataCache("Encoding", GetEncodingIdentifier(false)) ||
       ShouldInvalidateDataCache("Channel", channelIdentifier) ||
       ShouldInvalidateDataCache("Localization", localizationIdentifier));

  const bool clearedFaultOutcomes = (shouldClearFaultOutcomes && ClearCachePath(faultOutcomesPath));
  if (clearedFaultOutcomes) {
    faultOutcomesByInitKey.erase(contextKey);
  }
  if (!clearedFaultOutcomes) {
    const auto cachedIt = faultOutcomesByInitKey.find(contextKey);
    if (cachedIt != faultOutcomesByInitKey.end() && faultOutcomeModels[contextKey] == modelIdentity &&
        FaultOutcomeCacheCoversLocalization(cachedIt->second, noise, mode)) {
      faultOutcomes = cachedIt->second;
      return faultOutcomes;
    }
  }

  if (std::filesystem::exists(faultOutcomesPath)) {
    try {
      std::ifstream validation(validationPath);
      const auto saved = nlohmann::json::parse(validation);
      if (saved.at("model") != modelIdentity || !saved.at("checksum").is_number_unsigned()) {
        throw std::runtime_error("Fault calibration record names a different prepared model or no checksum.");
      }
      faultOutcomes = LoadFaultOutcomes(faultOutcomesPath, saved.at("checksum").get<std::uint64_t>());
      if (!faultOutcomes.empty() && FaultOutcomeCacheMatchesDetectorModel(faultOutcomes, detectors) &&
          FaultOutcomeCacheCoversLocalization(faultOutcomes, noise, mode)) {
        faultOutcomesByInitKey[contextKey] = faultOutcomes;
        faultOutcomeModels[contextKey] = modelIdentity;
        return faultOutcomes;
      }
    } catch (const std::exception&) {
      faultOutcomes.clear();
    }
  }

  faultOutcomes =
      const_cast<ErrorCorrectionCodeBase*>(this)->ComputeFaultOutcomes(noise, initialization, observable, mode);
  // Outcomes are published first, so a record always names outcomes already in place; any other pairing fails the
  // checksum and is rebuilt.
  const std::uint64_t checksum = SaveFaultOutcomes(faultOutcomesPath, faultOutcomes);
  WriteFileAtomically(validationPath, [&](std::ostream& validation) {
    validation << nlohmann::json{{"model", modelIdentity}, {"checksum", checksum}}.dump();
  });
  faultOutcomesByInitKey[contextKey] = faultOutcomes;
  faultOutcomeModels[contextKey] = modelIdentity;
  return faultOutcomes;
}

FaultEvent ErrorCorrectionCodeBase::BuildFaultOutcomeBranch(
    const FaultOutcomeBranchSpec& branch,
    const Noise& noise,
    const PauliEigenstate& initialization,
    const PauliEigenstate& referenceInitialization,
    const PauliOperator& observable,
    const std::string& simulatorIdentifier,
    const Simulator& referenceState,
    std::mutex& extractionMutex,
    const PreparedEncodingCircuits* calibrationCircuits,
    const Simulator* cleanReadoutReference) {
  FaultEvent faultEvent;
  faultEvent.faultOperationType = branch.operationLabel;
  faultEvent.circuitLocation = branch.circuitLocation;
  SampledFaultConfiguration faultConfiguration;
  auto& cycle = faultConfiguration[branch.circuitLocation.cycleIndex];
  auto& slot = ((branch.prePostSlot == 0) ? cycle.first : cycle.second);
  slot.first.push_back(branch.siteIndex);
  slot.second.push_back(branch.operationLabelIndex);
  faultEvent.outcomes = BuildFaultConfigurationOutcomes(
      faultConfiguration,
      noise,
      initialization,
      referenceInitialization,
      observable,
      simulatorIdentifier,
      referenceState,
      extractionMutex,
      calibrationCircuits,
      cleanReadoutReference);
  return faultEvent;
}

std::vector<std::pair<FaultOutcome, AffineBit>> ErrorCorrectionCodeBase::ExtractSymbolicFaultParities(
    const Simulator&,
    const PauliEigenstate&,
    const FaultOutcome&) const {
  throw std::logic_error("Encoding does not supply symbolic fault parities.");
}

std::vector<FaultOutcome> ExpandSymbolicFaultParities(const std::vector<std::pair<FaultOutcome, AffineBit>>& parities) {
  AffineBit baseline;
  std::map<std::size_t, AffineBit> columns;
  for (std::size_t row = 0; row < parities.size(); ++row) {
    const auto outputBit = AffineBit::Variable(row);
    const auto& expression = parities[row].second;
    if (expression.constant) {
      baseline ^= outputBit;
    }
    for (std::size_t word = 0; word < expression.coefficients.size(); ++word) {
      auto remaining = expression.coefficients[word];
      while (remaining) {
        columns[word * 64 + std::countr_zero(remaining)] ^= outputBit;
        remaining &= remaining - 1;
      }
    }
  }
  std::map<std::size_t, AffineBit> basis;
  for (auto& [variable, column] : columns) {
    (void)variable;
    while (const auto pivot = column.Pivot()) {
      const auto found = basis.find(*pivot);
      if (found == basis.end()) {
        basis.emplace(*pivot, std::move(column));
        break;
      }
      column ^= found->second;
    }
  }
  std::vector<AffineBit> patterns{std::move(baseline)};
  for (const auto& [pivot, column] : basis) {
    (void)pivot;
    const auto count = patterns.size();
    if (count > patterns.max_size() / 2) {
      throw std::length_error("Exact symbolic fault distribution exceeds container capacity.");
    }
    patterns.reserve(count * 2);
    for (std::size_t i = 0; i < count; ++i) {
      patterns.push_back(patterns[i] ^ column);
    }
  }
  std::sort(
      patterns.begin(), patterns.end(), [](const auto& a, const auto& b) { return a.coefficients < b.coefficients; });
  std::vector<FaultOutcome> outcomes;
  outcomes.reserve(patterns.size());
  const double probability = std::ldexp(1.0, -static_cast<int>(basis.size()));
  for (const auto& pattern : patterns) {
    FaultOutcome outcome;
    outcome.probability = probability;
    outcome.branchId = outcomes.size();
    for (std::size_t row = 0; row < parities.size(); ++row) {
      if (row / 64 >= pattern.coefficients.size() || !(pattern.coefficients[row / 64] & (1ULL << (row % 64)))) {
        continue;
      }
      const auto& atom = parities[row].first;
      outcome.detectors.insert(outcome.detectors.end(), atom.detectors.begin(), atom.detectors.end());
      for (const auto& [qubit, letters] : atom.observables) {
        outcome.observables[qubit] = letters;
      }
    }
    outcomes.push_back(std::move(outcome));
  }
  return outcomes;
}

std::vector<FaultOutcome> ErrorCorrectionCodeBase::BuildFaultConfigurationOutcomes(
    const SampledFaultConfiguration& faultConfiguration,
    const Noise& noise,
    const PauliEigenstate& initialization,
    const PauliEigenstate& referenceInitialization,
    const PauliOperator& observable,
    const std::string& simulatorIdentifier,
    const Simulator& referenceState,
    std::mutex& extractionMutex,
    const PreparedEncodingCircuits* calibrationCircuits,
    const Simulator* cleanReadoutReference) {
  const auto MakeReferenceState = [&]() {
    if (!noisyInitalization || !UsesReadoutParityFaultModel()) {
      return referenceState;
    }
    // Noisy parity-model preparation is already part of encodedCircuit.
    Simulator state(simulatorIdentifier, encodedQubitCount);
    state().RegisterQubits(preparedEncodedCircuits.at(initialization)->coordinates);
    return state;
  };

  // Calibrate observable flips in the requested output basis.
  // The noiseless readout fixes signs changed by logical Clifford gates (e.g. St).
  std::optional<Simulator> ownedCleanReadout;
  const Simulator* cleanReadout = cleanReadoutReference;
  if (!cleanReadout && UsesReadoutParityFaultModel() && !observable.second.empty()) {
    ownedCleanReadout = MakeReferenceState();
    cleanReadout = &*ownedCleanReadout;
    for (const auto& cycle : encodedCircuit) {
      (*ownedCleanReadout)().Evolve(cycle);
    }
    if (!noisyObservables) {
      for (const auto& batch : encodedIdealObservableCircuits.at({initialization, observable})) {
        (*ownedCleanReadout)().Evolve(batch);
      }
    }
  }

  const bool symbolic =
      (UsesSymbolicFaultCalibration() &&
       (noisyInitalization || dynamic_cast<const StabilizerState*>(&referenceState()) != nullptr));
  std::vector<std::pair<FaultOutcome, AffineBit>> symbolicParities;
  const auto SimulateBranch = [&](const std::vector<bool>& forcedOutcomes) {
    Simulator state = MakeReferenceState();
    if (!noisyInitalization) {
      const auto& priorMeasurements = state().GetMeasurementRegister();
      if (!UsesReadoutParityFaultModel() && !priorMeasurements.empty()) {
        state().SetCycleIndex(priorMeasurements.rbegin()->first + 1);
      }
    }

    std::vector<std::int8_t> forcedEigenvalues;
    forcedEigenvalues.reserve(forcedOutcomes.size());
    for (const bool measuredOne : forcedOutcomes) {
      forcedEigenvalues.push_back(measuredOne ? std::int8_t{-1} : std::int8_t{1});
    }
    if (symbolic) {
      static_cast<StabilizerState&>(state()).EnableOutcomeAnalysis();
    } else {
      state().BeginConditionedMeasurements(std::move(forcedEigenvalues));
    }

    std::size_t endingCycleIndex = encodedCircuit.size();
    if (noisyObservables && endingCycleIndex > 0) {
      endingCycleIndex--;
    }
    for (std::size_t cycle = 0; cycle < endingCycleIndex; ++cycle) {
      if (calibrationCircuits) {
        state().Evolve(*calibrationCircuits->batches[cycle], faultConfiguration, noise);
      } else {
        state().Evolve(encodedCircuit[cycle], faultConfiguration, noise);
      }
    }

    if (noisyObservables) {
      state().Evolve(encodedCircuit.back(), faultConfiguration, noise);
    } else {
      const auto& observableMeasurmentCircuits = encodedIdealObservableCircuits.at({initialization, observable});
      for (const auto& observableMeasurmentCircuit : observableMeasurmentCircuits) {
        state().Evolve(observableMeasurmentCircuit);
      }
    }

    FaultOutcome outcome;
    {
      std::lock_guard lock(extractionMutex);
      const auto* previousReference = activeFaultOutcomeReferenceState;
      const auto* previousReadout = activeFaultOutcomeReadout;
      const std::pair readoutKey{initialization, observable};
      activeFaultOutcomeReferenceState = (noisyInitalization ? nullptr : &referenceState);
      activeFaultOutcomeReadout = &readoutKey;
      try {
        outcome.detectors = ExtractDecoderDetectorFlips(state, referenceInitialization);
        PauliEigenstate readoutReference = referenceInitialization;
        if (cleanReadout) {
          for (const auto& [qubit, axis] : observable.second) {
            const auto pauli = EncodeObservable({false, {{qubit, axis}}});
            const double referenceExpectation =
                (pauli.first ? -1.0 : 1.0) * (*cleanReadout)().PeekPauliExpectation(pauli);
            readoutReference[qubit] = {axis, referenceExpectation >= 0.0};
          }
        }
        ResolveFaultOutcomeLogicalMeasurements(state, readoutReference);
        outcome.observables = ExtractObservableFlips(state, readoutReference);
        if (symbolic) {
          symbolicParities = ExtractSymbolicFaultParities(state, readoutReference, outcome);
        }
      } catch (...) {
        activeFaultOutcomeReferenceState = previousReference;
        activeFaultOutcomeReadout = previousReadout;
        throw;
      }
      activeFaultOutcomeReferenceState = previousReference;
      activeFaultOutcomeReadout = previousReadout;
    }
    return std::pair{
        std::move(outcome),
        symbolic ? std::vector<SimulatorBase::MeasurementResult>{} : state().EndConditionedMeasurements()};
  };

  const auto RandomMeasurements = [](const std::vector<SimulatorBase::MeasurementResult>& measurements) {
    std::vector<SimulatorBase::MeasurementResult> randomMeasurements;
    for (const SimulatorBase::MeasurementResult& measurement : measurements) {
      if (!measurement.branchDecisionIndex.has_value()) {
        continue;
      }
      if (measurement.branchDecisionIndex.value() != randomMeasurements.size()) {
        throw std::runtime_error(
            "ErrorCorrectionCodeBase::BuildFaultOutcomeBranch: nonsequential measurement branch index.");
      }
      randomMeasurements.push_back(measurement);
    }
    return randomMeasurements;
  };
  const auto ValidateMeasurementBranches = [](const std::vector<SimulatorBase::MeasurementResult>& expected,
                                              const std::vector<SimulatorBase::MeasurementResult>& observed) {
    if (observed.size() != expected.size()) {
      throw std::runtime_error("ErrorCorrectionCodeBase::BuildFaultOutcomeBranch: branch-dependent measurement count.");
    }
    constexpr double probabilityTolerance = 1e-10;
    for (std::size_t index = 0; index < expected.size(); ++index) {
      if (expected[index].branchDecisionIndex != observed[index].branchDecisionIndex) {
        throw std::runtime_error(
            "ErrorCorrectionCodeBase::BuildFaultOutcomeBranch: branch-dependent random measurement positions.");
      }
      if (!expected[index].branchDecisionIndex.has_value()) {
        continue;
      }
      if (std::abs(expected[index].plusProbability - observed[index].plusProbability) > probabilityTolerance ||
          std::abs(expected[index].minusProbability - observed[index].minusProbability) > probabilityTolerance) {
        throw std::runtime_error(
            "ErrorCorrectionCodeBase::BuildFaultOutcomeBranch: branch-dependent measurement probabilities.");
      }
    }
  };

  auto [discoveryOutcome, discoveryMeasurements] = SimulateBranch({});
  if (symbolic) {
    return ExpandSymbolicFaultParities(symbolicParities);
  }
  (void)discoveryOutcome;
  const std::size_t randomMeasurementCount = RandomMeasurements(discoveryMeasurements).size();
  auto [firstOutcome, zeroBranchMeasurements] = SimulateBranch(std::vector<bool>(randomMeasurementCount, false));
  const std::vector<SimulatorBase::MeasurementResult> branchMeasurements = RandomMeasurements(zeroBranchMeasurements);
  ValidateMeasurementBranches(zeroBranchMeasurements, discoveryMeasurements);

  ////////////////////////////////////////////////////////////
  /// @struct OutcomeParity
  /// @brief Parity signatures used when combining conditioned fault outcomes.
  ////////////////////////////////////////////////////////////
  struct OutcomeParity {
      ////////////////////////////////////////////////////////////
      /// @brief Detector keys present with odd parity.
      ////////////////////////////////////////////////////////////
      std::set<std::string> detectorKeys;

      ////////////////////////////////////////////////////////////
      /// @brief Logical-observable keys present with odd parity.
      ////////////////////////////////////////////////////////////
      std::set<std::string> observableKeys;
  };

  std::map<std::string, Detector> detectorPool;
  std::map<std::string, std::pair<QubitCoordinates, char>> observablePool;
  const auto ToggleKey = [](std::set<std::string>& keys, const std::string& key) {
    if (!keys.erase(key)) {
      keys.insert(key);
    }
  };
  const auto ObservableKey = [](const QubitCoordinates& qubit, const char letter) {
    std::ostringstream key;
    for (const std::uint16_t coordinate : qubit) {
      key << coordinate << ',';
    }
    key << '|' << letter;
    return key.str();
  };
  const auto ToParity = [&](const FaultOutcome& outcome) {
    OutcomeParity parity;
    for (const Detector& detector : outcome.detectors) {
      const std::string key = FaultOutcomeDetectorKey(detector);
      detectorPool.try_emplace(key, detector);
      ToggleKey(parity.detectorKeys, key);
    }
    for (const auto& [qubit, letters] : outcome.observables) {
      for (const char letter : letters) {
        const std::string key = ObservableKey(qubit, letter);
        observablePool.try_emplace(key, qubit, letter);
        ToggleKey(parity.observableKeys, key);
      }
    }
    return parity;
  };
  const auto XorParity = [&](OutcomeParity lhs, const OutcomeParity& rhs) {
    for (const std::string& key : rhs.detectorKeys) {
      ToggleKey(lhs.detectorKeys, key);
    }
    for (const std::string& key : rhs.observableKeys) {
      ToggleKey(lhs.observableKeys, key);
    }
    return lhs;
  };
  const auto ParityKey = [](const OutcomeParity& parity) {
    std::ostringstream key;
    for (const std::string& detectorKey : parity.detectorKeys) {
      key << 'D' << detectorKey.size() << ':' << detectorKey;
    }
    for (const std::string& observableKey : parity.observableKeys) {
      key << 'O' << observableKey.size() << ':' << observableKey;
    }
    return key.str();
  };
  const auto FromParity = [&](const OutcomeParity& parity) {
    FaultOutcome outcome;
    outcome.detectors.reserve(parity.detectorKeys.size());
    for (const std::string& key : parity.detectorKeys) {
      outcome.detectors.push_back(detectorPool.at(key));
    }
    for (const std::string& key : parity.observableKeys) {
      const auto& [qubit, letter] = observablePool.at(key);
      outcome.observables[qubit].push_back(letter);
    }
    return outcome;
  };

  // A fixed Clifford circuit maps its independent stabilizer-measurement bits
  // affinely to detector and logical parities.  Evaluate the zero branch and
  // each basis bit once, then aggregate equal output classes exactly instead
  // of simulating all 2^m raw measurement strings.
  const OutcomeParity baselineParity = ToParity(firstOutcome);
  std::vector<OutcomeParity> basisEffects;
  basisEffects.reserve(randomMeasurementCount);
  for (std::size_t decisionIndex = 0; decisionIndex < randomMeasurementCount; ++decisionIndex) {
    std::vector<bool> forcedOutcomes(randomMeasurementCount, false);
    forcedOutcomes[decisionIndex] = true;
    auto [basisOutcome, basisMeasurements] = SimulateBranch(forcedOutcomes);
    ValidateMeasurementBranches(zeroBranchMeasurements, basisMeasurements);
    basisEffects.push_back(XorParity(baselineParity, ToParity(basisOutcome)));
  }

  if (randomMeasurementCount > 1) {
    const std::vector<bool> validationBits(randomMeasurementCount, true);
    auto [validationOutcome, validationMeasurements] = SimulateBranch(validationBits);
    ValidateMeasurementBranches(zeroBranchMeasurements, validationMeasurements);
    OutcomeParity predictedParity = baselineParity;
    for (const OutcomeParity& basisEffect : basisEffects) {
      predictedParity = XorParity(std::move(predictedParity), basisEffect);
    }
    if (ParityKey(predictedParity) != ParityKey(ToParity(validationOutcome))) {
      throw std::runtime_error(
          "ErrorCorrectionCodeBase::BuildFaultOutcomeBranch: detector/logical outcomes are not affine in the random "
          "measurement decisions.");
    }
  }

  ////////////////////////////////////////////////////////////
  /// @brief Outcome parity paired with its probability weight.
  ////////////////////////////////////////////////////////////
  using WeightedParity = std::pair<OutcomeParity, double>;
  std::map<std::string, WeightedParity> outcomeClasses;
  outcomeClasses.emplace(ParityKey(baselineParity), WeightedParity{baselineParity, 1.0});
  for (std::size_t decisionIndex = 0; decisionIndex < basisEffects.size(); ++decisionIndex) {
    const OutcomeParity& basisEffect = basisEffects[decisionIndex];
    const double plusProbability = branchMeasurements[decisionIndex].plusProbability;
    const double minusProbability = branchMeasurements[decisionIndex].minusProbability;
    std::map<std::string, WeightedParity> nextClasses;
    const auto AddClass = [&](OutcomeParity parity, const double probability) {
      const std::string key = ParityKey(parity);
      const auto [classIt, inserted] = nextClasses.try_emplace(key, WeightedParity{std::move(parity), probability});
      if (!inserted) {
        classIt->second.second += probability;
      }
    };
    for (const auto& [key, weightedParity] : outcomeClasses) {
      (void)key;
      AddClass(weightedParity.first, plusProbability * weightedParity.second);
      OutcomeParity toggledParity = XorParity(weightedParity.first, basisEffect);
      AddClass(std::move(toggledParity), minusProbability * weightedParity.second);
    }
    outcomeClasses = std::move(nextClasses);
  }

  std::vector<FaultOutcome> outcomes;
  outcomes.reserve(outcomeClasses.size());
  std::uint64_t branchId = 0;
  for (const auto& [key, weightedParity] : outcomeClasses) {
    (void)key;
    FaultOutcome outcome = FromParity(weightedParity.first);
    outcome.probability = weightedParity.second;
    outcome.branchId = branchId++;
    outcomes.push_back(std::move(outcome));
  }
  return outcomes;
}

Simulator ErrorCorrectionCodeBase::MakeFaultCalibrationReference(
    const Noise& noise,
    const PauliEigenstate& initialization) {
  if (noisyInitalization && UsesReadoutParityFaultModel()) {
    return Simulator("StabilizerState", encodedQubitCount);
  }
  if (!noisyInitalization) {
    const auto& executionReference = encodedIdealInitalizationStates.at(initialization);
    if (dynamic_cast<const StabilizerState*>(&executionReference())) {
      return executionReference;
    }
  }

  // EncodeState may update projection-round metadata. Reproduce the same ideal
  // preparation on a copy, leaving the live execution circuit and model intact.
  auto calibrationEncoding = Clone();
  auto calibrationNoise = noise;
  auto reference = calibrationEncoding->EncodeState(initialization, calibrationNoise, "StabilizerState");
  if (!noisyInitalization) {
    reference().RegisterQubits(encodedIdealInitalizationStates.at(initialization)().GetRegisteredQubits());
  }
  return reference;
}

std::shared_ptr<const EncodingBase::PreparedEncodingCircuits> ErrorCorrectionCodeBase::PrepareFaultCalibrationCircuits(
    const Simulator& referenceState,
    const PauliEigenstate& initialization) const {
  // Noisy non-parity codes have an independently encoded preparation prelude.
  // Initializations outside the configured rows, such as decoder-training states, have no prepared body and use
  // layout execution.
  const auto execution = preparedEncodedCircuits.find(initialization);
  if (!UsesSymbolicFaultCalibration() || execution == preparedEncodedCircuits.end() ||
      (noisyInitalization && !UsesReadoutParityFaultModel())) {
    return nullptr;
  }
  Simulator preparation = referenceState;
  auto prepared = std::make_shared<PreparedEncodingCircuits>();
  if (noisyInitalization) {
    prepared->coordinates = execution->second->coordinates;
    preparation().RegisterQubits(prepared->coordinates);
  }
  for (const auto& batch : encodedCircuit) {
    prepared->batches.push_back(preparation().PrepareCircuit(batch));
  }
  return prepared;
}

std::vector<FaultOutcome> ErrorCorrectionCodeBase::ComputeFaultConfigurationOutcomes(
    const SampledFaultConfiguration& faultConfiguration,
    const Noise& noise,
    const PauliEigenstate& initialization,
    const PauliOperator& observable) {
  if (uninitialized) {
    throw std::logic_error("ErrorCorrectionCodeBase::ComputeFaultConfigurationOutcomes: encoding is not initialized.");
  }
  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& labels = GetSerializedFaultOperationLabelTable();
  std::set<std::size_t> usedSites;
  for (const auto& [cycle, slots] : faultConfiguration) {
    for (const bool before : {true, false}) {
      const auto& slot = (before ? slots.first : slots.second);
      if (slot.first.size() != slot.second.size()) {
        throw std::invalid_argument(
            "ErrorCorrectionCodeBase::ComputeFaultConfigurationOutcomes: fault vector size mismatch.");
      }
      for (std::size_t index = 0; index < slot.first.size(); ++index) {
        const auto site = slot.first[index];
        if (site >= schedule.size() || slot.second[index] >= labels.size()) {
          throw std::invalid_argument(
              "ErrorCorrectionCodeBase::ComputeFaultConfigurationOutcomes: invalid fault index.");
        }
        const auto& location = schedule[site].first;
        if (location.cycleIndex != cycle || !usedSites.insert(site).second ||
            (noise.localization().GetEncodedLocalizedNoisePlacement(site) == NoisePlacement::BEFORE) != before ||
            !GetStabilizerChannelCircuitLayouts(location.qubits.size()).contains(labels[slot.second[index]])) {
          throw std::invalid_argument(
              "ErrorCorrectionCodeBase::ComputeFaultConfigurationOutcomes: inconsistent fault location or operation.");
        }
      }
    }
  }
  const std::string simulatorIdentifier = "StabilizerState";
  const Simulator referenceState = MakeFaultCalibrationReference(noise, initialization);
  const auto calibrationCircuits = PrepareFaultCalibrationCircuits(referenceState, initialization);
  std::mutex extractionMutex;
  return BuildFaultConfigurationOutcomes(
      faultConfiguration,
      noise,
      initialization,
      initialization,
      observable,
      simulatorIdentifier,
      referenceState,
      extractionMutex,
      calibrationCircuits.get());
}

std::vector<FaultEvent> ErrorCorrectionCodeBase::ComputeFaultOutcomes(
    const Noise& noise,
    const PauliEigenstate& initialization,
    const PauliOperator& observable,
    DecoderFaultModelMode mode) {
  const std::string simulatorIdentifier = "StabilizerState";
  PauliEigenstate referenceInitialization = initialization;
  const Simulator referenceState = MakeFaultCalibrationReference(noise, referenceInitialization);
  const auto calibrationCircuits = PrepareFaultCalibrationCircuits(referenceState, initialization);

  const auto& localizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& localizedMultipliers = noise.localization().GetEncodedLocalizedMultipliers();
  if (localizedSchedule.size() != localizedMultipliers.size()) {
    throw std::runtime_error(
        "ErrorCorrectionCodeBase::ComputeFaultOutcomes: localized schedule/multiplier size mismatch");
  }

  auto [noiseParameter, faultCount] = noise.localization().GetNoiseParameter();
  (void)(faultCount);
  if (noiseParameter <= 0.0) {
    noiseParameter = std::get<1>(noise.GetChannelInfidelityRange());
  }

  std::vector<FaultOutcomeBranchSpec> branches;
  for (std::size_t siteIndex = 0; siteIndex < localizedSchedule.size(); ++siteIndex) {
    const auto& [circuitLocation, channelIndex] = localizedSchedule[siteIndex];
    const std::vector<std::string> operationLabels = FaultOutcomeOperationLabels(
        noise, circuitLocation, channelIndex, localizedMultipliers[siteIndex], noiseParameter, mode);

    const int prePostSlot =
        ((noise.localization().GetEncodedLocalizedNoisePlacement(siteIndex) == NoisePlacement::BEFORE) ? 0 : 1);

    const auto& labelIndexMap = GetSerializedFaultOperationLabelIndexMap();
    for (const std::string& operationLabel : operationLabels) {
      const auto labelIt = labelIndexMap.find(operationLabel);
      if (labelIt == labelIndexMap.end()) {
        throw std::runtime_error(
            "ErrorCorrectionCodeBase: operation label is not in the serialized label table: " + operationLabel);
      }
      branches.push_back({siteIndex, circuitLocation, operationLabel, prePostSlot, labelIt->second});
    }
  }

  std::vector<FaultEvent> generatedFaultEvents(branches.size());
  if (mode != DecoderFaultModelMode::ADAPTIVE && !Quiet()) {
    std::osyncstream(std::cout) << DecoderFaultModelIdentifier(mode) << ": calibrating " << localizedSchedule.size()
                                << " noisy sites, " << branches.size() << " compact operations" << std::endl;
  }
  // The circuit/readout context determines the clean output independently of the inserted fault, so one state
  // built exactly as BuildFaultConfigurationOutcomes would build it serves every branch. Its lifetime encloses
  // all workers; no global cache or mutable shared simulator is needed.
  std::optional<Simulator> cleanReadout;
  if (!branches.empty() && UsesReadoutParityFaultModel() && !observable.second.empty()) {
    cleanReadout = referenceState;
    if (noisyInitalization) {
      (*cleanReadout)().RegisterQubits(preparedEncodedCircuits.at(initialization)->coordinates);
    }
    for (const auto& cycle : encodedCircuit) {
      (*cleanReadout)().Evolve(cycle);
    }
    if (!noisyObservables) {
      for (const auto& batch : encodedIdealObservableCircuits.at({initialization, observable})) {
        (*cleanReadout)().Evolve(batch);
      }
    }
  }
  const std::string progressTag = "Generating fault outcomes";
  ProgressBar progressBar(branches.size(), 1);
  std::mutex extractionMutex;

  if (Verbose()) {
    for (std::size_t branchIndex = 0; branchIndex < branches.size(); ++branchIndex) {
      progressBar.StartTask(progressTag);
      generatedFaultEvents[branchIndex] = BuildFaultOutcomeBranch(
          branches[branchIndex],
          noise,
          initialization,
          referenceInitialization,
          observable,
          simulatorIdentifier,
          referenceState,
          extractionMutex,
          calibrationCircuits.get(),
          cleanReadout ? &*cleanReadout : nullptr);
      progressBar.EndTask(progressTag);
    }
  } else {
    std::atomic_bool generationFailed = false;
    std::exception_ptr generationException;
    std::mutex generationExceptionMutex;
    std::vector<std::size_t> branchIndices(branches.size());
    std::iota(branchIndices.begin(), branchIndices.end(), std::size_t{0});
    // Branch extraction and exception collection synchronize through mutexes.
    std::for_each(std::execution::par, branchIndices.begin(), branchIndices.end(), [&](const std::size_t branchIndex) {
      if (generationFailed.load(std::memory_order_relaxed)) {
        return;
      }
      try {
        generatedFaultEvents[branchIndex] = BuildFaultOutcomeBranch(
            branches[branchIndex],
            noise,
            initialization,
            referenceInitialization,
            observable,
            simulatorIdentifier,
            referenceState,
            extractionMutex,
            calibrationCircuits.get(),
            cleanReadout ? &*cleanReadout : nullptr);
      } catch (...) {
        {
          const std::lock_guard exceptionLock(generationExceptionMutex);
          if (!generationException) {
            generationException = std::current_exception();
          }
        }
        generationFailed.store(true, std::memory_order_relaxed);
      }
    });
    if (generationException) {
      std::rethrow_exception(generationException);
    }
  }

  if (Verbose() && !branches.empty()) {
    progressBar.EndTask(progressTag, true);
  }

  AddMissingDetectorBoundaryFaultEvents(generatedFaultEvents, detectors);
  return generatedFaultEvents;
}

std::vector<FaultEvent> ErrorCorrectionCodeBase::LoadFaultOutcomes(
    const std::filesystem::path& faultOutcomesPath,
    std::optional<std::uint64_t> expectedChecksum) {
  std::ifstream file(faultOutcomesPath, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error(
        "ErrorCorrectionCodeBase::LoadFaultOutcomes: Failed to open file: " + faultOutcomesPath.string());
  }
  if (expectedChecksum) {
    // Hashing and parsing one open stream keeps both on the same file when another process replaces the path.
    if (HashFnv1a64(file) != *expectedChecksum) {
      throw std::runtime_error(
          "ErrorCorrectionCodeBase::LoadFaultOutcomes: checksum mismatch in " + faultOutcomesPath.string());
    }
    file.clear();
    file.seekg(0);
  }

  std::uint64_t faultEventCount = 0;
  file.read(reinterpret_cast<char*>(&faultEventCount), sizeof(faultEventCount));
  if (!file) {
    throw std::runtime_error(
        "ErrorCorrectionCodeBase::LoadFaultOutcomes: Corrupt or truncated file: " + faultOutcomesPath.string());
  }

  std::vector<FaultEvent> loadedFaultOutcomes;
  loadedFaultOutcomes.reserve(faultEventCount);
  for (std::uint64_t eventIndex = 0; eventIndex < faultEventCount; ++eventIndex) {
    FaultEvent faultEvent;

    std::uint8_t synthetic = 0;
    file.read(reinterpret_cast<char*>(&synthetic), sizeof(synthetic));
    if (!file || synthetic > 1U) {
      throw std::runtime_error("ErrorCorrectionCodeBase::LoadFaultOutcomes: invalid synthetic flag.");
    }
    faultEvent.synthetic = (synthetic != 0U);

    std::uint32_t faultOperationTypeLength = 0;
    file.read(reinterpret_cast<char*>(&faultOperationTypeLength), sizeof(faultOperationTypeLength));
    faultEvent.faultOperationType.resize(faultOperationTypeLength);
    if (faultOperationTypeLength > 0) {
      file.read(faultEvent.faultOperationType.data(), faultOperationTypeLength);
    }

    file.read(
        reinterpret_cast<char*>(&faultEvent.circuitLocation.cycleIndex), sizeof(faultEvent.circuitLocation.cycleIndex));

    std::uint32_t operationTypeLength = 0;
    file.read(reinterpret_cast<char*>(&operationTypeLength), sizeof(operationTypeLength));
    faultEvent.circuitLocation.operationType.resize(operationTypeLength);
    if (operationTypeLength > 0) {
      file.read(faultEvent.circuitLocation.operationType.data(), operationTypeLength);
    }

    std::uint32_t qubitCount = 0;
    file.read(reinterpret_cast<char*>(&qubitCount), sizeof(qubitCount));
    faultEvent.circuitLocation.qubits.resize(qubitCount);
    for (std::uint32_t qubitIndex = 0; qubitIndex < qubitCount; ++qubitIndex) {
      std::uint16_t coordinateCount = 0;
      file.read(reinterpret_cast<char*>(&coordinateCount), sizeof(coordinateCount));
      faultEvent.circuitLocation.qubits[qubitIndex].resize(coordinateCount);
      if (coordinateCount > 0) {
        file.read(
            reinterpret_cast<char*>(faultEvent.circuitLocation.qubits[qubitIndex].data()),
            coordinateCount * sizeof(std::uint16_t));
      }
    }

    std::uint32_t outcomeCount = 0;
    file.read(reinterpret_cast<char*>(&outcomeCount), sizeof(outcomeCount));
    faultEvent.outcomes.resize(outcomeCount);

    for (std::uint32_t outcomeIndex = 0; outcomeIndex < outcomeCount; ++outcomeIndex) {
      FaultOutcome& faultOutcome = faultEvent.outcomes[outcomeIndex];
      // Generated outcomes carry branch identifiers (IDs) equal to their vector index, so the index is the persisted
      // branch identity. Saving another order would require serializing the branch ID.
      faultOutcome.branchId = outcomeIndex;

      file.read(reinterpret_cast<char*>(&faultOutcome.probability), sizeof(faultOutcome.probability));

      std::uint32_t detectorCount = 0;
      file.read(reinterpret_cast<char*>(&detectorCount), sizeof(detectorCount));
      faultOutcome.detectors.resize(detectorCount);

      for (std::uint32_t detectorIndex = 0; detectorIndex < detectorCount; ++detectorIndex) {
        Detector detector;

        std::uint32_t detectorFamilyLength = 0;
        file.read(reinterpret_cast<char*>(&detectorFamilyLength), sizeof(detectorFamilyLength));
        std::string detectorFamily(detectorFamilyLength, '\0');
        if (detectorFamilyLength > 0) {
          file.read(detectorFamily.data(), detectorFamilyLength);
        }
        detector.family = ParseDetectorFamily(detectorFamily);

        std::uint32_t detectorEntryCount = 0;
        file.read(reinterpret_cast<char*>(&detectorEntryCount), sizeof(detectorEntryCount));

        for (std::uint32_t detectorEntryIndex = 0; detectorEntryIndex < detectorEntryCount; ++detectorEntryIndex) {
          QubitCoordinates qubitCoordinates;
          std::uint16_t coordinateCount = 0;
          file.read(reinterpret_cast<char*>(&coordinateCount), sizeof(coordinateCount));
          qubitCoordinates.resize(coordinateCount);
          if (coordinateCount > 0) {
            file.read(reinterpret_cast<char*>(qubitCoordinates.data()), coordinateCount * sizeof(std::uint16_t));
          }

          std::uint32_t measurementCycleCount = 0;
          file.read(reinterpret_cast<char*>(&measurementCycleCount), sizeof(measurementCycleCount));
          std::vector<std::uint64_t> measurementCycles(measurementCycleCount);
          if (measurementCycleCount > 0) {
            file.read(reinterpret_cast<char*>(measurementCycles.data()), measurementCycleCount * sizeof(std::uint64_t));
          }

          detector.emplace(std::move(qubitCoordinates), std::move(measurementCycles));
        }

        faultOutcome.detectors[detectorIndex] = std::move(detector);
      }

      std::uint32_t observableEntryCount = 0;
      file.read(reinterpret_cast<char*>(&observableEntryCount), sizeof(observableEntryCount));

      for (std::uint32_t observableEntryIndex = 0; observableEntryIndex < observableEntryCount;
           ++observableEntryIndex) {
        QubitCoordinates qubitCoordinates;
        std::uint16_t coordinateCount = 0;
        file.read(reinterpret_cast<char*>(&coordinateCount), sizeof(coordinateCount));
        qubitCoordinates.resize(coordinateCount);
        if (coordinateCount > 0) {
          file.read(reinterpret_cast<char*>(qubitCoordinates.data()), coordinateCount * sizeof(std::uint16_t));
        }

        std::uint32_t flipCount = 0;
        file.read(reinterpret_cast<char*>(&flipCount), sizeof(flipCount));
        std::vector<char> flips(flipCount);
        if (flipCount > 0) {
          file.read(flips.data(), flipCount);
        }

        faultOutcome.observables.emplace(std::move(qubitCoordinates), std::move(flips));
      }
    }

    loadedFaultOutcomes.push_back(std::move(faultEvent));
    if (!file) {
      throw std::runtime_error(
          "ErrorCorrectionCodeBase::LoadFaultOutcomes: Corrupt or truncated file: " + faultOutcomesPath.string());
    }
  }

  return loadedFaultOutcomes;
}

std::uint64_t ErrorCorrectionCodeBase::SaveFaultOutcomes(
    const std::filesystem::path& faultOutcomesPath,
    const std::vector<FaultEvent>& faultOutcomesToSave) {
  std::ostringstream file(std::ios::binary);
  const std::uint64_t faultEventCount = faultOutcomesToSave.size();
  file.write(reinterpret_cast<const char*>(&faultEventCount), sizeof(faultEventCount));
  if (!file) {
    throw std::runtime_error(
        "ErrorCorrectionCodeBase::SaveFaultOutcomes: Failed to write fault event count to: " +
        faultOutcomesPath.string());
  }

  for (const FaultEvent& faultEvent : faultOutcomesToSave) {
    const std::uint8_t synthetic = (faultEvent.synthetic ? 1U : 0U);
    file.write(reinterpret_cast<const char*>(&synthetic), sizeof(synthetic));
    const std::uint32_t faultOperationTypeLength = CheckedIntegerCast<std::uint32_t>(
        faultEvent.faultOperationType.size(), "ErrorCorrectionCodeBase::SaveFaultOutcomes fault operation type length");
    file.write(reinterpret_cast<const char*>(&faultOperationTypeLength), sizeof(faultOperationTypeLength));
    if (faultOperationTypeLength > 0) {
      file.write(faultEvent.faultOperationType.data(), faultOperationTypeLength);
    }

    file.write(
        reinterpret_cast<const char*>(&faultEvent.circuitLocation.cycleIndex),
        sizeof(faultEvent.circuitLocation.cycleIndex));

    const std::uint32_t operationTypeLength = CheckedIntegerCast<std::uint32_t>(
        faultEvent.circuitLocation.operationType.size(),
        "ErrorCorrectionCodeBase::SaveFaultOutcomes operation type length");
    file.write(reinterpret_cast<const char*>(&operationTypeLength), sizeof(operationTypeLength));
    if (operationTypeLength > 0) {
      file.write(faultEvent.circuitLocation.operationType.data(), operationTypeLength);
    }

    const std::uint32_t qubitCount = CheckedIntegerCast<std::uint32_t>(
        faultEvent.circuitLocation.qubits.size(), "ErrorCorrectionCodeBase::SaveFaultOutcomes qubit count");
    file.write(reinterpret_cast<const char*>(&qubitCount), sizeof(qubitCount));
    for (const QubitCoordinates& qubitCoordinates : faultEvent.circuitLocation.qubits) {
      const std::uint16_t coordinateCount = CheckedIntegerCast<std::uint16_t>(
          qubitCoordinates.size(), "ErrorCorrectionCodeBase::SaveFaultOutcomes qubit coordinate count");
      file.write(reinterpret_cast<const char*>(&coordinateCount), sizeof(coordinateCount));
      if (coordinateCount > 0) {
        file.write(reinterpret_cast<const char*>(qubitCoordinates.data()), coordinateCount * sizeof(std::uint16_t));
      }
    }

    const std::uint32_t outcomeCount = CheckedIntegerCast<std::uint32_t>(
        faultEvent.outcomes.size(), "ErrorCorrectionCodeBase::SaveFaultOutcomes outcome count");
    file.write(reinterpret_cast<const char*>(&outcomeCount), sizeof(outcomeCount));

    for (const FaultOutcome& faultOutcome : faultEvent.outcomes) {
      file.write(reinterpret_cast<const char*>(&faultOutcome.probability), sizeof(faultOutcome.probability));

      const std::uint32_t detectorCount = CheckedIntegerCast<std::uint32_t>(
          faultOutcome.detectors.size(), "ErrorCorrectionCodeBase::SaveFaultOutcomes detector count");
      file.write(reinterpret_cast<const char*>(&detectorCount), sizeof(detectorCount));

      for (const Detector& detector : faultOutcome.detectors) {
        const std::string detectorFamily = DetectorFamilyToString(detector.family);
        const std::uint32_t detectorFamilyLength = CheckedIntegerCast<std::uint32_t>(
            detectorFamily.size(), "ErrorCorrectionCodeBase::SaveFaultOutcomes detector family length");
        file.write(reinterpret_cast<const char*>(&detectorFamilyLength), sizeof(detectorFamilyLength));
        if (detectorFamilyLength > 0) {
          file.write(detectorFamily.data(), detectorFamilyLength);
        }

        const std::uint32_t detectorEntryCount = CheckedIntegerCast<std::uint32_t>(
            detector.size(), "ErrorCorrectionCodeBase::SaveFaultOutcomes detector entry count");
        file.write(reinterpret_cast<const char*>(&detectorEntryCount), sizeof(detectorEntryCount));

        std::vector<QubitCoordinates> detectorQubitCoordinates;
        detectorQubitCoordinates.reserve(detector.size());
        for (const auto& detectorEntry : detector) {
          detectorQubitCoordinates.push_back(detectorEntry.first);
        }
        std::sort(
            detectorQubitCoordinates.begin(),
            detectorQubitCoordinates.end(),
            [](const QubitCoordinates& lhs, const QubitCoordinates& rhs) {
              return std::lexicographical_compare(lhs.begin(), lhs.end(), rhs.begin(), rhs.end());
            });

        for (const QubitCoordinates& qubitCoordinates : detectorQubitCoordinates) {
          const std::uint16_t coordinateCount = CheckedIntegerCast<std::uint16_t>(
              qubitCoordinates.size(), "ErrorCorrectionCodeBase::SaveFaultOutcomes detector coordinate count");
          file.write(reinterpret_cast<const char*>(&coordinateCount), sizeof(coordinateCount));
          if (coordinateCount > 0) {
            file.write(reinterpret_cast<const char*>(qubitCoordinates.data()), coordinateCount * sizeof(std::uint16_t));
          }

          const std::vector<std::uint64_t>& measurementCycles = detector.at(qubitCoordinates);
          const std::uint32_t measurementCycleCount = CheckedIntegerCast<std::uint32_t>(
              measurementCycles.size(), "ErrorCorrectionCodeBase::SaveFaultOutcomes measurement cycle count");
          file.write(reinterpret_cast<const char*>(&measurementCycleCount), sizeof(measurementCycleCount));
          if (measurementCycleCount > 0) {
            file.write(
                reinterpret_cast<const char*>(measurementCycles.data()), measurementCycleCount * sizeof(std::uint64_t));
          }
        }
      }

      const std::uint32_t observableEntryCount = CheckedIntegerCast<std::uint32_t>(
          faultOutcome.observables.size(), "ErrorCorrectionCodeBase::SaveFaultOutcomes observable entry count");
      file.write(reinterpret_cast<const char*>(&observableEntryCount), sizeof(observableEntryCount));

      std::vector<QubitCoordinates> observableQubitCoordinates;
      observableQubitCoordinates.reserve(faultOutcome.observables.size());
      for (const auto& observableEntry : faultOutcome.observables) {
        observableQubitCoordinates.push_back(observableEntry.first);
      }
      std::sort(
          observableQubitCoordinates.begin(),
          observableQubitCoordinates.end(),
          [](const QubitCoordinates& lhs, const QubitCoordinates& rhs) {
            return std::lexicographical_compare(lhs.begin(), lhs.end(), rhs.begin(), rhs.end());
          });

      for (const QubitCoordinates& qubitCoordinates : observableQubitCoordinates) {
        const std::uint16_t coordinateCount = CheckedIntegerCast<std::uint16_t>(
            qubitCoordinates.size(), "ErrorCorrectionCodeBase::SaveFaultOutcomes observable coordinate count");
        file.write(reinterpret_cast<const char*>(&coordinateCount), sizeof(coordinateCount));
        if (coordinateCount > 0) {
          file.write(reinterpret_cast<const char*>(qubitCoordinates.data()), coordinateCount * sizeof(std::uint16_t));
        }

        const std::vector<char>& flips = faultOutcome.observables.at(qubitCoordinates);
        const std::uint32_t flipCount =
            CheckedIntegerCast<std::uint32_t>(flips.size(), "ErrorCorrectionCodeBase::SaveFaultOutcomes flip count");
        file.write(reinterpret_cast<const char*>(&flipCount), sizeof(flipCount));
        if (flipCount > 0) {
          file.write(flips.data(), flipCount);
        }
      }
    }

    if (!file) {
      throw std::runtime_error(
          "ErrorCorrectionCodeBase::SaveFaultOutcomes: Failed while writing fault event to: " +
          faultOutcomesPath.string());
    }
  }

  const std::string bytes = file.str();
  WriteFileAtomically(faultOutcomesPath, [&](std::ostream& output) { output << bytes; });
  return HashFnv1a64(bytes);
}

bool FaultOutcomesContainDetectorColumn(const std::vector<FaultEvent>& faultEvents) {
  for (const FaultEvent& faultEvent : faultEvents) {
    for (const FaultOutcome& outcome : faultEvent.outcomes) {
      if (!outcome.detectors.empty()) {
        return true;
      }
    }
  }
  return false;
}

std::string FaultOutcomeDetectorKey(const Detector& detector) {
  std::vector<std::pair<QubitCoordinates, std::vector<std::uint64_t>>> entries(detector.begin(), detector.end());
  for (auto& [qubit, cycles] : entries) {
    (void)(qubit);
    std::sort(cycles.begin(), cycles.end());
  }
  std::sort(entries.begin(), entries.end());

  std::ostringstream key;
  key << DetectorFamilyToString(detector.family) << '|';
  for (const auto& [qubit, cycles] : entries) {
    for (const auto coordinate : qubit) {
      key << coordinate << ',';
    }
    key << ':';
    for (const auto cycle : cycles) {
      key << cycle << ',';
    }
    key << ';';
  }
  return key.str();
}

int FaultOutcomeChannelArity(const Noise& noise, const CircuitLocation& circuitLocation) {
  if (circuitLocation.qubits.size() == 2 && noise.UseTwoQubitChannels() &&
      TWO_QUBIT_OPERATIONS.contains(circuitLocation.operationType)) {
    return 2;
  }
  return 1;
}

std::string FaultOutcomeLocationKey(const CircuitLocation& circuitLocation) {
  std::ostringstream key;
  key << circuitLocation.cycleIndex << '|' << circuitLocation.operationType << '|';
  for (const QubitCoordinates& qubit : circuitLocation.qubits) {
    key << '(';
    for (const std::uint16_t coordinate : qubit) {
      key << coordinate << ',';
    }
    key << ')';
  }
  return key.str();
}

std::string FaultOutcomeEventKey(const CircuitLocation& circuitLocation, const std::string& operationLabel) {
  return FaultOutcomeLocationKey(circuitLocation) + "|" + operationLabel;
}

std::vector<std::string> FaultOutcomeOperationLabels(
    const Noise& noise,
    const CircuitLocation& circuitLocation,
    const std::uint8_t channelIndex,
    const double configuredPhysicalMetricValue,
    const double noiseParameter,
    DecoderFaultModelMode mode) {
  const int channelQubitArity = FaultOutcomeChannelArity(noise, circuitLocation);
  if (mode != DecoderFaultModelMode::ADAPTIVE) {
    std::vector<std::string> labels;
    for (const auto& [label, probability] : DecoderUniformEndpoint(mode, channelQubitArity)) {
      labels.push_back(label);
    }
    return labels;
  }
  std::set<std::string> operationLabelSet;

  if (channelQubitArity == 1 && !noise.UseTwoQubitChannels()) {
    const auto& singleQubitFaultLayouts = GetStabilizerChannelCircuitLayouts(1);
    for (const auto& [operationLabel, layout] : singleQubitFaultLayouts) {
      (void)(layout);
      if (operationLabel != "I") {
        operationLabelSet.insert(operationLabel);
      }
    }
    return {operationLabelSet.begin(), operationLabelSet.end()};
  }

  const auto& channel = noise.GetChannel(channelIndex);
  const auto AddSamplingSupport = [&](const double configuredNoiseParameter) {
    const double effectivePhysicalMetricValue =
        (noise.RelativePhysicalMetricValues() ? (configuredPhysicalMetricValue * configuredNoiseParameter)
                                              : configuredPhysicalMetricValue);
    const double channelInfidelity =
        channel().ResolveChannelInfidelity(effectivePhysicalMetricValue, channelQubitArity, noise.GetPhysicalMetric());
    const auto& samplingDistribution = channel().GetSamplingDistribution(
        channelInfidelity, channelQubitArity, noise.GetDecompositionApproximationTolerance());
    for (const auto& [operationLabel, probability] : samplingDistribution) {
      if (operationLabel != "I" && probability > 0.0) {
        operationLabelSet.insert(operationLabel);
      }
    }
  };

  const auto [minimumNoiseParameter, maximumNoiseParameter, resolution] = noise.GetChannelInfidelityRange();
  std::vector<double> configuredNoiseParameters =
      GenerateRange(minimumNoiseParameter, maximumNoiseParameter, resolution);
  if (noiseParameter > 0.0) {
    configuredNoiseParameters.push_back(noiseParameter);
  }

  if (noise.GetDecompositionApproximationTolerance() == 0.0 &&
      !channel().HasParameterIndependentConditionalDistribution(channelQubitArity) &&
      !channel().ComputesQuasiDistributionDirectly(channelQubitArity)) {
    double maximumChannelInfidelity = 0.0;
    for (const double configuredNoiseParameter : configuredNoiseParameters) {
      const double effectivePhysicalMetricValue =
          (noise.RelativePhysicalMetricValues() ? (configuredPhysicalMetricValue * configuredNoiseParameter)
                                                : configuredPhysicalMetricValue);
      maximumChannelInfidelity = std::max(
          maximumChannelInfidelity,
          channel().ResolveChannelInfidelity(
              effectivePhysicalMetricValue, channelQubitArity, noise.GetPhysicalMetric()));
    }
    const auto& stableRegions =
        channel().GetStableChannelDistributionRegions(channelQubitArity, maximumChannelInfidelity);
    for (const StableChannelDistributionRegion& stableRegion : stableRegions) {
      for (const auto& [operationLabel, coefficient] : stableRegion.referenceDistribution) {
        (void)coefficient;
        if (operationLabel != "I") {
          operationLabelSet.insert(operationLabel);
        }
      }
    }
  } else {
    for (const double configuredNoiseParameter : configuredNoiseParameters) {
      AddSamplingSupport(configuredNoiseParameter);
    }
  }

  return {operationLabelSet.begin(), operationLabelSet.end()};
}

bool FaultOutcomeCacheCoversLocalization(
    const std::vector<FaultEvent>& faultEvents,
    const Noise& noise,
    DecoderFaultModelMode mode) {
  const auto& localizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& localizedMultipliers = noise.localization().GetEncodedLocalizedMultipliers();
  if (localizedSchedule.size() != localizedMultipliers.size()) {
    return false;
  }

  auto [noiseParameter, faultCount] = noise.localization().GetNoiseParameter();
  (void)(faultCount);
  if (noiseParameter <= 0.0) {
    noiseParameter = std::get<1>(noise.GetChannelInfidelityRange());
  }

  std::unordered_set<std::string> expectedEvents;
  for (std::size_t siteIndex = 0; siteIndex < localizedSchedule.size(); ++siteIndex) {
    const auto& [circuitLocation, channelIndex] = localizedSchedule[siteIndex];
    for (const std::string& operationLabel : FaultOutcomeOperationLabels(
             noise, circuitLocation, channelIndex, localizedMultipliers[siteIndex], noiseParameter, mode)) {
      expectedEvents.insert(FaultOutcomeEventKey(circuitLocation, operationLabel));
    }
  }

  std::unordered_set<std::string> cachedEvents;
  cachedEvents.reserve(faultEvents.size());
  for (const FaultEvent& faultEvent : faultEvents) {
    cachedEvents.insert(FaultOutcomeEventKey(faultEvent.circuitLocation, faultEvent.faultOperationType));
  }

  for (const std::string& expectedEvent : expectedEvents) {
    if (!cachedEvents.contains(expectedEvent)) {
      return false;
    }
  }
  return true;
}

bool FaultOutcomeCacheMatchesDetectorModel(
    const std::vector<FaultEvent>& faultEvents,
    const std::vector<Detector>& registeredDetectors) {
  if (registeredDetectors.empty()) {
    return true;
  }
  if (!FaultOutcomesContainDetectorColumn(faultEvents)) {
    return false;
  }

  std::unordered_set<std::string> registeredDetectorKeys;
  registeredDetectorKeys.reserve(registeredDetectors.size());
  for (const Detector& detector : registeredDetectors) {
    if (detector.empty()) {
      continue;
    }
    registeredDetectorKeys.insert(FaultOutcomeDetectorKey(detector));
  }
  if (registeredDetectorKeys.empty()) {
    return true;
  }

  std::unordered_set<std::string> faultOutcomeDetectorKeys;
  for (const FaultEvent& faultEvent : faultEvents) {
    for (const FaultOutcome& outcome : faultEvent.outcomes) {
      for (const Detector& detector : outcome.detectors) {
        if (detector.empty()) {
          continue;
        }
        faultOutcomeDetectorKeys.insert(FaultOutcomeDetectorKey(detector));
      }
    }
  }

  for (const std::string& registeredKey : registeredDetectorKeys) {
    if (!faultOutcomeDetectorKeys.contains(registeredKey)) {
      return false;
    }
  }
  return true;
}

void AddMissingDetectorBoundaryFaultEvents(
    std::vector<FaultEvent>& faultEvents,
    const std::vector<Detector>& registeredDetectors) {
  if (faultEvents.empty() || registeredDetectors.empty()) {
    return;
  }

  std::unordered_set<std::string> boundaryDetectorKeys;
  for (const FaultEvent& faultEvent : faultEvents) {
    for (const FaultOutcome& outcome : faultEvent.outcomes) {
      if (outcome.detectors.size() != 1) {
        continue;
      }
      for (const Detector& detector : outcome.detectors) {
        boundaryDetectorKeys.insert(FaultOutcomeDetectorKey(detector));
      }
    }
  }

  const FaultEvent templateFaultEvent = faultEvents.front();
  for (const Detector& detector : registeredDetectors) {
    if (detector.empty()) {
      continue;
    }
    const std::string detectorKey = FaultOutcomeDetectorKey(detector);
    if (boundaryDetectorKeys.contains(detectorKey)) {
      continue;
    }

    FaultEvent boundaryFaultEvent;
    boundaryFaultEvent.synthetic = true;
    boundaryFaultEvent.faultOperationType = templateFaultEvent.faultOperationType;
    boundaryFaultEvent.circuitLocation = templateFaultEvent.circuitLocation;

    FaultOutcome boundaryOutcome;
    boundaryOutcome.probability = ARTIFICIAL_BOUNDARY_OUTCOME_PROBABILITY;
    boundaryOutcome.detectors.push_back(detector);
    boundaryFaultEvent.outcomes.push_back(std::move(boundaryOutcome));
    faultEvents.push_back(std::move(boundaryFaultEvent));
    boundaryDetectorKeys.insert(detectorKey);
  }
}

std::string BuildDensePauliEigenstateCacheKey(
    const std::vector<QubitCoordinates>& logicalQubits,
    const PauliEigenstate& initialization) {
  std::vector<QubitCoordinates> sortedQubits = logicalQubits;
  std::sort(sortedQubits.begin(), sortedQubits.end());
  sortedQubits.erase(std::unique(sortedQubits.begin(), sortedQubits.end()), sortedQubits.end());

  std::ostringstream key;
  for (const QubitCoordinates& logicalQubit : sortedQubits) {
    char axis = 'Z';
    bool plusEigen = true;
    const auto initIt = initialization.find(logicalQubit);
    if (initIt != initialization.end()) {
      axis = initIt->second.first;
      plusEigen = initIt->second.second;
    }
    if (!plusEigen) {
      key << '_';
    }
    key << axis;
  }

  std::string keyString = key.str();
  if (keyString.empty()) {
    keyString = "Default";
  }
  return SanitizeFilenameToken(keyString);
}

std::string BuildDenseObservableCacheKey(
    const std::vector<QubitCoordinates>& logicalQubits,
    const PauliOperator& observable) {
  std::vector<QubitCoordinates> sortedQubits = logicalQubits;
  std::sort(sortedQubits.begin(), sortedQubits.end());
  sortedQubits.erase(std::unique(sortedQubits.begin(), sortedQubits.end()), sortedQubits.end());

  std::ostringstream key;
  for (const QubitCoordinates& logicalQubit : sortedQubits) {
    char axis = 'Z';
    const auto observableIt = observable.second.find(logicalQubit);
    if (observableIt != observable.second.end()) {
      axis = observableIt->second;
    }
    key << axis;
  }

  std::string keyString = key.str();
  if (keyString.empty()) {
    keyString = "Default";
  }
  return SanitizeFilenameToken(keyString);
}

std::string BuildDecodingCircuitCacheKey(const std::string& circuitIdentifier) {
  if (circuitIdentifier == "Memory" || circuitIdentifier.rfind("Memory(", 0) == 0) {
    return "Memory";
  }
  return SanitizeFilenameToken(circuitIdentifier.empty() ? std::string("Default") : circuitIdentifier);
}

std::string BuildNoiseChannelCacheKey(const Noise& noise) {
  const auto [channelIdentifier, localizationIdentifier] =
      ParseParameterizedIdentifier(noise.GetNoiseIdentifier(false), "[]");
  (void)localizationIdentifier;
  std::string cacheKey = (channelIdentifier.empty() ? noise.GetNoiseIdentifier(false) : channelIdentifier);
  if (noise.GetDecompositionApproximationTolerance() != 0.0) {
    cacheKey += "__DecompositionApproximationTolerance_" +
        std::to_string(QuantizeDouble(noise.GetDecompositionApproximationTolerance()));
  }
  return SanitizeFilenameToken(cacheKey);
}

std::string BuildFaultOutcomeModelCacheKey(const Noise& noise, DecoderFaultModelMode mode) {
  if (mode != DecoderFaultModelMode::ADAPTIVE) {
    return SanitizeFilenameToken(DecoderFaultModelIdentifier(mode));
  }
  if (noise.UseTwoQubitChannels()) {
    return BuildNoiseChannelCacheKey(noise);
  }
  std::string cacheKey = "SingleQubitStabilizerFaults";
  if (noise.GetDecompositionApproximationTolerance() != 0.0) {
    cacheKey += "__DecompositionApproximationTolerance_" +
        std::to_string(QuantizeDouble(noise.GetDecompositionApproximationTolerance()));
  }
  return cacheKey;
}

std::string BuildFaultOutcomeContextCacheKey(
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier,
    const PauliEigenstate& initialization,
    const PauliOperator& observable,
    DecoderFaultModelMode mode) {
  const std::string observableContext =
      (observable.second.empty() ? std::string("Fidelity")
                                 : ((encoding.HasNoisyObservables() || encoding.UsesReadoutParityFaultModel())
                                        ? BuildDenseObservableCacheKey(encoding.GetLogicalQubits(), observable)
                                        : std::string("PauliFrame")));
  return noise.localization().GetLocalizationIdentifier(true) + "|" + BuildFaultOutcomeModelCacheKey(noise, mode) +
      "|" + "NoisePlacement=" + noise.GetNoisePlacementIdentifier() + "|" +
      BuildDecodingCircuitCacheKey(circuitIdentifier) + "|" +
      (encoding.HasNoisyInitalization() ? "InitNoisy" : "InitIdeal") + "|" +
      BuildDensePauliEigenstateCacheKey(encoding.GetLogicalQubits(), initialization) + "|" +
      (encoding.HasNoisyObservables() ? "ObservableNoisy" : "ObservableIdeal") + "|" + observableContext;
}

std::vector<std::tuple<PauliEigenstate, PauliOperator, std::string>> ResolveFaultOutcomeCacheContexts(
    const EncodingBase& encoding,
    const std::string& circuitIdentifier,
    bool coalesce) {
  std::vector<std::tuple<PauliEigenstate, PauliOperator, std::string>> contexts;
  std::set<std::string> seenContextKeys;
  const std::string requestedCircuitKey = BuildDecodingCircuitCacheKey(circuitIdentifier);
  const bool aggregateMemoryRequest =
      (circuitIdentifier == "Memory" || circuitIdentifier == "Memory(AVG)" || circuitIdentifier == "Memory(WRST)");

  for (const auto& [initialization, observableConfigs] : encoding.GetCircuitConfigurations()) {
    for (const auto& [observable, configuredCircuitIdentifier] : observableConfigs) {
      const bool matchesRequestedCircuit =
          (circuitIdentifier.empty() || configuredCircuitIdentifier == circuitIdentifier ||
           (aggregateMemoryRequest &&
            BuildDecodingCircuitCacheKey(configuredCircuitIdentifier) == requestedCircuitKey));
      if (!matchesRequestedCircuit) {
        continue;
      }
      const std::string observableContext =
          (observable.second.empty() ? std::string("Fidelity")
                                     : ((encoding.HasNoisyObservables() || encoding.UsesReadoutParityFaultModel())
                                            ? BuildDenseObservableCacheKey(encoding.GetLogicalQubits(), observable)
                                            : std::string("PauliFrame")));
      const std::string contextKey = BuildDecodingCircuitCacheKey(configuredCircuitIdentifier) + "|" +
          (encoding.HasNoisyInitalization() ? "InitNoisy" : "InitIdeal") + "|" +
          BuildDensePauliEigenstateCacheKey(encoding.GetLogicalQubits(), initialization) + "|" +
          (encoding.HasNoisyObservables() ? "ObservableNoisy" : "ObservableIdeal") + "|" + observableContext;
      if (!coalesce || seenContextKeys.insert(contextKey).second) {
        contexts.emplace_back(initialization, observable, configuredCircuitIdentifier);
      }
    }
  }
  if (!contexts.empty() || circuitIdentifier.empty()) {
    return contexts;
  }

  for (const auto& [initialization, observableConfigs] : encoding.GetCircuitConfigurations()) {
    for (const auto& [observable, configuredCircuitIdentifier] : observableConfigs) {
      (void)configuredCircuitIdentifier;
      const std::string observableContext =
          (observable.second.empty() ? std::string("Fidelity")
                                     : ((encoding.HasNoisyObservables() || encoding.UsesReadoutParityFaultModel())
                                            ? BuildDenseObservableCacheKey(encoding.GetLogicalQubits(), observable)
                                            : std::string("PauliFrame")));
      const std::string contextKey = BuildDecodingCircuitCacheKey(circuitIdentifier) + "|" +
          (encoding.HasNoisyInitalization() ? "InitNoisy" : "InitIdeal") + "|" +
          BuildDensePauliEigenstateCacheKey(encoding.GetLogicalQubits(), initialization) + "|" +
          (encoding.HasNoisyObservables() ? "ObservableNoisy" : "ObservableIdeal") + "|" + observableContext;
      if (!coalesce || seenContextKeys.insert(contextKey).second) {
        contexts.emplace_back(initialization, observable, circuitIdentifier);
      }
    }
  }
  return contexts;
}

std::filesystem::path BuildFaultOutcomeCachePath(
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier,
    const PauliEigenstate& initialization,
    const PauliOperator& observable,
    DecoderFaultModelMode mode) {
  const std::string observableContext =
      (observable.second.empty() ? std::string("Fidelity")
                                 : ((encoding.HasNoisyObservables() || encoding.UsesReadoutParityFaultModel())
                                        ? BuildDenseObservableCacheKey(encoding.GetLogicalQubits(), observable)
                                        : std::string("PauliFrame")));
  return GetEncodingsPath() / encoding.GetEncodingIdentifier(true) / "ExplicitReadout" /
      noise.localization().GetLocalizationIdentifier(true) / BuildDecodingCircuitCacheKey(circuitIdentifier) /
      BuildFaultOutcomeModelCacheKey(noise, mode) / "NoisePlacement" / noise.GetNoisePlacementIdentifier() /
      (encoding.HasNoisyInitalization() ? "InitNoisy" : "InitIdeal") /
      BuildDensePauliEigenstateCacheKey(encoding.GetLogicalQubits(), initialization) /
      (encoding.HasNoisyObservables() ? "ObservableNoisy" : "ObservableIdeal") / observableContext /
      "FaultOutcomes.bin";
}

std::filesystem::path BuildMWPMTopologyCacheRoot(
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier,
    const PauliEigenstate& initialization,
    const PauliOperator& observable,
    DecoderFaultModelMode mode) {
  const std::string observableContext =
      (observable.second.empty() ? std::string("Fidelity")
                                 : ((encoding.HasNoisyObservables() || encoding.UsesReadoutParityFaultModel())
                                        ? BuildDenseObservableCacheKey(encoding.GetLogicalQubits(), observable)
                                        : std::string("PauliFrame")));
  return GetEncodingsPath() / encoding.GetEncodingIdentifier(true) / "ExplicitReadout" /
      noise.localization().GetLocalizationIdentifier(true) / BuildDecodingCircuitCacheKey(circuitIdentifier) /
      ((mode == DecoderFaultModelMode::ADAPTIVE) ? BuildNoiseChannelCacheKey(noise)
                                                 : BuildFaultOutcomeModelCacheKey(noise, mode)) /
      "NoisePlacement" / noise.GetNoisePlacementIdentifier() / "MWPM" /
      (encoding.HasNoisyInitalization() ? "InitNoisy" : "InitIdeal") /
      BuildDensePauliEigenstateCacheKey(encoding.GetLogicalQubits(), initialization) /
      (encoding.HasNoisyObservables() ? "ObservableNoisy" : "ObservableIdeal") / observableContext;
}

std::string BuildMWPMTopologyCacheContextKey(
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier,
    const PauliEigenstate& initialization,
    const PauliOperator& observable,
    DecoderFaultModelMode mode) {
  const std::string observableContext =
      (observable.second.empty() ? std::string("Fidelity")
                                 : ((encoding.HasNoisyObservables() || encoding.UsesReadoutParityFaultModel())
                                        ? BuildDenseObservableCacheKey(encoding.GetLogicalQubits(), observable)
                                        : std::string("PauliFrame")));
  return encoding.GetEncodingIdentifier(true) + "|" + noise.localization().GetLocalizationIdentifier(true) + "|" +
      BuildDecodingCircuitCacheKey(circuitIdentifier) + "|" +
      ((mode == DecoderFaultModelMode::ADAPTIVE) ? BuildNoiseChannelCacheKey(noise)
                                                 : BuildFaultOutcomeModelCacheKey(noise, mode)) +
      "|" + "NoisePlacement=" + noise.GetNoisePlacementIdentifier() + "|" +
      (encoding.HasNoisyInitalization() ? "InitNoisy" : "InitIdeal") + "|" +
      BuildDensePauliEigenstateCacheKey(encoding.GetLogicalQubits(), initialization) + "|" +
      (encoding.HasNoisyObservables() ? "ObservableNoisy" : "ObservableIdeal") + "|" + observableContext;
}
