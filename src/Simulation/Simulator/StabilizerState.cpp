////////////////////////////////////////////////////////////
/// @file StabilizerState.cpp
/// @brief Quantum state representation and stabilizer formalism implementation for quantum simulation.
///
/// This file contains the implementation of the StabilizerState class, which implements quantum
/// state representation using the stabilizer formalism for efficient quantum simulation.
/// The class implements Clifford group operations, measurement
/// operations, and quantum state manipulation, enabling scalable simulation of quantum
/// circuits and error correction protocols within the FaultSim framework.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "StabilizerState.hpp"

#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Numeric.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <stim/circuit/circuit_instruction.h>
#include <stim/circuit/gate_target.h>
#include <stim/gates/gates.h>
#include <stim/mem/span_ref.h>
#include <stim/simulators/tableau_simulator.h>
#include <stim/stabilizers/tableau.h>
#include <unordered_set>

#include "SimulatorBase.hpp"

StabilizerState::StabilizerState(uint64_t numQubits, std::mt19937 rng)
    : rng(std::move(rng)),
      state(
          std::mt19937_64((static_cast<std::uint64_t>(this->rng()) << 32) | static_cast<std::uint64_t>(this->rng())),
          numQubits) {
}

StabilizerState::StabilizerState(const StabilizerState& other)
    : SimulatorBase(other),
      rng(other.rng),
      state(other.state, std::mt19937_64{other.state.rng}),
      noisyCycleIndex(other.noisyCycleIndex) {
}

std::unique_ptr<SimulatorBase> StabilizerState::Clone() const {
  return std::make_unique<StabilizerState>(*this);
}

void StabilizerState::ReseedMeasurementRNG(const std::optional<std::uint64_t> seed) {
  const std::uint64_t resolvedSeed = ReseedRandomEngine(rng, seed);
  state.rng.seed(resolvedSeed);
}

uint64_t StabilizerState::GetNumQubits() const {
  return state.inv_state.num_qubits;
}

void StabilizerState::EnableOutcomeAnalysis(bool enabled) {
  if (ConditionedMeasurementsActive())
    throw std::logic_error("Cannot change analysis during a measurement session.");
  if (enabled)
    outcomeAnalysis.emplace(GetNumQubits());
  else
    outcomeAnalysis.reset();
}

const AffineBit& StabilizerState::SymbolicOutcome(const QubitCoordinates& qubit) const {
  if (!outcomeAnalysis)
    throw std::logic_error("Outcome analysis is disabled.");
  return outcomeAnalysis->Latest(qubitCoordinateToID.at(qubit));
}

const AffineBit& StabilizerState::RegisteredSymbolicOutcome(std::uint64_t cycle, const QubitCoordinates& qubit) const {
  if (!outcomeAnalysis)
    throw std::logic_error("Outcome analysis is disabled.");
  return outcomeAnalysis->outcomes.at(outcomeAnalysis->registered.at(cycle).at(qubitCoordinateToID.at(qubit)));
}

void StabilizerState::TrackPauliCorrection(const PauliOperator& pauli, const AffineBit& difference) {
  if (!outcomeAnalysis)
    throw std::logic_error("Outcome analysis is disabled.");
  for (const auto& [coordinate, basis] : pauli.second) {
    const auto q = qubitCoordinateToID.at(coordinate);
    if (basis == 'X' || basis == 'Y')
      outcomeAnalysis->x[q] ^= difference;
    if (basis == 'Z' || basis == 'Y')
      outcomeAnalysis->z[q] ^= difference;
  }
}

double StabilizerState::ConditionalPauliExpectation(const PauliOperator& pauli) const {
  if (!outcomeAnalysis)
    throw std::logic_error("Outcome analysis is disabled.");
  if (!outcomeAnalysis->acceptance.IsConsistent())
    throw std::logic_error("No accepted histories.");
  const double reference = PeekPauliExpectation(pauli) * (pauli.first ? -1.0 : 1.0);
  if (reference == 0.0)
    return 0.0;
  AffineBit negative{reference < 0.0, {}};
  for (const auto& [coordinate, basis] : pauli.second) {
    if (basis != 'I')
      negative ^= outcomeAnalysis->Anticommutes(qubitCoordinateToID.at(coordinate), basis);
  }
  auto joint = outcomeAnalysis->acceptance;
  joint.Require(negative, true);
  return 1.0 - 2.0 * joint.ProbabilityGiven(outcomeAnalysis->acceptance);
}

void StabilizerState::ConjugateOutcomeFrame(stim::GateType gate, const std::vector<std::uint64_t>& qubits) {
  if (!outcomeAnalysis || qubits.empty())
    return;
  const auto tableau = stim::GATE_DATA[gate].tableau<stim::MAX_BITWORD_WIDTH>();
  const auto width = tableau.num_qubits;
  if (qubits.size() % width != 0)
    throw std::logic_error("Invalid symbolic Clifford targets.");
  for (std::size_t offset = 0; offset < qubits.size(); offset += width) {
    std::array<AffineBit, 2> x, z;
    for (std::size_t input = 0; input < width; ++input) {
      const auto q = qubits[offset + input];
      for (std::size_t output = 0; output < width; ++output) {
        if (tableau.xs[input].xs[output])
          x[output] ^= outcomeAnalysis->x.at(q);
        if (tableau.xs[input].zs[output])
          z[output] ^= outcomeAnalysis->x.at(q);
        if (tableau.zs[input].xs[output])
          x[output] ^= outcomeAnalysis->z.at(q);
        if (tableau.zs[input].zs[output])
          z[output] ^= outcomeAnalysis->z.at(q);
      }
    }
    for (std::size_t output = 0; output < width; ++output) {
      outcomeAnalysis->x.at(qubits[offset + output]) = std::move(x[output]);
      outcomeAnalysis->z.at(qubits[offset + output]) = std::move(z[output]);
    }
  }
}

void StabilizerState::ApplyAnalyzedReset(stim::GateType measurement, const std::vector<std::uint64_t>& qubits) {
  for (const auto q : qubits) {
    ++resetMeasurementDepth;
    std::int8_t outcome;
    try {
      outcome = ApplyStimMeasurement(measurement, {q}).front();
    } catch (...) {
      --resetMeasurementDepth;
      throw;
    }
    --resetMeasurementDepth;
    if (outcome < 0) {
      if (measurement == stim::GateType::MX)
        Z({q});
      else
        X({q});
    }
    // The target is now a fixed product eigenstate. Its relative Pauli is
    // removable; kickback dependencies on the other targets remain intact.
    outcomeAnalysis->x.at(q) = {};
    outcomeAnalysis->z.at(q) = {};
  }
}

std::vector<PauliOperator> StabilizerState::GetStabilizerGenerators(const std::set<QubitCoordinates>& qubits) const {
  std::vector<PauliOperator> stabilizerGenerators;

  const_cast<StabilizerState*>(this)->state.ensure_large_enough_for_qubits(GetNumQubits());
  std::vector<stim::PauliString<stim::MAX_BITWORD_WIDTH>> gens = state.canonical_stabilizers();

  std::set<QubitCoordinates> supportingQubits = qubits;
  if (supportingQubits.empty()) {
    for (const auto& [qubitCord, qubitID] : qubitCoordinateToID) {
      supportingQubits.insert(qubitCord);
    }
  }

  const uint64_t n = GetNumQubits();
  for (const auto& ps : gens) {
    const bool isNegative = ps.sign;
    std::map<QubitCoordinates, char> pauliMap;
    bool validStabilizer = true;

    for (uint64_t j = 0; j < n; j++) {
      const bool hasX = ps.xs[j];
      const bool hasZ = ps.zs[j];

      if (!qubitIDToCoordinate.contains(j) ||
          (qubitIDToCoordinate.contains(j) && !supportingQubits.contains(qubitIDToCoordinate.at(j)))) {
        if (hasX || hasZ) {
          validStabilizer = false;
          break;
        }
        continue;
      }

      char pauli;
      if (hasX && hasZ) {
        pauli = 'Y';
      } else if (hasX) {
        pauli = 'X';
      } else if (hasZ) {
        pauli = 'Z';
      } else {
        pauli = 'I';
      }

      if (pauli != 'I') {
        pauliMap[qubitIDToCoordinate.at(j)] = pauli;
      }
    }

    if (validStabilizer && !pauliMap.empty()) {
      stabilizerGenerators.emplace_back(isNegative, pauliMap);
    }
  }

  return stabilizerGenerators;
}

std::vector<PauliOperator> StabilizerState::ConjugatePauliOperators(
    const std::vector<PauliOperator>& pauliOperators,
    const CircuitLayout& circuitLayout,
    const bool useInverseConjugation) {
  StabilizerState scratch(0);

  std::unordered_set<QubitCoordinates> coordinates;
  for (const auto& pauliOperator : pauliOperators) {
    for (const auto& [qubit, pauliLetter] : pauliOperator.second) {
      (void)pauliLetter;
      coordinates.insert(qubit);
    }
  }
  for (const auto& instructionCycle : circuitLayout) {
    for (const auto& [operation, qubits] : instructionCycle) {
      (void)operation;
      for (const auto& qubit : qubits) {
        coordinates.insert(qubit);
      }
    }
  }
  scratch.AddQubits(coordinates);
  scratch.Evolve(circuitLayout);
  return scratch.ConjugatePauliOperatorsByTableau(pauliOperators, useInverseConjugation);
}

std::vector<PauliOperator> StabilizerState::ConjugatePauliOperatorsByTableau(
    const std::vector<PauliOperator>& pauliOperators,
    const bool useInverseConjugation) const {
  const_cast<StabilizerState*>(this)->state.ensure_large_enough_for_qubits(GetNumQubits());

  const StimTableau& inverseTableau = state.inv_state;
  const StimTableau forwardTableau = inverseTableau.inverse();

  std::vector<PauliOperator> conjugatedPauliOperators;
  conjugatedPauliOperators.reserve(pauliOperators.size());
  for (const auto& pauliOperator : pauliOperators) {
    const StimPauliString stimPauli = ToStimPauliString(pauliOperator);
    const StimPauliString conjugatedStimPauli =
        (useInverseConjugation ? inverseTableau(stimPauli) : forwardTableau(stimPauli));
    conjugatedPauliOperators.push_back(FromStimPauliString(conjugatedStimPauli));
  }
  return conjugatedPauliOperators;
}

StimPauliString StabilizerState::ToStimPauliString(const PauliOperator& pauli) const {
  const uint64_t numQubits = GetNumQubits();
  StimPauliString stimPauli(numQubits);
  stimPauli.sign = pauli.first;

  for (const auto& [qubitCoordinates, pauliLetter] : pauli.second) {
    if (!qubitCoordinateToID.contains(qubitCoordinates)) {
      throw std::invalid_argument("StabilizerState::ToStimPauliString: unregistered qubit coordinates");
    }
    const uint64_t qubitIndex = qubitCoordinateToID.at(qubitCoordinates);
    if (qubitIndex >= numQubits) {
      throw std::invalid_argument("StabilizerState::ToStimPauliString: qubit index out of range");
    }
    switch (pauliLetter) {
      case 'I':
        break;
      case 'X':
        stimPauli.xs[qubitIndex] = true;
        break;
      case 'Z':
        stimPauli.zs[qubitIndex] = true;
        break;
      case 'Y':
        stimPauli.xs[qubitIndex] = true;
        stimPauli.zs[qubitIndex] = true;
        break;
      default:
        throw std::invalid_argument("StabilizerState::ToStimPauliString: invalid Pauli letter");
    }
  }
  return stimPauli;
}

PauliOperator StabilizerState::FromStimPauliString(const StimPauliString& pauliString) const {
  const uint64_t numQubits = GetNumQubits();
  std::map<QubitCoordinates, char> pauliMap;

  for (uint64_t qubitIndex = 0; qubitIndex < numQubits; ++qubitIndex) {
    if (!qubitIDToCoordinate.contains(qubitIndex)) {
      if (pauliString.xs[qubitIndex] || pauliString.zs[qubitIndex]) {
        throw std::invalid_argument("StabilizerState::FromStimPauliString: Pauli acts on unregistered qubit index");
      }
      continue;
    }

    const bool hasX = pauliString.xs[qubitIndex];
    const bool hasZ = pauliString.zs[qubitIndex];
    char pauliLetter;
    if (hasX && hasZ) {
      pauliLetter = 'Y';
    } else if (hasX) {
      pauliLetter = 'X';
    } else if (hasZ) {
      pauliLetter = 'Z';
    } else {
      pauliLetter = 'I';
    }

    if (pauliLetter != 'I') {
      pauliMap[qubitIDToCoordinate.at(qubitIndex)] = pauliLetter;
    }
  }

  return {pauliString.sign, std::move(pauliMap)};
}

double StabilizerState::InnerProduct(const StabilizerState& other) const {
  const uint64_t n = GetNumQubits();
  if (n != other.GetNumQubits()) {
    return 0.0;
  }

  const_cast<StabilizerState*>(this)->state.ensure_large_enough_for_qubits(n);
  const_cast<StabilizerState&>(other).state.ensure_large_enough_for_qubits(other.GetNumQubits());

  std::vector<stim::PauliString<stim::MAX_BITWORD_WIDTH>> stateA = state.canonical_stabilizers();
  std::vector<stim::PauliString<stim::MAX_BITWORD_WIDTH>> stateB = other.state.canonical_stabilizers();

  if (stateA.size() != n || stateB.size() != n) {
    return 0.0;
  }

  for (uint64_t i = 0; i < n; i++) {
    bool same_xz = true;
    for (uint64_t j = 0; j < n; j++) {
      if (stateA[i].xs[j] != stateB[i].xs[j] || stateA[i].zs[j] != stateB[i].zs[j]) {
        same_xz = false;
        break;
      }
    }
    if (same_xz && stateA[i].sign != stateB[i].sign) {
      return 0.0;
    }
  }

  uint64_t differentCount = 0;
  for (uint64_t i = 0; i < n; i++) {
    bool any_diff = false;
    for (uint64_t j = 0; j < n; j++) {
      if (stateA[i].xs[j] != stateB[i].xs[j] || stateA[i].zs[j] != stateB[i].zs[j]) {
        any_diff = true;
        break;
      }
    }
    if (any_diff) {
      differentCount++;
    }
  }

  return std::pow(2.0, -(differentCount / 2.0));
}

std::shared_ptr<SimulatorBase::PreparedCircuit> StabilizerState::CreatePreparedCircuit() const {
  return std::make_shared<PreparedStabilizerCircuit>();
}

void StabilizerState::PrepareBackendOperation(PreparedCircuit& circuit, const PreparedOperation& operation) const {
  auto& native = static_cast<PreparedStabilizerCircuit&>(circuit).operations.emplace_back();
  const auto& label = operation.operation;
  if (label == "H")
    native.gate = stim::GateType::H;
  else if (label == "S")
    native.gate = stim::GateType::S;
  else if (label == "X")
    native.gate = stim::GateType::X;
  else if (label == "Y")
    native.gate = stim::GateType::Y;
  else if (label == "Z")
    native.gate = stim::GateType::Z;
  else if (label == "CNOT" || label == "CX")
    native.gate = stim::GateType::CX;
  else if (label == "CY")
    native.gate = stim::GateType::CY;
  else if (label == "CZ")
    native.gate = stim::GateType::CZ;
  else if (label == "SWAP")
    native.gate = stim::GateType::SWAP;
  if (!native.gate)
    return;
  native.targets.reserve(operation.qubits.size());
  for (const auto id : operation.qubits) {
    native.targets.push_back(
        stim::GateTarget{CheckedIntegerCast<std::uint32_t>(id, "StabilizerState::PrepareBackendOperation qubit id")});
  }
}

void StabilizerState::ApplyPreparedOperation(
    const PreparedCircuit& circuit,
    const PreparedOperation& operation,
    std::unordered_map<std::uint64_t, std::int8_t>& measurements) {
  const auto& native = static_cast<const PreparedStabilizerCircuit&>(circuit).operations[operation.index];
  if (native.gate && !native.targets.empty()) {
    state.do_gate({*native.gate, {}, native.targets, ""});
    ConjugateOutcomeFrame(*native.gate, operation.qubits);
  } else {
    SimulatorBase::ApplyPreparedOperation(circuit, operation, measurements);
  }
}

void StabilizerState::Evolve(
    const PreparedCircuit& circuit,
    const SampledFaultConfiguration& faultConfiguration,
    const Noise& noise) {
  ValidatePreparedCircuit(circuit);
  if (executionRecord) {
    RecordExecution(circuit, &faultConfiguration, &noise, noisyCycleIndex);
  }
  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& labels = GetSerializedFaultOperationLabelTable();
  for (std::size_t i = 0; i < PreparedCircuitDepth(circuit); ++i) {
    const auto found = faultConfiguration.find(noisyCycleIndex);
    if (found != faultConfiguration.end()) {
      const auto& faults = found->second.first;
      for (std::size_t j = 0; j < faults.first.size(); ++j) {
        ApplyTemplateInstructionCycles(schedule[faults.first[j]].first, labels[faults.second[j]]);
      }
    }
    ApplyPreparedCycle(circuit, i);
    if (found != faultConfiguration.end()) {
      const auto& faults = found->second.second;
      for (std::size_t j = 0; j < faults.first.size(); ++j) {
        ApplyTemplateInstructionCycles(schedule[faults.first[j]].first, labels[faults.second[j]]);
      }
    }
    ++cycleIndex;
    ++noisyCycleIndex;
  }
}

void StabilizerState::Evolve(
    const CircuitLayout& circuitLayout,
    const SampledFaultConfiguration& faultConfiguration,
    const Noise& noise) {
  if (executionRecord) {
    RecordExecution(*PrepareCircuit(circuitLayout), &faultConfiguration, &noise, noisyCycleIndex);
  }
  (void)noise;
  const auto& encodedLocalizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& labelTable = GetSerializedFaultOperationLabelTable();

  for (const auto& instructionCycle : circuitLayout) {
    const auto cycleFaultConfigurationIt = faultConfiguration.find(noisyCycleIndex);
    if (cycleFaultConfigurationIt != faultConfiguration.end()) {
      const auto& cycleFaults = cycleFaultConfigurationIt->second.first;
      for (std::size_t faultIndex = 0; faultIndex < cycleFaults.first.size(); ++faultIndex) {
        const std::size_t scheduleIndex = cycleFaults.first[faultIndex];
        const auto& circuitLocation = encodedLocalizedSchedule[scheduleIndex].first;
        ApplyTemplateInstructionCycles(circuitLocation, labelTable[cycleFaults.second[faultIndex]]);
      }
    }

    ApplyInstructionCycle(instructionCycle);

    if (cycleFaultConfigurationIt != faultConfiguration.end()) {
      const auto& cycleFaults = cycleFaultConfigurationIt->second.second;
      for (std::size_t faultIndex = 0; faultIndex < cycleFaults.first.size(); ++faultIndex) {
        const std::size_t scheduleIndex = cycleFaults.first[faultIndex];
        const auto& circuitLocation = encodedLocalizedSchedule[scheduleIndex].first;
        ApplyTemplateInstructionCycles(circuitLocation, labelTable[cycleFaults.second[faultIndex]]);
      }
    }

    cycleIndex++;
    noisyCycleIndex++;
  }
}

void StabilizerState::Evolve(
    const std::vector<CircuitLayout>& instructionCycleCircuits,
    const SampledFaultConfiguration& faultConfiguration,
    const Noise& noise) {
  if (executionRecord) {
    RecordExecution(*PrepareCircuit(instructionCycleCircuits), &faultConfiguration, &noise, noisyCycleIndex);
  }
  (void)noise;
  const auto& encodedLocalizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& labelTable = GetSerializedFaultOperationLabelTable();

  std::size_t maxDepth = 0;
  for (const auto& instructionCycleCircuit : instructionCycleCircuits) {
    maxDepth = std::max(maxDepth, instructionCycleCircuit.size());
  }

  for (std::size_t i = 0; i < maxDepth; i++) {
    const auto cycleFaultConfigurationIt = faultConfiguration.find(noisyCycleIndex);
    if (cycleFaultConfigurationIt != faultConfiguration.end()) {
      const auto& cycleFaults = cycleFaultConfigurationIt->second.first;
      for (std::size_t faultIndex = 0; faultIndex < cycleFaults.first.size(); ++faultIndex) {
        const std::size_t scheduleIndex = cycleFaults.first[faultIndex];
        const auto& circuitLocation = encodedLocalizedSchedule[scheduleIndex].first;
        ApplyTemplateInstructionCycles(circuitLocation, labelTable[cycleFaults.second[faultIndex]]);
      }
    }

    for (const auto& instructionCycleCircuit : instructionCycleCircuits) {
      if (i >= instructionCycleCircuit.size()) {
        continue;
      }
      const auto& instructionCycle = instructionCycleCircuit[i];

      ApplyInstructionCycle(instructionCycle);
    }

    if (cycleFaultConfigurationIt != faultConfiguration.end()) {
      const auto& cycleFaults = cycleFaultConfigurationIt->second.second;
      for (std::size_t faultIndex = 0; faultIndex < cycleFaults.first.size(); ++faultIndex) {
        const std::size_t scheduleIndex = cycleFaults.first[faultIndex];
        const auto& circuitLocation = encodedLocalizedSchedule[scheduleIndex].first;
        ApplyTemplateInstructionCycles(circuitLocation, labelTable[cycleFaults.second[faultIndex]]);
      }
    }

    cycleIndex++;
    noisyCycleIndex++;
  }
}

void StabilizerState::ApplyTemplateInstructionCycles(
    const CircuitLocation& circuitLocation,
    const std::string& stabilizerOperation) {
  auto& [cycleIndex, _, qubits] = circuitLocation;

  const std::size_t numQubitOperation = qubits.size();
  const auto& templateCircuitLayout = GetStabilizerChannelCircuitLayouts(numQubitOperation).at(stabilizerOperation);

  for (const auto& templateInstructionCycle : templateCircuitLayout) {
    std::unordered_map<std::uint64_t, std::int8_t> cycleMeasurementRegister;
    for (const auto& [operation, qubitIndices] : templateInstructionCycle) {
      std::vector<std::uint64_t> qubitIDs;

      for (const auto& qubitIndex : qubitIndices) {
        const auto& qubitCoordinates = qubits[qubitIndex[0]];
        if (!qubitCoordinateToID.contains(qubitCoordinates)) {
          const std::uint64_t newId = qubitCoordinateToID.size();
          qubitCoordinateToID[qubitCoordinates] = newId;
          qubitIDToCoordinate[newId] = qubitCoordinates;
          if (qubitIDToCoordinate.size() > GetNumQubits()) {
            throw std::invalid_argument(
                "StabilizerState::Evolve : Circuit asking for more qubits than the state contains : " +
                std::to_string(qubitIDToCoordinate.size()) + " not in [0, " + std::to_string(GetNumQubits()) + "]");
          }
        }
        qubitIDs.push_back(qubitCoordinateToID.at(qubitCoordinates));
      }

      ApplyOperation(operation, qubitIDs, cycleMeasurementRegister);
    }
  }
}

void StabilizerState::AddQubits(const std::uint64_t additionalQubits) {
  if (additionalQubits == 0) {
    return;
  }
  const std::size_t newCount = state.inv_state.num_qubits + additionalQubits;
  state.ensure_large_enough_for_qubits(newCount);
  if (outcomeAnalysis)
    outcomeAnalysis->Resize(newCount);
}

void StabilizerState::H(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::H, qubits);
}

void StabilizerState::S(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::S, qubits);
}

void StabilizerState::CNOT(const std::vector<std::uint64_t>& qubits) {
  ApplyStimTwoQubitGate(stim::GateType::CX, qubits, "CNOT");
}

void StabilizerState::CZ(const std::vector<std::uint64_t>& qubits) {
  ApplyStimTwoQubitGate(stim::GateType::CZ, qubits, "CZ");
}

void StabilizerState::CY(const std::vector<std::uint64_t>& qubits) {
  ApplyStimTwoQubitGate(stim::GateType::CY, qubits, "CY");
}

void StabilizerState::XCY(const std::vector<std::uint64_t>& qubits) {
  ApplyStimTwoQubitGate(stim::GateType::XCY, qubits, "XCY");
}

std::vector<std::int8_t> StabilizerState::MZ(const std::vector<std::uint64_t>& qubits) {
  return ApplyStimMeasurement(stim::GateType::M, qubits);
}

void StabilizerState::SWAP(const std::vector<std::uint64_t>& qubits) {
  ApplyStimTwoQubitGate(stim::GateType::SWAP, qubits, "SWAP");
}

std::vector<std::int8_t> StabilizerState::MX(const std::vector<std::uint64_t>& qubits) {
  return ApplyStimMeasurement(stim::GateType::MX, qubits);
}

std::vector<std::int8_t> StabilizerState::MY(const std::vector<std::uint64_t>& qubits) {
  return ApplyStimMeasurement(stim::GateType::MY, qubits);
}

double StabilizerState::PeekPauliExpectation(const PauliOperator& pauli) const {
  const PauliOperator unsignedPauli{false, pauli.second};
  return static_cast<double>(state.peek_observable_expectation(ToStimPauliString(unsignedPauli)));
}

void StabilizerState::Z(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::Z, qubits);
}

void StabilizerState::X(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::X, qubits);
}

void StabilizerState::Y(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::Y, qubits);
}

void StabilizerState::RZ(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { RZ(occurrence); }))
    return;
  if (outcomeAnalysis) {
    ApplyAnalyzedReset(stim::GateType::M, qubits);
    return;
  }
  if (ConditionedMeasurementsActive()) {
    SimulatorBase::RZ(qubits);
    return;
  }
  if (ExecutionRecordingActive()) {
    RecordResetMeasurements(stim::GateType::M, qubits);
  }
  ApplyStimSingleQubitGate(stim::GateType::R, qubits);
}

void StabilizerState::RX(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { RX(occurrence); }))
    return;
  if (outcomeAnalysis) {
    ApplyAnalyzedReset(stim::GateType::MX, qubits);
    return;
  }
  if (ConditionedMeasurementsActive()) {
    SimulatorBase::RX(qubits);
    return;
  }
  if (ExecutionRecordingActive()) {
    RecordResetMeasurements(stim::GateType::MX, qubits);
  }
  ApplyStimSingleQubitGate(stim::GateType::RX, qubits);
}

void StabilizerState::RY(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { RY(occurrence); }))
    return;
  if (outcomeAnalysis) {
    ApplyAnalyzedReset(stim::GateType::MY, qubits);
    return;
  }
  if (ConditionedMeasurementsActive()) {
    SimulatorBase::RY(qubits);
    return;
  }
  if (ExecutionRecordingActive()) {
    RecordResetMeasurements(stim::GateType::MY, qubits);
  }
  ApplyStimSingleQubitGate(stim::GateType::RY, qubits);
}

void StabilizerState::St(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::S_DAG, qubits);
}

void StabilizerState::SqrtX(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::SQRT_X, qubits);
}

void StabilizerState::SqrtXt(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::SQRT_X_DAG, qubits);
}

void StabilizerState::V(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::C_ZNYX, qubits);
}

void StabilizerState::W(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::C_XNYZ, qubits);
}

void StabilizerState::VX(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::C_ZYX, qubits);
}

void StabilizerState::VY(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::C_ZYNX, qubits);
}

void StabilizerState::VZ(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::C_NZYX, qubits);
}

void StabilizerState::WX(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::C_NXYZ, qubits);
}

void StabilizerState::WY(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::C_XYNZ, qubits);
}

void StabilizerState::WZ(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::C_XYZ, qubits);
}

void StabilizerState::HX(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::SQRT_Y_DAG, qubits);
}

void StabilizerState::HY(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::H_NXZ, qubits);
}

void StabilizerState::HZ(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::SQRT_Y, qubits);
}

void StabilizerState::HV(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::SQRT_X_DAG, qubits);
}

void StabilizerState::HVX(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::SQRT_X, qubits);
}

void StabilizerState::HVY(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::H_NYZ, qubits);
}

void StabilizerState::HVZ(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::H_YZ, qubits);
}

void StabilizerState::HW(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::S, qubits);
}

void StabilizerState::HWX(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::H_XY, qubits);
}

void StabilizerState::HWY(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::H_NXY, qubits);
}

void StabilizerState::HWZ(const std::vector<std::uint64_t>& qubits) {
  ApplyStimSingleQubitGate(stim::GateType::S_DAG, qubits);
}

////////////////////////////////////////////////////////////
/// @brief Streams the text representation of a stabilizer tableau.
///
/// @param os Output stream receiving the tableau text.
/// @param stab Stabilizer state to print.
/// @return Reference to @p os after writing.
////////////////////////////////////////////////////////////
std::ostream& operator<<(std::ostream& os, const StabilizerState& stab) {
  const std::string text = stab;
  return os << text;
}

StabilizerState::operator std::string() const {
  const uint64_t n = GetNumQubits();
  auto& mut = const_cast<StabilizerState&>(*this);
  mut.state.ensure_large_enough_for_qubits(n);
  const stim::Tableau<stim::MAX_BITWORD_WIDTH> fwd = mut.state.inv_state.inverse();
  std::stringstream ss;
  ss << "Tableau (Stabilizer Representation) for " << n << " qubits:\n";
  for (uint64_t row = 0; row < 2 * n + 1; row++) {
    if (row == 2 * n) {
      for (uint64_t col = 0; col < n; ++col) {
        ss << "0 ";
      }
      ss << "| ";
      for (uint64_t col = 0; col < n; ++col) {
        ss << "0 ";
      }
      ss << "| 0\n";
    } else {
      const stim::PauliStringRef<stim::MAX_BITWORD_WIDTH> pref = ((row < n) ? fwd.xs[row] : fwd.zs[row - n]);
      for (uint64_t col = 0; col < n; ++col) {
        ss << (pref.xs[col] ? "1" : "0") << " ";
      }
      ss << "| ";
      for (uint64_t col = 0; col < n; ++col) {
        ss << (pref.zs[col] ? "1" : "0") << " ";
      }
      ss << "| " << (pref.sign ? 2 : 0) << "\n";
    }
    if (row == n - 1 || row == 2 * n - 1) {
      for (uint64_t k = 0; k < 2 * n + 3; k++) {
        ss << "--";
      }
      ss << "\n";
    }
  }
  return ss.str();
}

void StabilizerState::ApplyStimSingleQubitGate(stim::GateType gate, const std::vector<std::uint64_t>& qubits) {
  std::vector<stim::GateTarget> targets;
  targets.reserve(qubits.size());

  for (std::uint64_t q : qubits) {
    targets.push_back(
        stim::GateTarget{CheckedIntegerCast<std::uint32_t>(q, "StabilizerState::ApplyStimSingleQubitGate qubit id")});
  }

  state.do_gate({gate, {}, targets, ""});
  ConjugateOutcomeFrame(gate, qubits);
}

void StabilizerState::ApplyStimTwoQubitGate(
    stim::GateType gate,
    const std::vector<std::uint64_t>& qubits,
    const char* operationLabel) {
  ValidateOperationPairs(qubits);
  if (qubits.size() % 2 != 0) {
    throw std::invalid_argument(
        std::string(operationLabel) + " : Qubits list must contain an even number of elements (control-target pairs).");
  }
  std::vector<stim::GateTarget> targets;
  targets.reserve(qubits.size());

  for (std::size_t i = 0; i < qubits.size(); i += 2) {
    targets.push_back(
        stim::GateTarget{CheckedIntegerCast<std::uint32_t>(
            qubits[i], std::string("StabilizerState::ApplyStimTwoQubitGate: ") + operationLabel + " first qubit id")});
    targets.push_back(
        stim::GateTarget{CheckedIntegerCast<std::uint32_t>(
            qubits[i + 1],
            std::string("StabilizerState::ApplyStimTwoQubitGate: ") + operationLabel + " second qubit id")});
  }

  state.do_gate({gate, {}, targets, ""});
  ConjugateOutcomeFrame(gate, qubits);
}

void StabilizerState::RecordResetMeasurements(stim::GateType basis, const std::vector<std::uint64_t>& qubits) {
  StabilizerState probe(*this);
  ++probe.resetMeasurementDepth;
  (void)probe.ApplyStimMeasurement(basis, qubits);
}

std::vector<std::int8_t> StabilizerState::ApplyStimMeasurement(
    stim::GateType gate,
    const std::vector<std::uint64_t>& qubits) {
  std::vector<std::int8_t> outcomes;
  outcomes.reserve(qubits.size());

  if (gate == stim::GateType::M && !ConditionedMeasurementsActive() && !outcomeAnalysis) {
    std::vector<std::uint32_t> targets;
    targets.reserve(qubits.size());
    bool requiresCollapse = false;
    for (const auto qubit : qubits) {
      const auto target = CheckedIntegerCast<std::uint32_t>(qubit, "StabilizerState::ApplyStimMeasurement qubit id");
      if (target >= GetNumQubits()) {
        throw std::out_of_range("StabilizerState::ApplyStimMeasurement: qubit id exceeds register size.");
      }
      targets.push_back(target);
      requiresCollapse |= (!state.is_deterministic_z(target));
    }
    if (requiresCollapse) {
      stim::TableauTransposedRaii<stim::MAX_BITWORD_WIDTH> transposed(state.inv_state);
      for (const auto target : targets) {
        const auto pivot = state.collapse_qubit_z(target, transposed);
        const bool randomOutcome = (pivot != SIZE_MAX);
        const bool measuredOne = state.inv_state.zs.signs[target];
        const double plusProbability = (randomOutcome ? 0.5 : (measuredOne ? 0.0 : 1.0));
        const double minusProbability = 1.0 - plusProbability;
        const MeasurementControl control = PrepareMeasurement(plusProbability, minusProbability, target);
        state.measurement_record.record_result(measuredOne);
        outcomes.push_back(CompleteMeasurement(
            control, measuredOne ? std::int8_t{-1} : std::int8_t{1}, plusProbability, minusProbability, target, 'Z'));
      }
      return outcomes;
    }
  }

  for (std::uint64_t qubit : qubits) {
    const std::uint32_t target =
        CheckedIntegerCast<std::uint32_t>(qubit, "StabilizerState::ApplyStimMeasurement qubit id");
    std::int8_t peekOutcome = 0;
    switch (gate) {
      case stim::GateType::M:
        peekOutcome = state.peek_z(target);
        break;
      case stim::GateType::MX:
        peekOutcome = state.peek_x(target);
        break;
      case stim::GateType::MY:
        peekOutcome = state.peek_y(target);
        break;
      default:
        throw std::invalid_argument("StabilizerState::ApplyStimMeasurement : unsupported Stim measurement gate");
    }

    const double plusProbability = ((peekOutcome < 0) ? 0.0 : ((peekOutcome > 0) ? 1.0 : 0.5));
    const double minusProbability = 1.0 - plusProbability;
    const MeasurementControl control = PrepareMeasurement(
        plusProbability,
        minusProbability,
        target);

    if (!control.forcedMeasurementEigenvalue.has_value() && !outcomeAnalysis) {
      const stim::GateTarget measurementTarget{target};
      state.do_gate({gate, {}, &measurementTarget, ""});
      const bool measuredOne = state.measurement_record.storage.back();
      outcomes.push_back(CompleteMeasurement(
          control,
          measuredOne ? std::int8_t{-1} : std::int8_t{1},
          plusProbability,
          minusProbability,
          target,
          (gate == stim::GateType::MX) ? 'X' : ((gate == stim::GateType::MY) ? 'Y' : 'Z')));
      continue;
    }

    std::pair<bool, StimPauliString> measurement{false, StimPauliString(0)};
    switch (gate) {
      case stim::GateType::M:
        measurement = state.measure_kickback_z(stim::GateTarget{target});
        break;
      case stim::GateType::MX:
        measurement = state.measure_kickback_x(stim::GateTarget{target});
        break;
      case stim::GateType::MY:
        measurement = state.measure_kickback_y(stim::GateTarget{target});
        break;
      default:
        throw std::invalid_argument("StabilizerState::ApplyStimMeasurement : unsupported Stim measurement gate");
    }

    bool measuredOne = measurement.first;
    if (control.forcedMeasurementEigenvalue.has_value() &&
        measuredOne != (control.forcedMeasurementEigenvalue.value() < 0)) {
      if (measurement.second.num_qubits == 0) {
        throw std::logic_error("StabilizerState::ApplyStimMeasurement: cannot change a deterministic measurement.");
      }
      // Stim returns a kickback Pauli for an intrinsically random measurement. Applying it
      // moves the tableau to the opposite post-measurement branch; update Stim's record too.
      state.paulis(measurement.second);
      measuredOne = (control.forcedMeasurementEigenvalue.value() < 0);
      state.measurement_record.storage.back() = measuredOne;
    }
    if (outcomeAnalysis) {
      const char basis = ((gate == stim::GateType::MX) ? 'X' : ((gate == stim::GateType::MY) ? 'Y' : 'Z'));
      auto expression = outcomeAnalysis->Anticommutes(target, basis);
      expression.constant ^= measuredOne;
      if (measurement.second.num_qubits != 0) {
        const auto branch = outcomeAnalysis->NewVariable();
        expression ^= branch;
        for (std::size_t q = 0; q < measurement.second.num_qubits; ++q) {
          if (measurement.second.xs[q])
            outcomeAnalysis->x[q] ^= branch;
          if (measurement.second.zs[q])
            outcomeAnalysis->z[q] ^= branch;
        }
      }
      if (!control.resetMeasurement)
        outcomeAnalysis->latest.at(target) = outcomeAnalysis->outcomes.size();
      outcomeAnalysis->outcomes.push_back(std::move(expression));
    }
    outcomes.push_back(CompleteMeasurement(
        control,
        measuredOne ? std::int8_t{-1} : std::int8_t{1},
        plusProbability,
        minusProbability,
        target,
        (gate == stim::GateType::MX) ? 'X' : ((gate == stim::GateType::MY) ? 'Y' : 'Z')));
  }
  return outcomes;
}

OutcomeAnalysis* StabilizerState::GetOutcomeAnalysis() {
  return outcomeAnalysis ? &*outcomeAnalysis : nullptr;
}

const OutcomeAnalysis* StabilizerState::GetOutcomeAnalysis() const {
  return outcomeAnalysis ? &*outcomeAnalysis : nullptr;
}
