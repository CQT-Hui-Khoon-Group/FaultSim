////////////////////////////////////////////////////////////
/// @file RepetitionCode.cpp
/// @brief Implementation of the axis-specific quantum repetition code.
///
/// Implements argument normalization, encoded gates, resets and measurements, adjacent-check syndrome rounds,
/// destructive readout, the native minimum-weight correction and the terminal recovery used by fault-outcome
/// calibration. Matching decoders stay in Decoding.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "RepetitionCode.hpp"

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Numeric.hpp>
#include <Simulation/Utility/Pauli.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_set>

RepetitionCode::RepetitionCode(const std::string& encodingArgs)
    : ErrorCorrectionCodeBase(
          ConstructParameterizedIdentifier("RepetitionCode", NormalizeArgumentFormat(encodingArgs))) {
  const std::vector<std::string> fields = SplitStringEveryDelimiter(NormalizeArgumentFormat(encodingArgs), '|');
  stabilizerCheckType = fields[0].front();
  distance = ParsePositiveSize(fields[1], "RepetitionCode::RepetitionCode distance");
  configuredRounds =
      ((fields.size() == 3) ? ParsePositiveSize(fields[2], "RepetitionCode::RepetitionCode rounds") : distance);
  supportedDecoderIdentifiers = {NATIVE_DECODER_IDENTIFIER, "MWPM"};
  distancePreservingDecoderIdentifiers = {NATIVE_DECODER_IDENTIFIER, "MWPM"};
  if (stabilizerCheckType == 'Z') {
    codeDistances = {{'X', CheckedIntegerCast<std::uint16_t>(distance, "RepetitionCode X distance")}, {'Z', 1}};
  } else {
    codeDistances = {{'X', 1}, {'Z', CheckedIntegerCast<std::uint16_t>(distance, "RepetitionCode Z distance")}};
  }
}

std::string RepetitionCode::NormalizeArgumentFormat(const std::string& encodingArgs) {
  if (encodingArgs.find(',') != std::string::npos) {
    throw std::invalid_argument("RepetitionCode::NormalizeArgumentFormat: comma-delimited arguments are not supported");
  }
  const std::vector<std::string> fields = SplitStringEveryDelimiter(encodingArgs, '|');
  if (fields.size() != 2 && fields.size() != 3) {
    throw std::invalid_argument("RepetitionCode::NormalizeArgumentFormat: expected X|d, Z|d, X|d|r, or Z|d|r");
  }
  if (fields[0].size() != 1) {
    throw std::invalid_argument("RepetitionCode::NormalizeArgumentFormat: check type must be X or Z");
  }
  const char axis = static_cast<char>(std::toupper(static_cast<unsigned char>(fields[0].front())));
  if (axis != 'X' && axis != 'Z') {
    throw std::invalid_argument("RepetitionCode::NormalizeArgumentFormat: only X and Z checks are supported");
  }
  const std::size_t parsedDistance = ParsePositiveSize(fields[1], "RepetitionCode::NormalizeArgumentFormat distance");
  if (parsedDistance < 2) {
    throw std::invalid_argument("RepetitionCode::NormalizeArgumentFormat: distance must be at least two");
  }
  const std::size_t parsedRounds =
      ((fields.size() == 3) ? ParsePositiveSize(fields[2], "RepetitionCode::NormalizeArgumentFormat rounds")
                            : parsedDistance);
  std::string canonical = std::string(1, axis) + "|" + std::to_string(parsedDistance);
  if (parsedRounds != parsedDistance) {
    canonical += "|" + std::to_string(parsedRounds);
  }
  return canonical;
}

std::vector<QubitCoordinates> RepetitionCode::GetDataQubits(const std::size_t logicalBlockId) const {
  const std::uint16_t block =
      CheckedIntegerCast<std::uint16_t>(logicalBlockId, "RepetitionCode::GetDataQubits logical block id");
  std::vector<QubitCoordinates> data;
  data.reserve(distance);
  for (std::size_t index = 0; index < distance; ++index) {
    data.push_back({CheckedIntegerCast<std::uint16_t>(index, "RepetitionCode::GetDataQubits data index"), block});
  }
  return data;
}

std::vector<QubitCoordinates> RepetitionCode::GetAncillaryQubits(const std::size_t logicalBlockId) const {
  const std::uint16_t block =
      CheckedIntegerCast<std::uint16_t>(logicalBlockId, "RepetitionCode::GetAncillaryQubits logical block id");
  std::vector<QubitCoordinates> ancillas;
  ancillas.reserve(distance - 1);
  for (std::size_t index = 0; index + 1 < distance; ++index) {
    ancillas.push_back(
        {CheckedIntegerCast<std::uint16_t>(distance + index, "RepetitionCode::GetAncillaryQubits ancilla index"),
         block});
  }
  return ancillas;
}

std::size_t RepetitionCode::GetEffectiveSyndromeRoundCount(const Noise& noise) const {
  return noise.localization().RequiresFaultTolerance() ? configuredRounds : 1;
}

char RepetitionCode::GetPrimaryCorrectionAxis() const {
  return (stabilizerCheckType == 'Z') ? 'X' : 'Z';
}

CircuitLayout RepetitionCode::BuildToCanonicalBasis(const std::size_t logicalBlockId) const {
  if (stabilizerCheckType == 'Z') {
    return {};
  }
  return {{{"H", GetDataQubits(logicalBlockId)}}};
}

CircuitLayout RepetitionCode::BuildFromCanonicalBasis(const std::size_t logicalBlockId) const {
  return BuildToCanonicalBasis(logicalBlockId);
}

PauliOperator RepetitionCode::BuildLogicalPauliOperator(const std::size_t logicalBlockId, const char axis) const {
  if (axis != 'X' && axis != 'Y' && axis != 'Z') {
    throw std::invalid_argument("RepetitionCode::BuildLogicalPauliOperator: axis must be X, Y, or Z");
  }
  const auto data = GetDataQubits(logicalBlockId);
  PauliOperator logical{false, {}};
  if (stabilizerCheckType == 'Z') {
    if (axis == 'Z') {
      logical.second[data[0]] = 'Z';
    } else if (axis == 'X') {
      for (const QubitCoordinates& qubit : data) {
        logical.second[qubit] = 'X';
      }
    } else {
      logical.second[data[0]] = 'Y';
      for (std::size_t index = 1; index < data.size(); ++index) {
        logical.second[data[index]] = 'X';
      }
    }
    return logical;
  }

  if (axis == 'Z') {
    logical.second[data[0]] = 'X';
  } else if (axis == 'X') {
    for (const QubitCoordinates& qubit : data) {
      logical.second[qubit] = 'Z';
    }
  } else {
    logical.first = true;
    logical.second[data[0]] = 'Y';
    for (std::size_t index = 1; index < data.size(); ++index) {
      logical.second[data[index]] = 'Z';
    }
  }
  return logical;
}

CircuitLayout RepetitionCode::BuildLogicalStatePreparation(
    const std::size_t logicalBlockId,
    const char axis,
    const bool plusEigen) const {
  if (axis != 'X' && axis != 'Y' && axis != 'Z') {
    throw std::invalid_argument("RepetitionCode::BuildLogicalStatePreparation: axis must be X, Y, or Z");
  }
  const auto data = GetDataQubits(logicalBlockId);
  CircuitLayout preparation;
  preparation.push_back({{"RZ", data}});
  if (axis == 'Z') {
    if (!plusEigen) {
      preparation.push_back({{"X", data}});
    }
  } else {
    preparation.push_back({{"H", {data[0]}}});
    if (axis == 'Y') {
      preparation.push_back({{plusEigen ? "S" : "St", {data[0]}}});
    } else if (!plusEigen) {
      preparation.push_back({{"Z", {data[0]}}});
    }
    for (std::size_t index = 1; index < data.size(); ++index) {
      preparation.push_back({{"CNOT", {data[0], data[index]}}});
    }
  }
  if (stabilizerCheckType == 'X') {
    preparation.push_back({{"H", data}});
  }
  return preparation;
}

CircuitLayout RepetitionCode::BuildSyndromeRound(const std::size_t logicalBlockId, const bool registerDetectors) {
  const auto data = GetDataQubits(logicalBlockId);
  const auto ancillas = GetAncillaryQubits(logicalBlockId);
  const bool xChecks = (stabilizerCheckType == 'X');
  CircuitLayout syndrome;
  syndrome.push_back({{xChecks ? "RX" : "RZ", ancillas}});
  InstructionCycle leftInteractions;
  InstructionCycle rightInteractions;
  for (std::size_t check = 0; check < ancillas.size(); ++check) {
    const std::array<QubitCoordinates, 2> left = {data[check], ancillas[check]};
    const std::array<QubitCoordinates, 2> right = {data[check + 1], ancillas[check]};
    leftInteractions["CNOT"].push_back(left[xChecks ? 1 : 0]);
    leftInteractions["CNOT"].push_back(left[xChecks ? 0 : 1]);
    rightInteractions["CNOT"].push_back(right[xChecks ? 1 : 0]);
    rightInteractions["CNOT"].push_back(right[xChecks ? 0 : 1]);
  }
  syndrome.push_back(std::move(leftInteractions));
  syndrome.push_back(std::move(rightInteractions));
  syndrome.push_back({{xChecks ? "MX" : "MZ", ancillas}});

  if (registerDetectors) {
    for (std::size_t check = 0; check < ancillas.size(); ++check) {
      RepetitionSyndromeMeasurementRecord record;
      record.logicalBlockId = logicalBlockId;
      record.checkIndex = check;
      record.ancilla = ancillas[check];
      record.measurementOrdinal = nextSyndromeMeasurementOrdinal++;
      record.predictedSign = 1;
      record.detectorIdentity.family =
          ((stabilizerCheckType == 'X') ? DetectorFamily::X_CHECK : DetectorFamily::Z_CHECK);
      record.detectorIdentity[record.ancilla] = {record.measurementOrdinal};
      for (std::size_t index = syndromeMeasurementRecords.size(); index > 0; --index) {
        const RepetitionSyndromeMeasurementRecord& earlier = syndromeMeasurementRecords[index - 1];
        if (earlier.ancilla == record.ancilla) {
          ++record.ancillaOccurrence;
        }
        if (!record.previousRecordIndex && earlier.logicalBlockId == logicalBlockId && earlier.checkIndex == check) {
          record.previousRecordIndex = index - 1;
        }
      }
      syndromeMeasurementRecords.push_back(record);
      detectors.push_back(record.detectorIdentity);
    }
  }
  return syndrome;
}

CircuitLayout RepetitionCode::BuildAllBlockSyndromeRounds(const std::size_t roundCount, const bool registerDetectors) {
  CircuitLayout result;
  for (std::size_t round = 0; round < roundCount; ++round) {
    std::vector<CircuitLayout> blockCircuits;
    blockCircuits.reserve(logicalQubitCount);
    for (std::size_t block = 0; block < logicalQubitCount; ++block) {
      blockCircuits.push_back(BuildSyndromeRound(block, registerDetectors));
    }
    const CircuitLayout interleaved = ConstructInterleavedCircuit(blockCircuits);
    result.insert(result.end(), interleaved.begin(), interleaved.end());
  }
  return result;
}

CircuitLayout RepetitionCode::EncodeSingleQubitOperation(
    const std::string& logicalOperation,
    const std::size_t logicalBlockId) const {
  if (logicalOperation == "I") {
    return {{{"I", GetDataQubits(logicalBlockId)}}};
  }
  if (logicalOperation == "X" || logicalOperation == "Y" || logicalOperation == "Z") {
    const PauliOperator logical = BuildLogicalPauliOperator(logicalBlockId, logicalOperation.front());
    InstructionCycle cycle;
    for (const auto& [qubit, letter] : logical.second) {
      cycle[std::string(1, letter)].push_back(qubit);
    }
    return {cycle};
  }
  if (logicalOperation == "S" || logicalOperation == "St") {
    CircuitLayout result = BuildToCanonicalBasis(logicalBlockId);
    result.push_back({{logicalOperation, {GetDataQubits(logicalBlockId).front()}}});
    const CircuitLayout restore = BuildFromCanonicalBasis(logicalBlockId);
    result.insert(result.end(), restore.begin(), restore.end());
    return result;
  }
  throw std::invalid_argument(
      "RepetitionCode::EncodeSingleQubitOperation: unsupported logical operation: " + logicalOperation);
}

CircuitLayout RepetitionCode::EncodeTwoQubitOperation(
    const std::string& logicalOperation,
    const std::pair<std::size_t, std::size_t> logicalBlockIds) const {
  const auto control = GetDataQubits(logicalBlockIds.first);
  const auto target = GetDataQubits(logicalBlockIds.second);
  CircuitLayout result;
  if (logicalOperation == "SWAP") {
    InstructionCycle cycle;
    for (std::size_t index = 0; index < distance; ++index) {
      cycle["SWAP"].push_back(control[index]);
      cycle["SWAP"].push_back(target[index]);
    }
    return {cycle};
  }

  if (logicalOperation != "CNOT" && logicalOperation != "CX" && logicalOperation != "CZ") {
    throw std::invalid_argument(
        "RepetitionCode::EncodeTwoQubitOperation: unsupported logical operation: " + logicalOperation);
  }
  const CircuitLayout controlToCanonical = BuildToCanonicalBasis(logicalBlockIds.first);
  const CircuitLayout targetToCanonical = BuildToCanonicalBasis(logicalBlockIds.second);
  const CircuitLayout toCanonical = ConstructInterleavedCircuit({controlToCanonical, targetToCanonical});
  result.insert(result.end(), toCanonical.begin(), toCanonical.end());
  InstructionCycle gateCycle;
  if (logicalOperation == "CZ") {
    gateCycle["CZ"] = {control.front(), target.front()};
  } else {
    for (std::size_t index = 0; index < distance; ++index) {
      gateCycle["CNOT"].push_back(control[index]);
      gateCycle["CNOT"].push_back(target[index]);
    }
  }
  result.push_back(std::move(gateCycle));
  const CircuitLayout controlRestore = BuildFromCanonicalBasis(logicalBlockIds.first);
  const CircuitLayout targetRestore = BuildFromCanonicalBasis(logicalBlockIds.second);
  const CircuitLayout restore = ConstructInterleavedCircuit({controlRestore, targetRestore});
  result.insert(result.end(), restore.begin(), restore.end());
  return result;
}

CircuitLayout RepetitionCode::EncodeReset(const std::string& resetOperation, const std::size_t logicalBlockId) {
  const auto eigenstate = SINGLE_QUBIT_RESET_PRIMITIVE_TO_PAULI_EIGENSTATE.find(resetOperation);
  if (eigenstate == SINGLE_QUBIT_RESET_PRIMITIVE_TO_PAULI_EIGENSTATE.end()) {
    throw std::invalid_argument("RepetitionCode::EncodeReset: unsupported reset operation: " + resetOperation);
  }
  return BuildLogicalStatePreparation(logicalBlockId, eigenstate->second.first, eigenstate->second.second);
}

CircuitLayout RepetitionCode::EncodeMeasurement(
    const std::string& measurementOperation,
    const std::size_t logicalBlockId) {
  const auto basis = SINGLE_QUBIT_MEASUREMENT_PRIMITIVE_TO_BASIS.find(measurementOperation);
  if (basis == SINGLE_QUBIT_MEASUREMENT_PRIMITIVE_TO_BASIS.end()) {
    throw std::invalid_argument(
        "RepetitionCode::EncodeMeasurement: unsupported measurement operation: " + measurementOperation);
  }
  destructiveReadoutBasisByBlock[logicalBlockId] = basis->second;
  destructiveReadoutExpectedSignByBlock[logicalBlockId] = 1;
  const PauliOperator logical = BuildLogicalPauliOperator(logicalBlockId, basis->second);
  InstructionCycle measurements;
  for (const auto& [qubit, letter] : logical.second) {
    measurements[SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE.at(letter)].push_back(qubit);
  }
  return {measurements};
}

std::vector<CircuitLayout> RepetitionCode::EncodeLogicalOperation(
    const std::string& logicalOperation,
    const std::vector<QubitCoordinates>& operationQubits,
    const std::size_t logicalCycleIndex,
    const Noise& noise) {
  if (logicalOperation.empty()) {
    throw std::invalid_argument("RepetitionCode::EncodeLogicalOperation: operation must not be empty");
  }
  std::vector<std::size_t> blocks;
  blocks.reserve(operationQubits.size());
  for (const QubitCoordinates& logicalQubit : operationQubits) {
    blocks.push_back(logicalQubitID.at(logicalQubit));
  }
  std::vector<CircuitLayout> operations;
  if (logicalOperation.front() == 'M') {
    for (const std::size_t block : blocks) {
      operations.push_back(EncodeMeasurement(logicalOperation, block));
    }
    return operations;
  }
  if (logicalOperation.front() == 'R') {
    for (const std::size_t block : blocks) {
      operations.push_back(EncodeReset(logicalOperation, block));
    }
    return operations;
  }

  const std::size_t roundCount = ((logicalCycleIndex > 0) ? GetEffectiveSyndromeRoundCount(noise) : 0);
  if (TWO_QUBIT_OPERATIONS.contains(logicalOperation)) {
    if (blocks.size() % 2 != 0) {
      throw std::invalid_argument("RepetitionCode::EncodeLogicalOperation: two-qubit operation requires pairs");
    }
    for (std::size_t index = 0; index < blocks.size(); index += 2) {
      CircuitLayout encoded = EncodeTwoQubitOperation(logicalOperation, {blocks[index], blocks[index + 1]});
      for (std::size_t round = 0; round < roundCount; ++round) {
        const CircuitLayout checks = ConstructInterleavedCircuit(
            {BuildSyndromeRound(blocks[index], true), BuildSyndromeRound(blocks[index + 1], true)});
        encoded.insert(encoded.end(), checks.begin(), checks.end());
      }
      operations.push_back(std::move(encoded));
    }
    return operations;
  }
  if (SINGLE_QUBIT_OPERATIONS.contains(logicalOperation)) {
    for (const std::size_t block : blocks) {
      CircuitLayout encoded = EncodeSingleQubitOperation(logicalOperation, block);
      for (std::size_t round = 0; round < roundCount; ++round) {
        const CircuitLayout checks = BuildSyndromeRound(block, true);
        encoded.insert(encoded.end(), checks.begin(), checks.end());
      }
      operations.push_back(std::move(encoded));
    }
    return operations;
  }
  throw std::invalid_argument(
      "RepetitionCode::EncodeLogicalOperation: unsupported logical operation: " + logicalOperation);
}

CircuitLayout RepetitionCode::BuildIdealInverseCircuit() const {
  CircuitLayout readout;
  CircuitLayout inverseLogical = logicalCircuit;
  if (noisyInitalization && !inverseLogical.empty()) {
    inverseLogical.erase(inverseLogical.begin());
  }
  inverseLogical = ConstructInverseCircuit(inverseLogical);
  for (const InstructionCycle& cycle : inverseLogical) {
    for (const auto& [operation, qubits] : cycle) {
      if (operation.empty() || operation.front() == 'M' || operation.front() == 'R') {
        continue;
      }
      std::vector<std::size_t> blocks;
      for (const QubitCoordinates& qubit : qubits) {
        blocks.push_back(logicalQubitID.at(qubit));
      }
      if (TWO_QUBIT_OPERATIONS.contains(operation)) {
        for (std::size_t index = 0; index < blocks.size(); index += 2) {
          const CircuitLayout encoded = EncodeTwoQubitOperation(operation, {blocks[index], blocks[index + 1]});
          readout.insert(readout.end(), encoded.begin(), encoded.end());
        }
      } else {
        for (const std::size_t block : blocks) {
          const CircuitLayout encoded = EncodeSingleQubitOperation(operation, block);
          readout.insert(readout.end(), encoded.begin(), encoded.end());
        }
      }
    }
  }
  return readout;
}

CircuitLayout RepetitionCode::BuildLogicalReadoutCircuit(
    const PauliEigenstate& initialization,
    const PauliOperator& observable) {
  if (!observable.second.empty()) {
    return {};
  }
  // Keep the perfect syndrome in ancilla records while the inverse and data
  // measurements run. Its Pauli correction is transported into that readout frame.
  CircuitLayout readout = BuildAllBlockSyndromeRounds(1, false);
  const auto inverse = BuildIdealInverseCircuit();
  readout.insert(readout.end(), inverse.begin(), inverse.end());
  std::vector<CircuitLayout> blockMeasurements;
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    char axis = 'Z';
    bool plusEigen = true;
    const auto target = initialization.find(logicalQubit);
    if (target != initialization.end()) {
      axis = target->second.first;
      plusEigen = target->second.second;
    }
    const std::size_t block = logicalQubitID.at(logicalQubit);
    const std::string measurement = SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE.at(axis);
    blockMeasurements.push_back(EncodeMeasurement(measurement, block));
    destructiveReadoutExpectedSignByBlock[block] = (plusEigen ? 1 : -1);
  }
  const CircuitLayout measurements = ConstructInterleavedCircuit(blockMeasurements);
  readout.insert(readout.end(), measurements.begin(), measurements.end());
  return readout;
}

void RepetitionCode::EncodeCircuit(Noise& noise) {
  syndromeMeasurementRecords.clear();
  destructiveReadoutBasisByBlock.clear();
  destructiveReadoutExpectedSignByBlock.clear();
  detectors.clear();
  encodedIdealObservableCircuits.clear();
  recoveredObservableTerms.clear();
  nextSyndromeMeasurementOrdinal = 0;

  std::vector<std::vector<CircuitLayout>> encodedCircuitLocal;
  QubitSet encodedQubits;
  std::size_t logicalCycleIndex = (noisyInitalization ? 0 : 1);
  for (const InstructionCycle& logicalInstructionCycle : logicalCircuit) {
    encodedCircuitLocal.emplace_back();
    for (const auto& [operation, qubits] : logicalInstructionCycle) {
      const auto encodedOperations = EncodeLogicalOperation(operation, qubits, logicalCycleIndex, noise);
      for (const CircuitLayout& encodedOperation : encodedOperations) {
        const auto operationQubits = GetQubitCoordinates(encodedOperation);
        encodedQubits.insert(operationQubits.begin(), operationQubits.end());
        encodedCircuitLocal.back().push_back(encodedOperation);
      }
    }
    ++logicalCycleIndex;
  }
  encodedCircuit = std::move(encodedCircuitLocal);

  for (std::size_t block = 0; block < logicalQubitCount; ++block) {
    const auto data = GetDataQubits(block);
    const auto ancillas = GetAncillaryQubits(block);
    encodedQubits.insert(data.begin(), data.end());
    encodedQubits.insert(ancillas.begin(), ancillas.end());
  }
  for (auto& [initialization, state] : encodedIdealInitalizationStates) {
    (void)(initialization);
    state().AddQubits(encodedQubits);
  }
  encodedQubitCount = static_cast<std::uint64_t>(logicalQubitCount * (2 * distance - 1));

  if (!noisyObservables) {
    for (const auto& [initialization, observableConfigs] : circuitConfigurations) {
      for (const auto& [observable, circuitIdentifier] : observableConfigs) {
        (void)(circuitIdentifier);
        const auto key = std::make_pair(initialization, observable);
        if (encodedIdealObservableCircuits.contains(key)) {
          continue;
        }
        const CircuitLayout readout = BuildLogicalReadoutCircuit(initialization, observable);
        encodedIdealObservableCircuits.emplace(key, std::vector<std::vector<CircuitLayout>>{{readout}});
        if (!observable.second.empty() && !recoveredObservableTerms.contains(observable)) {
          recoveredObservableTerms.emplace(observable, BuildRecoveredObservable(observable));
        }
      }
    }
  }
}

Simulator RepetitionCode::EncodeState(
    const PauliEigenstate& initializationState,
    Noise& noise,
    const std::string& simulatorIdentifier) {
  (void)(noise);
  const std::uint64_t qubitCount =
      ((encodedQubitCount > 0) ? encodedQubitCount : logicalQubitCount * (2 * distance - 1));
  Simulator state(simulatorIdentifier, qubitCount);
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    char axis = 'Z';
    bool plusEigen = true;
    const auto target = initializationState.find(logicalQubit);
    if (target != initializationState.end()) {
      axis = target->second.first;
      plusEigen = target->second.second;
    }
    const CircuitLayout preparation = BuildLogicalStatePreparation(logicalQubitID.at(logicalQubit), axis, plusEigen);
    state().Evolve({preparation});
  }
  return state;
}

void RepetitionCode::EnsureSyndromeMeasurementCyclesBound(const Simulator& state) const {
  std::map<QubitCoordinates, std::vector<std::uint64_t>> cyclesByQubit;
  for (const auto& [cycle, measurements] : state().GetMeasurementRegister()) {
    for (const auto& [qubit, outcome] : measurements) {
      (void)(outcome);
      cyclesByQubit[qubit].push_back(cycle);
    }
  }
  for (RepetitionSyndromeMeasurementRecord& record : syndromeMeasurementRecords) {
    const auto cycles = cyclesByQubit.find(record.ancilla);
    if (cycles == cyclesByQubit.end() || record.ancillaOccurrence >= cycles->second.size()) {
      throw std::runtime_error("RepetitionCode::EnsureSyndromeMeasurementCyclesBound: missing syndrome measurement");
    }
    record.simulatorMeasurementCycle = cycles->second[record.ancillaOccurrence];
  }
}

std::int8_t RepetitionCode::ReadSyndromeSign(const Simulator& state, const RepetitionSyndromeMeasurementRecord& record)
    const {
  const auto& measurementRegister = state().GetMeasurementRegister();
  const auto cycle = measurementRegister.find(record.simulatorMeasurementCycle);
  if (cycle == measurementRegister.end() || !cycle->second.contains(record.ancilla)) {
    throw std::runtime_error("RepetitionCode::ReadSyndromeSign: bound syndrome measurement is unavailable");
  }
  return (cycle->second.at(record.ancilla) < 0) ? -1 : 1;
}

std::vector<Detector> RepetitionCode::ExtractDetectorFlips(const Simulator& state) const {
  EnsureSyndromeMeasurementCyclesBound(state);
  std::vector<Detector> defects;
  for (const RepetitionSyndromeMeasurementRecord& record : syndromeMeasurementRecords) {
    const std::int8_t reference =
        (record.previousRecordIndex ? ReadSyndromeSign(state, syndromeMeasurementRecords[*record.previousRecordIndex])
                                    : record.predictedSign);
    if (ReadSyndromeSign(state, record) != reference) {
      defects.push_back(record.detectorIdentity);
    }
  }
  return defects;
}

std::vector<std::size_t> RepetitionCode::FindMinimumWeightBitCorrection(
    const std::vector<std::int8_t>& terminalSyndrome) const {
  if (terminalSyndrome.size() != distance - 1) {
    throw std::invalid_argument("RepetitionCode::FindMinimumWeightBitCorrection: terminal syndrome has wrong size");
  }
  std::vector<std::size_t> firstCandidate;
  std::vector<std::size_t> secondCandidate;
  bool bit = false;
  if (bit) {
    firstCandidate.push_back(0);
  }
  for (std::size_t check = 0; check < terminalSyndrome.size(); ++check) {
    if (terminalSyndrome[check] < 0) {
      bit = !bit;
    }
    if (bit) {
      firstCandidate.push_back(check + 1);
    }
  }
  for (std::size_t index = 0; index < distance; ++index) {
    if (std::find(firstCandidate.begin(), firstCandidate.end(), index) == firstCandidate.end()) {
      secondCandidate.push_back(index);
    }
  }
  if (firstCandidate.size() < secondCandidate.size()) {
    return firstCandidate;
  }
  if (secondCandidate.size() < firstCandidate.size()) {
    return secondCandidate;
  }
  return std::lexicographical_compare(
             firstCandidate.begin(), firstCandidate.end(), secondCandidate.begin(), secondCandidate.end())
      ? firstCandidate
      : secondCandidate;
}

QubitPauliCorrections RepetitionCode::Decode(const Simulator& state) const {
  EnsureSyndromeMeasurementCyclesBound(state);
  QubitPauliCorrections corrections;
  for (std::size_t block = 0; block < logicalQubitCount; ++block) {
    std::vector<std::int8_t> terminal(distance - 1, 1);
    std::vector<std::uint64_t> ordinals(distance - 1, 0);
    for (const RepetitionSyndromeMeasurementRecord& record : syndromeMeasurementRecords) {
      if (record.logicalBlockId != block) {
        continue;
      }
      if (record.measurementOrdinal >= ordinals[record.checkIndex]) {
        ordinals[record.checkIndex] = record.measurementOrdinal;
        terminal[record.checkIndex] = ReadSyndromeSign(state, record);
      }
    }
    const std::vector<std::size_t> indices = FindMinimumWeightBitCorrection(terminal);
    const auto data = GetDataQubits(block);
    for (const std::size_t index : indices) {
      corrections[data[index]].push_back(GetPrimaryCorrectionAxis());
    }
  }
  return corrections;
}

std::int8_t RepetitionCode::ReadLogicalSign(const Simulator& state, const std::size_t logicalBlockId, const char axis)
    const {
  const PauliOperator logical = BuildLogicalPauliOperator(logicalBlockId, axis);
  std::int8_t sign = (logical.first ? -1 : 1);
  const auto& measurementRegister = state().GetMeasurementRegister();
  for (const auto& [qubit, letter] : logical.second) {
    (void)(letter);
    bool found = false;
    for (auto cycle = measurementRegister.rbegin(); cycle != measurementRegister.rend(); ++cycle) {
      const auto measured = cycle->second.find(qubit);
      if (measured != cycle->second.end()) {
        sign = static_cast<std::int8_t>(sign * ((measured->second < 0) ? -1 : 1));
        found = true;
        break;
      }
    }
    if (!found) {
      throw std::runtime_error("RepetitionCode::ReadLogicalSign: missing destructive data measurement");
    }
  }
  return sign;
}

char RepetitionCode::ResolveReadoutAxis(
    const QubitCoordinates& logicalQubit,
    const PauliOperator& observable,
    const PauliEigenstate& initialization) const {
  if (const auto axis = observable.second.find(logicalQubit); axis != observable.second.end()) {
    return axis->second;
  }
  if (!noisyObservables && observable.second.empty()) {
    const auto target = initialization.find(logicalQubit);
    return (target == initialization.end()) ? 'Z' : target->second.first;
  }
  const auto axis = destructiveReadoutBasisByBlock.find(logicalQubitID.at(logicalQubit));
  return (axis == destructiveReadoutBasisByBlock.end()) ? 'Z' : axis->second;
}

void RepetitionCode::ApplyLogicalCorrections(
    std::unordered_map<std::string, QubitOutcomes>& registers,
    const std::unordered_map<std::string, QubitPauliCorrections>& decodedFlipsByDecoder,
    const PauliOperator& observable,
    const PauliEigenstate& initialization) const {
  for (const auto& [decoderIdentifier, corrections] : decodedFlipsByDecoder) {
    if (!registers.contains(decoderIdentifier)) {
      continue;
    }
    for (const auto& [correctionQubit, correctionLetters] : corrections) {
      for (const QubitCoordinates& logicalQubit : logicalQubits) {
        const std::size_t block = logicalQubitID.at(logicalQubit);
        const char readoutAxis = ResolveReadoutAxis(logicalQubit, observable, initialization);
        const PauliOperator logical = BuildLogicalPauliOperator(block, readoutAxis);
        for (const char correctionLetter : correctionLetters) {
          bool anticommutes = false;
          if (decoderIdentifier != NATIVE_DECODER_IDENTIFIER && correctionQubit == logicalQubit) {
            anticommutes =
                ((readoutAxis == 'X' && correctionLetter == 'Z') || (readoutAxis == 'Z' && correctionLetter == 'X') ||
                 (readoutAxis == 'Y' && correctionLetter != 'Y' && correctionLetter != 'I'));
          } else if (decoderIdentifier == NATIVE_DECODER_IDENTIFIER && logical.second.contains(correctionQubit)) {
            const char measuredLetter = logical.second.at(correctionQubit);
            anticommutes = (measuredLetter != correctionLetter && measuredLetter != 'I' && correctionLetter != 'I');
          }
          if (anticommutes) {
            registers[decoderIdentifier][logicalQubit] =
                static_cast<std::int8_t>(-registers[decoderIdentifier][logicalQubit]);
          }
        }
      }
    }
  }
}

std::unordered_map<std::string, QubitOutcomes> RepetitionCode::DecodeLogicalRegisters(
    Decoding& decoding,
    const Simulator& state,
    const PauliOperator& observable,
    const PauliEigenstate& initialization) {
  const std::vector<Detector> defects = ExtractDetectorFlips(state);
  auto correctionsByDecoder = DecodeReadoutContext(decoding, defects, initialization, observable);
  const bool idealFidelityReadout = (!noisyObservables && observable.second.empty());
  const PauliOperator readoutCorrection =
      (idealFidelityReadout ? BuildReadoutCorrection(state) : PauliOperator{false, {}});
  if (idealFidelityReadout) {
    for (const auto& [qubit, letter] : readoutCorrection.second) {
      correctionsByDecoder[NATIVE_DECODER_IDENTIFIER][qubit].push_back(letter);
    }
  } else {
    correctionsByDecoder[NATIVE_DECODER_IDENTIFIER] = Decode(state);
  }
  correctionsByDecoder.try_emplace(NATIVE_DECODER_IDENTIFIER);

  std::unordered_map<std::string, QubitOutcomes> registers;
  for (const auto& [decoderIdentifier, corrections] : correctionsByDecoder) {
    (void)(corrections);
    for (const QubitCoordinates& logicalQubit : logicalQubits) {
      const std::size_t block = logicalQubitID.at(logicalQubit);
      const char axis = ResolveReadoutAxis(logicalQubit, observable, initialization);
      registers[decoderIdentifier][logicalQubit] = ReadLogicalSign(state, block, axis);
      if (decoderIdentifier != NATIVE_DECODER_IDENTIFIER && idealFidelityReadout &&
          PauliOperatorsAnticommute(readoutCorrection, BuildLogicalPauliOperator(block, axis))) {
        registers[decoderIdentifier][logicalQubit] =
            static_cast<std::int8_t>(-registers[decoderIdentifier][logicalQubit]);
      }
    }
  }
  ApplyLogicalCorrections(registers, correctionsByDecoder, observable, initialization);
  return registers;
}

std::unordered_map<std::string, double> RepetitionCode::DecodeObservableExpectations(
    Decoding& decoding,
    const Simulator& state,
    const PauliEigenstate& initialization,
    const PauliOperator& observable) {
  const std::vector<Detector> defects = ExtractDetectorFlips(state);
  auto correctionsByDecoder = DecodeReadoutContext(decoding, defects, initialization, observable);
  correctionsByDecoder[NATIVE_DECODER_IDENTIFIER] = {};
  const auto cached = recoveredObservableTerms.find(observable);
  const bool hasCachedTerms = (cached != recoveredObservableTerms.end());
  const std::vector<std::pair<double, PauliOperator>> builtTerms =
      (hasCachedTerms ? std::vector<std::pair<double, PauliOperator>>{} : BuildRecoveredObservable(observable));
  const auto& terms = (hasCachedTerms ? cached->second : builtTerms);
  double expectation = 0.0;
  for (const auto& [coefficient, pauli] : terms) {
    expectation += coefficient * (pauli.first ? -1.0 : 1.0) * state().PeekPauliExpectation(pauli);
  }
  std::unordered_map<std::string, double> expectations;
  for (const auto& [decoderIdentifier, corrections] : correctionsByDecoder) {
    double corrected = expectation;
    for (const auto& [correctionQubit, correctionLetters] : corrections) {
      for (const char correctionLetter : correctionLetters) {
        bool anticommutes = false;
        const auto logicalAxis = observable.second.find(correctionQubit);
        if (logicalAxis != observable.second.end()) {
          anticommutes = (correctionLetter != 'I' && correctionLetter != logicalAxis->second);
        }
        if (anticommutes) {
          corrected = -corrected;
        }
      }
    }
    expectations[decoderIdentifier] = corrected;
  }
  return expectations;
}

PauliOperator RepetitionCode::EncodeObservable(const PauliOperator& observable) const {
  PauliOperator encoded{false, {}};
  for (const auto& [logicalQubit, axis] : observable.second) {
    encoded = MultiplyPauliOperators(encoded, BuildLogicalPauliOperator(logicalQubitID.at(logicalQubit), axis));
  }
  return encoded;
}

QubitPauliCorrections RepetitionCode::ExtractObservableFlips(
    const Simulator& state,
    const PauliEigenstate& referenceInitialization) const {
  QubitPauliCorrections flips;
  std::optional<PauliOperator> readoutCorrection;
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    if (activeFaultOutcomeReadout != nullptr && !activeFaultOutcomeReadout->second.second.empty() &&
        !activeFaultOutcomeReadout->second.second.contains(logicalQubit)) {
      continue;
    }
    char axis = 'Z';
    bool plusEigen = true;
    const auto target = referenceInitialization.find(logicalQubit);
    if (target != referenceInitialization.end()) {
      axis = target->second.first;
      plusEigen = target->second.second;
    }
    const std::size_t block = logicalQubitID.at(logicalQubit);
    const PauliOperator logical = BuildLogicalPauliOperator(block, axis);
    bool hasDestructiveReadout =
        (noisyObservables || activeFaultOutcomeReadout == nullptr || activeFaultOutcomeReadout->second.second.empty());
    const auto& measurementRegister = state().GetMeasurementRegister();
    for (const auto& [physicalQubit, letter] : logical.second) {
      (void)(letter);
      bool found = false;
      for (auto cycle = measurementRegister.rbegin(); cycle != measurementRegister.rend(); ++cycle) {
        if (cycle->second.contains(physicalQubit)) {
          found = true;
          break;
        }
      }
      if (!found) {
        hasDestructiveReadout = false;
        break;
      }
    }
    std::int8_t measured = 0;
    if (hasDestructiveReadout) {
      measured = ReadLogicalSign(state, block, axis);
      if (!noisyObservables) {
        if (!readoutCorrection) {
          readoutCorrection = BuildReadoutCorrection(state);
        }
        if (PauliOperatorsAnticommute(*readoutCorrection, logical)) {
          measured = static_cast<std::int8_t>(-measured);
        }
      }
    } else {
      const double expectation = (logical.first ? -1.0 : 1.0) * state().PeekPauliExpectation(logical);
      if (std::abs(std::abs(expectation) - 1.0) > DETERMINISTIC_EXPECTATION_TOLERANCE) {
        throw std::runtime_error("RepetitionCode::ExtractObservableFlips: unresolved logical measurement branch");
      }
      measured = ((expectation < 0.0) ? -1 : 1);
    }
    const std::int8_t expected = (plusEigen ? 1 : -1);
    if (measured != expected) {
      flips[logicalQubit].push_back((axis == 'X') ? 'Z' : 'X');
    }
  }
  return flips;
}

PauliOperator RepetitionCode::BuildReadoutCorrection(const Simulator& state) const {
  PauliOperator correction{false, {}};
  for (std::size_t block = 0; block < logicalQubitCount; ++block) {
    std::vector<std::int8_t> syndrome;
    for (const auto& ancilla : GetAncillaryQubits(block)) {
      bool found = false;
      const auto& measurements = state().GetMeasurementRegister();
      for (auto cycle = measurements.rbegin(); cycle != measurements.rend(); ++cycle) {
        const auto value = cycle->second.find(ancilla);
        if (value != cycle->second.end()) {
          syndrome.push_back((value->second < 0) ? -1 : 1);
          found = true;
          break;
        }
      }
      if (!found) {
        throw std::runtime_error("RepetitionCode::BuildReadoutCorrection: missing terminal syndrome");
      }
    }
    const auto data = GetDataQubits(block);
    for (auto index : FindMinimumWeightBitCorrection(syndrome)) {
      correction.second[data[index]] = GetPrimaryCorrectionAxis();
    }
  }
  return StabilizerState::ConjugatePauliOperators({correction}, BuildIdealInverseCircuit()).front();
}

std::vector<std::pair<double, PauliOperator>> RepetitionCode::BuildRecoveredObservable(
    const PauliOperator& observable) const {
  std::vector<std::pair<double, PauliOperator>> terms{{1.0, {false, {}}}};
  for (const auto& [qubit, axis] : observable.second) {
    const auto block = logicalQubitID.at(qubit);
    const auto logical = BuildLogicalPauliOperator(block, axis);
    const auto data = GetDataQubits(block);
    std::vector<std::pair<double, PauliOperator>> localTerms;
    const bool invariant = std::all_of(logical.second.begin(), logical.second.end(), [&](const auto& entry) {
      return entry.second == GetPrimaryCorrectionAxis() || entry.second == 'I';
    });
    if (invariant) {
      localTerms.emplace_back(1.0, logical);
    } else {
      if (distance - 1 >= std::numeric_limits<std::size_t>::digits) {
        throw std::length_error("RepetitionCode: terminal recovery expansion exceeds addressable size");
      }
      const std::size_t count = std::size_t{1} << (distance - 1);
      std::vector<double> coefficients(count);
      for (std::size_t mask = 0; mask < count; ++mask) {
        std::vector<std::int8_t> syndrome(distance - 1, 1);
        for (std::size_t check = 0; check < distance - 1; ++check) {
          if ((mask >> check) & 1) {
            syndrome[check] = -1;
          }
        }
        PauliOperator correction{false, {}};
        for (auto index : FindMinimumWeightBitCorrection(syndrome)) {
          correction.second[data[index]] = GetPrimaryCorrectionAxis();
        }
        coefficients[mask] = (PauliOperatorsAnticommute(correction, logical) ? -1.0 : 1.0);
      }
      // Walsh transform of the recovery parity gives the syndrome-projector
      // expansion without sampling a terminal measurement in ordinary trials.
      for (std::size_t width = 1; width < count; width *= 2) {
        for (std::size_t start = 0; start < count; start += 2 * width) {
          for (std::size_t index = 0; index < width; ++index) {
            const double left = coefficients[start + index];
            const double right = coefficients[start + index + width];
            coefficients[start + index] = left + right;
            coefficients[start + index + width] = left - right;
          }
        }
      }
      for (std::size_t mask = 0; mask < count; ++mask) {
        if (coefficients[mask] == 0.0) {
          continue;
        }
        auto pauli = logical;
        for (std::size_t check = 0; check < distance - 1; ++check) {
          if ((mask >> check) & 1) {
            pauli = MultiplyPauliOperators(
                pauli, {false, {{data[check], stabilizerCheckType}, {data[check + 1], stabilizerCheckType}}});
          }
        }
        localTerms.emplace_back(coefficients[mask] / static_cast<double>(count), std::move(pauli));
      }
    }
    std::vector<std::pair<double, PauliOperator>> product;
    for (const auto& [coefficient, pauli] : terms) {
      for (const auto& [localCoefficient, localPauli] : localTerms) {
        product.emplace_back(coefficient * localCoefficient, MultiplyPauliOperators(pauli, localPauli));
      }
    }
    terms = std::move(product);
  }
  return terms;
}

void RepetitionCode::ResolveFaultOutcomeLogicalMeasurements(Simulator& state, const PauliEigenstate& initialization)
    const {
  if (!noisyObservables && activeFaultOutcomeReadout != nullptr && !activeFaultOutcomeReadout->second.second.empty()) {
    for (std::size_t block = 0; block < logicalQubitCount; ++block) {
      const auto data = GetDataQubits(block);
      std::vector<std::int8_t> syndrome;
      for (std::size_t check = 0; check < distance - 1; ++check) {
        const PauliOperator pauli{false, {{data[check], stabilizerCheckType}, {data[check + 1], stabilizerCheckType}}};
        ResolveFaultOutcomePauliMeasurement(state, pauli);
        const double expectation = state().PeekPauliExpectation(pauli);
        if (std::abs(std::abs(expectation) - 1.0) > DETERMINISTIC_EXPECTATION_TOLERANCE) {
          throw std::runtime_error("RepetitionCode: unresolved terminal calibration syndrome");
        }
        syndrome.push_back((expectation < 0.0) ? -1 : 1);
      }
      for (auto index : FindMinimumWeightBitCorrection(syndrome)) {
        state().Evolve(CircuitLayout{{{std::string(1, GetPrimaryCorrectionAxis()), {data[index]}}}});
      }
    }
  }
  ErrorCorrectionCodeBase::ResolveFaultOutcomeLogicalMeasurements(state, initialization);
}

bool RepetitionCode::UsesReadoutParityFaultModel() const {
  return true;
}

std::unique_ptr<EncodingBase> RepetitionCode::Clone() const {
  return std::make_unique<RepetitionCode>(*this);
}

FidelityPredictor RepetitionCode::GetFidelityPredictor(const std::string& args, const FidelityFitRequest& request) {
  (void)args;
  FidelityFitRequest bounded = request;
  bounded.tailFidelity = 0.5;
  return GetBoundedStretchedFidelityPredictor(bounded);
}
