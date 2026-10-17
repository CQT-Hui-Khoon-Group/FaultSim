////////////////////////////////////////////////////////////
/// @file FourTwoTwoCode.cpp
/// @brief Implementation of the data-plus-gauge [[4,2,2]] error-detecting code.
///
/// Implements encoded preparation, syndrome postselection, logical readout, and
/// encoding-owned fidelity and acceptance predictors used during collation.
/// Validates periodic syndrome repetitions while retaining the ideal closing check.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "FourTwoTwoCode.hpp"

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Utility/Numeric.hpp>
#include <Simulation/Utility/Pauli.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_set>

FourTwoTwoCode::FourTwoTwoCode(
    const std::string& encodingArgs,
    const std::string& simulatorIdentifier)
    : ErrorCorrectionCodeBase(
          ConstructParameterizedIdentifier(
              "FourTwoTwoCode",
              NormalizeArgumentFormat(encodingArgs)),
          simulatorIdentifier),
      configuredSyndromeRounds(ParsePositiveSize(
          NormalizeArgumentFormat(encodingArgs),
          "FourTwoTwoCode::FourTwoTwoCode syndrome rounds")) {
  supportedDecoderIdentifiers = {NATIVE_DECODER_IDENTIFIER};
  codeDistances = {{'X', 2}, {'Z', 2}};
}

std::string FourTwoTwoCode::NormalizeArgumentFormat(const std::string& encodingArgs) {
  const std::string token = RemoveWhitespace(encodingArgs);
  if (token.empty())
    return "2";
  return std::to_string(ParsePositiveSize(token, "FourTwoTwoCode::NormalizeArgumentFormat syndrome rounds"));
}

bool FourTwoTwoCode::CheckRejectionSupport() {
  return true;
}

std::function<double(std::size_t)> FourTwoTwoCode::GetAcceptancePredictor(
    const std::string& args,
    const std::string& circuitConfig,
    const std::vector<std::pair<std::size_t, double>>& successesByFaultCount,
    const std::vector<std::pair<std::size_t, double>>& trialsByFaultCount) {
  NormalizeArgumentFormat(args);
  Circuit::GetLogicalQubitAndGateCount(circuitConfig);
  std::map<std::size_t, double> successes, rates{{0, 1.0}};
  for (const auto& [k, accepted] : successesByFaultCount) {
    if (!std::isfinite(accepted) || accepted < 0.0 || !successes.emplace(k, accepted).second)
      throw std::invalid_argument("FourTwoTwo acceptance: invalid or duplicate accepted counts");
  }
  std::set<std::size_t> seen;
  for (const auto& [k, attempts] : trialsByFaultCount) {
    if (!seen.insert(k).second || !successes.contains(k) || !std::isfinite(attempts) || attempts < successes.at(k))
      throw std::invalid_argument("FourTwoTwo acceptance: inconsistent proposal counts");
    if (k == 0 && successes.at(k) != attempts)
      throw std::invalid_argument("FourTwoTwo acceptance: zero-fault proposals must be accepted");
    if (k > 0 && attempts > 0.0)
      rates.emplace(k, successes.at(k) / attempts);
  }
  if (seen.size() != successes.size() || rates.size() < 2)
    throw std::invalid_argument("FourTwoTwo acceptance: missing positive-fault observations");

  std::vector<std::size_t> knots;
  std::vector<double> values, widths, secants;
  for (const auto& [k, probability] : rates) {
    knots.push_back(k);
    values.push_back(probability);
  }
  for (std::size_t i = 1; i < knots.size(); ++i) {
    widths.push_back(static_cast<double>(knots[i] - knots[i - 1]));
    secants.push_back((values[i] - values[i - 1]) / widths.back());
  }
  std::vector<double> slopes(knots.size(), 0.0);
  if (knots.size() == 2) {
    slopes.front() = slopes.back() = secants.front();
  } else {
    for (std::size_t i = 1; i + 1 < knots.size(); ++i) {
      const double left = secants[i - 1], right = secants[i];
      if (left == 0.0 || right == 0.0 || std::signbit(left) != std::signbit(right))
        continue;
      const double w1 = 2.0 * widths[i] + widths[i - 1];
      const double w2 = widths[i] + 2.0 * widths[i - 1];
      slopes[i] = (w1 + w2) / (w1 / left + w2 / right);
    }
    // One-sided PCHIP endpoint slopes, limited to preserve the adjacent segment's shape.
    for (const bool last : {false, true}) {
      const std::size_t edge = last ? secants.size() - 1 : 0;
      const std::size_t neighbor = last ? edge - 1 : 1;
      const double h0 = widths[edge], h1 = widths[neighbor];
      const double m0 = secants[edge], m1 = secants[neighbor];
      double slope = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
      if (m0 == 0.0 || std::signbit(slope) != std::signbit(m0))
        slope = 0.0;
      else if (std::signbit(m0) != std::signbit(m1) && std::abs(slope) > 3.0 * std::abs(m0))
        slope = 3.0 * m0;
      slopes[last ? slopes.size() - 1 : 0] = slope;
    }
  }
  return [knots = std::move(knots), values = std::move(values), slopes = std::move(slopes)](std::size_t k) {
    if (k >= knots.back())
      return values.back();
    const std::size_t i = std::upper_bound(knots.begin(), knots.end(), k) - knots.begin() - 1;
    const double width = static_cast<double>(knots[i + 1] - knots[i]);
    const double t = static_cast<double>(k - knots[i]) / width;
    const double t2 = t * t, t3 = t2 * t;
    const double probability = (2.0 * t3 - 3.0 * t2 + 1.0) * values[i] +
        (t3 - 2.0 * t2 + t) * width * slopes[i] +
        (-2.0 * t3 + 3.0 * t2) * values[i + 1] + (t3 - t2) * width * slopes[i + 1];
    return std::clamp(probability, std::min(values[i], values[i + 1]), std::max(values[i], values[i + 1]));
  };
}

std::vector<QubitCoordinates> FourTwoTwoCode::GetDataQubits(
    const std::size_t logicalBlockId) const {
  const std::uint16_t block = CheckedIntegerCast<std::uint16_t>(
      logicalBlockId,
      "FourTwoTwoCode::GetDataQubits logical block id");
  return {{0, block}, {1, block}, {2, block}, {3, block}};
}

QubitCoordinates FourTwoTwoCode::GetXAncilla(
    const std::size_t logicalBlockId) const {
  return {
      4,
      CheckedIntegerCast<std::uint16_t>(
          logicalBlockId,
          "FourTwoTwoCode::GetXAncilla logical block id")};
}

QubitCoordinates FourTwoTwoCode::GetZAncilla(
    const std::size_t logicalBlockId) const {
  return {
      5,
      CheckedIntegerCast<std::uint16_t>(
          logicalBlockId,
          "FourTwoTwoCode::GetZAncilla logical block id")};
}

PauliOperator FourTwoTwoCode::BuildInternalLogicalPauli(
    const std::size_t logicalBlockId,
    const std::size_t internalLogicalIndex,
    const char axis) const {
  if (internalLogicalIndex > 1) {
    throw std::out_of_range(
        "FourTwoTwoCode::BuildInternalLogicalPauli: internal logical index must be zero or one");
  }
  if (axis != 'X' && axis != 'Y' && axis != 'Z') {
    throw std::invalid_argument(
        "FourTwoTwoCode::BuildInternalLogicalPauli: axis must be X, Y, or Z");
  }

  const auto data = GetDataQubits(logicalBlockId);
  PauliOperator logicalX{false, {}};
  PauliOperator logicalZ{false, {}};
  if (internalLogicalIndex == 0) {
    logicalX.second[data[0]] = 'X';
    logicalX.second[data[1]] = 'X';
    logicalZ.second[data[1]] = 'Z';
    logicalZ.second[data[3]] = 'Z';
  } else {
    logicalX.second[data[0]] = 'X';
    logicalX.second[data[2]] = 'X';
    logicalZ.second[data[2]] = 'Z';
    logicalZ.second[data[3]] = 'Z';
  }

  if (axis == 'X') {
    return logicalX;
  }
  if (axis == 'Z') {
    return logicalZ;
  }
  PauliOperator logicalY = MultiplyPauliOperators(logicalX, logicalZ);
  logicalY.first = !logicalY.first;
  return logicalY;
}

CircuitLayout FourTwoTwoCode::BuildDataStatePreparation(
    const std::size_t logicalBlockId,
    const char axis,
    const bool plusEigen,
    const bool registerDetectors) {
  if (axis != 'X' && axis != 'Y' && axis != 'Z') {
    throw std::invalid_argument(
        "FourTwoTwoCode::BuildDataStatePreparation: axis must be X, Y, or Z");
  }
  const auto data = GetDataQubits(logicalBlockId);
  CircuitLayout preparation;
  preparation.push_back({{"RZ", data}});

  preparation.push_back({{"H", {data[0]}}});
  preparation.push_back({{"CNOT", {data[0], data[1]}}});
  preparation.push_back({{"CNOT", {data[0], data[2]}}});
  preparation.push_back({{"CNOT", {data[0], data[3]}}});
  // Verify the initialized data Z eigenvalue before changing basis. Gauge flips
  // are harmless; code checks at the attempt boundary detect residual single errors.
  const auto ancilla = GetZAncilla(logicalBlockId);
  preparation.push_back({{"RZ", {ancilla}}});
  preparation.push_back({{"CNOT", {data[1], ancilla}}});
  preparation.push_back({{"CNOT", {data[3], ancilla}}});
  AppendCheckMeasurement(preparation, logicalBlockId, ancilla, 'Z', "preparation", 0, registerDetectors);
  if (axis == 'X' || axis == 'Y') {
    preparation.push_back({{"H", data}});
  }
  if (axis == 'Y') {
    const auto phase = BuildProtectedRotation(logicalBlockId, 'Z', registerDetectors);
    preparation.insert(preparation.end(), phase.begin(), phase.end());
  }
  if (!plusEigen) {
    const auto correction = EncodeSingleQubitOperation(axis == 'Z' ? "X" : "Z", logicalBlockId, registerDetectors);
    preparation.insert(preparation.end(), correction.begin(), correction.end());
  }
  return preparation;
}

CircuitLayout FourTwoTwoCode::BuildSyndromeRound(
    const std::size_t logicalBlockId,
    const std::size_t roundIndex,
    const bool registerDetectors) {
  const auto data = GetDataQubits(logicalBlockId);
  CircuitLayout syndrome;
  // The other check ancilla flags hooks while each weight-four check is measured.
  // Reset/measure before exchanging roles; no simultaneous ownership is assumed.
  for (const char axis : {'X', 'Z'}) {
    const auto ancilla = axis == 'X' ? GetXAncilla(logicalBlockId) : GetZAncilla(logicalBlockId);
    const auto flag = axis == 'X' ? GetZAncilla(logicalBlockId) : GetXAncilla(logicalBlockId);
    syndrome.push_back({{"RZ", {ancilla, flag}}});
    syndrome.push_back({{"H", {axis == 'X' ? ancilla : flag}}});
    for (std::size_t i = 0; i < data.size(); ++i) {
      if (i == 1 || i == 3)
        syndrome.push_back({{"CNOT", axis == 'X' ? std::vector{ancilla, flag} : std::vector{flag, ancilla}}});
      syndrome.push_back({{"CNOT", axis == 'X' ? std::vector{ancilla, data[i]} : std::vector{data[i], ancilla}}});
    }
    syndrome.push_back({{"H", {axis == 'X' ? ancilla : flag}}});
    AppendCheckMeasurement(syndrome, logicalBlockId, ancilla, axis, "syndrome", roundIndex, registerDetectors);
    AppendCheckMeasurement(syndrome, logicalBlockId, flag, axis, "flag", roundIndex, registerDetectors);
  }
  return syndrome;
}

void FourTwoTwoCode::AppendCheckMeasurement(
    CircuitLayout& circuit,
    const std::size_t block,
    const QubitCoordinates& ancilla,
    const char axis,
    const std::string& role,
    const std::size_t round,
    const bool registerDetectors) {
  circuit.push_back({{"MZ", {ancilla}}});
  if (!registerDetectors)
    return;
  FourTwoTwoSyndromeMeasurementRecord record;
  record.logicalBlockId = block;
  record.roundIndex = round;
  record.checkAxis = axis;
  record.checkRole = role;
  record.ancilla = ancilla;
  record.encodedMeasurementCycleIndex = circuit.size() - 1;
  record.measurementOrdinal = nextSyndromeMeasurementOrdinal++;
  record.detectorIdentity.family = axis == 'X' ? DetectorFamily::XCheck : DetectorFamily::ZCheck;
  record.detectorIdentity[ancilla] = {record.measurementOrdinal};
  syndromeMeasurementRecords.push_back(record);
  detectors.push_back(record.detectorIdentity);
}

void FourTwoTwoCode::AppendPhysicalRotation(
    CircuitLayout& circuit,
    const char axis,
    const QubitCoordinates& first,
    const QubitCoordinates& second) const {
  const std::vector<QubitCoordinates> pair{first, second};
  if (axis == 'Y')
    circuit.push_back({{"St", pair}});
  if (axis != 'Z')
    circuit.push_back({{"H", pair}});
  circuit.push_back({{"CNOT", pair}});
  circuit.push_back({{axis == 'X' ? "St" : "S", {second}}});
  circuit.push_back({{"CNOT", pair}});
  if (axis != 'Z')
    circuit.push_back({{"H", pair}});
  if (axis == 'Y')
    circuit.push_back({{"S", pair}});
}

CircuitLayout FourTwoTwoCode::BuildProtectedRotation(
    const std::size_t block,
    const char axis,
    const bool registerDetectors) {
  const auto data = GetDataQubits(block);
  const auto a = GetXAncilla(block), b = GetZAncilla(block);
  const auto c = axis == 'Z' ? data[1] : data[0];
  const auto d = axis == 'Z' ? data[3] : data[1];
  CircuitLayout circuit{{{"RZ", {a, b}}}, {{"H", {a}}}, {{"CNOT", {a, b}}}};
  // Gerhard--Brun, arXiv:2408.14828v4, Figs. 4(a)/5(a), Table I.
  // Bell -> ++ permits independent destructive checks before ancilla reuse.
  if (axis == 'Z') {
    AppendPhysicalRotation(circuit, 'Z', a, d);
    AppendPhysicalRotation(circuit, 'X', a, c);
    AppendPhysicalRotation(circuit, 'Z', a, b);
    AppendPhysicalRotation(circuit, 'Y', b, c);
    AppendPhysicalRotation(circuit, 'X', a, c);
    circuit.push_back({{"SqrtX", {b}}});
    AppendPhysicalRotation(circuit, 'Z', a, b);
    AppendPhysicalRotation(circuit, 'Z', a, d);
    AppendPhysicalRotation(circuit, 'Y', b, c);
    circuit.push_back({{"Z", {a, c}}});
  } else if (axis == 'X') {
    AppendPhysicalRotation(circuit, 'X', a, d);
    AppendPhysicalRotation(circuit, 'Z', a, c);
    AppendPhysicalRotation(circuit, 'X', a, c);
    AppendPhysicalRotation(circuit, 'Y', b, c);
    AppendPhysicalRotation(circuit, 'Z', a, b);
    AppendPhysicalRotation(circuit, 'Z', a, c);
    circuit.push_back({{"SqrtX", {b}}});
    AppendPhysicalRotation(circuit, 'X', a, d);
    AppendPhysicalRotation(circuit, 'Z', a, b);
    circuit.push_back({{"Z", {b}}, {"Y", {c}}});
  } else {
    throw std::invalid_argument("FourTwoTwo protected rotation requires X or Z");
  }
  circuit.push_back({{"H", {a, b}}});
  AppendCheckMeasurement(circuit, block, a, 'X', "gadget", 0, registerDetectors);
  AppendCheckMeasurement(circuit, block, b, 'X', "gadget", 0, registerDetectors);
  return circuit;
}

CircuitLayout FourTwoTwoCode::BuildAllBlockSyndromeRounds(
    const std::size_t roundCount,
    const bool registerDetectors) {
  CircuitLayout allRounds;
  for (std::size_t round = 0; round < roundCount; ++round) {
    std::vector<CircuitLayout> blockRounds;
    blockRounds.reserve(logicalQubitCount);
    for (std::size_t block = 0; block < logicalQubitCount; ++block) {
      blockRounds.push_back(BuildSyndromeRound(block, round, registerDetectors));
    }
    const CircuitLayout interleaved = ConstructInterleavedCircuit(blockRounds);
    allRounds.insert(allRounds.end(), interleaved.begin(), interleaved.end());
  }
  return allRounds;
}

std::size_t FourTwoTwoCode::GetNoisySyndromeRoundCount(const Noise& noise) const {
  return noise.localization().RequiresFaultTolerance() ? configuredSyndromeRounds : 0;
}

CircuitLayout FourTwoTwoCode::EncodeSingleQubitOperation(
    const std::string& logicalOperation,
    const std::size_t logicalBlockId,
    const bool registerDetectors) {
  const auto data = GetDataQubits(logicalBlockId);
  if (logicalOperation == "I") {
    return {{{"I", data}}};
  }
  if (logicalOperation == "H") {
    CircuitLayout result = BuildProtectedRotation(logicalBlockId, 'Z', registerDetectors);
    const auto rotation = BuildProtectedRotation(logicalBlockId, 'X', registerDetectors);
    result.insert(result.end(), rotation.begin(), rotation.end());
    // The published XX gadget rotates by -pi/2; X converts it to +pi/2.
    const auto correction = EncodeSingleQubitOperation("X", logicalBlockId, registerDetectors);
    result.insert(result.end(), correction.begin(), correction.end());
    const auto phase = BuildProtectedRotation(logicalBlockId, 'Z', registerDetectors);
    result.insert(result.end(), phase.begin(), phase.end());
    return result;
  }
  if (logicalOperation == "S" || logicalOperation == "St") {
    auto result = BuildProtectedRotation(logicalBlockId, 'Z', registerDetectors);
    if (logicalOperation == "St") {
      const auto correction = EncodeSingleQubitOperation("Z", logicalBlockId, registerDetectors);
      result.insert(result.end(), correction.begin(), correction.end());
    }
    return result;
  }
  if (logicalOperation == "X" || logicalOperation == "Y" || logicalOperation == "Z") {
    const PauliOperator physical =
        BuildInternalLogicalPauli(logicalBlockId, 0, logicalOperation.front());
    InstructionCycle cycle;
    for (const auto& [qubit, letter] : physical.second) {
      cycle[std::string(1, letter)].push_back(qubit);
    }
    return {cycle};
  }
  const auto expansion = CLIFFORD_PRIMITIVE_EXECUTION_EXPANSIONS_ALL_QUBITS.find(logicalOperation);
  if (expansion != CLIFFORD_PRIMITIVE_EXECUTION_EXPANSIONS_ALL_QUBITS.end()) {
    CircuitLayout result;
    for (const auto& primitive : expansion->second) {
      const auto part = EncodeSingleQubitOperation(primitive, logicalBlockId, registerDetectors);
      result.insert(result.end(), part.begin(), part.end());
    }
    return result;
  }
  throw std::invalid_argument(
      "FourTwoTwoCode::EncodeSingleQubitOperation: unsupported logical operation: " +
      logicalOperation);
}

CircuitLayout FourTwoTwoCode::EncodeTwoQubitOperation(
    const std::string& logicalOperation,
    const std::pair<std::size_t, std::size_t> logicalBlockIds,
    const bool registerDetectors) {
  const auto control = GetDataQubits(logicalBlockIds.first);
  const auto target = GetDataQubits(logicalBlockIds.second);
  CircuitLayout result;
  if (logicalOperation == "CNOT" || logicalOperation == "CX") {
    InstructionCycle cycle;
    for (std::size_t index = 0; index < control.size(); ++index) {
      cycle["CNOT"].push_back(control[index]);
      cycle["CNOT"].push_back(target[index]);
    }
    result.push_back(std::move(cycle));
    return result;
  }
  if (logicalOperation == "CZ") {
    result = EncodeSingleQubitOperation("H", logicalBlockIds.second, registerDetectors);
    InstructionCycle cnotCycle;
    for (std::size_t index = 0; index < control.size(); ++index) {
      cnotCycle["CNOT"].push_back(control[index]);
      cnotCycle["CNOT"].push_back(target[index]);
    }
    result.push_back(std::move(cnotCycle));
    const auto hadamard = EncodeSingleQubitOperation("H", logicalBlockIds.second, registerDetectors);
    result.insert(result.end(), hadamard.begin(), hadamard.end());
    return result;
  }
  if (logicalOperation == "CY") {
    result = EncodeSingleQubitOperation("St", logicalBlockIds.second, registerDetectors);
    const auto cnot = EncodeTwoQubitOperation("CNOT", logicalBlockIds, registerDetectors);
    result.insert(result.end(), cnot.begin(), cnot.end());
    const auto phase = EncodeSingleQubitOperation("S", logicalBlockIds.second, registerDetectors);
    result.insert(result.end(), phase.begin(), phase.end());
    return result;
  }
  if (logicalOperation == "XCY") {
    result = EncodeSingleQubitOperation("H", logicalBlockIds.first, registerDetectors);
    const auto controlled = EncodeTwoQubitOperation("CY", logicalBlockIds, registerDetectors);
    result.insert(result.end(), controlled.begin(), controlled.end());
    const auto hadamard = EncodeSingleQubitOperation("H", logicalBlockIds.first, registerDetectors);
    result.insert(result.end(), hadamard.begin(), hadamard.end());
    return result;
  }
  if (logicalOperation == "SWAP") {
    for (std::size_t layer = 0; layer < 3; ++layer) {
      InstructionCycle cnotCycle;
      for (std::size_t index = 0; index < control.size(); ++index) {
        if (layer == 1) {
          cnotCycle["CNOT"].push_back(target[index]);
          cnotCycle["CNOT"].push_back(control[index]);
        } else {
          cnotCycle["CNOT"].push_back(control[index]);
          cnotCycle["CNOT"].push_back(target[index]);
        }
      }
      result.push_back(std::move(cnotCycle));
    }
    return result;
  }
  throw std::invalid_argument(
      "FourTwoTwoCode::EncodeTwoQubitOperation: unsupported logical operation: " +
      logicalOperation);
}

CircuitLayout FourTwoTwoCode::EncodeReset(
    const std::string& resetOperation,
    const std::size_t logicalBlockId) {
  const auto eigenstate =
      SINGLE_QUBIT_RESET_PRIMITIVE_TO_PAULI_EIGENSTATE.find(resetOperation);
  if (eigenstate == SINGLE_QUBIT_RESET_PRIMITIVE_TO_PAULI_EIGENSTATE.end()) {
    throw std::invalid_argument(
        "FourTwoTwoCode::EncodeReset: unsupported reset operation: " + resetOperation);
  }
  return BuildDataStatePreparation(
      logicalBlockId,
      eigenstate->second.first,
      eigenstate->second.second, true);
}

CircuitLayout FourTwoTwoCode::EncodeMeasurement(
    const std::string& measurementOperation,
    const std::size_t logicalBlockId) {
  const auto basis =
      SINGLE_QUBIT_MEASUREMENT_PRIMITIVE_TO_BASIS.find(measurementOperation);
  if (basis == SINGLE_QUBIT_MEASUREMENT_PRIMITIVE_TO_BASIS.end()) {
    throw std::invalid_argument(
        "FourTwoTwoCode::EncodeMeasurement: unsupported measurement operation: " +
        measurementOperation);
  }
  destructiveReadoutBasisByBlock[logicalBlockId] = basis->second;
  const PauliOperator first = BuildInternalLogicalPauli(logicalBlockId, 0, basis->second);
  InstructionCycle measurementCycle;
  for (const auto& [qubit, letter] : first.second) {
    measurementCycle[SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE.at(letter)].push_back(qubit);
  }
  return {measurementCycle};
}

std::vector<CircuitLayout> FourTwoTwoCode::EncodeLogicalOperation(
    const std::string& logicalOperation,
    const std::vector<QubitCoordinates>& operationQubits,
    const std::size_t logicalCycleIndex,
    const Noise& noise) {
  if (logicalOperation.empty()) {
    throw std::invalid_argument(
        "FourTwoTwoCode::EncodeLogicalOperation: operation must not be empty");
  }
  std::vector<std::size_t> blocks;
  blocks.reserve(operationQubits.size());
  for (const QubitCoordinates& logicalQubit : operationQubits) {
    blocks.push_back(logicalQubitID.at(logicalQubit));
  }

  std::vector<CircuitLayout> encodedOperations;
  if (logicalOperation.front() == 'M') {
    for (const std::size_t block : blocks) {
      encodedOperations.push_back(EncodeMeasurement(logicalOperation, block));
    }
    return encodedOperations;
  }
  if (logicalOperation.front() == 'R') {
    for (const std::size_t block : blocks) {
      encodedOperations.push_back(EncodeReset(logicalOperation, block));
    }
    return encodedOperations;
  }

  const std::size_t noisyRoundCount =
      logicalCycleIndex > 0 ? GetNoisySyndromeRoundCount(noise) : 0;
  if (TWO_QUBIT_OPERATIONS.contains(logicalOperation)) {
    if (blocks.size() % 2 != 0) {
      throw std::invalid_argument(
          "FourTwoTwoCode::EncodeLogicalOperation: two-qubit operation requires pairs");
    }
    for (std::size_t index = 0; index < blocks.size(); index += 2) {
      CircuitLayout operation = EncodeTwoQubitOperation(
          logicalOperation,
          {blocks[index], blocks[index + 1]}, true);
      for (std::size_t round = 0; round < noisyRoundCount; ++round) {
        const CircuitLayout checks = ConstructInterleavedCircuit({
            BuildSyndromeRound(blocks[index], round, true),
            BuildSyndromeRound(blocks[index + 1], round, true)});
        operation.insert(operation.end(), checks.begin(), checks.end());
      }
      encodedOperations.push_back(std::move(operation));
    }
    return encodedOperations;
  }

  if (SINGLE_QUBIT_OPERATIONS.contains(logicalOperation)) {
    for (const std::size_t block : blocks) {
      CircuitLayout operation = EncodeSingleQubitOperation(logicalOperation, block, true);
      for (std::size_t round = 0; round < noisyRoundCount; ++round) {
        const CircuitLayout checks = BuildSyndromeRound(block, round, true);
        operation.insert(operation.end(), checks.begin(), checks.end());
      }
      encodedOperations.push_back(std::move(operation));
    }
    return encodedOperations;
  }
  throw std::invalid_argument(
      "FourTwoTwoCode::EncodeLogicalOperation: unsupported logical operation: " +
      logicalOperation);
}

CircuitLayout FourTwoTwoCode::BuildLogicalReadoutCircuit(
    const PauliEigenstate& initialization,
    const PauliOperator& observable) {
  CircuitLayout readout;
  if (!observable.second.empty()) {
    return readout;
  }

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
          const CircuitLayout encoded = EncodeTwoQubitOperation(
              operation,
              {blocks[index], blocks[index + 1]}, false);
          readout.insert(readout.end(), encoded.begin(), encoded.end());
        }
      } else {
        for (const std::size_t block : blocks) {
          const CircuitLayout encoded = EncodeSingleQubitOperation(operation, block, false);
          readout.insert(readout.end(), encoded.begin(), encoded.end());
        }
      }
    }
  }

  std::vector<CircuitLayout> blockMeasurements;
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    char axis = 'Z';
    const auto target = initialization.find(logicalQubit);
    if (target != initialization.end()) {
      axis = target->second.first;
    }
    const std::size_t block = logicalQubitID.at(logicalQubit);
    const std::string measurement =
        SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE.at(axis);
    blockMeasurements.push_back(EncodeMeasurement(measurement, block));
  }
  const CircuitLayout measurements = ConstructInterleavedCircuit(blockMeasurements);
  readout.insert(readout.end(), measurements.begin(), measurements.end());
  return readout;
}

void FourTwoTwoCode::EncodeCircuit(
    Noise& noise) {
  syndromeMeasurementRecords.clear();
  destructiveReadoutBasisByBlock.clear();
  detectors.clear();
  encodedIdealObservableCircuits.clear();
  syndromeCycleBindingComplete = false;
  nextSyndromeMeasurementOrdinal = 0;

  std::vector<std::vector<CircuitLayout>> encodedCircuitLocal;
  std::unordered_set<QubitCoordinates, ProjectHash<QubitCoordinates>> encodedQubits;
  std::size_t logicalCycleIndex = noisyInitalization ? 0 : 1;
  for (const InstructionCycle& logicalInstructionCycle : logicalCircuit) {
    encodedCircuitLocal.emplace_back();
    for (const auto& [operation, qubits] : logicalInstructionCycle) {
      const auto encodedOperations = EncodeLogicalOperation(
          operation,
          qubits,
          logicalCycleIndex,
          noise);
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
    encodedQubits.insert(data.begin(), data.end());
    encodedQubits.insert(GetXAncilla(block));
    encodedQubits.insert(GetZAncilla(block));
  }
  for (auto& [initialization, state] : encodedIdealInitalizationStates) {
    (void)(initialization);
    state().AddQubits(encodedQubits);
  }
  encodedQubitCount = static_cast<std::uint64_t>(logicalQubitCount * 6);

  idealClosingSyndromeCircuit = BuildAllBlockSyndromeRounds(1, false);

  if (!noisyObservables) {
    for (const auto& [initialization, observableConfigs] : circuitConfigurations) {
      for (const auto& [observable, circuitIdentifier] : observableConfigs) {
        (void)(circuitIdentifier);
        const auto key = std::make_pair(initialization, observable);
        if (encodedIdealObservableCircuits.contains(key)) {
          continue;
        }
        const CircuitLayout readout =
            BuildLogicalReadoutCircuit(initialization, observable);
        encodedIdealObservableCircuits.emplace(
            key,
            std::vector<std::vector<CircuitLayout>>{{readout}});
      }
    }
  }
}

Simulator FourTwoTwoCode::EncodeState(
    const PauliEigenstate& initializationState,
    Noise& noise,
    const std::string& simulatorIdentifier) {
  (void)(noise);
  const std::uint64_t qubitCount =
      encodedQubitCount > 0 ? encodedQubitCount : logicalQubitCount * 6;
  Simulator encodedState(simulatorIdentifier, qubitCount);
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    char axis = 'Z';
    bool plusEigen = true;
    const auto initialization = initializationState.find(logicalQubit);
    if (initialization != initializationState.end()) {
      axis = initialization->second.first;
      plusEigen = initialization->second.second;
    }
    CircuitLayout preparation = BuildDataStatePreparation(
        logicalQubitID.at(logicalQubit),
        axis,
        plusEigen, false);
    // These ideal checks are deterministic +1. Omit their readouts from the cached
    // preparation so noisy-body measurement occurrences start at zero on every backend.
    for (auto& cycle : preparation)
      std::erase_if(cycle, [](const auto& operation) { return operation.first == "MZ"; });
    encodedState().Evolve({preparation});
  }
  return encodedState;
}

void FourTwoTwoCode::EnsureSyndromeMeasurementCyclesBound(
    const Simulator& state) const {
  if (syndromeCycleBindingComplete) {
    return;
  }
  FourTwoTwoCode* mutableThis = const_cast<FourTwoTwoCode*>(this);
  const auto& measurementRegister = state().GetMeasurementRegister();
  for (FourTwoTwoSyndromeMeasurementRecord& record :
       mutableThis->syndromeMeasurementRecords) {
    std::size_t occurrence = 0;
    for (const FourTwoTwoSyndromeMeasurementRecord& previous :
         syndromeMeasurementRecords) {
      if (previous.measurementOrdinal >= record.measurementOrdinal) {
        continue;
      }
      if (previous.ancilla == record.ancilla) {
        ++occurrence;
      }
    }
    std::size_t seen = 0;
    bool found = false;
    for (const auto& [cycle, measurements] : measurementRegister) {
      if (!measurements.contains(record.ancilla)) {
        continue;
      }
      if (seen == occurrence) {
        record.simulatorMeasurementCycle = cycle;
        found = true;
        break;
      }
      ++seen;
    }
    if (!found) {
      throw std::runtime_error(
          "FourTwoTwoCode::EnsureSyndromeMeasurementCyclesBound: missing syndrome measurement");
    }
  }
  mutableThis->syndromeCycleBindingComplete = true;
}

std::int8_t FourTwoTwoCode::ReadSyndromeSign(
    const Simulator& state,
    const FourTwoTwoSyndromeMeasurementRecord& record) const {
  const auto& measurementRegister = state().GetMeasurementRegister();
  const auto cycle = measurementRegister.find(record.simulatorMeasurementCycle);
  if (cycle == measurementRegister.end() || !cycle->second.contains(record.ancilla)) {
    throw std::runtime_error(
        "FourTwoTwoCode::ReadSyndromeSign: bound syndrome measurement is unavailable");
  }
  return cycle->second.at(record.ancilla) < 0 ? -1 : 1;
}

std::int8_t FourTwoTwoCode::ReadInternalLogicalSign(
    const Simulator& state,
    const std::size_t logicalBlockId,
    const std::size_t internalLogicalIndex,
    const char axis) const {
  const PauliOperator logical =
      BuildInternalLogicalPauli(logicalBlockId, internalLogicalIndex, axis);
  std::int8_t sign = logical.first ? -1 : 1;
  const auto& measurementRegister = state().GetMeasurementRegister();
  for (const auto& [qubit, letter] : logical.second) {
    (void)(letter);
    bool found = false;
    for (auto cycle = measurementRegister.rbegin();
         cycle != measurementRegister.rend();
         ++cycle) {
      const auto result = cycle->second.find(qubit);
      if (result != cycle->second.end()) {
        sign = static_cast<std::int8_t>(sign * (result->second < 0 ? -1 : 1));
        found = true;
        break;
      }
    }
    if (!found) {
      throw std::runtime_error(
          "FourTwoTwoCode::ReadInternalLogicalSign: missing destructive data measurement");
    }
  }
  return sign;
}

double FourTwoTwoCode::EvaluateDataObservableProjector(
    const Simulator& state,
    const PauliOperator& observable) const {
  const auto physical = EncodeObservable(observable);
  const double requestedSign = observable.first ? -1.0 : 1.0;
  const double expectation = (physical.first ? -1.0 : 1.0) * state().PeekPauliExpectation(physical);
  return std::clamp((1.0 + requestedSign * expectation) / 2.0, 0.0, 1.0);
}

double FourTwoTwoCode::EvaluateDataInitializationProjector(
    const Simulator& state,
    const PauliEigenstate& initialization) const {
  std::vector<PauliOperator> generators;
  generators.reserve(logicalQubitCount);
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    char axis = 'Z';
    bool plusEigen = true;
    const auto target = initialization.find(logicalQubit);
    if (target != initialization.end()) {
      axis = target->second.first;
      plusEigen = target->second.second;
    }
    const std::size_t block = logicalQubitID.at(logicalQubit);
    PauliOperator generator = BuildInternalLogicalPauli(block, 0, axis);
    if (!plusEigen)
      generator.first = !generator.first;
    generators.push_back(std::move(generator));
  }
  if (generators.size() >= std::numeric_limits<std::uint64_t>::digits) {
    throw std::runtime_error(
        "FourTwoTwoCode::EvaluateDataInitializationProjector: too many logical blocks");
  }
  const std::uint64_t termCount = std::uint64_t{1} << generators.size();
  double sum = 0.0;
  for (std::uint64_t mask = 0; mask < termCount; ++mask) {
    PauliOperator term{false, {}};
    for (std::size_t generator = 0; generator < generators.size(); ++generator) {
      if ((mask & (std::uint64_t{1} << generator)) != 0) {
        term = MultiplyPauliOperators(term, generators[generator]);
      }
    }
    sum += (term.first ? -1.0 : 1.0) * state().PeekPauliExpectation(term);
  }
  return std::clamp(sum / static_cast<double>(termCount), 0.0, 1.0);
}

std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>>> FourTwoTwoCode::DecodeLogicalRegisters(
    Decoding& decoding,
    const Simulator& state,
    const PauliOperator& observable,
    const PauliEigenstate& initialization) {
  (void)(decoding);
  std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>> logicalRegister;
  if (observable.second.empty()) {
    for (const QubitCoordinates& logicalQubit : logicalQubits) {
      const std::size_t block = logicalQubitID.at(logicalQubit);
      char axis = destructiveReadoutBasisByBlock.contains(block) ? destructiveReadoutBasisByBlock.at(block) : 'Z';
      if (!noisyObservables) {
        const auto target = initialization.find(logicalQubit);
        axis = target == initialization.end() ? 'Z' : target->second.first;
      }
      logicalRegister[logicalQubit] = ReadInternalLogicalSign(state, block, 0, axis);
    }
  } else {
    std::int8_t firstProduct = 1;
    for (const auto& [logicalQubit, axis] : observable.second) {
      const std::size_t block = logicalQubitID.at(logicalQubit);
      firstProduct = static_cast<std::int8_t>(
          firstProduct * ReadInternalLogicalSign(state, block, 0, axis));
    }
    const std::int8_t target = observable.first ? -1 : 1;
    const bool success = firstProduct == target;
    for (const auto& [logicalQubit, axis] : observable.second) {
      (void)(axis);
      logicalRegister[logicalQubit] = 1;
    }
    logicalRegister[observable.second.begin()->first] = success ? target : -target;
  }
  return {{NATIVE_DECODER_IDENTIFIER, std::move(logicalRegister)}};
}

std::unordered_map<std::string, double> FourTwoTwoCode::DecodeObservableExpectations(
    Decoding& decoding,
    const Simulator& state,
    const PauliEigenstate& initialization,
    const PauliOperator& observable) {
  (void)(decoding);
  double fidelity = 0.0;
  double requestedSign = 1.0;
  if (observable.second.empty()) {
    fidelity = EvaluateDataInitializationProjector(state, initialization);
  } else {
    fidelity = EvaluateDataObservableProjector(state, observable);
    requestedSign = observable.first ? -1.0 : 1.0;
  }
  return {{NATIVE_DECODER_IDENTIFIER, requestedSign * (2.0 * fidelity - 1.0)}};
}

PauliOperator FourTwoTwoCode::EncodeObservable(
    const PauliOperator& observable) const {
  PauliOperator encoded{false, {}};
  for (const auto& [logicalQubit, axis] : observable.second) {
    encoded = MultiplyPauliOperators(
        encoded,
        BuildInternalLogicalPauli(logicalQubitID.at(logicalQubit), 0, axis));
  }
  return encoded;
}

std::vector<Detector> FourTwoTwoCode::ExtractDetectorFlips(
    const Simulator& state) const {
  FourTwoTwoCode* mutableThis = const_cast<FourTwoTwoCode*>(this);
  mutableThis->syndromeCycleBindingComplete = false;
  EnsureSyndromeMeasurementCyclesBound(state);
  std::vector<Detector> flips;
  for (const FourTwoTwoSyndromeMeasurementRecord& record :
       syndromeMeasurementRecords) {
    if (ReadSyndromeSign(state, record) < 0) {
      flips.push_back(record.detectorIdentity);
    }
  }
  return flips;
}

std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> FourTwoTwoCode::ExtractObservableFlips(
    const Simulator& state,
    const PauliEigenstate& referenceInitialization) const {
  std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> flips;
  if (EvaluateDataInitializationProjector(state, referenceInitialization) < 0.5) {
    for (const QubitCoordinates& logicalQubit : logicalQubits) {
      flips[logicalQubit] = {'X', 'Z'};
    }
  }
  return flips;
}

double FourTwoTwoCode::EvolveAttemptAndConditionOnAcceptance(
    Simulator& state,
    const PauliEigenstate& initialization,
    const SampledFaultConfiguration& faultConfiguration,
    Noise& noise,
    const std::size_t endingCycleIndex) const {
  std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>> requiredEigenvalues;
  for (std::size_t block = 0; block < logicalQubitCount; ++block) {
    requiredEigenvalues.emplace(GetXAncilla(block), 1);
    requiredEigenvalues.emplace(GetZAncilla(block), 1);
  }
  state().BeginPostselectedMeasurements(requiredEigenvalues);
  try {
    ErrorCorrectionCodeBase::EvolveAttemptAndConditionOnAcceptance(
        state, initialization, faultConfiguration, noise, endingCycleIndex);
    state().Evolve({idealClosingSyndromeCircuit});
  } catch (...) {
    state().EndPostselectedMeasurements();
    throw;
  }
  return state().EndPostselectedMeasurements();
}

std::unique_ptr<EncodingBase> FourTwoTwoCode::Clone() const {
  return std::make_unique<FourTwoTwoCode>(*this);
}

FidelityPredictor FourTwoTwoCode::GetFidelityPredictor(const std::string& args, const FidelityFitRequest& request) {
  (void)args;
  return GetProtectedFidelityPredictor(request, 1);
}
