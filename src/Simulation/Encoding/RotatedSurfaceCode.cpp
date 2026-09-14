////////////////////////////////////////////////////////////
/// @file RotatedSurfaceCode.cpp
/// @brief Implementation of the rotated surface-code workflow.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "RotatedSurfaceCode.hpp"

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

RotatedSurfaceCode::RotatedSurfaceCode(
    const std::string& encodingArgs,
    const std::string& simulatorIdentifier)
    : ErrorCorrectionCodeBase("RotatedSurfaceCode(" + NormalizeArgumentFormat(encodingArgs) + ")", simulatorIdentifier) {
  distance = ExtractRotatedDistanceValue(encodingArgs);
  constexpr std::size_t maxCoordinate = std::numeric_limits<std::uint16_t>::max();
  if (distance - 1U > maxCoordinate / 2U) {
    throw std::overflow_error("RotatedSurfaceCode: distance exceeds QubitCoordinates uint16 range");
  }
  codeDistances = {
      {'X', static_cast<std::uint16_t>(distance)},
      {'Z', static_cast<std::uint16_t>(distance)}};
  supportedDecoderIdentifiers.insert("MWPM");
}

std::string RotatedSurfaceCode::NormalizeArgumentFormat(
    const std::string& encodingArgs) {
  const std::size_t normalizedDistance = ExtractRotatedDistanceValue(encodingArgs);
  if (normalizedDistance < 3) {
    throw std::invalid_argument("RotatedSurfaceCode::NormalizeArgumentFormat: distance must be at least 3");
  }
  if (normalizedDistance % 2 == 0) {
    throw std::invalid_argument("RotatedSurfaceCode::NormalizeArgumentFormat: distance must be odd");
  }
  return std::to_string(normalizedDistance);
}

std::unique_ptr<EncodingBase> RotatedSurfaceCode::Clone() const {
  return std::make_unique<RotatedSurfaceCode>(*this);
}

std::size_t RotatedSurfaceCode::GetDistance() const {
  return distance;
}

const RotatedPatchGeometry& RotatedSurfaceCode::GetPatchGeometry(
    const std::size_t logicalBlockId) const {
  const auto patchIt = patchGeometries.find(logicalBlockId);
  if (patchIt == patchGeometries.end()) {
    throw std::out_of_range("RotatedSurfaceCode::GetPatchGeometry: unknown logical block");
  }
  return patchIt->second;
}

const std::vector<RotatedStabilizerSpec>& RotatedSurfaceCode::GetStabilizerSpecs(
    const std::size_t logicalBlockId) const {
  const auto stabilizerIt = stabilizerSpecsByBlock.find(logicalBlockId);
  if (stabilizerIt == stabilizerSpecsByBlock.end()) {
    throw std::out_of_range("RotatedSurfaceCode::GetStabilizerSpecs: unknown logical block");
  }
  return stabilizerIt->second;
}

const std::vector<RotatedPatchRouteStep>& RotatedSurfaceCode::GetRouteSchedule() const {
  return routeSchedule;
}

void RotatedSurfaceCode::BuildPatches() {
  patchGeometries.clear();
  stabilizerSpecsByBlock.clear();
  logicalFrames.clear();
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    const std::size_t blockId = logicalQubitID.at(logicalQubit);
    RotatedPatchGeometry patchGeometry = BuildPatchGeometry(blockId);
    stabilizerSpecsByBlock[blockId] = BuildStabilizerSpecs(patchGeometry);
    patchGeometries.emplace(blockId, std::move(patchGeometry));
    logicalFrames[blockId] = {};
  }
}

RotatedPatchGeometry RotatedSurfaceCode::BuildPatchGeometry(
    const std::size_t logicalBlockId) const {
  const std::uint16_t blockCoordinate = CheckedIntegerCast<std::uint16_t>(
      logicalBlockId,
      "RotatedSurfaceCode::BuildPatchGeometry logical block id");
  RotatedPatchGeometry patchGeometry;
  patchGeometry.logicalBlockId = logicalBlockId;
  patchGeometry.distance = distance;
  patchGeometry.latticeCell = {blockCoordinate, 0};

  patchGeometry.dataQubits.reserve(distance * distance);
  for (std::size_t row = 0; row < distance; ++row) {
    for (std::size_t col = 0; col < distance; ++col) {
      QubitCoordinates dataQubit = {
          static_cast<std::uint16_t>(col),
          static_cast<std::uint16_t>(row),
          blockCoordinate,
          0};
      patchGeometry.dataQubits.push_back(dataQubit);
      if (row == distance / 2) {
        patchGeometry.logicalXRepresentative.push_back(dataQubit);
      }
      if (col == distance / 2) {
        patchGeometry.logicalZRepresentative.push_back(dataQubit);
      }
    }
  }

  patchGeometry.syndromeQubits.reserve((distance * distance) - 1U);
  const auto AppendSyndromeQubit =
      [&patchGeometry, blockCoordinate](
          const std::size_t x,
          const std::size_t y) {
        patchGeometry.syndromeQubits.push_back({
            static_cast<std::uint16_t>(x),
            static_cast<std::uint16_t>(y),
            blockCoordinate,
            1});
      };
  for (std::size_t row = 0; row < distance - 1; ++row) {
    for (std::size_t col = 0; col < distance - 1; ++col) {
      AppendSyndromeQubit((2 * col) + 1, (2 * row) + 1);
    }
  }
  for (std::size_t col = 1; col < distance - 1; col += 2) {
    AppendSyndromeQubit((2 * col) + 1, 0);
  }
  for (std::size_t col = 0; col < distance - 1; col += 2) {
    AppendSyndromeQubit((2 * col) + 1, 2 * (distance - 1));
  }
  for (std::size_t row = 0; row < distance - 1; row += 2) {
    AppendSyndromeQubit(0, (2 * row) + 1);
  }
  for (std::size_t row = 1; row < distance - 1; row += 2) {
    AppendSyndromeQubit(2 * (distance - 1), (2 * row) + 1);
  }
  return patchGeometry;
}

std::vector<RotatedStabilizerSpec> RotatedSurfaceCode::BuildStabilizerSpecs(
    const RotatedPatchGeometry& patchGeometry) const {
  std::vector<RotatedStabilizerSpec> specs;
  specs.reserve(patchGeometry.syndromeQubits.size());
  std::size_t stabilizerId = 0;
  const auto AppendSpec =
      [&specs, &patchGeometry, &stabilizerId, this](
          const char pauliType,
          const std::vector<std::pair<std::size_t, std::size_t>>& supportCells,
          const std::vector<std::size_t>& scheduleOrder) {
        if (supportCells.size() != scheduleOrder.size()) {
          throw std::invalid_argument("RotatedSurfaceCode::BuildStabilizerSpecs: support/schedule size mismatch.");
        }
        RotatedStabilizerSpec spec;
        spec.stabilizerId = stabilizerId;
        spec.pauliType = pauliType;
        spec.ancilla = patchGeometry.syndromeQubits.at(stabilizerId);
        for (std::size_t supportIndex = 0; supportIndex < supportCells.size(); ++supportIndex) {
          const auto& [supportRow, supportCol] = supportCells[supportIndex];
          const std::size_t dataIndex = (supportRow * distance) + supportCol;
          spec.support.push_back(patchGeometry.dataQubits.at(dataIndex));
          spec.scheduleOrder.push_back(scheduleOrder[supportIndex]);
        }
        specs.push_back(std::move(spec));
        ++stabilizerId;
      };

  // Interior support is listed NW, NE, SW, SE. scheduleOrder stores the CNOT layer assigned to
  // each entry, so Z executes SE, SW, NE, NW while X executes SE, NE, SW, NW. These mirrored
  // N/Z paths orient propagated ancilla hooks toward the compatible rough/smooth boundary.
  for (std::size_t row = 0; row < distance - 1; ++row) {
    for (std::size_t col = 0; col < distance - 1; ++col) {
      AppendSpec(
          ((row + col) % 2 == 0) ? 'Z' : 'X',
          {{row, col}, {row, col + 1}, {row + 1, col}, {row + 1, col + 1}},
          ((row + col) % 2 == 0) ?
              std::vector<std::size_t>{3, 2, 1, 0} :
              std::vector<std::size_t>{3, 1, 2, 0});
    }
  }
  // The top/bottom boundaries contain Z checks and the left/right boundaries contain X checks.
  // Each weight-two check keeps the two layers it would occupy in the adjacent interior pattern:
  // top/left use layers 0-1, while bottom/right use layers 2-3.
  for (std::size_t col = 1; col < distance - 1; col += 2) {
    AppendSpec('Z', {{0, col}, {0, col + 1}}, {1, 0});
  }
  for (std::size_t col = 0; col < distance - 1; col += 2) {
    AppendSpec('Z', {{distance - 1, col}, {distance - 1, col + 1}}, {3, 2});
  }
  for (std::size_t row = 0; row < distance - 1; row += 2) {
    AppendSpec('X', {{row, 0}, {row + 1, 0}}, {1, 0});
  }
  for (std::size_t row = 1; row < distance - 1; row += 2) {
    AppendSpec('X', {{row, distance - 1}, {row + 1, distance - 1}}, {3, 2});
  }
  if (stabilizerId != patchGeometry.syndromeQubits.size()) {
    throw std::runtime_error("RotatedSurfaceCode::BuildStabilizerSpecs: stabilizer/syndrome count mismatch.");
  }
  return specs;
}

const std::vector<QubitCoordinates>& RotatedSurfaceCode::GetDataQubits(
    const std::size_t logicalBlockId) const {
  return GetPatchGeometry(logicalBlockId).dataQubits;
}

std::vector<QubitCoordinates> RotatedSurfaceCode::GetLogicalRepresentative(
    const std::size_t logicalBlockId,
    const char axis) const {
  const RotatedPatchGeometry& patchGeometry = GetPatchGeometry(logicalBlockId);
  const auto frameIt = logicalFrames.find(logicalBlockId);
  const bool representativesSwapped =
      frameIt != logicalFrames.end() && frameIt->second.representativesSwapped;
  if (axis == 'X') {
    return representativesSwapped ? patchGeometry.logicalZRepresentative : patchGeometry.logicalXRepresentative;
  }
  if (axis == 'Z') {
    return representativesSwapped ? patchGeometry.logicalXRepresentative : patchGeometry.logicalZRepresentative;
  }
  return representativesSwapped ? patchGeometry.logicalZRepresentative : patchGeometry.logicalXRepresentative;
}

PauliOperator RotatedSurfaceCode::BuildLogicalPauliOperator(
    const std::size_t logicalBlockId,
    const char axis) const {
  if (axis != 'X' && axis != 'Y' && axis != 'Z') {
    throw std::invalid_argument("RotatedSurfaceCode::BuildLogicalPauliOperator: unsupported Pauli axis");
  }
  if (axis == 'Y') {
    return MultiplyPauliOperators(
        BuildLogicalPauliOperator(logicalBlockId, 'Z'),
        BuildLogicalPauliOperator(logicalBlockId, 'X'));
  }
  PauliOperator blockPauli{false, {}};
  for (const QubitCoordinates& supportQubit : GetLogicalRepresentative(logicalBlockId, axis)) {
    blockPauli.second[supportQubit] = axis;
  }
  return blockPauli;
}

void RotatedSurfaceCode::ApplyLogicalPauliOperation(
    Simulator& state,
    const std::size_t logicalBlockId,
    const char axis) const {
  InstructionCycle correctionCycle;
  for (const auto& [qubit, letter] : BuildLogicalPauliOperator(logicalBlockId, axis).second) {
    correctionCycle[std::string(1, letter)].push_back(qubit);
  }
  if (!correctionCycle.empty()) {
    state().Evolve(CircuitLayout{correctionCycle});
  }
}

std::int8_t RotatedSurfaceCode::MeasureLogicalPauliSign(
    Simulator& state,
    const std::size_t logicalBlockId,
    const PauliOperator& pauli) const {
  const RotatedPatchGeometry& patchGeometry = GetPatchGeometry(logicalBlockId);
  if (patchGeometry.syndromeQubits.empty()) {
    throw std::runtime_error("RotatedSurfaceCode::MeasureLogicalPauliSign: no syndrome ancilla available");
  }
  const QubitCoordinates& ancilla = patchGeometry.syndromeQubits.front();

  CircuitLayout measurementCircuit;
  measurementCircuit.push_back({{"RZ", {ancilla}}});

  InstructionCycle yPreBasisCycle;
  InstructionCycle xAndYPreBasisCycle;
  for (const auto& [qubit, letter] : pauli.second) {
    if (letter == 'Y') {
      yPreBasisCycle["St"].push_back(qubit);
    }
    if (letter == 'X' || letter == 'Y') {
      xAndYPreBasisCycle["H"].push_back(qubit);
    }
  }
  if (!yPreBasisCycle.empty()) {
    measurementCircuit.push_back(std::move(yPreBasisCycle));
  }
  if (!xAndYPreBasisCycle.empty()) {
    measurementCircuit.push_back(std::move(xAndYPreBasisCycle));
  }

  for (const auto& [qubit, letter] : pauli.second) {
    (void)(letter);
    InstructionCycle parityCycle;
    parityCycle["CNOT"].push_back(qubit);
    parityCycle["CNOT"].push_back(ancilla);
    measurementCircuit.push_back(std::move(parityCycle));
  }

  InstructionCycle xAndYPostBasisCycle;
  InstructionCycle yPostBasisCycle;
  for (const auto& [qubit, letter] : pauli.second) {
    if (letter == 'X' || letter == 'Y') {
      xAndYPostBasisCycle["H"].push_back(qubit);
    }
    if (letter == 'Y') {
      yPostBasisCycle["S"].push_back(qubit);
    }
  }
  if (!xAndYPostBasisCycle.empty()) {
    measurementCircuit.push_back(std::move(xAndYPostBasisCycle));
  }
  if (!yPostBasisCycle.empty()) {
    measurementCircuit.push_back(std::move(yPostBasisCycle));
  }

  measurementCircuit.push_back({{"MZ", {ancilla}}});
  state().Evolve(measurementCircuit);

  const auto& measurementRegister = state().GetMeasurementRegister();
  if (measurementRegister.empty()) {
    throw std::runtime_error("RotatedSurfaceCode::MeasureLogicalPauliSign: measurement register is empty");
  }
  const auto latestMeasurementIt = measurementRegister.rbegin()->second.find(ancilla);
  if (latestMeasurementIt == measurementRegister.rbegin()->second.end()) {
    throw std::runtime_error("RotatedSurfaceCode::MeasureLogicalPauliSign: missing ancilla measurement");
  }

  std::int8_t sign = RotatedMeasurementSign(latestMeasurementIt->second);
  if (pauli.first) {
    sign = static_cast<std::int8_t>(-sign);
  }
  return sign;
}

CircuitLayout RotatedSurfaceCode::BuildSyndromeMeasurementCircuit(
    const std::size_t logicalBlockId,
    const Noise& noise,
    std::size_t rounds,
    const bool registerDetectors) {
  (void)(noise);
  if (rounds == 0) {
    rounds = 1;
  }
  const auto& specs = GetStabilizerSpecs(logicalBlockId);
  CircuitLayout syndromeCircuit;
  syndromeCircuit.reserve(rounds * 8);
  for (std::size_t round = 0; round < rounds; ++round) {
    syndromeCircuit.emplace_back();
    for (const RotatedStabilizerSpec& spec : specs) {
      syndromeCircuit.back()["RZ"].push_back(spec.ancilla);
    }

    syndromeCircuit.emplace_back();
    for (const RotatedStabilizerSpec& spec : specs) {
      if (spec.pauliType == 'X') {
        syndromeCircuit.back()["H"].push_back(spec.ancilla);
      }
    }

    constexpr std::size_t rotatedSyndromeCnotCycles = 4;
    for (std::size_t scheduleIndex = 0; scheduleIndex < rotatedSyndromeCnotCycles; ++scheduleIndex) {
      syndromeCircuit.emplace_back();
      for (const RotatedStabilizerSpec& spec : specs) {
        for (std::size_t supportIndex = 0; supportIndex < spec.support.size(); ++supportIndex) {
          if (spec.scheduleOrder[supportIndex] != scheduleIndex) {
            continue;
          }
          if (spec.pauliType == 'X') {
            syndromeCircuit.back()["CNOT"].push_back(spec.ancilla);
            syndromeCircuit.back()["CNOT"].push_back(spec.support[supportIndex]);
          } else {
            syndromeCircuit.back()["CNOT"].push_back(spec.support[supportIndex]);
            syndromeCircuit.back()["CNOT"].push_back(spec.ancilla);
          }
        }
      }
    }

    syndromeCircuit.emplace_back();
    for (const RotatedStabilizerSpec& spec : specs) {
      if (spec.pauliType == 'X') {
        syndromeCircuit.back()["H"].push_back(spec.ancilla);
      }
    }

    syndromeCircuit.emplace_back();
    const std::uint64_t measurementCycleIndex = encodedLayoutStepCounter + syndromeCircuit.size() - 1;
    for (const RotatedStabilizerSpec& spec : specs) {
      syndromeCircuit.back()["MZ"].push_back(spec.ancilla);
      if (!registerDetectors) {
        continue;
      }
      RotatedMeasurementRecord record;
      record.logicalBlockId = logicalBlockId;
      record.stabilizerId = spec.stabilizerId;
      record.roundIndex = round;
      record.measurementCycleIndex = measurementCycleIndex;
      record.ancilla = spec.ancilla;
      record.predictedSign = spec.expectedSign;
      record.detectorIdentity.family = spec.pauliType == 'X' ?
          DetectorFamily::XCheck : DetectorFamily::ZCheck;
      record.detectorIdentity[spec.ancilla] = {static_cast<std::uint64_t>(record.roundIndex)};
      measurementRecords.push_back(record);
      detectors.push_back(record.detectorIdentity);
    }
  }
  encodedLayoutStepCounter += syndromeCircuit.size();
  return syndromeCircuit;
}

CircuitLayout RotatedSurfaceCode::EncodeSingleQubitGate(
    const std::string& logicalOperation,
    const std::size_t logicalBlockId) {
  if (logicalOperation == "I") {
    return {};
  }

  CircuitLayout gateCircuit(1);
  gateCircuit.back()[logicalOperation] = GetDataQubits(logicalBlockId);
  if (logicalOperation == "H" || logicalOperation == "HX" || logicalOperation == "HZ") {
    logicalFrames[logicalBlockId].representativesSwapped = !logicalFrames[logicalBlockId].representativesSwapped;
  }
  return gateCircuit;
}

RotatedPatchRouteStep RotatedSurfaceCode::BuildRouteStep(
    const std::size_t sourceBlockId,
    const std::size_t targetBlockId,
    const int logicalCycleIndex) const {
  const RotatedPatchGeometry& sourcePatch = GetPatchGeometry(sourceBlockId);
  const RotatedPatchGeometry& targetPatch = GetPatchGeometry(targetBlockId);

  RotatedPatchRouteStep routeStep;
  routeStep.logicalCycleIndex = logicalCycleIndex;
  routeStep.sourceBlockId = sourceBlockId;
  routeStep.targetBlockId = targetBlockId;
  routeStep.sourceCell = sourcePatch.latticeCell;
  routeStep.targetCell = targetPatch.latticeCell;

  const bool sourceSwapped = logicalFrames.contains(sourceBlockId) && logicalFrames.at(sourceBlockId).representativesSwapped;
  const bool targetSwapped = logicalFrames.contains(targetBlockId) && logicalFrames.at(targetBlockId).representativesSwapped;
  routeStep.rotatesDuringMove = sourceSwapped != targetSwapped;

  int currentX = sourcePatch.latticeCell.empty() ? 0 : sourcePatch.latticeCell[0];
  int currentY = sourcePatch.latticeCell.size() < 2 ? 0 : sourcePatch.latticeCell[1];
  const int targetX = targetPatch.latticeCell.empty() ? currentX : targetPatch.latticeCell[0];
  const int targetY = targetPatch.latticeCell.size() < 2 ? currentY : targetPatch.latticeCell[1];
  int codeBeat = logicalCycleIndex;

  routeStep.spaceTimePath.push_back({
      static_cast<std::uint16_t>(currentX),
      static_cast<std::uint16_t>(currentY),
      CheckedIntegerCast<std::uint16_t>(
          codeBeat,
          "RotatedSurfaceCode::BuildRouteStep route code beat")});
  while (currentX != targetX) {
    currentX += currentX < targetX ? 1 : -1;
    ++codeBeat;
    routeStep.spaceTimePath.push_back({
        static_cast<std::uint16_t>(currentX),
        static_cast<std::uint16_t>(currentY),
        CheckedIntegerCast<std::uint16_t>(
            codeBeat,
            "RotatedSurfaceCode::BuildRouteStep route code beat")});
  }
  while (currentY != targetY) {
    currentY += currentY < targetY ? 1 : -1;
    ++codeBeat;
    routeStep.spaceTimePath.push_back({
        static_cast<std::uint16_t>(currentX),
        static_cast<std::uint16_t>(currentY),
        CheckedIntegerCast<std::uint16_t>(
            codeBeat,
            "RotatedSurfaceCode::BuildRouteStep route code beat")});
  }
  return routeStep;
}

CircuitLayout RotatedSurfaceCode::EncodeTwoQubitGate(
    const std::string& logicalOperation,
    const std::size_t controlBlockId,
    const std::size_t targetBlockId) {
  if (logicalOperation == "CNOT") {
    logicalFrames[targetBlockId].representativesSwapped = logicalFrames[controlBlockId].representativesSwapped;
  }
  const std::vector<QubitCoordinates>& controlData = GetDataQubits(controlBlockId);
  const std::vector<QubitCoordinates>& targetData = GetDataQubits(targetBlockId);
  CircuitLayout gateCircuit(1);
  for (std::size_t dataIndex = 0; dataIndex < controlData.size(); ++dataIndex) {
    gateCircuit.back()[logicalOperation].push_back(controlData[dataIndex]);
    gateCircuit.back()[logicalOperation].push_back(targetData[dataIndex]);
  }
  return gateCircuit;
}

CircuitLayout RotatedSurfaceCode::EncodeReset(
    const std::string& resetOperation,
    const std::size_t logicalBlockId,
    const Noise& noise) {
  CircuitLayout resetCircuit(1);
  resetCircuit.back()[resetOperation] = GetDataQubits(logicalBlockId);
  AppendRotatedCircuitLayouts(
      resetCircuit,
      BuildSyndromeMeasurementCircuit(
          logicalBlockId,
          noise,
          GetRotatedRoundCount(noise, distance),
          true));
  return resetCircuit;
}

CircuitLayout RotatedSurfaceCode::EncodeMeasurement(
    const std::string& measurementOperation,
    const std::size_t logicalBlockId) const {
  const char axis = measurementOperation.empty() ? 'Z' : measurementOperation.back();
  CircuitLayout measurementCircuit(1);
  const PauliOperator readoutPauli = BuildLogicalPauliOperator(logicalBlockId, axis);
  for (const auto& [qubit, letter] : readoutPauli.second) {
    measurementCircuit.back()["M" + std::string(1, letter)].push_back(qubit);
  }
  return measurementCircuit;
}

std::vector<CircuitLayout> RotatedSurfaceCode::EncodeLogicalOperation(
    const std::string& logicalOperation,
    const std::vector<QubitCoordinates>& logicalOperationQubits,
    const int logicalCycleIndex,
    const Noise& noise) {
  std::vector<CircuitLayout> encodedOperationCircuits;
  std::vector<std::size_t> blockIds;
  blockIds.reserve(logicalOperationQubits.size());
  for (const QubitCoordinates& logicalQubit : logicalOperationQubits) {
    blockIds.push_back(logicalQubitID.at(logicalQubit));
  }

  if (logicalOperation.empty()) {
    return encodedOperationCircuits;
  }
  if (logicalOperation[0] == 'M') {
    for (const std::size_t blockId : blockIds) {
      encodedOperationCircuits.push_back(EncodeMeasurement(logicalOperation, blockId));
    }
    return encodedOperationCircuits;
  }
  if (logicalOperation[0] == 'R') {
    for (const std::size_t blockId : blockIds) {
      encodedOperationCircuits.push_back(EncodeReset(logicalOperation, blockId, noise));
    }
    return encodedOperationCircuits;
  }
  if (TWO_QUBIT_OPERATIONS.contains(logicalOperation)) {
    if (blockIds.size() % 2 != 0) {
      throw std::invalid_argument("RotatedSurfaceCode::EncodeLogicalOperation: two-qubit operation requires pairs");
    }
    for (std::size_t blockIndex = 0; blockIndex < blockIds.size(); blockIndex += 2) {
      routeSchedule.push_back(BuildRouteStep(
          blockIds[blockIndex],
          blockIds[blockIndex + 1],
          logicalCycleIndex));
      CircuitLayout gateCircuit = EncodeTwoQubitGate(
          logicalOperation,
          blockIds[blockIndex],
          blockIds[blockIndex + 1]);
      if (logicalCycleIndex > 0 && noise.localization().RequiresFaultTolerance()) {
        CircuitLayout controlSyndrome = BuildSyndromeMeasurementCircuit(
            blockIds[blockIndex],
            noise,
            GetRotatedRoundCount(noise, distance),
            true);
        CircuitLayout targetSyndrome = BuildSyndromeMeasurementCircuit(
            blockIds[blockIndex + 1],
            noise,
            GetRotatedRoundCount(noise, distance),
            true);
        AppendRotatedCircuitLayouts(gateCircuit, ConstructInterleavedCircuit({controlSyndrome, targetSyndrome}));
      }
      encodedOperationCircuits.push_back(std::move(gateCircuit));
    }
    return encodedOperationCircuits;
  }
  if (SINGLE_QUBIT_OPERATIONS.contains(logicalOperation)) {
    for (const std::size_t blockId : blockIds) {
      CircuitLayout gateCircuit = EncodeSingleQubitGate(logicalOperation, blockId);
      if (logicalCycleIndex > 0 && noise.localization().RequiresFaultTolerance()) {
        AppendRotatedCircuitLayouts(
            gateCircuit,
            BuildSyndromeMeasurementCircuit(
                blockId,
                noise,
                GetRotatedRoundCount(noise, distance),
                true));
      }
      encodedOperationCircuits.push_back(std::move(gateCircuit));
    }
    return encodedOperationCircuits;
  }
  throw std::invalid_argument("RotatedSurfaceCode::EncodeLogicalOperation: unsupported operation: " + logicalOperation);
}

CircuitLayout RotatedSurfaceCode::BuildLogicalReadoutCircuit(
    const QubitCoordinates& logicalQubit,
    const char axis) const {
  const std::size_t blockId = logicalQubitID.at(logicalQubit);
  CircuitLayout readoutCircuit(1);
  const PauliOperator readoutPauli = BuildLogicalPauliOperator(blockId, axis);
  for (const auto& [qubit, letter] : readoutPauli.second) {
    const std::string measurementOperation = SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE.at(letter);
    readoutCircuit.back()[measurementOperation].push_back(qubit);
  }
  return readoutCircuit;
}

void RotatedSurfaceCode::EncodeCircuit(
    Noise& noise) {
  syndromeCycleBindingComplete = false;
  measurementRecords.clear();
  detectors.clear();
  cleanDetectorBaselineByInitKey.clear();
  routeSchedule.clear();
  encodedCircuit.clear();
  encodedIdealObservableCircuits.clear();
  fidelityReadoutPaulis.clear();
  encodedLayoutStepCounter = 0;
  BuildPatches();

  std::unordered_set<QubitCoordinates> encodedQubits;
  for (const auto& [blockId, patchGeometry] : patchGeometries) {
    (void)(blockId);
    encodedQubits.insert(patchGeometry.dataQubits.begin(), patchGeometry.dataQubits.end());
    encodedQubits.insert(patchGeometry.syndromeQubits.begin(), patchGeometry.syndromeQubits.end());
  }

  int logicalCycleIndex = noisyInitalization ? 0 : 1;
  for (const InstructionCycle& logicalInstructionCycle : logicalCircuit) {
    encodedCircuit.emplace_back();
    for (const auto& [logicalOperation, logicalOperationQubits] : logicalInstructionCycle) {
      const std::vector<CircuitLayout> operationCircuits = EncodeLogicalOperation(
          logicalOperation,
          logicalOperationQubits,
          logicalCycleIndex,
          noise);
      for (const CircuitLayout& operationCircuit : operationCircuits) {
        encodedCircuit.back().push_back(operationCircuit);
        const auto operationQubits = GetQubitCoordinates(operationCircuit);
        encodedQubits.insert(operationQubits.begin(), operationQubits.end());
      }
    }
    ++logicalCycleIndex;
  }

  encodedQubitCount = encodedQubits.size();
  if (encodedQubitCount == 0) {
    const std::uint64_t qubitsPerBlock = (2ULL * distance * distance) - 1ULL;
    encodedQubitCount = logicalQubits.size() * qubitsPerBlock;
  }

  if (!noisyObservables) {
    CircuitLayout bodyLogical = logicalCircuit;
    if (noisyInitalization && !bodyLogical.empty()) {
      bodyLogical.erase(bodyLogical.begin());
    }
    const bool isIdleLogicalCircuit = std::all_of(
        bodyLogical.begin(),
        bodyLogical.end(),
        [](const InstructionCycle& instructionCycle) {
          return std::all_of(
              instructionCycle.begin(),
              instructionCycle.end(),
              [](const auto& operation) {
                return operation.first == "I";
              });
        });
    for (const auto& [initialization, observableConfigs] : circuitConfigurations) {
      for (const auto& [observable, circuitId] : observableConfigs) {
        (void)(circuitId);
        const std::pair<PauliEigenstate, PauliOperator> observableKey = {initialization, observable};
        if (encodedIdealObservableCircuits.contains(observableKey)) {
          continue;
        }

        CircuitLayout observableLayout;
        if (observable.second.empty()) {
          // Encode only the inverse unitary: no idle noise, syndrome rounds, or routing updates.
          for (const auto& cycle : ConstructInverseCircuit(bodyLogical)) {
            InstructionCycle physicalCycle;
            for (const auto& [operation, targets] : cycle) {
              if (operation == "I") continue;
              if (TWO_QUBIT_OPERATIONS.contains(operation)) {
                for (std::size_t i = 0; i < targets.size(); i += 2) {
                  const auto& control = GetDataQubits(logicalQubitID.at(targets.at(i)));
                  const auto& target = GetDataQubits(logicalQubitID.at(targets.at(i + 1)));
                  for (std::size_t q = 0; q < control.size(); ++q) {
                    physicalCycle[operation].push_back(control[q]);
                    physicalCycle[operation].push_back(target[q]);
                  }
                }
              } else {
                for (const auto& target : targets) {
                  const auto& data = GetDataQubits(logicalQubitID.at(target));
                  physicalCycle[operation].insert(physicalCycle[operation].end(), data.begin(), data.end());
                }
              }
            }
            if (!physicalCycle.empty()) observableLayout.push_back(std::move(physicalCycle));
          }
          // U followed by U^-1 restores preparation geometry. Keep the body's frame untouched.
          RotatedSurfaceCode readoutEncoder(*this);
          for (auto& [block, frame] : readoutEncoder.logicalFrames) frame = {};
          for (const QubitCoordinates& logicalQubit : logicalQubits) {
            char axis = 'Z';
            const auto initIt = initialization.find(logicalQubit);
            if (initIt != initialization.end()) {
              axis = initIt->second.first;
            }
            fidelityReadoutPaulis[initialization][logicalQubit] =
                readoutEncoder.BuildLogicalPauliOperator(logicalQubitID.at(logicalQubit), axis);
            AppendRotatedCircuitLayouts(observableLayout, readoutEncoder.BuildLogicalReadoutCircuit(logicalQubit, axis));
          }
        } else if (isIdleLogicalCircuit) {
          for (const QubitCoordinates& logicalQubit : logicalQubits) {
            AppendRotatedCircuitLayouts(
                observableLayout,
                BuildSyndromeMeasurementCircuit(
                    logicalQubitID.at(logicalQubit),
                    noise,
                    1,
                    false));
          }
        }
        encodedIdealObservableCircuits.emplace(observableKey, std::vector<std::vector<CircuitLayout>>{{observableLayout}});
      }
    }
  }
}

EncodingRunResult RotatedSurfaceCode::Run(
    Noise& noise,
    Decoding& decoding,
    const std::string& simulatorIdentifier) {
  const Noise* previousActiveDecodeNoise = activeDecodeNoise;
  activeDecodeNoise = &noise;
  try {
    auto results = ErrorCorrectionCodeBase::Run(noise, decoding, simulatorIdentifier);
    activeDecodeNoise = previousActiveDecodeNoise;
    return results;
  } catch (...) {
    activeDecodeNoise = previousActiveDecodeNoise;
    throw;
  }
}

CircuitExecutionTrace RotatedSurfaceCode::TraceFaultConfiguration(
    const std::string& circuitConfig,
    const SampledFaultConfiguration& faults,
    Noise& noise,
    Decoding& decoding,
    const std::string& simulatorIdentifier,
    std::optional<std::uint64_t> seed) {
  const Noise* previousActiveDecodeNoise = activeDecodeNoise;
  activeDecodeNoise = &noise;
  try {
    auto trace = ErrorCorrectionCodeBase::TraceFaultConfiguration(circuitConfig, faults, noise, decoding, simulatorIdentifier, seed);
    activeDecodeNoise = previousActiveDecodeNoise;
    return trace;
  } catch (...) {
    activeDecodeNoise = previousActiveDecodeNoise;
    throw;
  }
}

CircuitDiagramDescription RotatedSurfaceCode::DescribeCircuit(
    const std::string& circuitConfig,
    Noise& noise,
    const std::string& simulatorIdentifier) const {
  auto description = EncodingBase::DescribeCircuit(circuitConfig, noise, simulatorIdentifier);
  for (const auto& qubit : description.wires) {
    if (qubit.size() != 4) {
      continue;
    }
    const double scale = qubit[3] == 0 ? 1.0 : 0.5;
    double x = qubit[0] * scale, y = qubit[1] * scale;
    if (qubit[3] != 0) {
      // Boundary identifiers use unsigned edge coordinates; display the checks outside the patch.
      if (x == 0) x -= 0.5;
      else if (x == distance - 1) x += 0.5;
      if (y == 0) y -= 0.5;
      else if (y == distance - 1) y += 0.5;
    }
    description.positions[qubit] = {x + qubit[2] * (distance + 2.0), y};
    if (qubit[3] == 0) {
      description.recoveryWires.push_back(qubit);
    }
  }
  for (const auto& [block, specs] : stabilizerSpecsByBlock) {
    (void)block;
    for (const auto& spec : specs) {
      CircuitTopologyRegion region{spec.support, {spec.ancilla}, spec.pauliType};
      // Scheduling order is not polygon order; sort around the true support centroid.
      std::pair<double,double> center{};
      for (const auto& q : region.boundary) {
        const auto xy = description.positions.at(q);
        center.first += xy.first/region.boundary.size();
        center.second += xy.second/region.boundary.size();
      }
      std::sort(region.boundary.begin(),region.boundary.end(),[&](const auto& a,const auto& b) {
        const auto p=description.positions.at(a), q=description.positions.at(b);
        return std::atan2(p.second-center.second,p.first-center.first) < std::atan2(q.second-center.second,q.first-center.first);
      });
      description.topologyRegions.push_back(std::move(region));
    }
  }
  return description;
}

Simulator RotatedSurfaceCode::EncodeState(
    const PauliEigenstate& initializationState,
    Noise& noise,
    const std::string& simulatorIdentifier) {
  BuildPatches();
  const std::uint64_t qubitsPerBlock = (2ULL * distance * distance) - 1ULL;
  const std::uint64_t numEncodedQubits = std::max(
      encodedQubitCount,
      logicalQubits.size() * qubitsPerBlock);
  Simulator encodedState(
      simulatorIdentifier,
      numEncodedQubits,
      std::mt19937(RotatedInitializationSeed(initializationState, distance)));
  if (preparationRecord) {
    encodedState().SetExecutionRecord(preparationRecord);
  }
  encodedState().BeginConditionedMeasurements(
      std::vector<std::int8_t>(2 * numEncodedQubits, 1));
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    char axis = 'Z';
    bool plusEigen = true;
    const auto initIt = initializationState.find(logicalQubit);
    if (initIt != initializationState.end()) {
      axis = initIt->second.first;
      plusEigen = initIt->second.second;
    }
    const char resetAxis = axis == 'Y' ? 'Z' : axis;
    const bool resetPlusEigen = axis == 'Y' ? true : plusEigen;
    const std::string label =
        (resetPlusEigen ? std::string("+") : std::string("-")) + std::string(1, resetAxis);
    const std::string resetOperation = INITIALIZATION_OPERATIONS.at(label);
    const std::size_t blockId = logicalQubitID.at(logicalQubit);
    CircuitLayout resetCircuit(1);
    resetCircuit.back()[resetOperation] = GetDataQubits(blockId);
    encodedState().Evolve(resetCircuit);
    CircuitLayout idealProjectionRound = BuildSyndromeMeasurementCircuit(
        blockId,
        noise,
        1,
        false);
    encodedState().Evolve(idealProjectionRound);
    const std::int8_t expectedSign = plusEigen ? static_cast<std::int8_t>(1) : static_cast<std::int8_t>(-1);
    const PauliOperator logicalPauli = BuildLogicalPauliOperator(blockId, axis);
    if (axis == 'Y') {
      const std::int8_t measuredSign = MeasureLogicalPauliSign(encodedState, blockId, logicalPauli);
      if (measuredSign != expectedSign) {
        ApplyLogicalPauliOperation(encodedState, blockId, 'X');
      }
      continue;
    }
    const double preparedSign = encodedState().PeekPauliExpectation(logicalPauli);
    constexpr double deterministicTolerance = 1e-6;
    if (std::abs(preparedSign) >= 1.0 - deterministicTolerance &&
        (preparedSign > 0.0 ? 1 : -1) != expectedSign) {
      const char correctionAxis = axis == 'X' ? 'Z' : 'X';
      ApplyLogicalPauliOperation(encodedState, blockId, correctionAxis);
    }
  }
  (void)encodedState().EndConditionedMeasurements();
  AdvanceRotatedSimulatorCycleIndexPastMeasurements(encodedState);
  return encodedState;
}

void RotatedSurfaceCode::EnsureSyndromeMeasurementCyclesBound(
    const Simulator& state,
    const PauliEigenstate* referenceInitialization) const {
  const auto& measurementRegister = state().GetMeasurementRegister();
  std::unordered_map<QubitCoordinates, std::vector<std::uint64_t>> cyclesByAncilla;
  for (const auto& [cycleIndex, measurementRound] : measurementRegister) {
    for (const auto& [measuredQubit, sign] : measurementRound) {
      (void)(sign);
      cyclesByAncilla[measuredQubit].push_back(cycleIndex);
    }
  }
  for (auto& [ancilla, cycles] : cyclesByAncilla) {
    (void)(ancilla);
    std::sort(cycles.begin(), cycles.end());
  }

  RotatedSurfaceCode* mutableThis = const_cast<RotatedSurfaceCode*>(this);
  std::unordered_map<QubitCoordinates, std::size_t> recordCountByAncilla;
  for (const RotatedMeasurementRecord& record : measurementRecords) {
    ++recordCountByAncilla[record.ancilla];
  }

  std::unordered_map<QubitCoordinates, std::size_t> initializationCycleCountByAncilla;
  if (!noisyInitalization && referenceInitialization != nullptr) {
    const auto* idealState = GetDetectorReferenceState(*referenceInitialization);
    if (idealState != nullptr) {
      for (const auto& [cycleIndex, measurementRound] :
           (*idealState)().GetMeasurementRegister()) {
        (void)(cycleIndex);
        for (const auto& [measuredQubit, sign] : measurementRound) {
          (void)(sign);
          if (cyclesByAncilla.contains(measuredQubit)) {
            ++initializationCycleCountByAncilla[measuredQubit];
          }
        }
      }
    }
  }

  std::unordered_map<QubitCoordinates, std::size_t> nextCycleByAncilla;
  if (!syndromeCycleBindingComplete) {
    mutableThis->detectors.clear();
  }
  std::unordered_map<std::string, std::size_t> maxRoundByStabilizer;
  for (const RotatedMeasurementRecord& record : measurementRecords) {
    const std::string recordKey =
        std::to_string(record.logicalBlockId) + ":" + std::to_string(record.stabilizerId);
    maxRoundByStabilizer[recordKey] =
        std::max(maxRoundByStabilizer[recordKey], record.roundIndex);
  }
  for (RotatedMeasurementRecord& record : mutableThis->measurementRecords) {
    const auto cyclesIt = cyclesByAncilla.find(record.ancilla);
    if (cyclesIt == cyclesByAncilla.end() || cyclesIt->second.empty()) {
      if (!syndromeCycleBindingComplete) {
        record.detectorIdentity.clear();
      }
      continue;
    }
    const std::vector<std::uint64_t>& cycles = cyclesIt->second;
    const std::size_t recordCount = recordCountByAncilla[record.ancilla];
    const std::size_t preBodyCycleCount = referenceInitialization != nullptr ?
        initializationCycleCountByAncilla[record.ancilla] :
        (cycles.size() > recordCount ? cycles.size() - recordCount : 0);
    std::size_t& nextCycleIndex = nextCycleByAncilla[record.ancilla];
    const std::size_t cycleIndex = preBodyCycleCount + nextCycleIndex;
    if (cycleIndex < cycles.size()) {
      record.simulatorMeasurementCycle = cycles[cycleIndex];
      record.hasReferenceSimulatorMeasurementCycle = cycleIndex > 0;
      if (record.hasReferenceSimulatorMeasurementCycle) {
        record.referenceSimulatorMeasurementCycle = cycles[cycleIndex - 1];
      }
      if (!syndromeCycleBindingComplete) {
        record.detectorIdentity.clear();
        record.detectorIdentity[record.ancilla] = {static_cast<std::uint64_t>(record.roundIndex)};
        mutableThis->detectors.push_back(record.detectorIdentity);
      }
      ++nextCycleIndex;
    } else if (!syndromeCycleBindingComplete) {
      record.detectorIdentity.clear();
    }
  }
  if (!syndromeCycleBindingComplete) {
    for (const RotatedMeasurementRecord& record : measurementRecords) {
      const std::string recordKey =
          std::to_string(record.logicalBlockId) + ":" + std::to_string(record.stabilizerId);
      const auto maxRoundIt = maxRoundByStabilizer.find(recordKey);
      if (maxRoundIt == maxRoundByStabilizer.end() || record.roundIndex != maxRoundIt->second) {
        continue;
      }
      Detector terminalDetector;
      terminalDetector.family = record.detectorIdentity.family;
      terminalDetector[record.ancilla] = {static_cast<std::uint64_t>(record.roundIndex + 1)};
      mutableThis->detectors.push_back(std::move(terminalDetector));
    }
  }
  mutableThis->syndromeCycleBindingComplete = true;
}

std::int8_t RotatedSurfaceCode::ReadSyndromeSign(
    const Simulator& state,
    const RotatedMeasurementRecord& record) const {
  const auto& measurementRegister = state().GetMeasurementRegister();
  const auto cycleIt = measurementRegister.find(record.simulatorMeasurementCycle);
  if (cycleIt == measurementRegister.end()) {
    return record.predictedSign;
  }
  const auto outcomeIt = cycleIt->second.find(record.ancilla);
  if (outcomeIt == cycleIt->second.end()) {
    return record.predictedSign;
  }
  return RotatedMeasurementSign(outcomeIt->second);
}

std::int8_t RotatedSurfaceCode::ReadTerminalSyndromeSign(
    const Simulator& state,
    const RotatedStabilizerSpec& spec) const {
  PauliOperator stabilizer{false, {}};
  for (const QubitCoordinates& dataQubit : spec.support) {
    stabilizer.second[dataQubit] = spec.pauliType;
  }
  const double expectation = state().PeekPauliExpectation(stabilizer);
  return expectation < 0.0 ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1);
}

std::vector<Detector> RotatedSurfaceCode::ExtractDetectorFlips(
    const Simulator& state) const {
  return ExtractDetectorFlipsForInitialization(state, nullptr);
}

void RotatedSurfaceCode::CompleteCircuitTrace(
    CircuitExecutionTrace& trace) const {
  for (auto& [decoder, diagnostic] : trace.decoders) {
    (void)decoder;
    diagnostic.executionCycles.resize(diagnostic.detectors.size());
    for (std::size_t row = 0; row < diagnostic.detectors.size(); ++row) {
      const auto& detector = diagnostic.detectors[row];
      for (const auto& record : measurementRecords) {
        if (record.detectorIdentity == detector) {
          diagnostic.executionCycles[row] = record.simulatorMeasurementCycle;
        }
      }
      if (diagnostic.executionCycles[row]) {
        continue;
      }
      std::set<QubitCoordinates> terminalAncillas;
      for (auto record = measurementRecords.rbegin(); record != measurementRecords.rend(); ++record) {
        if (!terminalAncillas.insert(record->ancilla).second) {
          continue;
        }
        Detector terminal;
        terminal.family = record->detectorIdentity.family;
        terminal[record->ancilla] = {record->roundIndex + 1};
        if (terminal == detector) {
          diagnostic.executionCycles[row] = trace.execution.endCycle;
        }
      }
    }
  }
}

std::vector<Detector> RotatedSurfaceCode::ExtractDetectorFlipsForInitialization(
    const Simulator& state,
    const PauliEigenstate* referenceInitialization) const {
  EnsureSyndromeMeasurementCyclesBound(state, referenceInitialization);
  std::vector<Detector> flippedDetectors;
  std::unordered_map<std::string, std::int8_t> previousSyndromeSigns;
  std::unordered_map<std::string, const RotatedMeasurementRecord*> lastRecordByStabilizer;
  for (const RotatedMeasurementRecord& record : measurementRecords) {
    if (record.detectorIdentity.empty()) {
      continue;
    }
    const std::int8_t measuredSign = ReadSyndromeSign(state, record);
    const std::string recordKey =
        std::to_string(record.logicalBlockId) + ":" + std::to_string(record.stabilizerId);
    const auto previousIt = previousSyndromeSigns.find(recordKey);
    std::int8_t referenceSign = record.predictedSign;
    if (previousIt != previousSyndromeSigns.end()) {
      referenceSign = previousIt->second;
    } else if (record.hasReferenceSimulatorMeasurementCycle) {
      RotatedMeasurementRecord referenceRecord = record;
      referenceRecord.simulatorMeasurementCycle = record.referenceSimulatorMeasurementCycle;
      referenceSign = ReadSyndromeSign(state, referenceRecord);
    }
    if (measuredSign != referenceSign) {
      flippedDetectors.push_back(record.detectorIdentity);
    }
    previousSyndromeSigns[recordKey] = measuredSign;
    lastRecordByStabilizer[recordKey] = &record;
  }
  for (const auto& [recordKey, record] : lastRecordByStabilizer) {
    const auto specsIt = stabilizerSpecsByBlock.find(record->logicalBlockId);
    if (specsIt == stabilizerSpecsByBlock.end()) {
      continue;
    }
    const auto& specs = specsIt->second;
    if (record->stabilizerId >= specs.size()) {
      continue;
    }
    const std::int8_t terminalSign =
        ReadTerminalSyndromeSign(state, specs[record->stabilizerId]);
    const auto previousIt = previousSyndromeSigns.find(recordKey);
    const std::int8_t referenceSign =
        previousIt != previousSyndromeSigns.end() ? previousIt->second : record->predictedSign;
    if (terminalSign != referenceSign) {
      Detector terminalDetector;
      terminalDetector.family = record->detectorIdentity.family;
      terminalDetector[record->ancilla] = {static_cast<std::uint64_t>(record->roundIndex + 1)};
      flippedDetectors.push_back(std::move(terminalDetector));
    }
  }
  return flippedDetectors;
}

std::vector<Detector> RotatedSurfaceCode::CleanDetectorBaseline(
    const PauliEigenstate& referenceInitialization) const {
  const std::string baselineKey = BuildInitializationCacheKey(referenceInitialization);
  const auto cachedBaselineIt = cleanDetectorBaselineByInitKey.find(baselineKey);
  if (cachedBaselineIt != cleanDetectorBaselineByInitKey.end()) {
    return cachedBaselineIt->second;
  }

  const auto* referenceState = GetDetectorReferenceState(referenceInitialization);
  if (referenceState == nullptr) {
    cleanDetectorBaselineByInitKey[baselineKey] = {};
    return {};
  }

  Simulator cleanState(*referenceState);
  const auto& priorMeasurements = cleanState().GetMeasurementRegister();
  if (!priorMeasurements.empty()) {
    cleanState().SetCycleIndex(priorMeasurements.rbegin()->first + 1);
  }

  std::size_t endingCycleIndex = encodedCircuit.size();
  if (noisyObservables && endingCycleIndex > 0) {
    --endingCycleIndex;
  }
  for (std::size_t cycle = 0; cycle < endingCycleIndex; ++cycle) {
    cleanState().Evolve(encodedCircuit[cycle]);
  }

  std::vector<Detector> baseline =
      ExtractDetectorFlipsForInitialization(cleanState, &referenceInitialization);
  cleanDetectorBaselineByInitKey[baselineKey] = baseline;
  return baseline;
}

std::vector<Detector> RotatedSurfaceCode::ExtractDecoderDetectorFlips(
    const Simulator& state,
    const PauliEigenstate& referenceInitialization) const {
  const std::vector<Detector> rawDefects =
      ExtractDetectorFlipsForInitialization(state, &referenceInitialization);
  const std::vector<Detector> cleanBaseline = CleanDetectorBaseline(referenceInitialization);
  return SymmetricDifferenceRotatedDetectors(rawDefects, cleanBaseline);
}

PauliOperator RotatedSurfaceCode::EncodeObservable(
    const PauliOperator& observable) const {
  PauliOperator jointPauli{false, {}};
  for (const auto& [logicalQubit, letter] : observable.second) {
    const std::size_t blockId = logicalQubitID.at(logicalQubit);
    const auto readout = activeFaultOutcomeReadout != nullptr && activeFaultOutcomeReadout->second.second.empty()
        ? fidelityReadoutPaulis.find(activeFaultOutcomeReadout->first) : fidelityReadoutPaulis.end();
    jointPauli = MultiplyPauliOperators(jointPauli, readout != fidelityReadoutPaulis.end()
        ? readout->second.at(logicalQubit) : BuildLogicalPauliOperator(blockId, letter));
  }
  return jointPauli;
}

std::int8_t RotatedSurfaceCode::ReadLogicalSign(
    const Simulator& state,
    const QubitCoordinates& logicalQubit,
    const char axis,
    const PauliOperator* readout) const {
  const auto& measurementRegister = state().GetMeasurementRegister();
  if (measurementRegister.empty()) {
    throw std::runtime_error("RotatedSurfaceCode::ReadLogicalSign: measurement register is empty");
  }
  const std::size_t blockId = logicalQubitID.at(logicalQubit);
  const PauliOperator logicalPauli = readout ? *readout : BuildLogicalPauliOperator(blockId, axis);
  std::vector<QubitCoordinates> representative;
  representative.reserve(logicalPauli.second.size());
  for (const auto& [qubit, letter] : logicalPauli.second) {
    (void)(letter);
    representative.push_back(qubit);
  }
  for (auto roundIt = measurementRegister.rbegin(); roundIt != measurementRegister.rend(); ++roundIt) {
    if (RotatedRoundContainsSupport(roundIt->second, representative)) {
      std::int8_t logicalSign = ProductRotatedMeasurementSigns(roundIt->second, representative);
      if (logicalPauli.first) {
        logicalSign = static_cast<std::int8_t>(-logicalSign);
      }
      return logicalSign;
    }
  }
  const double expectation = (logicalPauli.first ? -1.0 : 1.0) * state().PeekPauliExpectation(logicalPauli);
  constexpr double deterministicTolerance = 1e-6;
  if (expectation >= 1.0 - deterministicTolerance) {
    return 1;
  }
  if (expectation <= -1.0 + deterministicTolerance) {
    return -1;
  }
  throw std::runtime_error("RotatedSurfaceCode::ReadLogicalSign: missing terminal readout for a nondeterministic logical Pauli");
}

char RotatedSurfaceCode::ResolveReadoutAxis(
    const PauliEigenstate& initialization,
    const QubitCoordinates& logicalQubit,
    const PauliOperator& observable) const {
  if (!observable.second.empty()) {
    const auto letterIt = observable.second.find(logicalQubit);
    if (letterIt != observable.second.end()) {
      return letterIt->second;
    }
  }
  const auto prepared = initialization.find(logicalQubit);
  return prepared == initialization.end() ? 'Z' : prepared->second.first;
}

std::unordered_map<QubitCoordinates, std::vector<char>> RotatedSurfaceCode::ExtractObservableFlips(
    const Simulator& state,
    const PauliEigenstate& referenceInitialization) const {
  std::unordered_map<QubitCoordinates, std::vector<char>> observableFlips;
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    char axis = 'Z';
    const auto initIt = referenceInitialization.find(logicalQubit);
    if (initIt != referenceInitialization.end()) {
      axis = initIt->second.first;
    }
    const auto representative = EncodeObservable({false, {{logicalQubit, axis}}});
    const std::int8_t measuredSign = ReadLogicalSign(state, logicalQubit, axis, &representative);
    const std::int8_t expectedSign = RotatedExpectedSign(referenceInitialization, logicalQubit);
    if (measuredSign != expectedSign) {
      observableFlips[logicalQubit] = RotatedCorrectionLettersForAxis(axis);
    }
  }
  return observableFlips;
}

std::unordered_map<QubitCoordinates, std::vector<char>> RotatedSurfaceCode::Decode(
    const std::vector<Detector>& defects,
    const Simulator& state) const {
  (void)(state);
  std::unordered_map<QubitCoordinates, std::vector<char>> logicalFlips;
  if (defects.empty()) {
    return logicalFlips;
  }
  return logicalFlips;
}

void RotatedSurfaceCode::ApplyLogicalCorrections(
    std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::int8_t>>& registers,
    const std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::vector<char>>>& decodedFlipsByDecoder,
    const PauliOperator& observable,
    const PauliEigenstate& initialization) const {
  for (const auto& [decoderIdentifier, decodedFlips] : decodedFlipsByDecoder) {
    auto registerIt = registers.find(decoderIdentifier);
    if (registerIt == registers.end()) {
      continue;
    }
    for (const auto& [logicalQubit, pauliLetters] : decodedFlips) {
      const char observableAxis = ResolveReadoutAxis(initialization, logicalQubit, observable);
      for (const char pauliLetter : pauliLetters) {
        const bool anticommutes =
            (observableAxis == 'X' && pauliLetter == 'Z') ||
            (observableAxis == 'Z' && pauliLetter == 'X') ||
            (observableAxis == 'Y' && (pauliLetter == 'X' || pauliLetter == 'Z'));
        if (anticommutes && registerIt->second.contains(logicalQubit)) {
          registerIt->second[logicalQubit] = static_cast<std::int8_t>(-registerIt->second[logicalQubit]);
        }
      }
    }
  }
}

std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::int8_t>> RotatedSurfaceCode::DecodeLogicalRegisters(
    Decoding& decoding,
    const Simulator& state,
    const PauliOperator& observable,
    const PauliEigenstate& initialization) {
  const std::vector<Detector> defects = ExtractDetectorFlips(state);

  std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::vector<char>>> decodedFlipsByDecoder;
  decodedFlipsByDecoder[NATIVE_DECODER_IDENTIFIER] = Decode(defects, state);
  decoding.RecordNativeDiagnostic(defects, decodedFlipsByDecoder.at(NATIVE_DECODER_IDENTIFIER));
  for (const auto& [decoderIdentifier, correctionFlips] :
       DecodeReadoutContext(decoding, defects, initialization, observable)) {
    decodedFlipsByDecoder[decoderIdentifier] = correctionFlips;
  }

  std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::int8_t>> registers;
  for (const auto& [decoderIdentifier, decodedFlips] : decodedFlipsByDecoder) {
    (void)(decodedFlips);
    for (const QubitCoordinates& logicalQubit : logicalQubits) {
      if (!observable.second.empty() && !observable.second.contains(logicalQubit)) continue;
      const char axis = ResolveReadoutAxis(initialization, logicalQubit, observable);
      const auto readout = fidelityReadoutPaulis.find(initialization);
      const PauliOperator* representative = observable.second.empty() && readout != fidelityReadoutPaulis.end()
          ? &readout->second.at(logicalQubit) : nullptr;
      registers[decoderIdentifier][logicalQubit] = ReadLogicalSign(state, logicalQubit, axis, representative);
    }
  }
  ApplyLogicalCorrections(registers, decodedFlipsByDecoder, observable, initialization);
  return registers;
}

std::unordered_map<std::string, double> RotatedSurfaceCode::DecodeObservableExpectations(
    Decoding& decoding,
    const Simulator& state,
    const PauliEigenstate& initialization,
    const PauliOperator& observable) {
  // Ideal readout is performed on a copy so decoding cannot change the simulated noisy state.
  // For idle memory, the ideal observable circuit contributes the terminal syndrome round before
  // detector extraction; the logical Pauli expectation is then corrected only in the Pauli frame.
  Simulator workState(state);
  const auto& observableMeasurmentCircuits =
      encodedIdealObservableCircuits.at({initialization, observable});
  for (const auto& observableMeasurmentCircuit : observableMeasurmentCircuits) {
    workState().Evolve(observableMeasurmentCircuit);
  }

  const std::vector<Detector> defects =
      ExtractDecoderDetectorFlips(workState, initialization);

  std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::vector<char>>> decodedFlipsByDecoder;
  decodedFlipsByDecoder[NATIVE_DECODER_IDENTIFIER] = Decode(defects, state);
  decoding.RecordNativeDiagnostic(defects, decodedFlipsByDecoder.at(NATIVE_DECODER_IDENTIFIER));
  const std::string decoderCircuitIdentifier = FindDecoderCircuitIdentifier(initialization, observable);
  if (activeDecodeNoise != nullptr && !decoderCircuitIdentifier.empty()) {
    for (const auto& [decoderIdentifier, correctionFlips] :
        decoding.DecodeWithContext(*this, *activeDecodeNoise, decoderCircuitIdentifier, defects)) {
      decodedFlipsByDecoder[decoderIdentifier] = correctionFlips;
    }
  } else {
    for (const auto& [decoderIdentifier, correctionFlips] : decoding.Decode(defects)) {
      decodedFlipsByDecoder[decoderIdentifier] = correctionFlips;
    }
  }

  const double pauliExpectation =
      workState().PeekPauliExpectation(EncodeObservable(observable));
  std::unordered_map<std::string, double> expectationsByDecoder;
  for (const auto& [decoderIdentifier, decodedFlips] : decodedFlipsByDecoder) {
    double correctedExpectation = pauliExpectation;
    for (const auto& [logicalQubit, pauliLetters] : decodedFlips) {
      const auto observableIt = observable.second.find(logicalQubit);
      if (observableIt == observable.second.end()) {
        continue;
      }
      const char observableAxis = observableIt->second;
      for (const char pauliLetter : pauliLetters) {
        const bool anticommutes =
            (observableAxis == 'X' && pauliLetter == 'Z') ||
            (observableAxis == 'Z' && pauliLetter == 'X') ||
            (observableAxis == 'Y' && (pauliLetter == 'X' || pauliLetter == 'Z'));
        if (anticommutes) {
          correctedExpectation = -correctedExpectation;
        }
      }
    }
    expectationsByDecoder[decoderIdentifier] = correctedExpectation;
  }
  return expectationsByDecoder;
}

std::vector<FaultEvent> RotatedSurfaceCode::CombineMemoryProbeOutcomes(
    const std::vector<FaultEvent>& primaryFaults,
    const std::vector<FaultEvent>& xFaults,
    const std::vector<FaultEvent>& zFaults,
    const PauliEigenstate& primaryInitialization) {
  const auto IsBoundary = [](const FaultEvent& event) {
    return !event.outcomes.empty() && std::all_of(event.outcomes.begin(), event.outcomes.end(), [](const FaultOutcome& outcome) {
      return outcome.probability > 0.0 && outcome.probability <= 1e-12 &&
          outcome.detectors.size() == 1 && outcome.observables.empty();
    });
  };
  const auto EventKey = [](const FaultEvent& event) {
    return FaultOutcomeLocationKey(event.circuitLocation) + "|" + event.faultOperationType;
  };
  const auto DetectorPattern = [](const FaultOutcome& outcome) {
    std::set<std::string> pattern;
    for (const auto& detector : outcome.detectors) {
      const auto [it, inserted] = pattern.insert(FaultOutcomeDetectorKey(detector));
      if (!inserted) pattern.erase(it);
    }
    return pattern;
  };
  const auto LogicalParity = [](const FaultOutcome& outcome, const PauliEigenstate& initialization, const char defaultAxis) {
    std::set<QubitCoordinates> flipped;
    for (const auto& [qubit, corrections] : outcome.observables) {
      const auto prepared = initialization.find(qubit);
      const char axis = prepared == initialization.end() ? defaultAxis : prepared->second.first;
      if (axis != 'X' && axis != 'Y' && axis != 'Z') {
        throw std::runtime_error("CombineMemoryProbeOutcomes: invalid logical preparation axis.");
      }
      bool parity = false;
      for (const char correction : corrections) {
        if (correction != 'X' && correction != 'Z') {
          throw std::runtime_error("CombineMemoryProbeOutcomes: invalid logical correction component.");
        }
        parity ^= correction != axis;
      }
      if (parity) flipped.insert(qubit);
    }
    return flipped;
  };
  const auto IndexEvents = [&](const std::vector<FaultEvent>& events) {
    std::map<std::string, const FaultEvent*> indexed;
    for (const auto& event : events) {
      if (!IsBoundary(event) && !indexed.emplace(EventKey(event), &event).second) {
        throw std::runtime_error("CombineMemoryProbeOutcomes: duplicate physical fault.");
      }
    }
    return indexed;
  };
  const auto GroupOutcomes = [&](const FaultEvent& event, const PauliEigenstate& initialization, const char defaultAxis) {
    std::map<std::set<std::string>, std::pair<double, std::set<QubitCoordinates>>> groups;
    double total = 0.0;
    for (const auto& outcome : event.outcomes) {
      const double probability = outcome.probability;
      const bool finite = (std::bit_cast<std::uint64_t>(probability) & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
      if (!finite || probability < 0.0 || probability > 1.0) {
        throw std::runtime_error("CombineMemoryProbeOutcomes: invalid probability for " + EventKey(event));
      }
      if (probability == 0.0) continue;
      const auto parity = LogicalParity(outcome, initialization, defaultAxis);
      auto [it, inserted] = groups.try_emplace(DetectorPattern(outcome), std::make_pair(0.0, parity));
      if (!inserted && it->second.second != parity) {
        throw std::runtime_error("CombineMemoryProbeOutcomes: ambiguous logical parity at fixed detector pattern for " + EventKey(event));
      }
      it->second.first += probability;
      total += probability;
    }
    if (std::abs(total - 1.0) > 1e-12) {
      throw std::runtime_error("CombineMemoryProbeOutcomes: unnormalized fault distribution for " + EventKey(event));
    }
    return groups;
  };

  const auto primaryEvents = IndexEvents(primaryFaults);
  const auto xEvents = IndexEvents(xFaults);
  const auto zEvents = IndexEvents(zFaults);
  if (primaryEvents.size() != xEvents.size() || primaryEvents.size() != zEvents.size()) {
    throw std::runtime_error("CombineMemoryProbeOutcomes: different physical-fault counts.");
  }
  auto combined = primaryFaults;
  for (auto& event : combined) {
    if (IsBoundary(event)) continue;
    const auto key = EventKey(event);
    const auto xEvent = xEvents.find(key);
    const auto zEvent = zEvents.find(key);
    if (xEvent == xEvents.end() || zEvent == zEvents.end()) {
      throw std::runtime_error("CombineMemoryProbeOutcomes: missing physical fault " + key);
    }
    const auto primaryGroups = GroupOutcomes(event, primaryInitialization, 'Z');
    const auto xGroups = GroupOutcomes(*xEvent->second, {}, 'X');
    const auto zGroups = GroupOutcomes(*zEvent->second, {}, 'Z');
    if (primaryGroups.size() != xGroups.size() || primaryGroups.size() != zGroups.size()) {
      throw std::runtime_error("CombineMemoryProbeOutcomes: different detector patterns for " + key);
    }
    for (auto& outcome : event.outcomes) {
      if (outcome.probability == 0.0) continue;
      const auto pattern = DetectorPattern(outcome);
      const auto x = xGroups.find(pattern);
      const auto z = zGroups.find(pattern);
      if (x == xGroups.end() || z == zGroups.end()) {
        throw std::runtime_error("CombineMemoryProbeOutcomes: missing detector pattern for " + key);
      }
      const auto& [probability, measuredParity] = primaryGroups.at(pattern);
      if (std::abs(probability - x->second.first) > 1e-12 || std::abs(probability - z->second.first) > 1e-12) {
        throw std::runtime_error("CombineMemoryProbeOutcomes: incompatible detector probabilities for " + key);
      }
      outcome.observables.clear();
      for (const auto& qubit : x->second.second) outcome.observables[qubit].push_back('Z');
      for (const auto& qubit : z->second.second) outcome.observables[qubit].push_back('X');
      if (LogicalParity(outcome, primaryInitialization, 'Z') != measuredParity) {
        throw std::runtime_error("CombineMemoryProbeOutcomes: reconstructed logical parity disagrees with the primary probe for " + key);
      }
    }
  }
  return combined;
}

const std::vector<FaultEvent>& RotatedSurfaceCode::GetFaultOutcomes(
    const Noise& noise,
    const std::string& circuitIdentifier) const {
  const auto contexts = ResolveFaultOutcomeCacheContexts(*this, circuitIdentifier);
  if (contexts.empty()) {
    return ErrorCorrectionCodeBase::GetFaultOutcomes(noise, circuitIdentifier);
  }

  if (!noisyInitalization && !noisyObservables &&
      BuildDecodingCircuitCacheKey(circuitIdentifier) == "Memory") {
    // Ideal memory readout supplies one physical syndrome trajectory but two independent logical
    // probes. The primary context provides detector effects; +X/X and the default +Z/Z context
    // determine the Z and X logical-frame components conditional on the full detector pattern.
    // Probe-local branch indices cannot identify the same outcome across readout bases.
    // An empty PauliEigenstate is the encoding convention for
    // the default +Z logical initialization.
    PauliEigenstate xInitialization;
    PauliEigenstate zInitialization;
    PauliOperator xObservable{false, {}};
    PauliOperator zObservable{false, {}};
    for (const QubitCoordinates& logicalQubit : logicalQubits) {
      xInitialization[logicalQubit] = {'X', true};
      xObservable.second[logicalQubit] = 'X';
      zObservable.second[logicalQubit] = 'Z';
    }

    const auto& [primaryInitialization, primaryObservable, configuredCircuitIdentifier] =
        contexts.front();
    EnsureDecoderTrainingInitialization(noise, primaryInitialization);
    EnsureDecoderTrainingInitialization(noise, xInitialization);
    EnsureDecoderTrainingInitialization(noise, zInitialization);
    const auto primaryObservableCircuitsIt =
        encodedIdealObservableCircuits.find({primaryInitialization, primaryObservable});
    if (primaryObservableCircuitsIt == encodedIdealObservableCircuits.end()) {
      throw std::runtime_error(
          "RotatedSurfaceCode::GetFaultOutcomes: missing ideal memory observable circuit.");
    }
    const auto primaryObservableCircuits = primaryObservableCircuitsIt->second;
    auto* mutableThis = const_cast<RotatedSurfaceCode*>(this);
    mutableThis->encodedIdealObservableCircuits.try_emplace(
        std::make_pair(xInitialization, xObservable),
        primaryObservableCircuits);
    mutableThis->encodedIdealObservableCircuits.try_emplace(
        std::make_pair(zInitialization, zObservable),
        primaryObservableCircuits);
    const std::vector<FaultEvent> primaryFaultOutcomes = GetFaultOutcomesForContext(
        noise,
        configuredCircuitIdentifier,
        primaryInitialization,
        primaryObservable);
    const std::vector<FaultEvent> xFaultOutcomes = GetFaultOutcomesForContext(
        noise,
        configuredCircuitIdentifier,
        xInitialization,
        xObservable);
    const std::vector<FaultEvent> zFaultOutcomes = GetFaultOutcomesForContext(
        noise,
        configuredCircuitIdentifier,
        zInitialization,
        zObservable);

    faultOutcomes = CombineMemoryProbeOutcomes(
        primaryFaultOutcomes, xFaultOutcomes, zFaultOutcomes, primaryInitialization);
    return faultOutcomes;
  }

  std::vector<FaultEvent> combinedFaultOutcomes;
  std::unordered_set<RotatedFaultEventFingerprint, RotatedFaultEventFingerprintHash>
      combinedFaultOutcomeKeys;
  for (const auto& [initialization, observable, configuredCircuitIdentifier] : contexts) {
    EnsureDecoderTrainingInitialization(noise, initialization);
    const std::vector<FaultEvent>& contextFaultOutcomes =
        GetFaultOutcomesForContext(noise, configuredCircuitIdentifier, initialization, observable);
    for (const FaultEvent& contextFaultOutcome : contextFaultOutcomes) {
      const RotatedFaultEventFingerprint contextFaultOutcomeFingerprint =
          BuildRotatedFaultEventFingerprint(contextFaultOutcome);
      if (combinedFaultOutcomeKeys.insert(contextFaultOutcomeFingerprint).second) {
        combinedFaultOutcomes.push_back(contextFaultOutcome);
      }
    }
  }

  faultOutcomes = std::move(combinedFaultOutcomes);
  return faultOutcomes;
}

std::vector<PauliEigenstate> RotatedSurfaceCode::BuildDecoderTrainingInitializations(
    const std::string& circuitIdentifier) const {
  std::map<std::string, PauliEigenstate> initializationByKey;
  for (const auto& [inputInitialization, observableConfigs] : circuitConfigurations) {
    for (const auto& [observable, circuitConfig] : observableConfigs) {
      if (!circuitIdentifier.empty() && circuitConfig != circuitIdentifier) {
        continue;
      }
      PauliEigenstate decoderInitialization;
      if (observable.second.empty()) {
        decoderInitialization = inputInitialization;
      } else {
        for (const auto& [logicalQubit, axis] : observable.second) {
          if (axis != 'Z') {
            decoderInitialization[logicalQubit] = {axis, true};
          }
        }
      }
      initializationByKey.emplace(
          BuildInitializationCacheKey(decoderInitialization),
          std::move(decoderInitialization));
    }
  }

  if (initializationByKey.empty() && !circuitIdentifier.empty()) {
    return BuildDecoderTrainingInitializations("");
  }

  std::vector<PauliEigenstate> decoderInitializations;
  decoderInitializations.reserve(initializationByKey.size());
  for (auto& [initializationKey, initialization] : initializationByKey) {
    (void)initializationKey;
    decoderInitializations.push_back(std::move(initialization));
  }
  return decoderInitializations;
}

std::string RotatedSurfaceCode::FindDecoderCircuitIdentifier(
    const PauliEigenstate& initialization,
    const PauliOperator& observable) const {
  const auto exactInitializationIt = circuitConfigurations.find(initialization);
  if (exactInitializationIt != circuitConfigurations.end()) {
    for (const auto& [configuredObservable, circuitConfig] : exactInitializationIt->second) {
      if (configuredObservable == observable) {
        return circuitConfig;
      }
    }
  }

  for (const auto& [configuredInitialization, observableConfigs] : circuitConfigurations) {
    if (configuredInitialization != initialization) {
      continue;
    }
    for (const auto& [configuredObservable, circuitConfig] : observableConfigs) {
      if (configuredObservable == observable) {
        return circuitConfig;
      }
    }
  }
  return {};
}

void RotatedSurfaceCode::EnsureDecoderTrainingInitialization(
    const Noise& noise,
    const PauliEigenstate& initialization) const {
  if (noisyInitalization || encodedIdealInitalizationStates.contains(initialization)) {
    return;
  }

  auto* mutableThis = const_cast<RotatedSurfaceCode*>(this);
  Noise& mutableNoise = const_cast<Noise&>(noise);
  mutableThis->encodedIdealInitalizationStates.emplace(
      initialization,
      mutableThis->EncodeState(initialization, mutableNoise, "StabilizerState"));
}

void AppendRotatedCircuitLayouts(
    CircuitLayout& destination,
    const CircuitLayout& source) {
  destination.insert(destination.end(), source.begin(), source.end());
}

std::int8_t RotatedMeasurementSign(
    const std::int8_t measurement) {
  return measurement < 0 ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1);
}

std::uint32_t RotatedInitializationSeed(
    const PauliEigenstate& initializationState,
    const std::size_t distance) {
  std::uint32_t seed = 0x5eed5eedU ^ static_cast<std::uint32_t>(distance * 0x9e37U);
  std::vector<QubitCoordinates> sortedQubits;
  sortedQubits.reserve(initializationState.size());
  for (const auto& [logicalQubit, axisPlus] : initializationState) {
    (void)axisPlus;
    sortedQubits.push_back(logicalQubit);
  }
  std::sort(sortedQubits.begin(), sortedQubits.end());

  for (const QubitCoordinates& logicalQubit : sortedQubits) {
    for (const std::uint16_t coordinate : logicalQubit) {
      seed = (seed * 16777619U) ^ static_cast<std::uint32_t>(coordinate);
    }
    const auto& [axis, plusEigen] = initializationState.at(logicalQubit);
    seed = (seed * 16777619U) ^ static_cast<std::uint32_t>(axis);
    seed = (seed * 16777619U) ^ static_cast<std::uint32_t>(plusEigen ? 1U : 0U);
  }
  return seed;
}

void ToggleRotatedDetector(
    std::unordered_map<std::string, Detector>& activeDetectors,
    const Detector& detector) {
  const std::string key = FaultOutcomeDetectorKey(detector);
  const auto detectorIt = activeDetectors.find(key);
  if (detectorIt != activeDetectors.end()) {
    activeDetectors.erase(detectorIt);
    return;
  }
  activeDetectors[key] = detector;
}

std::vector<Detector> SymmetricDifferenceRotatedDetectors(
    const std::vector<Detector>& first,
    const std::vector<Detector>& second) {
  std::unordered_map<std::string, Detector> activeDetectors;
  for (const Detector& detector : first) {
    ToggleRotatedDetector(activeDetectors, detector);
  }
  for (const Detector& detector : second) {
    ToggleRotatedDetector(activeDetectors, detector);
  }

  std::vector<std::pair<std::string, Detector>> orderedDetectors(
      activeDetectors.begin(),
      activeDetectors.end());
  std::sort(
      orderedDetectors.begin(),
      orderedDetectors.end(),
      [](const auto& lhs, const auto& rhs) {
        return lhs.first < rhs.first;
      });

  std::vector<Detector> defects;
  defects.reserve(orderedDetectors.size());
  for (auto& [detectorKey, detector] : orderedDetectors) {
    (void)(detectorKey);
    defects.push_back(std::move(detector));
  }
  return defects;
}

std::string TrimRotatedArgument(
    const std::string& value) {
  std::size_t first = 0;
  while (first < value.size() && std::isspace(static_cast<unsigned char>(value[first]))) {
    ++first;
  }
  std::size_t last = value.size();
  while (last > first && std::isspace(static_cast<unsigned char>(value[last - 1]))) {
    --last;
  }
  return value.substr(first, last - first);
}

std::size_t ExtractRotatedDistanceValue(
    const std::string& encodingArgs) {
  const std::string trimmedArgs = TrimRotatedArgument(encodingArgs);
  if (trimmedArgs.empty() || trimmedArgs == "default") {
    return 3;
  }
  if (trimmedArgs.find_first_of("=,:|") == std::string::npos) {
    return ParsePositiveSize(
        trimmedArgs,
        "RotatedSurfaceCode::NormalizeArgumentFormat distance");
  }

  const auto ExtractNamedValue = [&trimmedArgs](const std::string& key) -> std::string {
    const std::size_t keyPosition = trimmedArgs.find(key);
    if (keyPosition == std::string::npos) {
      return {};
    }
    const std::size_t valueBegin = keyPosition + key.size();
    std::size_t valueEnd = trimmedArgs.find_first_of(",|", valueBegin);
    if (valueEnd == std::string::npos) {
      valueEnd = trimmedArgs.size();
    }
    return trimmedArgs.substr(valueBegin, valueEnd - valueBegin);
  };

  std::string distanceValue = ExtractNamedValue("distance=");
  if (distanceValue.empty()) {
    distanceValue = ExtractNamedValue("qubits=");
  }
  if (!distanceValue.empty()) {
    return ParsePositiveSize(
        TrimRotatedArgument(distanceValue),
        "RotatedSurfaceCode::NormalizeArgumentFormat distance");
  }

  if (trimmedArgs.find(':') != std::string::npos) {
    const std::size_t delimiter = trimmedArgs.find(':');
    std::size_t valueEnd = trimmedArgs.find('|', delimiter + 1);
    if (valueEnd == std::string::npos) {
      valueEnd = trimmedArgs.size();
    }
    return ParsePositiveSize(
        TrimRotatedArgument(trimmedArgs.substr(delimiter + 1, valueEnd - delimiter - 1)),
        "RotatedSurfaceCode::NormalizeArgumentFormat distance");
  }

  throw std::invalid_argument("RotatedSurfaceCode::NormalizeArgumentFormat: invalid argument format: " + encodingArgs);
}

std::size_t GetRotatedRoundCount(
    const Noise& noise,
    const std::size_t distance) {
  return noise.localization().RequiresFaultTolerance() ? distance : 1;
}

std::int8_t ProductRotatedMeasurementSigns(
    const std::unordered_map<QubitCoordinates, std::int8_t>& measurementRound,
    const std::vector<QubitCoordinates>& support) {
  std::int8_t sign = 1;
  for (const QubitCoordinates& qubit : support) {
    const auto outcomeIt = measurementRound.find(qubit);
    if (outcomeIt == measurementRound.end()) {
      throw std::runtime_error("RotatedSurfaceCode: missing logical readout measurement");
    }
    sign = static_cast<std::int8_t>(sign * RotatedMeasurementSign(outcomeIt->second));
  }
  return sign;
}

bool RotatedRoundContainsSupport(
    const std::unordered_map<QubitCoordinates, std::int8_t>& measurementRound,
    const std::vector<QubitCoordinates>& support) {
  for (const QubitCoordinates& qubit : support) {
    if (!measurementRound.contains(qubit)) {
      return false;
    }
  }
  return true;
}

std::int8_t RotatedExpectedSign(
    const PauliEigenstate& initializationState,
    const QubitCoordinates& logicalQubit) {
  const auto initIt = initializationState.find(logicalQubit);
  if (initIt == initializationState.end()) {
    return 1;
  }
  return initIt->second.second ? static_cast<std::int8_t>(1) : static_cast<std::int8_t>(-1);
}

std::vector<char> RotatedCorrectionLettersForAxis(
    const char axis) {
  if (axis == 'X') {
    return {'Z'};
  }
  if (axis == 'Z') {
    return {'X'};
  }
  return {'X'};
}

void AdvanceRotatedSimulatorCycleIndexPastMeasurements(
    Simulator& simulator) {
  const auto& measurementRegister = simulator().GetMeasurementRegister();
  if (measurementRegister.empty()) {
    simulator().SetCycleIndex(0);
    return;
  }
  simulator().SetCycleIndex(measurementRegister.rbegin()->first + 1);
}

bool RotatedFaultEventFingerprint::operator==(
    const RotatedFaultEventFingerprint& rhs) const {
  return first == rhs.first && second == rhs.second;
}

std::size_t RotatedFaultEventFingerprintHash::operator()(
    const RotatedFaultEventFingerprint& fingerprint) const {
  return static_cast<std::size_t>(
      fingerprint.first ^ (fingerprint.second + 0x9e3779b97f4a7c15ULL +
          (fingerprint.first << 6) + (fingerprint.first >> 2)));
}

void MixRotatedFingerprint(
    RotatedFaultEventFingerprint& fingerprint,
    std::uint64_t value) {
  fingerprint.first ^= value;
  fingerprint.first *= 1099511628211ULL;
  fingerprint.second ^= value + 0x9e3779b97f4a7c15ULL +
      (fingerprint.second << 6) + (fingerprint.second >> 2);
  fingerprint.second *= 14029467366897019727ULL;
}

void MixRotatedFingerprint(
    RotatedFaultEventFingerprint& fingerprint,
    const std::string& value) {
  MixRotatedFingerprint(fingerprint, static_cast<std::uint64_t>(value.size()));
  for (const unsigned char character : value) {
    MixRotatedFingerprint(fingerprint, static_cast<std::uint64_t>(character));
  }
}

void MixRotatedFingerprint(
    RotatedFaultEventFingerprint& fingerprint,
    const QubitCoordinates& qubit) {
  MixRotatedFingerprint(fingerprint, static_cast<std::uint64_t>(qubit.size()));
  for (const std::uint16_t coordinate : qubit) {
    MixRotatedFingerprint(fingerprint, static_cast<std::uint64_t>(coordinate));
  }
}

RotatedFaultEventFingerprint BuildRotatedDetectorFingerprint(
    const Detector& detector) {
  RotatedFaultEventFingerprint fingerprint;
  MixRotatedFingerprint(fingerprint, DetectorFamilyToString(detector.family));
  std::vector<QubitCoordinates> qubits;
  qubits.reserve(detector.size());
  for (const auto& [qubit, cycles] : detector) {
    (void)cycles;
    qubits.push_back(qubit);
  }
  std::sort(qubits.begin(), qubits.end());
  for (const QubitCoordinates& qubit : qubits) {
    MixRotatedFingerprint(fingerprint, qubit);
    std::vector<std::uint64_t> cycles = detector.at(qubit);
    std::sort(cycles.begin(), cycles.end());
    MixRotatedFingerprint(fingerprint, static_cast<std::uint64_t>(cycles.size()));
    for (const std::uint64_t cycle : cycles) {
      MixRotatedFingerprint(fingerprint, cycle);
    }
  }
  return fingerprint;
}

RotatedFaultEventFingerprint BuildRotatedFaultEventFingerprint(
    const FaultEvent& faultEvent) {
  RotatedFaultEventFingerprint fingerprint;
  MixRotatedFingerprint(fingerprint, faultEvent.circuitLocation.cycleIndex);
  MixRotatedFingerprint(fingerprint, faultEvent.circuitLocation.operationType);
  MixRotatedFingerprint(fingerprint, faultEvent.faultOperationType);

  std::vector<QubitCoordinates> locationQubits = faultEvent.circuitLocation.qubits;
  std::sort(locationQubits.begin(), locationQubits.end());
  for (const QubitCoordinates& qubit : locationQubits) {
    MixRotatedFingerprint(fingerprint, qubit);
  }

  std::vector<RotatedFaultEventFingerprint> outcomeFingerprints;
  outcomeFingerprints.reserve(faultEvent.outcomes.size());
  for (const FaultOutcome& outcome : faultEvent.outcomes) {
    RotatedFaultEventFingerprint outcomeFingerprint;
    MixRotatedFingerprint(
        outcomeFingerprint,
        static_cast<std::uint64_t>(std::hash<double>{}(outcome.probability)));
    MixRotatedFingerprint(outcomeFingerprint, outcome.branchId);

    std::vector<RotatedFaultEventFingerprint> detectorFingerprints;
    detectorFingerprints.reserve(outcome.detectors.size());
    for (const Detector& detector : outcome.detectors) {
      detectorFingerprints.push_back(BuildRotatedDetectorFingerprint(detector));
    }
    std::sort(
        detectorFingerprints.begin(),
        detectorFingerprints.end(),
        [](const auto& lhs, const auto& rhs) {
          return std::tie(lhs.first, lhs.second) < std::tie(rhs.first, rhs.second);
        });
    for (const RotatedFaultEventFingerprint& detectorFingerprint : detectorFingerprints) {
      MixRotatedFingerprint(outcomeFingerprint, detectorFingerprint.first);
      MixRotatedFingerprint(outcomeFingerprint, detectorFingerprint.second);
    }

    std::vector<QubitCoordinates> observableQubits;
    observableQubits.reserve(outcome.observables.size());
    for (const auto& [qubit, observables] : outcome.observables) {
      (void)observables;
      observableQubits.push_back(qubit);
    }
    std::sort(observableQubits.begin(), observableQubits.end());
    for (const QubitCoordinates& qubit : observableQubits) {
      MixRotatedFingerprint(outcomeFingerprint, qubit);
      std::vector<char> observables = outcome.observables.at(qubit);
      std::sort(observables.begin(), observables.end());
      MixRotatedFingerprint(outcomeFingerprint, static_cast<std::uint64_t>(observables.size()));
      for (const char observable : observables) {
        MixRotatedFingerprint(outcomeFingerprint, static_cast<std::uint64_t>(observable));
      }
    }
    outcomeFingerprints.push_back(outcomeFingerprint);
  }
  std::sort(
      outcomeFingerprints.begin(),
      outcomeFingerprints.end(),
      [](const auto& lhs, const auto& rhs) {
        return std::tie(lhs.first, lhs.second) < std::tie(rhs.first, rhs.second);
      });
  for (const RotatedFaultEventFingerprint& outcomeFingerprint : outcomeFingerprints) {
    MixRotatedFingerprint(fingerprint, outcomeFingerprint.first);
    MixRotatedFingerprint(fingerprint, outcomeFingerprint.second);
  }
  return fingerprint;
}
