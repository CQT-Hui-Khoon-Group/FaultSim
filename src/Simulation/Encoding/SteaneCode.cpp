////////////////////////////////////////////////////////////
/// @file SteaneCode.cpp
/// @brief Implementation of the SteaneCode class for the [[7,1,3]] Steane quantum error correction code.
///
/// This file contains the implementation of the SteaneCode class, which represents
/// the Steane [[7,1,3]] code encoding scheme. It provides functionality for mapping
/// one logical qubit into seven physical qubits, encoding logical operations,
/// extracting syndromes, detecting defects, and decoding measurement outcomes.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "SteaneCode.hpp"

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Noise/Channel/ChannelCalculations.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Numeric.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

SteanePauliString SteanePauliString::SteaneXCheck(const std::size_t checkIndex) {
  SteanePauliString pauliString;
  for (const std::size_t dataIndex : STEANE_CHECK_DATA_INDICES[checkIndex]) {
    pauliString.x = static_cast<std::uint8_t>(pauliString.x | (1U << dataIndex));
  }
  return pauliString;
}

SteanePauliString SteanePauliString::SteaneZCheck(const std::size_t checkIndex) {
  SteanePauliString pauliString;
  for (const std::size_t dataIndex : STEANE_CHECK_DATA_INDICES[checkIndex]) {
    pauliString.z = static_cast<std::uint8_t>(pauliString.z | (1U << dataIndex));
  }
  return pauliString;
}

void SteanePauliString::ConjugateH() {
  std::swap(x, z);
}

bool SteanePauliString::MatchesSteaneXCheck(const std::size_t checkIndex) const {
  return x == SteaneXCheck(checkIndex).x && z == SteaneXCheck(checkIndex).z;
}

bool SteanePauliString::MatchesSteaneZCheck(const std::size_t checkIndex) const {
  return x == SteaneZCheck(checkIndex).x && z == SteaneZCheck(checkIndex).z;
}

void SteanePauliString::ConjugateCNOT(const int control, const int target) {
  const std::uint8_t xOnControl = static_cast<std::uint8_t>((x >> control) & 1U);
  const std::uint8_t zOnTarget = static_cast<std::uint8_t>((z >> target) & 1U);

  if (xOnControl != 0U && zOnTarget != 0U) {
    sign = static_cast<std::int8_t>(-sign);
  }

  if (xOnControl != 0U) {
    x = static_cast<std::uint8_t>(x ^ (1U << target));
  }
  if (zOnTarget != 0U) {
    z = static_cast<std::uint8_t>(z ^ (1U << control));
  }
}

SteaneCode::SteaneCode(const std::string& encodingArgs, const std::string& simulatorIdentifier)
    : ErrorCorrectionCodeBase(
          ConstructParameterizedIdentifier("SteaneCode", NormalizeArgumentFormat(encodingArgs)),
          simulatorIdentifier) {
  supportedDecoderIdentifiers = {NATIVE_DECODER_IDENTIFIER, "MWPM"};
  distancePreservingDecoderIdentifiers = {NATIVE_DECODER_IDENTIFIER, "MWPM"};
  const std::string normalizedArgs = NormalizeArgumentFormat(encodingArgs);
  auto [errorCorrectionFrequencyStr, numSyndromeRoundsStr] = SplitStringFirstDelimiter(normalizedArgs, '|');
  errorCorrectionFrequency =
      ParsePositiveSize(errorCorrectionFrequencyStr, "SteaneCode::SteaneCode error correction frequency");
  numSyndromeRounds = ParsePositiveSize(numSyndromeRoundsStr, "SteaneCode::SteaneCode syndrome rounds");

  codeDistances = {{'X', 3}, {'Z', 3}};
}

std::string SteaneCode::NormalizeArgumentFormat(const std::string& encodingArgs) {
  auto attributes = SplitStringEveryDelimiter(encodingArgs, '|');
  if (attributes.empty() || (attributes.size() == 1 && attributes[0].empty())) {
    return "1|3";
  }
  if (attributes.size() != 2) {
    throw std::invalid_argument("SteaneCode::NormalizeArgumentFormat: Invalid argument format: " + encodingArgs);
  }

  const std::size_t parsedErrorCorrectionFrequency =
      ParsePositiveSize(attributes[0], "SteaneCode::NormalizeArgumentFormat error correction frequency");
  const std::size_t parsedSyndromeRounds =
      ParsePositiveSize(attributes[1], "SteaneCode::NormalizeArgumentFormat syndrome rounds");
  return std::to_string(parsedErrorCorrectionFrequency) + "|" + std::to_string(parsedSyndromeRounds);
}

std::unique_ptr<EncodingBase> SteaneCode::Clone() const {
  return std::make_unique<SteaneCode>(*this);
}

std::size_t SteaneCode::GetEffectiveSyndromeRoundCount(const Noise& noise) const {
  if (noise.localization().RequiresFaultTolerance()) {
    return numSyndromeRounds;
  }
  return 1;
}

std::vector<QubitCoordinates> SteaneCode::GetDataQubits(std::size_t logicalQubitID) const {
  std::vector<QubitCoordinates> dataQubits;
  dataQubits.reserve(7);
  const std::uint16_t lid =
      CheckedIntegerCast<std::uint16_t>(logicalQubitID, "SteaneCode::GetDataQubits logical block id");
  for (std::uint16_t d = 0; d < 7; ++d) {
    dataQubits.push_back({d, lid});
  }
  return dataQubits;
}

std::vector<QubitCoordinates> SteaneCode::GetAncillaryQubits(std::size_t logicalQubitID) const {
  std::vector<QubitCoordinates> ancillaryQubits;
  ancillaryQubits.reserve(4);
  const std::uint16_t lid =
      CheckedIntegerCast<std::uint16_t>(logicalQubitID, "SteaneCode::GetAncillaryQubits logical block id");
  for (std::uint16_t a = 7; a <= 10; ++a) {
    ancillaryQubits.push_back({a, lid});
  }
  return ancillaryQubits;
}

void SteaneCode::RegisterSyndromeDetector(SteaneSyndromeMeasurementRecord& record) {
  if (record.roundIndex == STEANE_INIT_SYNDROME_ROUND_INDEX) {
    record.predictedSign = 1;
  } else {
    record.bodySyndromeMeasurementOrdinal = nextBodySyndromeMeasurementOrdinal++;
    record.predictedSign = GetExpectedSyndromeSign(record.logicalBlockId, record.syndromeType, record.checkIndex);
  }
  syndromeMeasurementRecords.push_back(record);
  detectors.push_back(record.detectorIdentity);
}

void SteaneCode::EnsureLogicalBlockFrame(const std::size_t logicalBlockId) {
  if (!logicalBlockFrameX.contains(logicalBlockId)) {
    logicalBlockFrameX[logicalBlockId] = {};
  }
  if (!logicalBlockFrameZ.contains(logicalBlockId)) {
    logicalBlockFrameZ[logicalBlockId] = {};
  }
}

std::int8_t SteaneCode::PredictedSignFromFrame(
    const std::size_t logicalBlockId,
    const char syndromeType,
    const std::size_t checkIndex) const {
  const std::array<uint8_t, 7> zeroFrame{};
  const std::array<uint8_t, 7>* frameBits = &zeroFrame;
  if (syndromeType == 'X') {
    const auto frameIt = logicalBlockFrameX.find(logicalBlockId);
    if (frameIt != logicalBlockFrameX.end()) {
      frameBits = &frameIt->second;
    }
  } else if (syndromeType == 'Z') {
    const auto frameIt = logicalBlockFrameZ.find(logicalBlockId);
    if (frameIt != logicalBlockFrameZ.end()) {
      frameBits = &frameIt->second;
    }
  } else {
    throw std::invalid_argument("SteaneCode::PredictedSignFromFrame: unsupported syndrome type");
  }

  const std::array<int, 3> syndromeBits = SteaneParitySyndromeFromBits(*frameBits);
  return (syndromeBits[checkIndex] == 0) ? static_cast<std::int8_t>(1) : static_cast<std::int8_t>(-1);
}

void SteaneCode::ApplyLogicalCircuitFrameUpdates(const CircuitLayout& logicalCircuitLayout) {
  const CircuitLayout primitiveExecutionLayout = ExpandCliffordCircuitToPrimitiveExecutionLayout(logicalCircuitLayout);
  for (const InstructionCycle& instructionCycle : primitiveExecutionLayout) {
    for (const auto& [logicalOperation, logicalOperationQubits] : instructionCycle) {
      if (logicalOperation.empty() || logicalOperation[0] == 'M' || logicalOperation[0] == 'R') {
        continue;
      }
      std::vector<std::size_t> logicalBlockIds;
      logicalBlockIds.reserve(logicalOperationQubits.size());
      for (const QubitCoordinates& logicalQubit : logicalOperationQubits) {
        logicalBlockIds.push_back(logicalQubitID.at(logicalQubit));
      }
      if (logicalOperation == "CNOT") {
        UpdatePredictedSyndromeFrameForLogicalOperation(logicalOperation, logicalBlockIds);
        for (const std::size_t blockId : logicalBlockIds) {
          EnsureLogicalBlockFrame(blockId);
          if (!logicalBlockExpectedSignX.contains(blockId)) {
            logicalBlockExpectedSignX[blockId] = {1, 1, 1};
            logicalBlockExpectedSignZ[blockId] = {1, 1, 1};
          }
          for (std::size_t checkIndex = 0; checkIndex < STEANE_CHECK_DATA_INDICES.size(); ++checkIndex) {
            logicalBlockExpectedSignX[blockId][checkIndex] = PredictedSignFromFrame(blockId, 'X', checkIndex);
            logicalBlockExpectedSignZ[blockId][checkIndex] = PredictedSignFromFrame(blockId, 'Z', checkIndex);
          }
        }
      } else {
        UpdatePredictedSyndromeFrameForLogicalOperation(logicalOperation, logicalBlockIds);
        UpdateExpectedSyndromeSignsForLogicalOperation(logicalOperation, logicalBlockIds);
      }
    }
  }
}

std::int8_t SteaneCode::GetExpectedSyndromeSign(
    const std::size_t logicalBlockId,
    const char syndromeType,
    const std::size_t checkIndex) const {
  const std::array<std::int8_t, 3> defaultSigns{1, 1, 1};
  if (syndromeType == 'X') {
    const auto signIt = logicalBlockExpectedSignX.find(logicalBlockId);
    if (signIt == logicalBlockExpectedSignX.end()) {
      return defaultSigns[checkIndex];
    }
    return signIt->second[checkIndex];
  }
  if (syndromeType == 'Z') {
    const auto signIt = logicalBlockExpectedSignZ.find(logicalBlockId);
    if (signIt == logicalBlockExpectedSignZ.end()) {
      return defaultSigns[checkIndex];
    }
    return signIt->second[checkIndex];
  }
  throw std::invalid_argument("SteaneCode::GetExpectedSyndromeSign: unsupported syndrome type");
}

void SteaneCode::UpdateExpectedSyndromeSignsForLogicalOperation(
    const std::string& logicalOperation,
    const std::vector<std::size_t>& logicalBlockIds) {
  const auto RemapExpectedSignsFromPauliChecks = [this](
                                                     const std::size_t blockId,
                                                     const std::array<SteanePauliString, STEANE_CHECK_COUNT>& xChecks,
                                                     const std::array<SteanePauliString, STEANE_CHECK_COUNT>& zChecks) {
    std::array<std::int8_t, STEANE_CHECK_COUNT> updatedSignX{1, 1, 1};
    std::array<std::int8_t, STEANE_CHECK_COUNT> updatedSignZ{1, 1, 1};
    for (std::size_t checkIndex = 0; checkIndex < STEANE_CHECK_DATA_INDICES.size(); ++checkIndex) {
      for (std::size_t candidateIndex = 0; candidateIndex < STEANE_CHECK_DATA_INDICES.size(); ++candidateIndex) {
        if (xChecks[checkIndex].MatchesSteaneXCheck(candidateIndex)) {
          updatedSignX[candidateIndex] = xChecks[checkIndex].sign;
          break;
        }
        if (xChecks[checkIndex].MatchesSteaneZCheck(candidateIndex)) {
          updatedSignZ[candidateIndex] = xChecks[checkIndex].sign;
          break;
        }
      }
      for (std::size_t candidateIndex = 0; candidateIndex < STEANE_CHECK_DATA_INDICES.size(); ++candidateIndex) {
        if (zChecks[checkIndex].MatchesSteaneZCheck(candidateIndex)) {
          updatedSignZ[candidateIndex] = zChecks[checkIndex].sign;
          break;
        }
        if (zChecks[checkIndex].MatchesSteaneXCheck(candidateIndex)) {
          updatedSignX[candidateIndex] = zChecks[checkIndex].sign;
          break;
        }
      }
    }
    logicalBlockExpectedSignX[blockId] = updatedSignX;
    logicalBlockExpectedSignZ[blockId] = updatedSignZ;
  };

  if (logicalOperation == "H") {
    for (const std::size_t blockId : logicalBlockIds) {
      EnsureLogicalBlockFrame(blockId);
      if (!logicalBlockExpectedSignX.contains(blockId)) {
        logicalBlockExpectedSignX[blockId] = {1, 1, 1};
        logicalBlockExpectedSignZ[blockId] = {1, 1, 1};
      }
      std::array<SteanePauliString, STEANE_CHECK_COUNT> xChecks{};
      std::array<SteanePauliString, STEANE_CHECK_COUNT> zChecks{};
      for (std::size_t checkIndex = 0; checkIndex < STEANE_CHECK_DATA_INDICES.size(); ++checkIndex) {
        xChecks[checkIndex] = SteanePauliString::SteaneXCheck(checkIndex);
        zChecks[checkIndex] = SteanePauliString::SteaneZCheck(checkIndex);
        xChecks[checkIndex].sign = logicalBlockExpectedSignX[blockId][checkIndex];
        zChecks[checkIndex].sign = logicalBlockExpectedSignZ[blockId][checkIndex];
        xChecks[checkIndex].ConjugateH();
        zChecks[checkIndex].ConjugateH();
      }
      RemapExpectedSignsFromPauliChecks(blockId, xChecks, zChecks);
    }
    return;
  }

  if (logicalOperation == "S" || logicalOperation == "St") {
    for (const std::size_t blockId : logicalBlockIds) {
      EnsureLogicalBlockFrame(blockId);
      if (!logicalBlockExpectedSignX.contains(blockId)) {
        logicalBlockExpectedSignX[blockId] = {1, 1, 1};
        logicalBlockExpectedSignZ[blockId] = {1, 1, 1};
      }
      for (std::size_t dataIndex = 0; dataIndex < logicalBlockFrameZ[blockId].size(); ++dataIndex) {
        logicalBlockFrameZ[blockId][dataIndex] ^= logicalBlockFrameX[blockId][dataIndex];
      }
      for (std::size_t checkIndex = 0; checkIndex < STEANE_CHECK_DATA_INDICES.size(); ++checkIndex) {
        logicalBlockExpectedSignX[blockId][checkIndex] = PredictedSignFromFrame(blockId, 'X', checkIndex);
        logicalBlockExpectedSignZ[blockId][checkIndex] = PredictedSignFromFrame(blockId, 'Z', checkIndex);
      }
    }
    return;
  }
}

void SteaneCode::UpdatePredictedSyndromeFrameForLogicalOperation(
    const std::string& logicalOperation,
    const std::vector<std::size_t>& logicalBlockIds) {
  if (logicalOperation == "H") {
    for (const std::size_t blockId : logicalBlockIds) {
      EnsureLogicalBlockFrame(blockId);
      for (std::size_t dataIndex = 0; dataIndex < logicalBlockFrameX[blockId].size(); ++dataIndex) {
        std::swap(logicalBlockFrameX[blockId][dataIndex], logicalBlockFrameZ[blockId][dataIndex]);
      }
    }
    return;
  }

  if (logicalOperation == "CNOT") {
    if (logicalBlockIds.size() % 2 != 0) {
      throw std::invalid_argument(
          "SteaneCode::UpdatePredictedSyndromeFrameForLogicalOperation: CNOT requires an even number of blocks");
    }
    for (std::size_t pairIndex = 0; pairIndex < logicalBlockIds.size(); pairIndex += 2) {
      const std::size_t controlBlockId = logicalBlockIds[pairIndex];
      const std::size_t targetBlockId = logicalBlockIds[pairIndex + 1];
      EnsureLogicalBlockFrame(controlBlockId);
      EnsureLogicalBlockFrame(targetBlockId);
      for (std::size_t dataIndex = 0; dataIndex < logicalBlockFrameX[targetBlockId].size(); ++dataIndex) {
        logicalBlockFrameX[targetBlockId][dataIndex] ^= logicalBlockFrameX[controlBlockId][dataIndex];
        logicalBlockFrameZ[controlBlockId][dataIndex] ^= logicalBlockFrameZ[targetBlockId][dataIndex];
      }
    }
  }
}

std::int8_t SteaneCode::MeasureSyndromeParitySign(const Simulator& state, const SteaneSyndromeMeasurementRecord& record)
    const {
  const auto& measurementRegister = state().GetMeasurementRegister();
  if (measurementRegister.empty()) {
    throw std::runtime_error("SteaneCode::MeasureSyndromeParitySign: measurement register is empty");
  }

  const auto ReadParityFromRound =
      [&record](const std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>>& measurementRound) {
        std::int8_t paritySign = 1;
        for (const QubitCoordinates& ancillaryQubit : record.ancillaryQubits) {
          const std::int8_t measurementSign =
              ((measurementRound.at(ancillaryQubit) < 0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1));
          paritySign = static_cast<std::int8_t>(paritySign * measurementSign);
        }
        return paritySign;
      };

  if (record.roundIndex == STEANE_INIT_SYNDROME_ROUND_INDEX) {
    if (record.simulatorMeasurementCycle > 0) {
      const auto cycleIt = measurementRegister.find(record.simulatorMeasurementCycle);
      if (cycleIt != measurementRegister.end() && SyndromeRecordMatchesMeasurementRound(cycleIt->second, record)) {
        return ReadParityFromRound(cycleIt->second);
      }
    }
    std::vector<std::uint64_t> initAncillaMeasurementCycles;
    initAncillaMeasurementCycles.reserve(syndromeMeasurementRecords.size());
    const std::uint64_t bodyOffset = GetBodySyndromeMeasurementCycleOffset();
    for (const auto& [cycleIndex, measurementRound] : measurementRegister) {
      if (cycleIndex >= bodyOffset) {
        continue;
      }
      if (SyndromeRecordMatchesMeasurementRound(measurementRound, record)) {
        initAncillaMeasurementCycles.push_back(cycleIndex);
      }
    }
    std::sort(initAncillaMeasurementCycles.begin(), initAncillaMeasurementCycles.end());
    std::size_t initRecordOrdinal = 0;
    for (const SteaneSyndromeMeasurementRecord& syndromeRecord : syndromeMeasurementRecords) {
      if (syndromeRecord.logicalBlockId != record.logicalBlockId ||
          syndromeRecord.roundIndex != STEANE_INIT_SYNDROME_ROUND_INDEX) {
        continue;
      }
      if (&syndromeRecord == &record) {
        if (initRecordOrdinal < initAncillaMeasurementCycles.size()) {
          const auto cycleIt = measurementRegister.find(initAncillaMeasurementCycles[initRecordOrdinal]);
          if (cycleIt != measurementRegister.end() && SyndromeRecordMatchesMeasurementRound(cycleIt->second, record)) {
            return ReadParityFromRound(cycleIt->second);
          }
        }
        break;
      }
      ++initRecordOrdinal;
    }
    throw std::runtime_error("SteaneCode::MeasureSyndromeParitySign: missing initialization measurement round");
  }

  EnsureBodySyndromeMeasurementCyclesBound(state);
  if (record.simulatorMeasurementCycle > 0) {
    const auto cycleIt = measurementRegister.find(record.simulatorMeasurementCycle);
    if (cycleIt != measurementRegister.end() && SyndromeRecordMatchesMeasurementRound(cycleIt->second, record)) {
      return ReadParityFromRound(cycleIt->second);
    }
  }

  throw std::runtime_error(
      "SteaneCode::MeasureSyndromeParitySign: missing body syndrome measurement round"
      " block=" +
      std::to_string(record.logicalBlockId) + " type=" + std::string(1, record.syndromeType) +
      " check=" + std::to_string(record.checkIndex) + " round=" + std::to_string(record.roundIndex) +
      " ordinal=" + std::to_string(record.bodySyndromeMeasurementOrdinal));
}

bool SteaneCode::SyndromeRecordMatchesMeasurementRound(
    const std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>>& measurementRound,
    const SteaneSyndromeMeasurementRecord& record) const {
  for (const QubitCoordinates& ancillaryQubit : record.ancillaryQubits) {
    if (!measurementRound.contains(ancillaryQubit)) {
      return false;
    }
  }
  return true;
}

bool SteaneCode::SyndromeRecordHasReadableMeasurementCycle(
    const std::map<std::uint64_t, std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>>>& measurementRegister,
    const SteaneSyndromeMeasurementRecord& record) const {
  if (record.simulatorMeasurementCycle == 0) {
    return false;
  }
  const auto measurementRoundIt = measurementRegister.find(record.simulatorMeasurementCycle);
  if (measurementRoundIt == measurementRegister.end()) {
    return false;
  }
  return SyndromeRecordMatchesMeasurementRound(measurementRoundIt->second, record);
}

CircuitLayout SteaneCode::ConstructSingleSyndromeExtractionCircuit(
    const std::string& syndromeType,
    const std::vector<QubitCoordinates>& dataQubits,
    const std::vector<QubitCoordinates>& ancillaryQubits,
    const Noise& noise,
    std::size_t logicalBlockId,
    std::size_t checkIndex,
    int roundIndex,
    const bool registerDetector) {
  CircuitLayout syndromeExtractionRoundCircuit;

  (void)(noise);
  // Keep RGHZ4 atomic so gate-level localization counts only visible syndrome-extraction locations.
  CircuitLayout ancillaPreparation(1);
  ancillaPreparation[0]["RGHZ4"] = ancillaryQubits;
  syndromeExtractionRoundCircuit.insert(
      syndromeExtractionRoundCircuit.end(), ancillaPreparation.begin(), ancillaPreparation.end());
  encodedLayoutStepCounter += ancillaPreparation.size();

  std::vector<QubitCoordinates> controlQubits = ancillaryQubits;
  std::vector<QubitCoordinates> targetQubits = dataQubits;
  if (syndromeType == "Z") {
    syndromeExtractionRoundCircuit.emplace_back();
    syndromeExtractionRoundCircuit.back()["H"] = ancillaryQubits;
    controlQubits = dataQubits;
    targetQubits = ancillaryQubits;
  }

  syndromeExtractionRoundCircuit.emplace_back();
  for (std::size_t q = 0; q < ancillaryQubits.size(); ++q) {
    syndromeExtractionRoundCircuit.back()["CNOT"].push_back(controlQubits[q]);
    syndromeExtractionRoundCircuit.back()["CNOT"].push_back(targetQubits[q]);
  }

  if (syndromeType == "X") {
    syndromeExtractionRoundCircuit.emplace_back();
    syndromeExtractionRoundCircuit.back()["H"] = ancillaryQubits;
  }

  syndromeExtractionRoundCircuit.emplace_back();
  syndromeExtractionRoundCircuit.back()["MZ"] = ancillaryQubits;
  syndromeExtractionRoundCircuit.emplace_back();
  syndromeExtractionRoundCircuit.back()["RZ"] = ancillaryQubits;

  SteaneSyndromeMeasurementRecord record;
  record.logicalBlockId = logicalBlockId;
  record.syndromeType = syndromeType[0];
  record.checkIndex = checkIndex;
  record.roundIndex = roundIndex;
  record.measurementCycleIndex = encodedLayoutStepCounter + syndromeExtractionRoundCircuit.size() - 2;
  record.ancillaryQubits = ancillaryQubits;
  record.detectorIdentity.family = ((record.syndromeType == 'X') ? DetectorFamily::XCheck : DetectorFamily::ZCheck);
  for (const QubitCoordinates& ancillaryQubit : ancillaryQubits) {
    record.detectorIdentity[ancillaryQubit] = {record.measurementCycleIndex};
  }
  if (registerDetector) {
    RegisterSyndromeDetector(record);
  }
  encodedLayoutStepCounter += syndromeExtractionRoundCircuit.size();

  return syndromeExtractionRoundCircuit;
}

CircuitLayout SteaneCode::ConstructStabilizerTypeSyndromeCircuit(
    std::size_t logicalQubitID,
    const Noise& noise,
    const char syndromeType,
    const int roundIndex,
    const bool registerDetectors) {
  const std::string checkSyndromeType(1, syndromeType);
  const std::vector<QubitCoordinates> dataQubits = GetDataQubits(logicalQubitID);
  const std::vector<QubitCoordinates> ancillaryQubits = GetAncillaryQubits(logicalQubitID);
  const std::vector<std::vector<QubitCoordinates>> checkDataQubitSets = {
      {dataQubits[0], dataQubits[3], dataQubits[5], dataQubits[6]},
      {dataQubits[1], dataQubits[3], dataQubits[4], dataQubits[6]},
      {dataQubits[2], dataQubits[3], dataQubits[4], dataQubits[5]},
  };

  CircuitLayout syndromeExtractionCircuit;
  std::size_t checkIndex = 0;
  for (const std::vector<QubitCoordinates>& checkDataQubitSet : checkDataQubitSets) {
    const CircuitLayout checkCircuit = ConstructSingleSyndromeExtractionCircuit(
        checkSyndromeType,
        checkDataQubitSet,
        ancillaryQubits,
        noise,
        logicalQubitID,
        checkIndex,
        roundIndex,
        registerDetectors);
    syndromeExtractionCircuit.insert(syndromeExtractionCircuit.end(), checkCircuit.begin(), checkCircuit.end());
    ++checkIndex;
  }
  return syndromeExtractionCircuit;
}

CircuitLayout SteaneCode::ConstructSyndromeExtractionCircuit(std::size_t logicalQubitID, const Noise& noise) {
  const std::vector<std::string> checkSyndromeTypes = {"Z", "X"};
  const std::vector<QubitCoordinates> dataQubits = GetDataQubits(logicalQubitID);
  const std::vector<QubitCoordinates> ancillaryQubits = GetAncillaryQubits(logicalQubitID);
  const std::vector<std::vector<QubitCoordinates>> checkDataQubitSets = {
      {dataQubits[0], dataQubits[3], dataQubits[5], dataQubits[6]},
      {dataQubits[1], dataQubits[3], dataQubits[4], dataQubits[6]},
      {dataQubits[2], dataQubits[3], dataQubits[4], dataQubits[5]},
  };

  CircuitLayout syndromeExtractionCircuit;
  const std::size_t effectiveRounds = GetEffectiveSyndromeRoundCount(noise);
  for (std::size_t round = 0; round < effectiveRounds; ++round) {
    for (const std::string& checkType : checkSyndromeTypes) {
      std::size_t checkIndex = 0;
      for (const std::vector<QubitCoordinates>& checkDataQubitSet : checkDataQubitSets) {
        const CircuitLayout checkCircuit = ConstructSingleSyndromeExtractionCircuit(
            checkType, checkDataQubitSet, ancillaryQubits, noise, logicalQubitID, checkIndex, static_cast<int>(round));
        syndromeExtractionCircuit.insert(syndromeExtractionCircuit.end(), checkCircuit.begin(), checkCircuit.end());
        ++checkIndex;
      }
    }
  }
  return syndromeExtractionCircuit;
}

const std::string& SteaneCode::GetTransversalSingleQubitOperation(const std::string& logicalOperation) {
  // Equivalent to conjugating the physical Clifford matrix entrywise. Keep
  // compound labels intact so a one-location Clifford remains one location.
  static const std::unordered_map<std::string, std::string> physicalOperations = {
      {"I", "I"}, {"X", "X"}, {"Y", "Y"}, {"Z", "Z"},
      {"H", "H"}, {"HX", "HX"}, {"HY", "HY"}, {"HZ", "HZ"},
      {"S", "St"}, {"St", "S"}, {"SqrtX", "SqrtXt"}, {"SqrtXt", "SqrtX"},
      {"V", "VX"}, {"VX", "V"}, {"VY", "VZ"}, {"VZ", "VY"},
      {"W", "WZ"}, {"WX", "WY"}, {"WY", "WX"}, {"WZ", "W"},
      {"HV", "HVX"}, {"HVX", "HV"}, {"HVY", "HVZ"}, {"HVZ", "HVY"},
      {"HW", "HWZ"}, {"HWX", "HWY"}, {"HWY", "HWX"}, {"HWZ", "HW"}};
  const auto it = physicalOperations.find(logicalOperation);
  if (it == physicalOperations.end()) {
    throw std::invalid_argument("SteaneCode: unsupported single-qubit Clifford: " + logicalOperation);
  }
  return it->second;
}

CircuitLayout SteaneCode::EncodeSingleQubitOperation(const std::string& logicalOperation, std::size_t logicalQubitID) const {
  CircuitLayout singleQubitOperationCircuit(1);
  singleQubitOperationCircuit[0][GetTransversalSingleQubitOperation(logicalOperation)] = GetDataQubits(logicalQubitID);
  return singleQubitOperationCircuit;
}

CircuitLayout SteaneCode::EncodeTwoQubitOperation(
    const std::string& logicalOperation,
    std::pair<std::size_t, std::size_t> logicalQubitIDPair) const {
  CircuitLayout twoQubitOperationCircuit(1);
  const auto controlDataQubits = GetDataQubits(logicalQubitIDPair.first);
  const auto targetDataQubits = GetDataQubits(logicalQubitIDPair.second);
  for (std::size_t q = 0; q < controlDataQubits.size(); ++q) {
    twoQubitOperationCircuit[0][logicalOperation].push_back(controlDataQubits[q]);
    twoQubitOperationCircuit[0][logicalOperation].push_back(targetDataQubits[q]);
  }
  // CY* = Z_control CY; conjugating its control by H gives the XCY correction.
  // The extra transversal Pauli is a real physical cycle and receives noise.
  if (logicalOperation == "CY" || logicalOperation == "XCY") {
    twoQubitOperationCircuit.push_back({{(logicalOperation == "CY") ? "Z" : "X", controlDataQubits}});
  }
  return twoQubitOperationCircuit;
}

CircuitLayout SteaneCode::EncodeMeasurement(
    const std::string& measurementOperation,
    std::size_t logicalQubitID,
    const std::size_t logicalCycleIndex) {
  (void)(logicalCycleIndex);
  const auto basisIt = SINGLE_QUBIT_MEASUREMENT_PRIMITIVE_TO_BASIS.find(measurementOperation);
  if (basisIt != SINGLE_QUBIT_MEASUREMENT_PRIMITIVE_TO_BASIS.end()) {
    destructiveReadoutBasisByBlock[logicalQubitID] = basisIt->second;
  }
  CircuitLayout measurementCircuit(1);
  measurementCircuit.back()[measurementOperation] = GetDataQubits(logicalQubitID);
  return measurementCircuit;
}

CircuitLayout SteaneCode::EncodeIdealLogicalCircuit(const CircuitLayout& logicalCircuitLayout) const {
  CircuitLayout encodedLayout;
  encodedLayout.reserve(logicalCircuitLayout.size());
  for (const InstructionCycle& logicalInstructionCycle : logicalCircuitLayout) {
    CircuitLayout encodedCycle;
    for (const auto& [logicalOperation, logicalOperationQubits] : logicalInstructionCycle) {
      if (logicalOperation == "I")
        continue;
      if (logicalOperation.empty() || logicalOperation[0] == 'M' || logicalOperation[0] == 'R') {
        throw std::invalid_argument("SteaneCode::EncodeIdealLogicalCircuit: expected only Clifford body operations");
      }
      if (TWO_QUBIT_OPERATIONS.contains(logicalOperation)) {
        if (logicalOperationQubits.size() % 2 != 0) {
          throw std::invalid_argument("SteaneCode::EncodeIdealLogicalCircuit: two-qubit operation requires pairs");
        }
        for (std::size_t q = 0; q < logicalOperationQubits.size(); q += 2) {
          const std::size_t controlBlockId = logicalQubitID.at(logicalOperationQubits[q]);
          const std::size_t targetBlockId = logicalQubitID.at(logicalOperationQubits[q + 1]);
          const auto gate = EncodeTwoQubitOperation(logicalOperation, {controlBlockId, targetBlockId});
          encodedCycle.resize(std::max(encodedCycle.size(), gate.size()));
          for (std::size_t step = 0; step < gate.size(); ++step) {
            for (const auto& [operation, targets] : gate[step]) {
              auto& destination = encodedCycle[step][operation];
              destination.insert(destination.end(), targets.begin(), targets.end());
            }
          }
        }
      } else if (SINGLE_QUBIT_OPERATIONS.contains(logicalOperation)) {
        for (const QubitCoordinates& logicalQubit : logicalOperationQubits) {
          const std::size_t blockId = logicalQubitID.at(logicalQubit);
          const auto dataQubits = GetDataQubits(blockId);
          if (encodedCycle.empty()) encodedCycle.emplace_back();
          auto& targets = encodedCycle[0][GetTransversalSingleQubitOperation(logicalOperation)];
          targets.insert(targets.end(), dataQubits.begin(), dataQubits.end());
        }
      } else {
        throw std::invalid_argument(
            "SteaneCode::EncodeIdealLogicalCircuit: invalid logical operation: " + logicalOperation);
      }
    }
    encodedLayout.insert(encodedLayout.end(), encodedCycle.begin(), encodedCycle.end());
  }
  return encodedLayout;
}

CircuitLayout SteaneCode::BuildTransversalDataOperationCircuit(std::size_t logicalQubitID, const std::string& operation)
    const {
  CircuitLayout operationCircuit(1);
  operationCircuit[0][operation] = GetDataQubits(logicalQubitID);
  return operationCircuit;
}

void SteaneCode::ApplyInitProjectionSyndromeCorrection(
    Simulator& state,
    const std::size_t logicalBlockId,
    const char stabilizerType) const {
  std::vector<Detector> projectionDefects;
  for (const SteaneSyndromeMeasurementRecord& record : syndromeMeasurementRecords) {
    if (record.logicalBlockId != logicalBlockId || record.roundIndex != STEANE_INIT_SYNDROME_ROUND_INDEX) {
      continue;
    }
    if (record.syndromeType != stabilizerType) {
      continue;
    }
    if (MeasureSyndromeParitySign(state, record) < 0) {
      projectionDefects.push_back(record.detectorIdentity);
    }
  }
  {
    const auto projectionCorrections = DecodeSyndromeDefects(projectionDefects, state);
    CircuitLayout correctionLayout;
    for (const auto& [qubitCoord, pauliLetters] : projectionCorrections) {
      for (const char pauliLetter : pauliLetters) {
        correctionLayout.emplace_back();
        if (pauliLetter == 'X') {
          correctionLayout.back()["X"].push_back(qubitCoord);
        } else if (pauliLetter == 'Z') {
          correctionLayout.back()["Z"].push_back(qubitCoord);
        }
      }
    }
    if (!correctionLayout.empty()) {
      state().Evolve(correctionLayout);
    }
  }
}

void SteaneCode::SetInitSyndromeFrameTrivial(
    const std::size_t logicalBlockId,
    const char initializationAxis,
    const bool plusEigen) {
  logicalBlockFrameX[logicalBlockId] = {};
  logicalBlockFrameZ[logicalBlockId] = {};

  std::array<std::int8_t, 3> expectedSignX{1, 1, 1};
  std::array<std::int8_t, 3> expectedSignZ{1, 1, 1};
  if (initializationAxis == 'X') {
    if (!plusEigen) {
      expectedSignX = {-1, -1, -1};
    }
    expectedSignZ = (plusEigen ? std::array<std::int8_t, 3>{-1, -1, -1} : std::array<std::int8_t, 3>{1, 1, 1});
  } else if (initializationAxis == 'Z') {
    if (!plusEigen) {
      expectedSignZ = {-1, -1, -1};
    }
  } else if (initializationAxis == 'Y') {
    expectedSignX = (plusEigen ? std::array<std::int8_t, 3>{1, 1, 1} : std::array<std::int8_t, 3>{-1, -1, -1});
    expectedSignZ = (plusEigen ? std::array<std::int8_t, 3>{1, 1, 1} : std::array<std::int8_t, 3>{-1, -1, -1});
  }
  logicalBlockExpectedSignX[logicalBlockId] = expectedSignX;
  logicalBlockExpectedSignZ[logicalBlockId] = expectedSignZ;

  for (SteaneSyndromeMeasurementRecord& record : syndromeMeasurementRecords) {
    if (record.logicalBlockId == logicalBlockId && record.roundIndex == STEANE_INIT_SYNDROME_ROUND_INDEX) {
      record.predictedSign = 1;
    }
  }
}

void SteaneCode::ClearInitializationSyndromeRecords() {
  for (auto recordIt = syndromeMeasurementRecords.begin(); recordIt != syndromeMeasurementRecords.end();) {
    if (recordIt->roundIndex != STEANE_INIT_SYNDROME_ROUND_INDEX) {
      ++recordIt;
      continue;
    }
    const auto detectorIt = std::find(detectors.begin(), detectors.end(), recordIt->detectorIdentity);
    if (detectorIt != detectors.end()) {
      detectors.erase(detectorIt);
    }
    recordIt = syndromeMeasurementRecords.erase(recordIt);
  }
}

void SteaneCode::AssignInitializationSyndromeSimulatorCycles(
    const Simulator& state,
    const std::size_t logicalBlockId,
    const char stabilizerType) {
  const std::vector<QubitCoordinates> ancillaryQubits = GetAncillaryQubits(logicalBlockId);
  std::uint64_t lastAssignedCycle = 0;
  for (const SteaneSyndromeMeasurementRecord& assignedRecord : syndromeMeasurementRecords) {
    if (assignedRecord.logicalBlockId != logicalBlockId ||
        assignedRecord.roundIndex != STEANE_INIT_SYNDROME_ROUND_INDEX) {
      continue;
    }
    lastAssignedCycle = std::max(lastAssignedCycle, assignedRecord.simulatorMeasurementCycle);
  }

  std::vector<std::uint64_t> syndromeMeasurementCycles;
  syndromeMeasurementCycles.reserve(STEANE_CHECK_COUNT);
  for (const auto& [cycleIndex, measurementRound] : state().GetMeasurementRegister()) {
    if (cycleIndex <= lastAssignedCycle) {
      continue;
    }
    bool hasAllAncillaMeasurements = true;
    for (const QubitCoordinates& ancillaryQubit : ancillaryQubits) {
      if (!measurementRound.contains(ancillaryQubit)) {
        hasAllAncillaMeasurements = false;
        break;
      }
    }
    if (hasAllAncillaMeasurements) {
      syndromeMeasurementCycles.push_back(cycleIndex);
    }
  }
  std::sort(syndromeMeasurementCycles.begin(), syndromeMeasurementCycles.end());

  if (syndromeMeasurementCycles.size() < STEANE_CHECK_DATA_INDICES.size()) {
    throw std::runtime_error(
        "SteaneCode::AssignInitializationSyndromeSimulatorCycles: incomplete initialization syndrome rounds");
  }

  const std::size_t firstCycleIndex = syndromeMeasurementCycles.size() - STEANE_CHECK_DATA_INDICES.size();
  std::size_t checkIndex = 0;
  for (SteaneSyndromeMeasurementRecord& record : syndromeMeasurementRecords) {
    if (record.logicalBlockId != logicalBlockId || record.roundIndex != STEANE_INIT_SYNDROME_ROUND_INDEX ||
        record.syndromeType != stabilizerType || record.simulatorMeasurementCycle != 0) {
      continue;
    }
    record.simulatorMeasurementCycle = syndromeMeasurementCycles[firstCycleIndex + checkIndex];
    ++checkIndex;
  }
}

std::uint64_t SteaneCode::GetBodySyndromeMeasurementCycleOffset() const {
  std::uint64_t bodyMeasurementCycleOffset = 0;
  for (const SteaneSyndromeMeasurementRecord& record : syndromeMeasurementRecords) {
    if (record.roundIndex == STEANE_INIT_SYNDROME_ROUND_INDEX && record.simulatorMeasurementCycle > 0) {
      bodyMeasurementCycleOffset = std::max(bodyMeasurementCycleOffset, record.simulatorMeasurementCycle + 1);
    }
  }
  return bodyMeasurementCycleOffset;
}

void SteaneCode::EnsureBodySyndromeMeasurementCyclesBound(const Simulator& state) const {
  if (bodySyndromeCycleBindingComplete) {
    return;
  }

  const auto& measurementRegister = state().GetMeasurementRegister();

  std::vector<std::uint64_t> sortedMeasurementCycles;
  sortedMeasurementCycles.reserve(measurementRegister.size());
  for (const auto& [cycleIndex, _] : measurementRegister) {
    sortedMeasurementCycles.push_back(cycleIndex);
  }
  std::sort(sortedMeasurementCycles.begin(), sortedMeasurementCycles.end());

  std::vector<SteaneSyndromeMeasurementRecord*> bodyRecords;
  bodyRecords.reserve(syndromeMeasurementRecords.size());
  SteaneCode* mutableThis = const_cast<SteaneCode*>(this);
  for (SteaneSyndromeMeasurementRecord& syndromeRecord : mutableThis->syndromeMeasurementRecords) {
    if (syndromeRecord.roundIndex >= 0) {
      bodyRecords.push_back(&syndromeRecord);
    }
  }

  std::sort(
      bodyRecords.begin(),
      bodyRecords.end(),
      [](const SteaneSyndromeMeasurementRecord* left, const SteaneSyndromeMeasurementRecord* right) {
        return left->bodySyndromeMeasurementOrdinal < right->bodySyndromeMeasurementOrdinal;
      });

  bool allAssignedBodyRecordsAreReadable = (!bodyRecords.empty());
  for (const SteaneSyndromeMeasurementRecord* record : bodyRecords) {
    if (!SyndromeRecordHasReadableMeasurementCycle(measurementRegister, *record)) {
      allAssignedBodyRecordsAreReadable = false;
      break;
    }
  }
  if (allAssignedBodyRecordsAreReadable) {
    mutableThis->bodySyndromeCycleBindingComplete = true;
    return;
  }

  const std::uint64_t bodyMeasurementCycleOffset = GetBodySyndromeMeasurementCycleOffset();
  for (SteaneSyndromeMeasurementRecord* record : bodyRecords) {
    record->simulatorMeasurementCycle = 0;
  }

  std::vector<std::size_t> logicalBlockIds;
  logicalBlockIds.reserve(bodyRecords.size());
  for (const SteaneSyndromeMeasurementRecord* record : bodyRecords) {
    if (std::find(logicalBlockIds.begin(), logicalBlockIds.end(), record->logicalBlockId) == logicalBlockIds.end()) {
      logicalBlockIds.push_back(record->logicalBlockId);
    }
  }
  std::sort(logicalBlockIds.begin(), logicalBlockIds.end());

  for (const std::size_t logicalBlockId : logicalBlockIds) {
    std::uint64_t nextSearchCycle = bodyMeasurementCycleOffset;
    for (SteaneSyndromeMeasurementRecord* record : bodyRecords) {
      if (record->logicalBlockId != logicalBlockId) {
        continue;
      }
      for (const std::uint64_t cycleIndex : sortedMeasurementCycles) {
        if (cycleIndex < nextSearchCycle) {
          continue;
        }
        const auto measurementRoundIt = measurementRegister.find(cycleIndex);
        if (measurementRoundIt == measurementRegister.end()) {
          continue;
        }
        if (!SyndromeRecordMatchesMeasurementRound(measurementRoundIt->second, *record)) {
          continue;
        }
        record->simulatorMeasurementCycle = cycleIndex;
        nextSearchCycle = cycleIndex + 1;
        break;
      }
    }
  }

  mutableThis->bodySyndromeCycleBindingComplete = true;
}

void SteaneCode::AssignSimulatorMeasurementCycles() {
  std::vector<SteaneSyndromeMeasurementRecord*> pendingBodyRecords;
  pendingBodyRecords.reserve(syndromeMeasurementRecords.size());
  for (SteaneSyndromeMeasurementRecord& record : syndromeMeasurementRecords) {
    if (record.roundIndex >= 0) {
      pendingBodyRecords.push_back(&record);
    }
  }

  std::uint64_t simulatorCycle = GetBodySyndromeMeasurementCycleOffset();
  std::size_t pendingRecordIndex = 0;
  for (const std::vector<CircuitLayout>& cycleBatch : encodedCircuit) {
    std::size_t maxDepth = 0;
    for (const CircuitLayout& layout : cycleBatch) {
      maxDepth = std::max(maxDepth, layout.size());
    }
    for (std::size_t layer = 0; layer < maxDepth; ++layer) {
      for (const CircuitLayout& layout : cycleBatch) {
        if (layer >= layout.size()) {
          continue;
        }
        const InstructionCycle& instructionCycle = layout[layer];
        const auto measurementIt = instructionCycle.find("MZ");
        if (measurementIt == instructionCycle.end()) {
          continue;
        }
        bool measuresSyndromeAncillas = false;
        for (const QubitCoordinates& qubit : measurementIt->second) {
          if (!qubit.empty() && qubit[0] >= 7) {
            measuresSyndromeAncillas = true;
            break;
          }
        }
        if (!measuresSyndromeAncillas || pendingRecordIndex >= pendingBodyRecords.size()) {
          continue;
        }
        const SteaneSyndromeMeasurementRecord& pendingRecord = *pendingBodyRecords[pendingRecordIndex];
        bool matchesPendingAncillaSet = true;
        for (const QubitCoordinates& ancillaryQubit : pendingRecord.ancillaryQubits) {
          if (std::find(measurementIt->second.begin(), measurementIt->second.end(), ancillaryQubit) ==
              measurementIt->second.end()) {
            matchesPendingAncillaSet = false;
            break;
          }
        }
        if (!matchesPendingAncillaSet) {
          continue;
        }
        pendingBodyRecords[pendingRecordIndex]->simulatorMeasurementCycle = simulatorCycle;
        ++pendingRecordIndex;
      }
      ++simulatorCycle;
    }
  }
}

CircuitLayout SteaneCode::EncodeReset(
    const std::string& resetOperation,
    std::size_t logicalQubitID,
    const std::size_t logicalCycleIndex,
    const Noise& noise) {
  (void)(logicalCycleIndex);
  const auto eigenstateIt = SINGLE_QUBIT_RESET_PRIMITIVE_TO_PAULI_EIGENSTATE.find(resetOperation);
  if (eigenstateIt == SINGLE_QUBIT_RESET_PRIMITIVE_TO_PAULI_EIGENSTATE.end()) {
    throw std::invalid_argument("SteaneCode::EncodeReset: unsupported reset operation: " + resetOperation);
  }

  const char axis = eigenstateIt->second.first;
  const bool plusEigen = eigenstateIt->second.second;

  bool registerInitDetectors = true;
  for (const SteaneSyndromeMeasurementRecord& record : syndromeMeasurementRecords) {
    if (record.logicalBlockId == logicalQubitID && record.roundIndex == STEANE_INIT_SYNDROME_ROUND_INDEX) {
      registerInitDetectors = false;
      break;
    }
  }

  CircuitLayout initializationCircuit;

  if (axis == 'Y') {
    const std::string xProductPrep = (plusEigen ? "RX" : "R_X");
    const CircuitLayout productPrepCircuit = BuildTransversalDataOperationCircuit(logicalQubitID, xProductPrep);
    initializationCircuit.insert(initializationCircuit.end(), productPrepCircuit.begin(), productPrepCircuit.end());
    const CircuitLayout zSyndromeCircuit = ConstructStabilizerTypeSyndromeCircuit(
        logicalQubitID, noise, 'Z', STEANE_INIT_SYNDROME_ROUND_INDEX, registerInitDetectors);
    initializationCircuit.insert(initializationCircuit.end(), zSyndromeCircuit.begin(), zSyndromeCircuit.end());
    const CircuitLayout xSyndromeCircuit = ConstructStabilizerTypeSyndromeCircuit(
        logicalQubitID, noise, 'X', STEANE_INIT_SYNDROME_ROUND_INDEX, registerInitDetectors);
    initializationCircuit.insert(initializationCircuit.end(), xSyndromeCircuit.begin(), xSyndromeCircuit.end());
    const CircuitLayout stGateCircuit = BuildTransversalDataOperationCircuit(logicalQubitID, "St");
    initializationCircuit.insert(initializationCircuit.end(), stGateCircuit.begin(), stGateCircuit.end());
    return initializationCircuit;
  }

  if (axis == 'Z') {
    const std::string productPrep = (plusEigen ? "RZ" : "R_Z");
    const CircuitLayout productPrepCircuit = BuildTransversalDataOperationCircuit(logicalQubitID, productPrep);
    initializationCircuit.insert(initializationCircuit.end(), productPrepCircuit.begin(), productPrepCircuit.end());
    const CircuitLayout xSyndromeCircuit = ConstructStabilizerTypeSyndromeCircuit(
        logicalQubitID, noise, 'X', STEANE_INIT_SYNDROME_ROUND_INDEX, registerInitDetectors);
    initializationCircuit.insert(initializationCircuit.end(), xSyndromeCircuit.begin(), xSyndromeCircuit.end());
    const CircuitLayout zSyndromeCircuit = ConstructStabilizerTypeSyndromeCircuit(
        logicalQubitID, noise, 'Z', STEANE_INIT_SYNDROME_ROUND_INDEX, registerInitDetectors);
    initializationCircuit.insert(initializationCircuit.end(), zSyndromeCircuit.begin(), zSyndromeCircuit.end());
    return initializationCircuit;
  }

  if (axis == 'X') {
    const std::string productPrep = (plusEigen ? "RX" : "R_X");
    const CircuitLayout productPrepCircuit = BuildTransversalDataOperationCircuit(logicalQubitID, productPrep);
    initializationCircuit.insert(initializationCircuit.end(), productPrepCircuit.begin(), productPrepCircuit.end());
    const CircuitLayout zSyndromeCircuit = ConstructStabilizerTypeSyndromeCircuit(
        logicalQubitID, noise, 'Z', STEANE_INIT_SYNDROME_ROUND_INDEX, registerInitDetectors);
    initializationCircuit.insert(initializationCircuit.end(), zSyndromeCircuit.begin(), zSyndromeCircuit.end());
    const CircuitLayout xSyndromeCircuit = ConstructStabilizerTypeSyndromeCircuit(
        logicalQubitID, noise, 'X', STEANE_INIT_SYNDROME_ROUND_INDEX, registerInitDetectors);
    initializationCircuit.insert(initializationCircuit.end(), xSyndromeCircuit.begin(), xSyndromeCircuit.end());
    return initializationCircuit;
  }

  throw std::invalid_argument("SteaneCode::EncodeReset: unsupported Pauli axis");
}

std::vector<CircuitLayout> SteaneCode::EncodeLogicalOperation(
    const std::string& logicalOperation,
    const std::vector<QubitCoordinates>& logicalQubits,
    const std::size_t logicalCycleIndex,
    const Noise& noise) {
  std::vector<CircuitLayout> encodedOperationCircuits;
  std::vector<std::size_t> logicalQubitIDs;
  logicalQubitIDs.reserve(logicalQubits.size());
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    logicalQubitIDs.push_back(logicalQubitID.at(logicalQubit));
  }

  if (!logicalOperation.empty() && logicalOperation[0] != 'M' && logicalOperation[0] != 'R') {
    ApplyLogicalCircuitFrameUpdates(CircuitLayout{InstructionCycle{{logicalOperation, logicalQubits}}});
  }

  const bool addErrorCorrection =
      (logicalCycleIndex > 0 && logicalOperation[0] != 'M' && logicalCycleIndex % errorCorrectionFrequency == 0);

  if (logicalOperation[0] == 'M') {
    for (const std::size_t blockId : logicalQubitIDs) {
      encodedOperationCircuits.push_back(EncodeMeasurement(logicalOperation, blockId, logicalCycleIndex));
    }
    return encodedOperationCircuits;
  }
  if (logicalOperation[0] == 'R') {
    for (const std::size_t blockId : logicalQubitIDs) {
      encodedOperationCircuits.push_back(EncodeReset(logicalOperation, blockId, logicalCycleIndex, noise));
    }
    return encodedOperationCircuits;
  }

  if (TWO_QUBIT_OPERATIONS.contains(logicalOperation)) {
    if (logicalQubitIDs.size() % 2 != 0) {
      throw std::invalid_argument(
          "SteaneCode::EncodeLogicalOperation: Two-qubit operation requires an even number of logical qubits");
    }
    for (std::size_t q = 0; q < logicalQubitIDs.size(); q += 2) {
      auto twoQubitOperationCircuit =
          EncodeTwoQubitOperation(logicalOperation, {logicalQubitIDs[q], logicalQubitIDs[q + 1]});
      if (addErrorCorrection && logicalCycleIndex > 0) {
        auto controlSyndrome = ConstructSyndromeExtractionCircuit(logicalQubitIDs[q], noise);
        auto targetSyndrome = ConstructSyndromeExtractionCircuit(logicalQubitIDs[q + 1], noise);
        const CircuitLayout parallelSyndrome = ConstructInterleavedCircuit({controlSyndrome, targetSyndrome});
        twoQubitOperationCircuit.insert(
            twoQubitOperationCircuit.end(), parallelSyndrome.begin(), parallelSyndrome.end());
      }
      encodedOperationCircuits.push_back(std::move(twoQubitOperationCircuit));
    }
    return encodedOperationCircuits;
  }

  if (SINGLE_QUBIT_OPERATIONS.contains(logicalOperation)) {
    for (const std::size_t blockId : logicalQubitIDs) {
      auto singleQubitOperationCircuit = EncodeSingleQubitOperation(logicalOperation, blockId);
      if (addErrorCorrection && logicalCycleIndex > 0) {
        const CircuitLayout syndromeCircuit = ConstructSyndromeExtractionCircuit(blockId, noise);
        singleQubitOperationCircuit.insert(
            singleQubitOperationCircuit.end(), syndromeCircuit.begin(), syndromeCircuit.end());
      }
      encodedOperationCircuits.push_back(std::move(singleQubitOperationCircuit));
    }
    return encodedOperationCircuits;
  }

  throw std::invalid_argument("SteaneCode::EncodeLogicalOperation: Invalid logical operation: " + logicalOperation);
}

void SteaneCode::Setup(Noise& noise) {
  (void)noise;
  encodedLayoutStepCounter = 0;
  syndromeMeasurementRecords.clear();
  detectors.clear();
  bodySyndromeCycleBindingComplete = false;
}

void SteaneCode::EncodeCircuit(Noise& noise) {
  phenomenologicalAbsoluteSyndromeDetectors = noise.localization().RequiresFaultTolerance();
  useRoundToRoundSyndromeDetectors = (!phenomenologicalAbsoluteSyndromeDetectors);
  skipTerminalDetectorComparison = (phenomenologicalAbsoluteSyndromeDetectors || !noisyObservables);
  bodySyndromeCycleBindingComplete = false;
  std::vector<SteaneSyndromeMeasurementRecord> preservedInitRoundRecords;
  std::vector<Detector> preservedInitDetectors;
  for (const SteaneSyndromeMeasurementRecord& record : syndromeMeasurementRecords) {
    if (record.roundIndex < 0) {
      preservedInitRoundRecords.push_back(record);
      preservedInitDetectors.push_back(record.detectorIdentity);
    }
  }

  syndromeMeasurementRecords.clear();
  destructiveReadoutBasisByBlock.clear();
  detectors.clear();
  logicalBlockFrameX.clear();
  logicalBlockFrameZ.clear();
  logicalBlockExpectedSignX.clear();
  logicalBlockExpectedSignZ.clear();
  logicalBlockBodyFrameX.clear();
  logicalBlockBodyFrameZ.clear();
  logicalBlockReadoutFrameX.clear();
  logicalBlockReadoutFrameZ.clear();
  cachedReadoutObservables.clear();
  recoveredPauliExpansionCache.clear();
  encodedLayoutStepCounter = 0;
  nextBodySyndromeMeasurementOrdinal = 0;
  const CircuitLayout& logicalCircuitRef = logicalCircuit;
  std::vector<std::vector<CircuitLayout>> encodedCircuitLocal;
  std::unordered_set<QubitCoordinates, ProjectHash<QubitCoordinates>> encodedQubits;

  std::size_t logicalCycleIndex = (noisyInitalization ? 0 : 1);
  for (const InstructionCycle& logicalInstructionCycle : logicalCircuitRef) {
    encodedCircuitLocal.emplace_back();
    for (const auto& [logicalOperation, logicalOperationQubits] : logicalInstructionCycle) {
      const auto encodedOperationCircuits =
          EncodeLogicalOperation(logicalOperation, logicalOperationQubits, logicalCycleIndex, noise);
      for (const CircuitLayout& encodedOperationCircuit : encodedOperationCircuits) {
        const auto operationQubits = GetQubitCoordinates(encodedOperationCircuit);
        encodedQubits.insert(operationQubits.begin(), operationQubits.end());
        encodedCircuitLocal.back().push_back(encodedOperationCircuit);
      }
    }
    ++logicalCycleIndex;
  }

  encodedCircuit = std::move(encodedCircuitLocal);
  logicalBlockBodyFrameX = logicalBlockFrameX;
  logicalBlockBodyFrameZ = logicalBlockFrameZ;
  logicalBlockReadoutFrameX = logicalBlockBodyFrameX;
  logicalBlockReadoutFrameZ = logicalBlockBodyFrameZ;

  std::uint64_t maxEncodedQubits = 0;
  for (auto& [initialization, initializationState] : encodedIdealInitalizationStates) {
    (void)(initialization);
    initializationState().AddQubits(encodedQubits);
    maxEncodedQubits = std::max(maxEncodedQubits, initializationState().GetNumQubits());
  }
  if (maxEncodedQubits == 0) {
    maxEncodedQubits = static_cast<std::uint64_t>(logicalQubits.size() * 11);
  }
  encodedQubitCount = maxEncodedQubits;

  if (!noisyObservables) {
    CircuitLayout bodyLogical = logicalCircuitRef;
    if (noisyInitalization && !bodyLogical.empty()) {
      bodyLogical.erase(bodyLogical.begin());
    }

    for (const auto& [initState, observableConfigs] : circuitConfigurations) {
      for (const auto& [observable, circuitId] : observableConfigs) {
        (void)(circuitId);
        const std::pair<PauliEigenstate, PauliOperator> observableKey = {initState, observable};
        if (!observable.second.empty()) {
          auto readoutIt = cachedReadoutObservables.find(observableKey);
          if (readoutIt == cachedReadoutObservables.end()) {
            readoutIt = cachedReadoutObservables.emplace(observableKey, BuildReadoutObservable(observable)).first;
          }
          if (!recoveredPauliExpansionCache.contains(readoutIt->second)) {
            recoveredPauliExpansionCache.emplace(readoutIt->second, BuildRecoveredPauliExpansion(readoutIt->second));
          }
        }
        if (encodedIdealObservableCircuits.find(observableKey) != encodedIdealObservableCircuits.end()) {
          continue;
        }

        logicalBlockFrameX = logicalBlockBodyFrameX;
        logicalBlockFrameZ = logicalBlockBodyFrameZ;
        logicalBlockReadoutFrameX = logicalBlockBodyFrameX;
        logicalBlockReadoutFrameZ = logicalBlockBodyFrameZ;

        CircuitLayout observableLayout;
        if (observable.second.empty()) {
          const CircuitLayout logicalObservableInverse = ConstructInverseCircuit(bodyLogical);
          ApplyLogicalCircuitFrameUpdates(logicalObservableInverse);
          logicalBlockReadoutFrameX = logicalBlockFrameX;
          logicalBlockReadoutFrameZ = logicalBlockFrameZ;
          observableLayout = EncodeIdealLogicalCircuit(logicalObservableInverse);

          InstructionCycle terminalMeasurementCycle;
          for (const QubitCoordinates& logicalQubit : logicalQubits) {
            char axis = 'Z';
            const auto initIt = initState.find(logicalQubit);
            if (initIt != initState.end()) {
              axis = initIt->second.first;
            }
            const std::size_t blockId = logicalQubitID.at(logicalQubit);
            SetDestructiveReadoutBasisForBlock(blockId, axis);
            AppendLogicalMeasurement(terminalMeasurementCycle, GetDataQubits(blockId), axis);
          }
          if (!terminalMeasurementCycle.empty()) {
            observableLayout.push_back(std::move(terminalMeasurementCycle));
          }
        } else {
          observableLayout.emplace_back();
        }

        encodedIdealObservableCircuits.emplace(
            observableKey, std::vector<std::vector<CircuitLayout>>{{observableLayout}});
      }
    }
    logicalBlockFrameX = logicalBlockBodyFrameX;
    logicalBlockFrameZ = logicalBlockBodyFrameZ;
  }

  syndromeMeasurementRecords.insert(
      syndromeMeasurementRecords.end(), preservedInitRoundRecords.begin(), preservedInitRoundRecords.end());
  detectors.insert(detectors.end(), preservedInitDetectors.begin(), preservedInitDetectors.end());

  AssignSimulatorMeasurementCycles();
}

CircuitDiagramDescription SteaneCode::DescribeCircuit(
    const std::string& circuitConfig,
    Noise& noise,
    const std::string& simulatorIdentifier) const {
  auto description = EncodingBase::DescribeCircuit(circuitConfig, noise, simulatorIdentifier);
  for (std::size_t block = 0; block < logicalQubits.size(); ++block) {
    const auto data = GetDataQubits(block);
    description.recoveryWires.insert(description.recoveryWires.end(), data.begin(), data.end());
    // Corners 0/1/2, center 3, and edge midpoints 4/5/6 respect the three check supports.
    const double height = 4.0 * std::sqrt(3.0);
    const std::array<std::pair<double, double>, 7> vertices = {
        {{0, height}, {-4, 0}, {4, 0}, {0, height / 3}, {0, 0}, {2, height / 2}, {-2, height / 2}}};
    for (std::size_t i = 0; i < data.size(); ++i)
      description.positions[data[i]] = {block * 10.0 + vertices[i].first, vertices[i].second};
    const auto ancillas = GetAncillaryQubits(block);
    for (const auto& face :
         std::array<std::array<std::size_t, 4>, 3>{{{{0, 5, 3, 6}}, {{1, 4, 3, 6}}, {{2, 5, 3, 4}}}}) {
      CircuitTopologyRegion region;
      for (const auto i : face)
        region.boundary.push_back(data[i]);
      region.ancillas = ancillas;
      description.topologyRegions.push_back(std::move(region));
    }
    // Start at the first check's actual coupling layout.
    std::pair<double, double> center{};
    for (const auto i : STEANE_CHECK_DATA_INDICES[0]) {
      center.first += description.positions.at(data[i]).first / 4;
      center.second += description.positions.at(data[i]).second / 4;
    }
    for (std::size_t i = 0; i < ancillas.size(); ++i) {
      const auto vertex = description.positions.at(data[STEANE_CHECK_DATA_INDICES[0][i]]);
      description.positions[ancillas[i]] = {
          .58 * center.first + .42 * vertex.first, .58 * center.second + .42 * vertex.second};
    }
  }
  return description;
}

void SteaneCode::CompleteCircuitTrace(CircuitExecutionTrace& trace) const {
  for (auto& [decoder, diagnostic] : trace.decoders) {
    if (decoder == NATIVE_DECODER_IDENTIFIER) {
      std::vector<Detector> fired;
      for (const auto index : diagnostic.flips)
        fired.push_back(diagnostic.detectors.at(index));
      diagnostic.detectors.clear();
      diagnostic.flips.clear();
      for (const auto& record : syndromeMeasurementRecords) {
        if (record.roundIndex < 0)
          continue;
        if (std::find(fired.begin(), fired.end(), record.detectorIdentity) != fired.end())
          diagnostic.flips.push_back(diagnostic.detectors.size());
        diagnostic.detectors.push_back(record.detectorIdentity);
      }
    }
    diagnostic.executionCycles.resize(diagnostic.detectors.size());
    diagnostic.syndromeRounds.resize(diagnostic.detectors.size());
    diagnostic.spatialSupports.resize(diagnostic.detectors.size());
    for (std::size_t row = 0; row < diagnostic.detectors.size(); ++row) {
      for (const auto& record : syndromeMeasurementRecords) {
        if (record.detectorIdentity == diagnostic.detectors[row]) {
          diagnostic.executionCycles[row] = record.simulatorMeasurementCycle;
          // Local round indices restart at each encoded operation; count the
          // actual check occurrences to keep the displayed history chronological.
          diagnostic.syndromeRounds[row] =
              ((record.roundIndex < 0)
                   ? -1
                   : static_cast<int>(std::count_if(
                         syndromeMeasurementRecords.begin(),
                         syndromeMeasurementRecords.end(),
                         [&](const auto& previous) {
                           return previous.roundIndex >= 0 && previous.logicalBlockId == record.logicalBlockId &&
                               previous.syndromeType == record.syndromeType &&
                               previous.checkIndex == record.checkIndex &&
                               previous.simulatorMeasurementCycle < record.simulatorMeasurementCycle;
                         })));
          for (const auto index : STEANE_CHECK_DATA_INDICES[record.checkIndex])
            diagnostic.spatialSupports[row].push_back(
                {static_cast<std::uint16_t>(index), static_cast<std::uint16_t>(record.logicalBlockId)});
        }
      }
    }
    // Calibration can retain ideal-preparation references with artificial boundary
    // support only. They are not measured body checks. Remove only such inactive
    // rows from the display copy; never remove defects or physical/selected edges.
    std::vector<std::size_t> remap(diagnostic.detectors.size(), diagnostic.detectors.size());
    std::size_t retained = 0;
    for (std::size_t row = 0; row < diagnostic.detectors.size(); ++row) {
      bool reference =
          (!diagnostic.executionCycles[row] &&
           std::find(diagnostic.flips.begin(), diagnostic.flips.end(), row) == diagnostic.flips.end());
      bool hasBoundary = false;
      for (const auto& edge : diagnostic.edges) {
        if (edge.first != row && edge.second != row)
          continue;
        hasBoundary = true;
        if (!edge.syntheticBoundary || edge.selected || edge.second)
          reference = false;
      }
      if (reference && hasBoundary)
        continue;
      remap[row] = retained++;
    }
    if (retained != diagnostic.detectors.size()) {
      std::erase_if(diagnostic.edges, [&](auto& edge) {
        if (remap[edge.first] >= retained || (edge.second && remap[*edge.second] >= retained))
          return true;
        edge.first = remap[edge.first];
        if (edge.second)
          edge.second = remap[*edge.second];
        return false;
      });
      for (auto& row : diagnostic.flips)
        row = remap[row];
      for (std::size_t row = 0; row < remap.size(); ++row) {
        if (remap[row] >= retained || remap[row] == row)
          continue;
        diagnostic.detectors[remap[row]] = std::move(diagnostic.detectors[row]);
        diagnostic.executionCycles[remap[row]] = diagnostic.executionCycles[row];
        diagnostic.syndromeRounds[remap[row]] = diagnostic.syndromeRounds[row];
        diagnostic.spatialSupports[remap[row]] = std::move(diagnostic.spatialSupports[row]);
      }
      diagnostic.detectors.resize(retained);
      diagnostic.executionCycles.resize(retained);
      diagnostic.syndromeRounds.resize(retained);
      diagnostic.spatialSupports.resize(retained);
    }
  }
}

Simulator SteaneCode::EncodeState(
    const PauliEigenstate& initializationState,
    Noise& noise,
    const std::string& simulatorIdentifier) {
  ClearInitializationSyndromeRecords();

  const std::uint64_t numEncodedQubits =
      ((encodedQubitCount > 0) ? encodedQubitCount : static_cast<std::uint64_t>(logicalQubits.size() * 11));
  Simulator encodedState(simulatorIdentifier, numEncodedQubits);
  // Ideal projection is corrected into the requested code state. Reproduce its
  // measurement history and correction-cycle count when reconstructing replay;
  // RunImpl separately seeds each noisy trial from its recorded trial seed.
  encodedState.ReseedMeasurementRNG(0);
  if (preparationRecord) {
    encodedState().SetExecutionRecord(preparationRecord);
  }

  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    char axis = 'Z';
    bool plusEigen = true;
    const auto initIt = initializationState.find(logicalQubit);
    if (initIt != initializationState.end()) {
      axis = initIt->second.first;
      plusEigen = initIt->second.second;
    }
    const std::string label = (plusEigen ? std::string("+") : std::string("-")) + std::string(1, axis);
    const std::string initializationOperation = INITIALIZATION_OPERATIONS.at(label);
    const std::size_t blockId = logicalQubitID.at(logicalQubit);

    if (axis == 'Y') {
      const std::string xProductPrep = (plusEigen ? "RX" : "R_X");
      encodedState().Evolve(BuildTransversalDataOperationCircuit(blockId, xProductPrep));
      encodedState().Evolve(
          ConstructStabilizerTypeSyndromeCircuit(blockId, noise, 'Z', STEANE_INIT_SYNDROME_ROUND_INDEX));
      AssignInitializationSyndromeSimulatorCycles(encodedState, blockId, 'Z');
      ApplyInitProjectionSyndromeCorrection(encodedState, blockId, 'Z');
      encodedState().Evolve(
          ConstructStabilizerTypeSyndromeCircuit(blockId, noise, 'X', STEANE_INIT_SYNDROME_ROUND_INDEX));
      AssignInitializationSyndromeSimulatorCycles(encodedState, blockId, 'X');
      ApplyInitProjectionSyndromeCorrection(encodedState, blockId, 'X');
      encodedState().Evolve(BuildTransversalDataOperationCircuit(blockId, "St"));
      SetInitSyndromeFrameTrivial(blockId, axis, plusEigen);
      continue;
    }

    if (axis == 'Z') {
      const std::string productPrep = (plusEigen ? "RZ" : "R_Z");
      encodedState().Evolve(BuildTransversalDataOperationCircuit(blockId, productPrep));
      encodedState().Evolve(
          ConstructStabilizerTypeSyndromeCircuit(blockId, noise, 'X', STEANE_INIT_SYNDROME_ROUND_INDEX));
      AssignInitializationSyndromeSimulatorCycles(encodedState, blockId, 'X');
      ApplyInitProjectionSyndromeCorrection(encodedState, blockId, 'X');
      encodedState().Evolve(
          ConstructStabilizerTypeSyndromeCircuit(blockId, noise, 'Z', STEANE_INIT_SYNDROME_ROUND_INDEX));
      AssignInitializationSyndromeSimulatorCycles(encodedState, blockId, 'Z');
    } else if (axis == 'X') {
      const std::string productPrep = (plusEigen ? "RX" : "R_X");
      encodedState().Evolve(BuildTransversalDataOperationCircuit(blockId, productPrep));
      encodedState().Evolve(
          ConstructStabilizerTypeSyndromeCircuit(blockId, noise, 'Z', STEANE_INIT_SYNDROME_ROUND_INDEX));
      AssignInitializationSyndromeSimulatorCycles(encodedState, blockId, 'Z');
      ApplyInitProjectionSyndromeCorrection(encodedState, blockId, 'Z');
      encodedState().Evolve(
          ConstructStabilizerTypeSyndromeCircuit(blockId, noise, 'X', STEANE_INIT_SYNDROME_ROUND_INDEX));
      AssignInitializationSyndromeSimulatorCycles(encodedState, blockId, 'X');
    } else {
      throw std::invalid_argument("SteaneCode::EncodeState: unsupported Pauli axis");
    }

    SetInitSyndromeFrameTrivial(blockId, axis, plusEigen);
  }
  return encodedState;
}

std::vector<Detector> SteaneCode::ExtractDetectorFlips(const Simulator& state) const {
  const_cast<SteaneCode*>(this)->bodySyndromeCycleBindingComplete = false;
  EnsureBodySyndromeMeasurementCyclesBound(state);
  std::vector<Detector> flippedDetectors;
  for (const SteaneSyndromeMeasurementRecord& record : syndromeMeasurementRecords) {
    if (record.roundIndex == STEANE_INIT_SYNDROME_ROUND_INDEX) {
      continue;
    }
    const std::int8_t measuredSign = MeasureSyndromeParitySign(state, record);
    const std::int8_t predictedSign = record.predictedSign;
    const SteaneSyndromeMeasurementRecord* previousRecord =
        FindPreviousSteaneSyndromeRecord(syndromeMeasurementRecords, record);
    bool detectorFired = false;
    if (phenomenologicalAbsoluteSyndromeDetectors) {
      detectorFired = (measuredSign != predictedSign);
    } else if (useRoundToRoundSyndromeDetectors && previousRecord != nullptr) {
      const std::int8_t previousMeasuredSign =
          ((previousRecord->roundIndex == STEANE_INIT_SYNDROME_ROUND_INDEX)
               ? previousRecord->predictedSign
               : MeasureSyndromeParitySign(state, *previousRecord));
      const std::int8_t previousPredictedSign = previousRecord->predictedSign;
      const std::int8_t measuredDelta = static_cast<std::int8_t>(measuredSign * previousMeasuredSign);
      const std::int8_t predictedDelta = static_cast<std::int8_t>(predictedSign * previousPredictedSign);
      detectorFired = (measuredDelta != predictedDelta);
    } else {
      detectorFired = (measuredSign != predictedSign);
    }
    if (detectorFired) {
      flippedDetectors.push_back(record.detectorIdentity);
    }
  }

  if (skipTerminalDetectorComparison) {
    return flippedDetectors;
  }

  for (const auto& [logicalBlockId, measurementAxis] : destructiveReadoutBasisByBlock) {
    const std::array<int, 7> dataMeasurementBits = ReadDataMeasurementBits(state, logicalBlockId);
    const std::array<int, 3> terminalSyndrome = SteaneParitySyndromeFromDataBits(dataMeasurementBits);

    const std::array<uint8_t, 7> zeroFrame{};
    const auto frameXIt = logicalBlockReadoutFrameX.find(logicalBlockId);
    const auto frameZIt = logicalBlockReadoutFrameZ.find(logicalBlockId);
    const std::array<uint8_t, 7>& frameX =
        ((frameXIt != logicalBlockReadoutFrameX.end()) ? frameXIt->second : zeroFrame);
    const std::array<uint8_t, 7>& frameZ =
        ((frameZIt != logicalBlockReadoutFrameZ.end()) ? frameZIt->second : zeroFrame);
    const std::array<int, 3> expectedXSyndrome = SteaneParitySyndromeFromBits(frameX);
    const std::array<int, 3> expectedZSyndrome = SteaneParitySyndromeFromBits(frameZ);

    auto AppendTerminalDefects = [&](const std::array<int, 3>& expectedSyndrome, const char stabilizerType) {
      for (std::size_t checkIndex = 0; checkIndex < STEANE_CHECK_DATA_INDICES.size(); ++checkIndex) {
        if (expectedSyndrome[checkIndex] == terminalSyndrome[checkIndex]) {
          continue;
        }
        const Detector detector =
            FindLastSteaneSyndromeDetector(syndromeMeasurementRecords, logicalBlockId, stabilizerType, checkIndex);
        if (!detector.empty()) {
          flippedDetectors.push_back(detector);
        }
      }
    };

    if (measurementAxis == 'Z') {
      AppendTerminalDefects(expectedZSyndrome, 'Z');
    } else if (measurementAxis == 'X') {
      AppendTerminalDefects(expectedXSyndrome, 'X');
    } else if (measurementAxis == 'Y') {
      for (std::size_t checkIndex = 0; checkIndex < STEANE_CHECK_DATA_INDICES.size(); ++checkIndex) {
        const int expectedTerminalBit = expectedXSyndrome[checkIndex] ^ expectedZSyndrome[checkIndex];
        if (expectedTerminalBit == terminalSyndrome[checkIndex]) {
          continue;
        }
        const Detector detector =
            FindLastSteaneSyndromeDetector(syndromeMeasurementRecords, logicalBlockId, 'Z', checkIndex);
        if (!detector.empty()) {
          flippedDetectors.push_back(detector);
        }
      }
    }
  }

  return flippedDetectors;
}

SteanePauliString SteaneCode::AssembleTransversalPauliWithFrame(
    char letter,
    const std::array<uint8_t, 7>& frameX,
    const std::array<uint8_t, 7>& frameZ) const {
  SteanePauliString blockPauli;
  blockPauli.sign = 1;
  for (std::size_t dataIndex = 0; dataIndex < frameX.size(); ++dataIndex) {
    const bool frameXBit = (frameX[dataIndex] != 0);
    const bool frameZBit = (frameZ[dataIndex] != 0);
    bool xBit = false;
    bool zBit = false;
    if (letter == 'Z') {
      if (frameXBit) {
        xBit = true;
      } else {
        zBit = true;
      }
    } else if (letter == 'X') {
      if (frameZBit) {
        zBit = true;
      } else {
        xBit = true;
      }
    } else if (letter == 'Y') {
      xBit = true;
      zBit = true;
      if (frameXBit) {
        std::swap(xBit, zBit);
      }
      if (frameZBit && xBit) {
        blockPauli.sign = static_cast<std::int8_t>(-blockPauli.sign);
      }
    } else {
      throw std::invalid_argument("SteaneCode::AssembleTransversalPauliWithFrame: unsupported Pauli letter");
    }
    if (xBit) {
      blockPauli.x = static_cast<std::uint8_t>(blockPauli.x | (1U << dataIndex));
    }
    if (zBit) {
      blockPauli.z = static_cast<std::uint8_t>(blockPauli.z | (1U << dataIndex));
    }
  }
  return blockPauli;
}

PauliOperator SteaneCode::PauliOperatorFromSteanePauliString(
    const SteanePauliString& blockPauli,
    std::size_t logicalBlockId) const {
  PauliOperator pauliOperator{blockPauli.sign < 0, {}};
  const std::uint16_t blockId = CheckedIntegerCast<std::uint16_t>(
      logicalBlockId, "SteaneCode::PauliOperatorFromSteanePauliString logical block id");
  for (std::size_t dataIndex = 0; dataIndex < STEANE_DATA_QUBIT_COUNT; ++dataIndex) {
    const bool xBit = (((blockPauli.x >> dataIndex) & 1U) != 0);
    const bool zBit = (((blockPauli.z >> dataIndex) & 1U) != 0);
    if (!xBit && !zBit) {
      continue;
    }
    char letter = 'Z';
    if (xBit && zBit) {
      letter = 'Y';
    } else if (xBit) {
      letter = 'X';
    }
    pauliOperator.second[{static_cast<std::uint16_t>(dataIndex), blockId}] = letter;
  }
  return pauliOperator;
}

PauliOperator SteaneCode::EncodeObservable(const PauliOperator& observable) const {
  if (activeFaultOutcomeReadout != nullptr)
    return BuildReadoutObservable(observable);
  SteaneCode& mutableSelf = const_cast<SteaneCode&>(*this);
  mutableSelf.logicalBlockFrameX = logicalBlockBodyFrameX;
  mutableSelf.logicalBlockFrameZ = logicalBlockBodyFrameZ;

  CircuitLayout bodyLogical = logicalCircuit;
  if (noisyInitalization && !bodyLogical.empty()) {
    bodyLogical.erase(bodyLogical.begin());
  }
  mutableSelf.ApplyLogicalCircuitFrameUpdates(ConstructInverseCircuit(bodyLogical));

  PauliOperator jointPauli{false, {}};
  for (const auto& [logicalQubit, letter] : observable.second) {
    const std::size_t blockId = logicalQubitID.at(logicalQubit);
    const std::array<uint8_t, 7> zeroFrame{};
    const auto frameXIt = logicalBlockFrameX.find(blockId);
    const auto frameZIt = logicalBlockFrameZ.find(blockId);
    const std::array<uint8_t, 7>& frameX = ((frameXIt != logicalBlockFrameX.end()) ? frameXIt->second : zeroFrame);
    const std::array<uint8_t, 7>& frameZ = ((frameZIt != logicalBlockFrameZ.end()) ? frameZIt->second : zeroFrame);
    const SteanePauliString blockPauli = AssembleTransversalPauliWithFrame(letter, frameX, frameZ);
    const PauliOperator blockOperator = PauliOperatorFromSteanePauliString(blockPauli, blockId);
    jointPauli = MultiplyPauliOperators(jointPauli, blockOperator);
  }
  return jointPauli;
}

PauliOperator SteaneCode::BuildReadoutLogicalPauli(const QubitCoordinates& logicalQubit, const char letter) const {
  const std::size_t blockId = logicalQubitID.at(logicalQubit);
  SteanePauliString blockPauli;
  if (letter == 'X') {
    blockPauli.x = 0x7FU;
  } else if (letter == 'Z') {
    blockPauli.z = 0x7FU;
  } else if (letter == 'Y') {
    blockPauli.x = 0x7FU;
    blockPauli.z = 0x7FU;
    blockPauli.sign = -1;
  } else {
    throw std::invalid_argument("SteaneCode::BuildReadoutLogicalPauli: unsupported Pauli letter");
  }
  return PauliOperatorFromSteanePauliString(blockPauli, blockId);
}

PauliOperator SteaneCode::BuildReadoutObservable(const PauliOperator& observable) const {
  PauliOperator readoutObservable{false, {}};
  for (const auto& [logicalQubit, letter] : observable.second) {
    readoutObservable = MultiplyPauliOperators(readoutObservable, BuildReadoutLogicalPauli(logicalQubit, letter));
  }
  return readoutObservable;
}

PauliOperator SteaneCode::BuildTerminalRecoveryCorrectionPauli(
    const std::size_t logicalBlockId,
    const std::array<std::int8_t, 3>& xSyndromeSigns,
    const std::array<std::int8_t, 3>& zSyndromeSigns) const {
  PauliOperator correction{false, {}};
  const std::uint16_t blockId = CheckedIntegerCast<std::uint16_t>(
      logicalBlockId, "SteaneCode::BuildTerminalRecoveryCorrectionPauli logical block id");

  const auto [hasZCorrection, zCorrectionIndex] = FindSteaneDataIndexForSyndromeSigns(xSyndromeSigns);
  if (hasZCorrection) {
    const QubitCoordinates dataQubit = {static_cast<std::uint16_t>(zCorrectionIndex), blockId};
    correction = MultiplyPauliOperators(correction, PauliOperator{false, {{dataQubit, 'Z'}}});
  }

  const auto [hasXCorrection, xCorrectionIndex] = FindSteaneDataIndexForSyndromeSigns(zSyndromeSigns);
  if (hasXCorrection) {
    const QubitCoordinates dataQubit = {static_cast<std::uint16_t>(xCorrectionIndex), blockId};
    correction = MultiplyPauliOperators(correction, PauliOperator{false, {{dataQubit, 'X'}}});
  }

  return correction;
}

std::vector<std::pair<double, PauliOperator>> SteaneCode::BuildTerminalRecoveryAdjointTermsForBlock(
    const std::size_t logicalBlockId,
    const PauliOperator& localPauli) const {
  if (localPauli.second.empty()) {
    return {{1.0, PauliOperator{false, {}}}};
  }

  std::vector<std::pair<double, PauliOperator>> terms;
  terms.reserve(64);

  for (int stabilizerSubset = 0; stabilizerSubset < 64; ++stabilizerSubset) {
    double coefficient = 0.0;
    for (int syndromeMask = 0; syndromeMask < 64; ++syndromeMask) {
      const int zMask = syndromeMask & 0x7;
      const int xMask = (syndromeMask >> 3) & 0x7;
      const std::array<std::int8_t, 3> zSyndromeSigns = SteaneSyndromeSignsFromMask(zMask);
      const std::array<std::int8_t, 3> xSyndromeSigns = SteaneSyndromeSignsFromMask(xMask);
      const PauliOperator correction =
          BuildTerminalRecoveryCorrectionPauli(logicalBlockId, xSyndromeSigns, zSyndromeSigns);
      int syndromeTermSign = (PauliOperatorsAnticommute(correction, localPauli) ? -1 : 1);

      for (std::size_t checkIndex = 0; checkIndex < STEANE_CHECK_DATA_INDICES.size(); ++checkIndex) {
        if (((stabilizerSubset >> checkIndex) & 1) != 0) {
          syndromeTermSign *= zSyndromeSigns[checkIndex];
        }
        if (((stabilizerSubset >> (checkIndex + STEANE_CHECK_COUNT)) & 1) != 0) {
          syndromeTermSign *= xSyndromeSigns[checkIndex];
        }
      }
      coefficient += syndromeTermSign;
    }

    coefficient /= 64.0;
    if (std::abs(coefficient) <= STEANE_EXACT_EXPECTATION_TOLERANCE) {
      continue;
    }

    PauliOperator termPauli = localPauli;
    for (std::size_t checkIndex = 0; checkIndex < STEANE_CHECK_DATA_INDICES.size(); ++checkIndex) {
      if (((stabilizerSubset >> checkIndex) & 1) != 0) {
        const PauliOperator stabilizer =
            PauliOperatorFromSteanePauliString(SteanePauliString::SteaneZCheck(checkIndex), logicalBlockId);
        termPauli = MultiplyPauliOperators(termPauli, stabilizer);
      }
      if (((stabilizerSubset >> (checkIndex + STEANE_CHECK_COUNT)) & 1) != 0) {
        const PauliOperator stabilizer =
            PauliOperatorFromSteanePauliString(SteanePauliString::SteaneXCheck(checkIndex), logicalBlockId);
        termPauli = MultiplyPauliOperators(termPauli, stabilizer);
      }
    }

    terms.emplace_back(coefficient, std::move(termPauli));
  }

  return terms;
}

std::vector<std::pair<double, PauliOperator>> SteaneCode::BuildRecoveredPauliExpansion(
    const PauliOperator& pauli) const {
  std::map<std::uint16_t, PauliOperator> localPaulisByBlock;
  for (const auto& [qubit, letter] : pauli.second) {
    if (qubit.size() < 2 || qubit[0] >= STEANE_DATA_QUBIT_COUNT) {
      continue;
    }
    const std::uint16_t blockId = qubit[1];
    localPaulisByBlock[blockId].second[qubit] = letter;
  }

  std::vector<std::pair<double, PauliOperator>> accumulatedTerms = {
      {pauli.first ? -1.0 : 1.0, PauliOperator{false, {}}}};
  for (const auto& [blockId, localPauli] : localPaulisByBlock) {
    const auto blockTerms = BuildTerminalRecoveryAdjointTermsForBlock(blockId, localPauli);
    std::vector<std::pair<double, PauliOperator>> nextTerms;
    nextTerms.reserve(accumulatedTerms.size() * blockTerms.size());
    for (const auto& [accumulatedCoefficient, accumulatedPauli] : accumulatedTerms) {
      for (const auto& [blockCoefficient, blockPauli] : blockTerms) {
        nextTerms.emplace_back(
            accumulatedCoefficient * blockCoefficient, MultiplyPauliOperators(accumulatedPauli, blockPauli));
      }
    }
    accumulatedTerms = std::move(nextTerms);
  }

  return accumulatedTerms;
}

double SteaneCode::PeekSignedPauliExpectation(const Simulator& state, const PauliOperator& pauli) const {
  const PauliOperator unsignedPauli{false, pauli.second};
  const double expectation = state().PeekPauliExpectation(unsignedPauli);
  return pauli.first ? -expectation : expectation;
}

double SteaneCode::EvaluateRecoveredPauliExpansionExpectation(
    const Simulator& state,
    const std::vector<std::pair<double, PauliOperator>>& recoveredTerms) const {
  double recoveredExpectation = 0.0;
  for (const auto& [coefficient, termPauli] : recoveredTerms) {
    recoveredExpectation += coefficient * PeekSignedPauliExpectation(state, termPauli);
  }
  return ClampNear(recoveredExpectation, -1.0, 1.0);
}

double SteaneCode::EvaluateTerminalRecoveredPauliExpectation(const Simulator& state, const PauliOperator& pauli) const {
  const auto cachedExpansion = recoveredPauliExpansionCache.find(pauli);
  if (cachedExpansion != recoveredPauliExpansionCache.end()) {
    return EvaluateRecoveredPauliExpansionExpectation(state, cachedExpansion->second);
  }

  return EvaluateRecoveredPauliExpansionExpectation(state, BuildRecoveredPauliExpansion(pauli));
}

double SteaneCode::EvaluateRecoveredInitializationProjector(
    const Simulator& state,
    const PauliEigenstate& initialization) const {
  std::vector<std::pair<double, PauliOperator>> projectorTerms = {{1.0, PauliOperator{false, {}}}};
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    char axis = 'Z';
    bool plusEigen = true;
    const auto initIt = initialization.find(logicalQubit);
    if (initIt != initialization.end()) {
      axis = initIt->second.first;
      plusEigen = initIt->second.second;
    }

    const PauliOperator logicalPauli = BuildReadoutLogicalPauli(logicalQubit, axis);
    std::vector<std::pair<double, PauliOperator>> nextTerms;
    nextTerms.reserve(projectorTerms.size() * 2);
    for (const auto& [coefficient, termPauli] : projectorTerms) {
      nextTerms.emplace_back(0.5 * coefficient, termPauli);
      nextTerms.emplace_back(
          0.5 * coefficient * (plusEigen ? 1.0 : -1.0), MultiplyPauliOperators(termPauli, logicalPauli));
    }
    projectorTerms = std::move(nextTerms);
  }

  double fidelity = 0.0;
  for (const auto& [coefficient, projectorPauli] : projectorTerms) {
    fidelity += coefficient * EvaluateTerminalRecoveredPauliExpectation(state, projectorPauli);
  }

  return ClampNear(fidelity, 0.0, 1.0);
}

void SteaneCode::AppendLogicalMeasurement(
    InstructionCycle& measurementCycle,
    const std::vector<QubitCoordinates>& dataQubits,
    char axis) const {
  const std::string measurementOperation = SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE.at(axis);
  measurementCycle[measurementOperation].insert(
      measurementCycle[measurementOperation].end(), dataQubits.begin(), dataQubits.end());
}

std::array<int, 7> SteaneCode::ReadDataMeasurementBits(const Simulator& state, const std::size_t logicalBlockId) const {
  const auto& measurementRegister = state().GetMeasurementRegister();
  if (measurementRegister.empty()) {
    throw std::runtime_error("SteaneCode: measurement register is empty");
  }
  const std::uint16_t blockId =
      CheckedIntegerCast<std::uint16_t>(logicalBlockId, "SteaneCode::ReadDataMeasurementBits logical block id");
  for (auto cycleIt = measurementRegister.rbegin(); cycleIt != measurementRegister.rend(); ++cycleIt) {
    bool hasAllDataMeasurements = true;
    for (std::size_t dataIndex = 0; dataIndex < STEANE_DATA_QUBIT_COUNT; ++dataIndex) {
      if (!cycleIt->second.contains({static_cast<std::uint16_t>(dataIndex), blockId})) {
        hasAllDataMeasurements = false;
        break;
      }
    }
    if (!hasAllDataMeasurements) {
      continue;
    }
    std::array<int, 7> measurementBits{};
    for (std::size_t dataIndex = 0; dataIndex < measurementBits.size(); ++dataIndex) {
      const QubitCoordinates dataQubit = {static_cast<std::uint16_t>(dataIndex), blockId};
      const auto outcomeIt = cycleIt->second.find(dataQubit);
      if (outcomeIt == cycleIt->second.end()) {
        throw std::runtime_error("SteaneCode: missing measurement outcome on support qubit");
      }
      measurementBits[dataIndex] = ((outcomeIt->second < 0) ? 1 : 0);
    }
    return measurementBits;
  }
  throw std::runtime_error("SteaneCode: missing destructive data-qubit measurement round");
}

std::int8_t SteaneCode::ReadLogicalMeasurementOutcome(
    const Simulator& state,
    const std::size_t logicalBlockId,
    const char axis,
    const bool applyHammingCorrection) const {
  std::array<int, 7> measurementBits = ReadDataMeasurementBits(state, logicalBlockId);
  if (applyHammingCorrection) {
    measurementBits = HammingCorrectSteaneDataMeasurementBits(measurementBits);
  }
  int parityBit = 0;
  for (const int measurementBit : measurementBits) {
    parityBit ^= measurementBit;
  }
  std::int8_t logicalSign = ((parityBit == 0) ? static_cast<std::int8_t>(1) : static_cast<std::int8_t>(-1));
  if (applyHammingCorrection && axis == 'Y') {
    logicalSign = static_cast<std::int8_t>(-logicalSign);
  }
  return logicalSign;
}

std::int8_t SteaneCode::ReadLogicalMeasurementOutcomeWithSyndromeBitCorrections(
    const Simulator& state,
    const std::size_t logicalBlockId,
    const char axis,
    const bool applyHammingCorrection,
    const std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>>& syndromeCorrections) const {
  std::array<int, 7> measurementBits = ReadDataMeasurementBits(state, logicalBlockId);
  const std::uint16_t blockId = CheckedIntegerCast<std::uint16_t>(
      logicalBlockId, "SteaneCode::ReadLogicalMeasurementOutcomeWithSyndromeBitCorrections logical block id");
  for (const auto& [dataQubit, pauliLetters] : syndromeCorrections) {
    const QubitCoordinates mappedDataQubit = {dataQubit[0], blockId};
    if (mappedDataQubit != dataQubit && dataQubit.size() != 1) {
      continue;
    }
    for (const char pauliLetter : pauliLetters) {
      const bool anticommutesWithMeasurement =
          ((axis == 'Z' && pauliLetter == 'X') || (axis == 'X' && pauliLetter == 'Z') ||
           (axis == 'Y' && (pauliLetter == 'X' || pauliLetter == 'Z')));
      if (anticommutesWithMeasurement) {
        const std::size_t dataIndex = dataQubit[0];
        measurementBits[dataIndex] ^= 1;
      }
    }
  }
  if (applyHammingCorrection) {
    measurementBits = HammingCorrectSteaneDataMeasurementBits(measurementBits);
  }
  int parityBit = 0;
  for (const int measurementBit : measurementBits) {
    parityBit ^= measurementBit;
  }
  std::int8_t logicalSign = ((parityBit == 0) ? static_cast<std::int8_t>(1) : static_cast<std::int8_t>(-1));
  if (applyHammingCorrection && axis == 'Y') {
    logicalSign = static_cast<std::int8_t>(-logicalSign);
  }
  return logicalSign;
}

std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> SteaneCode::ExtractObservableFlips(
    const Simulator& state,
    const PauliEigenstate& referenceInitialization) const {
  std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> observableFlips;
  for (const QubitCoordinates& logicalQubit : logicalQubits) {
    if (activeFaultOutcomeReadout != nullptr && !activeFaultOutcomeReadout->second.second.empty() &&
        !activeFaultOutcomeReadout->second.second.contains(logicalQubit))
      continue;
    char axis = 'Z';
    bool plusEigen = true;
    const auto initIt = referenceInitialization.find(logicalQubit);
    if (initIt != referenceInitialization.end()) {
      axis = initIt->second.first;
      plusEigen = initIt->second.second;
    }
    const std::int8_t expectedSign = (plusEigen ? static_cast<std::int8_t>(1) : static_cast<std::int8_t>(-1));
    const std::size_t blockId = logicalQubitID.at(logicalQubit);
    std::int8_t measuredSign = 0;
    // Ideal Pauli calibration has already applied full CSS recovery and resolved
    // the logical measurement. Do not reinterpret its parity measurements as a
    // destructive seven-data-qubit readout (or apply Hamming recovery twice).
    const bool resolvedIdealPauli =
        (!noisyObservables && activeFaultOutcomeReadout != nullptr &&
         !activeFaultOutcomeReadout->second.second.empty());
    if (!resolvedIdealPauli) {
      try {
        measuredSign = ReadLogicalMeasurementOutcome(state, blockId, axis, true);
      } catch (const std::runtime_error&) {
        // Non-destructive readout: use its resolved logical expectation below.
      }
    }
    if (measuredSign == 0) {
      const double measuredExpectation =
          PeekSignedPauliExpectation(state, BuildReadoutLogicalPauli(logicalQubit, axis));
      constexpr double deterministicTolerance = 1e-6;
      if (measuredExpectation >= 1.0 - deterministicTolerance) {
        measuredSign = 1;
      } else if (measuredExpectation <= -1.0 + deterministicTolerance) {
        measuredSign = -1;
      } else {
        throw std::runtime_error("SteaneCode::ExtractObservableFlips: unresolved logical measurement branch");
      }
    }
    std::vector<char> flips;
    if (measuredSign != expectedSign) {
      // A single anticommuting logical Pauli represents a flipped readout bit.
      // X and Z together would commute with Y and erase its predicted flip.
      flips.push_back((axis == 'X') ? 'Z' : 'X');
    }
    if (!flips.empty()) {
      observableFlips.emplace(logicalQubit, std::move(flips));
    }
  }
  return observableFlips;
}

std::pair<bool, std::size_t> FindSteaneDataIndexForSyndromeSigns(const std::array<std::int8_t, 3>& syndromeSigns) {
  std::array<int, 3> syndromeBits{};
  for (std::size_t checkIndex = 0; checkIndex < STEANE_CHECK_DATA_INDICES.size(); ++checkIndex) {
    syndromeBits[checkIndex] = ((syndromeSigns[checkIndex] < 0) ? 1 : 0);
  }
  return FindSteaneDataIndexForSyndromeBits(syndromeBits);
}

std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> ApplySteaneNativeCorrectionFromSyndromeMaps(
    const std::unordered_map<std::size_t, std::array<std::int8_t, 3>>& xSyndromesByBlock,
    const std::unordered_map<std::size_t, std::array<std::int8_t, 3>>& zSyndromesByBlock) {
  std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> logicalFlips;

  std::unordered_set<std::size_t> logicalBlockIds;
  for (const auto& [logicalBlockId, _] : xSyndromesByBlock) {
    logicalBlockIds.insert(logicalBlockId);
  }
  for (const auto& [logicalBlockId, _] : zSyndromesByBlock) {
    logicalBlockIds.insert(logicalBlockId);
  }

  for (const std::size_t logicalBlockId : logicalBlockIds) {
    const std::uint16_t blockId = CheckedIntegerCast<std::uint16_t>(
        logicalBlockId, "SteaneCode::ApplySteaneNativeCorrectionFromSyndromeMaps logical block id");
    const std::array<std::int8_t, 3> defaultSyndromes{1, 1, 1};
    const auto xIt = xSyndromesByBlock.find(logicalBlockId);
    const auto zIt = zSyndromesByBlock.find(logicalBlockId);
    const std::array<std::int8_t, 3>& xSyndromes = ((xIt != xSyndromesByBlock.end()) ? xIt->second : defaultSyndromes);
    const std::array<std::int8_t, 3>& zSyndromes = ((zIt != zSyndromesByBlock.end()) ? zIt->second : defaultSyndromes);

    const auto [hasZCorrection, zCorrectionIndex] = FindSteaneDataIndexForSyndromeSigns(xSyndromes);
    if (hasZCorrection) {
      const QubitCoordinates dataQubit = {static_cast<std::uint16_t>(zCorrectionIndex), blockId};
      logicalFlips[dataQubit].push_back('Z');
    }

    const auto [hasXCorrection, xCorrectionIndex] = FindSteaneDataIndexForSyndromeSigns(zSyndromes);
    if (hasXCorrection) {
      const QubitCoordinates dataQubit = {static_cast<std::uint16_t>(xCorrectionIndex), blockId};
      logicalFlips[dataQubit].push_back('X');
    }
  }

  return logicalFlips;
}

std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> SteaneCode::DecodeSyndromeDefects(
    const std::vector<Detector>& defects,
    const Simulator& state) const {
  std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> logicalFlips;
  if (defects.empty()) {
    return logicalFlips;
  }

  std::unordered_map<std::size_t, std::array<std::int8_t, 3>> xSyndromesByBlock;
  std::unordered_map<std::size_t, std::array<std::int8_t, 3>> zSyndromesByBlock;

  for (const Detector& defect : defects) {
    const SteaneSyndromeMeasurementRecord* matchedRecord = nullptr;
    for (const SteaneSyndromeMeasurementRecord& record : syndromeMeasurementRecords) {
      if (defect == record.detectorIdentity) {
        matchedRecord = &record;
        break;
      }
    }
    if (matchedRecord == nullptr) {
      continue;
    }
    const SteaneSyndromeMeasurementRecord& record = *matchedRecord;
    const std::int8_t measuredSign = MeasureSyndromeParitySign(state, record);
    const std::int8_t predictedSign = record.predictedSign;
    std::int8_t defectSign = static_cast<std::int8_t>(measuredSign * predictedSign);
    const SteaneSyndromeMeasurementRecord* previousRecord =
        FindPreviousSteaneSyndromeRecord(syndromeMeasurementRecords, record);
    if (!phenomenologicalAbsoluteSyndromeDetectors && useRoundToRoundSyndromeDetectors && previousRecord != nullptr) {
      const std::int8_t previousMeasuredSign =
          ((previousRecord->roundIndex == STEANE_INIT_SYNDROME_ROUND_INDEX)
               ? previousRecord->predictedSign
               : MeasureSyndromeParitySign(state, *previousRecord));
      const std::int8_t previousPredictedSign = previousRecord->predictedSign;
      const std::int8_t measuredDelta = static_cast<std::int8_t>(measuredSign * previousMeasuredSign);
      const std::int8_t predictedDelta = static_cast<std::int8_t>(predictedSign * previousPredictedSign);
      if (measuredDelta != predictedDelta) {
        defectSign = measuredDelta;
      }
    }
    const std::int8_t syndromeSign = (phenomenologicalAbsoluteSyndromeDetectors ? measuredSign : defectSign);
    if (record.syndromeType == 'X') {
      auto [syndromeIt, inserted] =
          xSyndromesByBlock.try_emplace(record.logicalBlockId, std::array<std::int8_t, 3>{1, 1, 1});
      (void)(inserted);
      syndromeIt->second[record.checkIndex] = syndromeSign;
    } else if (record.syndromeType == 'Z') {
      auto [syndromeIt, inserted] =
          zSyndromesByBlock.try_emplace(record.logicalBlockId, std::array<std::int8_t, 3>{1, 1, 1});
      (void)(inserted);
      syndromeIt->second[record.checkIndex] = syndromeSign;
    }
  }

  return ApplySteaneNativeCorrectionFromSyndromeMaps(xSyndromesByBlock, zSyndromesByBlock);
}

std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> SteaneCode::DecodeFromMeasuredBodySyndromes(
    const Simulator& state) const {
  const_cast<SteaneCode*>(this)->bodySyndromeCycleBindingComplete = false;
  EnsureBodySyndromeMeasurementCyclesBound(state);

  std::unordered_map<std::size_t, std::array<std::int8_t, 3>> xSyndromesByBlock;
  std::unordered_map<std::size_t, std::array<std::int8_t, 3>> zSyndromesByBlock;
  std::unordered_map<std::size_t, int> maxBodyRoundByBlock;

  for (const SteaneSyndromeMeasurementRecord& record : syndromeMeasurementRecords) {
    if (record.roundIndex < 0) {
      continue;
    }
    maxBodyRoundByBlock[record.logicalBlockId] =
        std::max(maxBodyRoundByBlock[record.logicalBlockId], record.roundIndex);
  }

  for (const SteaneSyndromeMeasurementRecord& record : syndromeMeasurementRecords) {
    if (record.roundIndex == STEANE_INIT_SYNDROME_ROUND_INDEX) {
      if (!SyndromeRecordHasReadableMeasurementCycle(state().GetMeasurementRegister(), record)) {
        continue;
      }
      const std::int8_t measuredSign = MeasureSyndromeParitySign(state, record);
      const std::int8_t predictedSign = record.predictedSign;
      if (measuredSign == predictedSign) {
        continue;
      }
      const std::int8_t defectSign = static_cast<std::int8_t>(measuredSign * predictedSign);
      if (record.syndromeType == 'X') {
        auto [syndromeIt, inserted] =
            xSyndromesByBlock.try_emplace(record.logicalBlockId, std::array<std::int8_t, 3>{1, 1, 1});
        (void)(inserted);
        syndromeIt->second[record.checkIndex] = defectSign;
      } else if (record.syndromeType == 'Z') {
        auto [syndromeIt, inserted] =
            zSyndromesByBlock.try_emplace(record.logicalBlockId, std::array<std::int8_t, 3>{1, 1, 1});
        (void)(inserted);
        syndromeIt->second[record.checkIndex] = defectSign;
      }
      continue;
    }
    if (record.roundIndex < 0) {
      continue;
    }
    const auto maxRoundIt = maxBodyRoundByBlock.find(record.logicalBlockId);
    if (maxRoundIt == maxBodyRoundByBlock.end() || record.roundIndex != maxRoundIt->second) {
      continue;
    }
    const std::int8_t measuredSign = MeasureSyndromeParitySign(state, record);
    const std::int8_t predictedSign = record.predictedSign;
    if (measuredSign == predictedSign) {
      continue;
    }
    const std::int8_t defectSign = static_cast<std::int8_t>(measuredSign * predictedSign);
    if (record.syndromeType == 'X') {
      auto [syndromeIt, inserted] =
          xSyndromesByBlock.try_emplace(record.logicalBlockId, std::array<std::int8_t, 3>{1, 1, 1});
      (void)(inserted);
      syndromeIt->second[record.checkIndex] = defectSign;
    } else if (record.syndromeType == 'Z') {
      auto [syndromeIt, inserted] =
          zSyndromesByBlock.try_emplace(record.logicalBlockId, std::array<std::int8_t, 3>{1, 1, 1});
      (void)(inserted);
      syndromeIt->second[record.checkIndex] = defectSign;
    }
  }

  return ApplySteaneNativeCorrectionFromSyndromeMaps(xSyndromesByBlock, zSyndromesByBlock);
}

std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> SteaneCode::Decode(
    const std::vector<Detector>& defects,
    const Simulator& state) const {
  if (phenomenologicalAbsoluteSyndromeDetectors) {
    return DecodeFromMeasuredBodySyndromes(state);
  }
  return DecodeSyndromeDefects(defects, state);
}

void SteaneCode::SetDestructiveReadoutBasisForBlock(const std::size_t logicalBlockId, const char measurementAxis) {
  destructiveReadoutBasisByBlock[logicalBlockId] = measurementAxis;
}

std::array<std::int8_t, 6> SteaneCode::ReadLatestBodySyndromeParitySigns(
    const Simulator& state,
    const std::size_t logicalBlockId) const {
  std::array<std::int8_t, 6> syndromeParitySigns{};
  int maxRoundIndex = -1;
  for (const SteaneSyndromeMeasurementRecord& record : syndromeMeasurementRecords) {
    if (record.logicalBlockId == logicalBlockId) {
      maxRoundIndex = std::max(maxRoundIndex, record.roundIndex);
    }
  }
  for (const SteaneSyndromeMeasurementRecord& record : syndromeMeasurementRecords) {
    if (record.logicalBlockId != logicalBlockId || record.roundIndex != maxRoundIndex) {
      continue;
    }
    const std::int8_t measuredSign = MeasureSyndromeParitySign(state, record);
    const std::size_t signIndex = ((record.syndromeType == 'Z') ? record.checkIndex : (3 + record.checkIndex));
    syndromeParitySigns[signIndex] = measuredSign;
  }
  return syndromeParitySigns;
}

std::array<std::int8_t, 6> SteaneCode::ReadInitializationSyndromeParitySigns(
    const Simulator& state,
    const std::size_t logicalBlockId) const {
  std::array<std::int8_t, 6> syndromeParitySigns{};
  for (const SteaneSyndromeMeasurementRecord& record : syndromeMeasurementRecords) {
    if (record.logicalBlockId != logicalBlockId || record.roundIndex >= 0) {
      continue;
    }
    const std::int8_t measuredSign = MeasureSyndromeParitySign(state, record);
    const std::size_t signIndex = ((record.syndromeType == 'Z') ? record.checkIndex : (3 + record.checkIndex));
    syndromeParitySigns[signIndex] = measuredSign;
  }
  return syndromeParitySigns;
}

std::array<std::int8_t, 6> SteaneCode::ReadIdealInitializationSyndromeParitySigns(
    const PauliEigenstate& initializationState) const {
  const auto idealStateIt = encodedIdealInitalizationStates.find(initializationState);
  if (idealStateIt == encodedIdealInitalizationStates.end()) {
    throw std::runtime_error("SteaneCode::ReadIdealInitializationSyndromeParitySigns: unknown initialization state");
  }
  if (logicalQubits.empty()) {
    throw std::runtime_error("SteaneCode::ReadIdealInitializationSyndromeParitySigns: encoding has no logical qubits");
  }
  const std::size_t logicalBlockId = logicalQubitID.at(logicalQubits.front());
  std::array<std::int8_t, 6> syndromeParitySigns{};
  for (const SteaneSyndromeMeasurementRecord& record : syndromeMeasurementRecords) {
    if (record.logicalBlockId != logicalBlockId || record.roundIndex != STEANE_INIT_SYNDROME_ROUND_INDEX) {
      continue;
    }
    const std::size_t signIndex = ((record.syndromeType == 'Z') ? record.checkIndex : (3 + record.checkIndex));
    syndromeParitySigns[signIndex] = record.predictedSign;
  }
  return syndromeParitySigns;
}

std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>>> SteaneCode::DecodeLogicalRegisters(
    Decoding& decoding,
    const Simulator& state,
    const PauliOperator& observable,
    const PauliEigenstate& initialization) {
  const std::vector<Detector> defects = ExtractDetectorFlips(state);
  auto nativeCorrections = Decode(defects, state);
  decoding.RecordNativeDiagnostic(defects, nativeCorrections);

  // Native corrections live on physical data qubits at the end of the body.
  // Fidelity readout first undoes that body, so transport its correction too.
  if (observable.second.empty() && !noisyObservables && !nativeCorrections.empty()) {
    CircuitLayout body = logicalCircuit;
    if (noisyInitalization && !body.empty())
      body.erase(body.begin());
    PauliOperator correction{false, {}};
    for (const auto& [qubit, letters] : nativeCorrections) {
      for (const char letter : letters) {
        correction = MultiplyPauliOperators(correction, PauliOperator{false, {{qubit, letter}}});
      }
    }
    const auto transported =
        StabilizerState::ConjugatePauliOperators({correction}, EncodeIdealLogicalCircuit(ConstructInverseCircuit(body)))
            .front();
    nativeCorrections.clear();
    for (const auto& [qubit, letter] : transported.second) {
      if (letter == 'X' || letter == 'Y')
        nativeCorrections[qubit].push_back('X');
      if (letter == 'Z' || letter == 'Y')
        nativeCorrections[qubit].push_back('Z');
    }
  }

  auto corrections = DecodeReadoutContext(decoding, defects, initialization, observable);
  corrections[NATIVE_DECODER_IDENTIFIER] = std::move(nativeCorrections);
  std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>>> result;
  for (const auto& [decoder, flips] : corrections) {
    for (const auto& logicalQubit : logicalQubits) {
      if (!observable.second.empty() && !observable.second.contains(logicalQubit))
        continue;
      const auto block = logicalQubitID.at(logicalQubit);
      char axis = 'Z';
      if (observable.second.contains(logicalQubit))
        axis = observable.second.at(logicalQubit);
      else if (initialization.contains(logicalQubit))
        axis = initialization.at(logicalQubit).first;
      else if (destructiveReadoutBasisByBlock.contains(block))
        axis = destructiveReadoutBasisByBlock.at(block);

      std::int8_t sign;
      if (decoder == NATIVE_DECODER_IDENTIFIER) {
        // The phenomenological Y convention already includes terminal recovery.
        // All other native paths correct raw bits before residual Hamming recovery.
        if (phenomenologicalAbsoluteSyndromeDetectors && axis == 'Y') {
          sign = ReadLogicalMeasurementOutcome(state, block, axis, true);
        } else {
          sign = ReadLogicalMeasurementOutcomeWithSyndromeBitCorrections(state, block, axis, true, flips);
        }
      } else {
        // Matching predicts parity flips of the calibrated terminal logical readout,
        // not physical data-qubit corrections to feed into Hamming recovery.
        sign = ReadLogicalMeasurementOutcome(state, block, axis, true);
        if (const auto it = flips.find(logicalQubit); it != flips.end()) {
          for (const char letter : it->second) {
            if (letter != 'I' && letter != axis)
              sign = static_cast<std::int8_t>(-sign);
          }
        }
      }
      result[decoder][logicalQubit] = sign;
    }
  }
  return result;
}

std::unordered_map<std::string, double> SteaneCode::DecodeObservableExpectations(
    Decoding& decoding,
    const Simulator& state,
    const PauliEigenstate& initialization,
    const PauliOperator& observable) {
  const std::pair<PauliEigenstate, PauliOperator> observableKey = {initialization, observable};
  Simulator workState(state);
  const auto& observableMeasurmentCircuits = encodedIdealObservableCircuits.at(observableKey);
  for (const auto& observableMeasurmentCircuit : observableMeasurmentCircuits) {
    workState().Evolve(observableMeasurmentCircuit);
  }
  std::unordered_map<std::string, double> expectationsByDecoder;
  if (observable.second.empty()) {
    const auto registers = DecodeLogicalRegisters(decoding, workState, observable, initialization);
    // This helper's native projector uses analytical terminal recovery independently of the
    // sampled lookup used for external decoders or production fidelity runs.
    RecordTerminalRecoveryDiagnostic(decoding, state, workState);
    for (const auto& decoderIdentifier : decoding.GetDecoderIdentifiers()) {
      expectationsByDecoder[decoderIdentifier] =
          ((decoderIdentifier == NATIVE_DECODER_IDENTIFIER)
               ? EvaluateRecoveredInitializationProjector(workState, initialization)
               : ComputeSampleFidelity(initialization, logicalQubits, registers.at(decoderIdentifier)));
    }
    return expectationsByDecoder;
  }
  RecordTerminalRecoveryDiagnostic(decoding, state, workState);

  PauliOperator uncachedReadoutObservable;
  const PauliOperator* readoutObservable = nullptr;
  const auto cachedReadout = cachedReadoutObservables.find(observableKey);
  if (cachedReadout != cachedReadoutObservables.end()) {
    readoutObservable = &cachedReadout->second;
  } else {
    uncachedReadoutObservable = BuildReadoutObservable(observable);
    readoutObservable = &uncachedReadoutObservable;
  }

  const double recoveredExpectation = EvaluateTerminalRecoveredPauliExpectation(workState, *readoutObservable);

  const auto defects = ExtractDecoderDetectorFlips(workState, initialization);
  const auto predictions = DecodeReadoutContext(decoding, defects, initialization, observable);
  for (const auto& decoderIdentifier : decoding.GetDecoderIdentifiers()) {
    if (decoderIdentifier == NATIVE_DECODER_IDENTIFIER) {
      expectationsByDecoder[decoderIdentifier] = recoveredExpectation;
      continue;
    }
    double expectation = recoveredExpectation;
    for (const auto& [qubit, letters] : predictions.at(decoderIdentifier)) {
      const auto axis = observable.second.find(qubit);
      if (axis == observable.second.end())
        continue;
      for (const char letter : letters) {
        if (letter != 'I' && letter != axis->second)
          expectation = -expectation;
      }
    }
    expectationsByDecoder[decoderIdentifier] = expectation;
  }
  return expectationsByDecoder;
}

void SteaneCode::ResolveFaultOutcomeLogicalMeasurements(Simulator& state, const PauliEigenstate& initialization) const {
  if (!noisyObservables && activeFaultOutcomeReadout != nullptr && !activeFaultOutcomeReadout->second.second.empty()) {
    for (const auto& logicalQubit : logicalQubits) {
      if (!activeFaultOutcomeReadout->second.second.contains(logicalQubit))
        continue;
      const auto block = logicalQubitID.at(logicalQubit);
      std::array<std::int8_t, 3> xSigns{}, zSigns{};
      for (std::size_t check = 0; check < STEANE_CHECK_COUNT; ++check) {
        for (const bool xCheck : {false, true}) {
          const auto pauli = PauliOperatorFromSteanePauliString(
              xCheck ? SteanePauliString::SteaneXCheck(check) : SteanePauliString::SteaneZCheck(check), block);
          ResolveFaultOutcomePauliMeasurement(state, pauli);
          const double expectation = PeekSignedPauliExpectation(state, pauli);
          if (!std::isfinite(expectation) || std::abs(std::abs(expectation) - 1.0) > 1e-6)
            throw std::runtime_error("Steane terminal calibration syndrome was not resolved");
          (xCheck ? xSigns : zSigns)[check] = ((expectation < 0.0) ? -1 : 1);
        }
      }
      const auto correction = BuildTerminalRecoveryCorrectionPauli(block, xSigns, zSigns);
      for (const auto& [qubit, letter] : correction.second)
        state().Evolve(CircuitLayout{{{std::string(1, letter), {qubit}}}});
    }
  }
  ErrorCorrectionCodeBase::ResolveFaultOutcomeLogicalMeasurements(state, initialization);
}

void SteaneCode::RecordTerminalRecoveryDiagnostic(
    Decoding& decoding,
    const Simulator& bodyState,
    const Simulator& readoutState) const {
  auto* diagnostic = decoding.NativeDiagnosticOutput();
  if (!diagnostic)
    return;
  decoding.RecordNativeDiagnostic(ExtractDetectorFlips(bodyState), {});
  // Three commuting checks per family: a Walsh transform of their eight product
  // expectations gives the exact syndrome marginal without collapsing the state.
  for (std::size_t block = 0; block < logicalQubits.size(); ++block) {
    for (const auto family : {DetectorFamily::XCheck, DetectorFamily::ZCheck}) {
      std::array<double, 8> moments{};
      for (unsigned subset = 0; subset < 8; ++subset) {
        PauliOperator product{false, {}};
        for (unsigned check = 0; check < 3; ++check) {
          if (!(subset & (1U << check)))
            continue;
          product = MultiplyPauliOperators(
              product,
              PauliOperatorFromSteanePauliString(
                  (family == DetectorFamily::XCheck) ? SteanePauliString::SteaneXCheck(check)
                                                     : SteanePauliString::SteaneZCheck(check),
                  block));
        }
        moments[subset] = PeekSignedPauliExpectation(readoutState, product);
      }
      for (unsigned mask = 0; mask < 8; ++mask) {
        double probability = 0;
        for (unsigned subset = 0; subset < 8; ++subset) {
          unsigned parity = 0;
          for (unsigned bits = subset & mask; bits; bits >>= 1)
            parity ^= bits & 1U;
          probability += (parity ? -1 : 1) * moments[subset] / 8;
        }
        if (probability <= STEANE_EXACT_EXPECTATION_TOLERANCE)
          continue;
        const auto signs = SteaneSyndromeSignsFromMask(mask);
        const std::array<std::int8_t, 3> positive{1, 1, 1};
        diagnostic->recoveryBranches.push_back(
            {block,
             family,
             mask,
             probability,
             BuildTerminalRecoveryCorrectionPauli(
                 block,
                 (family == DetectorFamily::XCheck) ? signs : positive,
                 (family == DetectorFamily::ZCheck) ? signs : positive)});
      }
    }
  }
}

const SteaneSyndromeMeasurementRecord* FindPreviousSteaneSyndromeRecord(
    const std::vector<SteaneSyndromeMeasurementRecord>& syndromeRecords,
    const SteaneSyndromeMeasurementRecord& record) {
  if (record.roundIndex < 0) {
    return nullptr;
  }

  const SteaneSyndromeMeasurementRecord* previousBodyRecord = nullptr;
  for (const SteaneSyndromeMeasurementRecord& candidate : syndromeRecords) {
    if (candidate.logicalBlockId != record.logicalBlockId || candidate.syndromeType != record.syndromeType ||
        candidate.checkIndex != record.checkIndex || candidate.roundIndex < 0) {
      continue;
    }
    if (candidate.bodySyndromeMeasurementOrdinal >= record.bodySyndromeMeasurementOrdinal) {
      continue;
    }
    if (previousBodyRecord == nullptr ||
        candidate.bodySyndromeMeasurementOrdinal > previousBodyRecord->bodySyndromeMeasurementOrdinal) {
      previousBodyRecord = &candidate;
    }
  }
  if (previousBodyRecord != nullptr) {
    return previousBodyRecord;
  }

  if (record.roundIndex > 0) {
    const int previousRoundIndex = record.roundIndex - 1;
    for (const SteaneSyndromeMeasurementRecord& candidate : syndromeRecords) {
      if (candidate.logicalBlockId == record.logicalBlockId && candidate.syndromeType == record.syndromeType &&
          candidate.checkIndex == record.checkIndex && candidate.roundIndex == previousRoundIndex) {
        return &candidate;
      }
    }
  }

  for (const SteaneSyndromeMeasurementRecord& candidate : syndromeRecords) {
    if (candidate.logicalBlockId == record.logicalBlockId && candidate.syndromeType == record.syndromeType &&
        candidate.checkIndex == record.checkIndex && candidate.roundIndex == STEANE_INIT_SYNDROME_ROUND_INDEX) {
      return &candidate;
    }
  }
  return nullptr;
}

Detector FindLastSteaneSyndromeDetector(
    const std::vector<SteaneSyndromeMeasurementRecord>& syndromeRecords,
    const std::size_t logicalBlockId,
    const char syndromeType,
    const std::size_t checkIndex) {
  int maxRoundIndex = -1;
  const SteaneSyndromeMeasurementRecord* matchedRecord = nullptr;
  for (const SteaneSyndromeMeasurementRecord& record : syndromeRecords) {
    if (record.logicalBlockId != logicalBlockId || record.syndromeType != syndromeType ||
        record.checkIndex != checkIndex) {
      continue;
    }
    if (record.roundIndex >= maxRoundIndex) {
      maxRoundIndex = record.roundIndex;
      matchedRecord = &record;
    }
  }
  if (matchedRecord == nullptr) {
    return {};
  }
  return matchedRecord->detectorIdentity;
}

std::array<int, 3> SteaneParitySyndromeFromDataBits(const std::array<int, 7>& measurementBits) {
  return SteaneParitySyndromeFromBits(measurementBits);
}

std::array<int, 3> SteaneParitySyndromeFromBits(const std::array<int, 7>& bits) {
  std::array<int, 3> syndromeBits{};
  for (std::size_t checkIndex = 0; checkIndex < STEANE_CHECK_DATA_INDICES.size(); ++checkIndex) {
    int parity = 0;
    for (const std::size_t dataIndex : STEANE_CHECK_DATA_INDICES[checkIndex]) {
      parity ^= bits[dataIndex] & 1;
    }
    syndromeBits[checkIndex] = parity;
  }
  return syndromeBits;
}

std::array<int, 3> SteaneParitySyndromeFromBits(const std::array<uint8_t, 7>& bits) {
  std::array<int, 7> integerBits{};
  for (std::size_t dataIndex = 0; dataIndex < integerBits.size(); ++dataIndex) {
    integerBits[dataIndex] = static_cast<int>(bits[dataIndex] & 1U);
  }
  return SteaneParitySyndromeFromBits(integerBits);
}

std::pair<bool, std::size_t> FindSteaneDataIndexForSyndromeBits(const std::array<int, 3>& syndromeBits) {
  if (syndromeBits[0] == 0 && syndromeBits[1] == 0 && syndromeBits[2] == 0) {
    return {false, 0};
  }
  const std::size_t dataQubitCount = STEANE_DATA_QUBIT_COUNT;
  for (std::size_t candidate = 0; candidate < dataQubitCount; ++candidate) {
    bool matchesSyndrome = true;
    for (std::size_t checkIndex = 0; checkIndex < STEANE_CHECK_DATA_INDICES.size(); ++checkIndex) {
      const auto& checkSupport = STEANE_CHECK_DATA_INDICES[checkIndex];
      const bool candidateInCheck =
          (std::find(checkSupport.begin(), checkSupport.end(), candidate) != checkSupport.end());
      if ((candidateInCheck ? 1 : 0) != syndromeBits[checkIndex]) {
        matchesSyndrome = false;
        break;
      }
    }
    if (matchesSyndrome) {
      return {true, candidate};
    }
  }
  return {false, 0};
}

std::array<int, 7> HammingCorrectSteaneDataMeasurementBits(std::array<int, 7> measurementBits) {
  const std::array<int, 3> syndrome = SteaneParitySyndromeFromDataBits(measurementBits);
  const auto [hasError, errorIndex] = FindSteaneDataIndexForSyndromeBits(syndrome);
  if (hasError) {
    measurementBits[errorIndex] ^= 1;
  }
  return measurementBits;
}

std::array<std::int8_t, 3> SteaneSyndromeSignsFromMask(const int mask) {
  std::array<std::int8_t, 3> signs{1, 1, 1};
  for (std::size_t checkIndex = 0; checkIndex < STEANE_CHECK_DATA_INDICES.size(); ++checkIndex) {
    if (((mask >> checkIndex) & 1) != 0) {
      signs[checkIndex] = -1;
    }
  }
  return signs;
}

bool PauliLettersAnticommute(const char left, const char right) {
  if (left == right || left == 'I' || right == 'I') {
    return false;
  }
  return true;
}

bool PauliOperatorsAnticommute(const PauliOperator& left, const PauliOperator& right) {
  int anticommutingSites = 0;
  for (const auto& [qubit, leftLetter] : left.second) {
    const auto rightIt = right.second.find(qubit);
    if (rightIt == right.second.end()) {
      continue;
    }
    if (PauliLettersAnticommute(leftLetter, rightIt->second)) {
      anticommutingSites ^= 1;
    }
  }
  return anticommutingSites != 0;
}

double ClampNear(const double value, const double lower, const double upper) {
  if (value < lower && value >= lower - STEANE_EXACT_EXPECTATION_TOLERANCE) {
    return lower;
  }
  if (value > upper && value <= upper + STEANE_EXACT_EXPECTATION_TOLERANCE) {
    return upper;
  }
  return value;
}

bool SteaneCode::UsesReadoutParityFaultModel() const {
  return true;
}

FidelityPredictor SteaneCode::GetFidelityPredictor(
    const std::string& args, const FidelityFitRequest& request) {
  (void)args;
  return GetLogisticFidelityPredictor(request);
}
