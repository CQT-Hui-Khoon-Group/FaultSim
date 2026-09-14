////////////////////////////////////////////////////////////
/// @file ExperimentHelpers.cpp
/// @brief Internal helper routines used by Experiment implementation.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Experiment/Experiment.hpp>

#include <zstd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <execution>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace {

////////////////////////////////////////////////////////////
/// @brief Compression level for accepted-trial and rejection-configuration frames.
////////////////////////////////////////////////////////////
constexpr int zstandardCompressionLevel = 9;

////////////////////////////////////////////////////////////
/// @brief Appends an unsigned base-128 integer, least-significant group first.
/// @param payload Destination byte buffer, extended in place.
/// @param value Integer to encode.
////////////////////////////////////////////////////////////
void AppendVarUint(std::vector<std::uint8_t>& payload, std::uint64_t value) {
  while (value >= 0x80) {
    payload.push_back(static_cast<std::uint8_t>(value) | 0x80);
    value >>= 7;
  }
  payload.push_back(static_cast<std::uint8_t>(value));
}

////////////////////////////////////////////////////////////
/// @brief Decodes a base-128 integer, rejecting truncation and overflow.
/// @param payload Source byte buffer.
/// @param offset Cursor advanced past the encoded integer.
/// @param fieldName Field description included in errors.
/// @return Decoded unsigned integer.
/// @throws std::runtime_error For malformed or truncated input.
////////////////////////////////////////////////////////////
std::uint64_t ReadVarUint(
    const std::vector<std::uint8_t>& payload,
    std::size_t& offset,
    const std::string_view fieldName) {
  std::uint64_t value = 0;
  for (unsigned shift = 0; shift < 64; shift += 7) {
    if (offset >= payload.size()) {
      throw std::runtime_error(
          "Compressed experiment data ends while reading " + std::string(fieldName) + ".");
    }
    const std::uint8_t byte = payload[offset++];
    if (shift == 63 && (byte & 0x7f) > 1) {
      throw std::runtime_error(
          "Compressed experiment data contains an overflowing " + std::string(fieldName) + ".");
    }
    value |= static_cast<std::uint64_t>(byte & 0x7f) << shift;
    if ((byte & 0x80) == 0) {
      return value;
    }
  }
  throw std::runtime_error(
      "Compressed experiment data contains an invalid " + std::string(fieldName) + ".");
}

////////////////////////////////////////////////////////////
/// @brief Appends a fixed-width value in host binary representation.
/// @tparam T Trivially copyable serialized value type.
/// @param payload Destination byte buffer, extended in place.
/// @param value Value whose object bytes are copied.
////////////////////////////////////////////////////////////
template <typename T>
void AppendPod(std::vector<std::uint8_t>& payload, const T& value) {
  const std::size_t oldSize = payload.size();
  payload.resize(oldSize + sizeof(T));
  std::memcpy(payload.data() + oldSize, &value, sizeof(T));
}

////////////////////////////////////////////////////////////
/// @brief Reads a fixed-width value in host binary representation.
/// @tparam T Trivially copyable serialized value type.
/// @param payload Source byte buffer.
/// @param offset Cursor advanced by sizeof(T).
/// @param fieldName Field description included in errors.
/// @return Decoded value.
/// @throws std::runtime_error If too few bytes remain.
////////////////////////////////////////////////////////////
template <typename T>
T ReadPod(
    const std::vector<std::uint8_t>& payload,
    std::size_t& offset,
    const std::string_view fieldName) {
  if (payload.size() - std::min(offset, payload.size()) < sizeof(T)) {
    throw std::runtime_error(
        "Compressed experiment data ends while reading " + std::string(fieldName) + ".");
  }
  T value;
  std::memcpy(&value, payload.data() + offset, sizeof(T));
  offset += sizeof(T);
  return value;
}

////////////////////////////////////////////////////////////
/// @brief Reads a base-128 count representable as size_t.
/// @param payload Source byte buffer.
/// @param offset Cursor advanced past the count.
/// @param fieldName Field description included in errors.
/// @return Decoded count.
/// @throws std::runtime_error For malformed input or an unrepresentable count.
////////////////////////////////////////////////////////////
std::size_t ReadSize(
    const std::vector<std::uint8_t>& payload,
    std::size_t& offset,
    const std::string_view fieldName) {
  const std::uint64_t value = ReadVarUint(payload, offset, fieldName);
  if (value > std::numeric_limits<std::size_t>::max()) {
    throw std::runtime_error(
        "Compressed experiment data contains an oversized " + std::string(fieldName) + ".");
  }
  return static_cast<std::size_t>(value);
}

////////////////////////////////////////////////////////////
/// @brief Appends sorted schedule-index deltas and labels for one cycle side.
/// @param payload Destination byte buffer, extended in place.
/// @param cycleFaults Parallel schedule-index and label-index vectors; not modified.
/// @throws std::runtime_error If the vector lengths differ.
////////////////////////////////////////////////////////////
void AppendCompactCycleFaults(
    std::vector<std::uint8_t>& payload,
    const std::pair<std::vector<std::size_t>, std::vector<std::uint16_t>>& cycleFaults) {
  if (cycleFaults.first.size() != cycleFaults.second.size()) {
    throw std::runtime_error(
        "Cannot serialize a fault configuration with mismatched location and label counts.");
  }
  std::vector<std::pair<std::size_t, std::uint16_t>> orderedFaults;
  orderedFaults.reserve(cycleFaults.first.size());
  for (std::size_t index = 0; index < cycleFaults.first.size(); ++index) {
    orderedFaults.emplace_back(cycleFaults.first[index], cycleFaults.second[index]);
  }
  std::sort(orderedFaults.begin(), orderedFaults.end());

  AppendVarUint(payload, orderedFaults.size());
  std::size_t previousScheduleIndex = 0;
  for (std::size_t index = 0; index < orderedFaults.size(); ++index) {
    const auto [scheduleIndex, labelIndex] = orderedFaults[index];
    const std::size_t scheduleDelta = index == 0
        ? scheduleIndex
        : scheduleIndex - previousScheduleIndex;
    AppendVarUint(payload, scheduleDelta);
    AppendVarUint(payload, labelIndex);
    previousScheduleIndex = scheduleIndex;
  }
}

////////////////////////////////////////////////////////////
/// @brief Appends sorted cycle deltas followed by before/after fault lists.
/// @param payload Destination byte buffer, extended in place.
/// @param faultConfiguration Configuration to encode without modifying its ordering.
/// @see WriteCompressedTrialDataBatch
////////////////////////////////////////////////////////////
void AppendCompactFaultConfiguration(
    std::vector<std::uint8_t>& payload,
    const SampledFaultConfiguration& faultConfiguration) {
  std::vector<std::uint64_t> cycleIndices;
  cycleIndices.reserve(faultConfiguration.size());
  for (const auto& [cycleIndex, cycleFaults] : faultConfiguration) {
    (void)cycleFaults;
    cycleIndices.push_back(cycleIndex);
  }
  std::sort(cycleIndices.begin(), cycleIndices.end());

  AppendVarUint(payload, cycleIndices.size());
  std::uint64_t previousCycleIndex = 0;
  for (std::size_t index = 0; index < cycleIndices.size(); ++index) {
    const std::uint64_t cycleIndex = cycleIndices[index];
    const std::uint64_t cycleDelta = index == 0
        ? cycleIndex
        : cycleIndex - previousCycleIndex;
    AppendVarUint(payload, cycleDelta);
    const auto& cycleFaults = faultConfiguration.at(cycleIndex);
    AppendCompactCycleFaults(payload, cycleFaults.first);
    AppendCompactCycleFaults(payload, cycleFaults.second);
    previousCycleIndex = cycleIndex;
  }
}

////////////////////////////////////////////////////////////
/// @brief Decodes the fault list for one side of a cycle.
/// @param payload Source byte buffer.
/// @param offset Cursor advanced past the fault list.
/// @return Parallel schedule-index and label-index vectors.
/// @throws std::runtime_error For malformed counts, deltas, labels, or truncation.
////////////////////////////////////////////////////////////
std::pair<std::vector<std::size_t>, std::vector<std::uint16_t>> ReadCompactCycleFaults(
    const std::vector<std::uint8_t>& payload,
    std::size_t& offset) {
  const std::size_t faultCount = ReadSize(payload, offset, "cycle fault count");
  if (faultCount > payload.size() - offset) {
    throw std::runtime_error(
        "Compressed experiment data contains an impossible cycle fault count.");
  }
  std::pair<std::vector<std::size_t>, std::vector<std::uint16_t>> cycleFaults;
  cycleFaults.first.reserve(faultCount);
  cycleFaults.second.reserve(faultCount);
  std::size_t previousScheduleIndex = 0;
  for (std::size_t index = 0; index < faultCount; ++index) {
    const std::size_t scheduleDelta = ReadSize(payload, offset, "fault schedule delta");
    if (index != 0 && scheduleDelta > std::numeric_limits<std::size_t>::max() - previousScheduleIndex) {
      throw std::runtime_error(
          "Compressed experiment data contains an overflowing fault schedule index.");
    }
    const std::size_t scheduleIndex = index == 0
        ? scheduleDelta
        : previousScheduleIndex + scheduleDelta;
    const std::uint64_t labelIndex = ReadVarUint(payload, offset, "fault label index");
    if (labelIndex > std::numeric_limits<std::uint16_t>::max()) {
      throw std::runtime_error(
          "Compressed experiment data contains an oversized fault label index.");
    }
    cycleFaults.first.push_back(scheduleIndex);
    cycleFaults.second.push_back(static_cast<std::uint16_t>(labelIndex));
    previousScheduleIndex = scheduleIndex;
  }
  return cycleFaults;
}

////////////////////////////////////////////////////////////
/// @brief Decodes cycle deltas and both fault lists for one configuration.
/// @param payload Source byte buffer.
/// @param offset Cursor advanced past the configuration.
/// @return Reconstructed configuration keyed by cycle index.
/// @throws std::runtime_error For malformed input, overflow, or duplicate cycles.
////////////////////////////////////////////////////////////
SampledFaultConfiguration ReadCompactFaultConfiguration(
    const std::vector<std::uint8_t>& payload,
    std::size_t& offset) {
  const std::size_t cycleCount = ReadSize(payload, offset, "fault-configuration cycle count");
  if (cycleCount > payload.size() - offset) {
    throw std::runtime_error(
        "Compressed experiment data contains an impossible cycle count.");
  }
  SampledFaultConfiguration faultConfiguration;
  faultConfiguration.reserve(cycleCount);
  std::uint64_t previousCycleIndex = 0;
  for (std::size_t index = 0; index < cycleCount; ++index) {
    const std::uint64_t cycleDelta = ReadVarUint(payload, offset, "fault cycle delta");
    if (index != 0 && cycleDelta > std::numeric_limits<std::uint64_t>::max() - previousCycleIndex) {
      throw std::runtime_error(
          "Compressed experiment data contains an overflowing fault cycle index.");
    }
    const std::uint64_t cycleIndex = index == 0
        ? cycleDelta
        : previousCycleIndex + cycleDelta;
    auto preCycleFaults = ReadCompactCycleFaults(payload, offset);
    auto postCycleFaults = ReadCompactCycleFaults(payload, offset);
    if (!faultConfiguration.emplace(
            cycleIndex,
            std::make_pair(std::move(preCycleFaults), std::move(postCycleFaults))).second) {
      throw std::runtime_error(
          "Compressed experiment data contains a duplicate fault cycle.");
    }
    previousCycleIndex = cycleIndex;
  }
  return faultConfiguration;
}

////////////////////////////////////////////////////////////
/// @brief Appends a host uint64_t byte count and one Zstandard frame.
/// @param out Binary output stream positioned at the append location.
/// @param payload Complete uncompressed batch payload.
/// @throws std::runtime_error If compression or writing fails.
////////////////////////////////////////////////////////////
void WriteCompressedPayload(
    std::ostream& out,
    const std::vector<std::uint8_t>& payload) {
  std::vector<std::uint8_t> compressed(ZSTD_compressBound(payload.size()));
  const std::size_t compressedSize = ZSTD_compress(
      compressed.data(),
      compressed.size(),
      payload.data(),
      payload.size(),
      zstandardCompressionLevel);
  if (ZSTD_isError(compressedSize)) {
    throw std::runtime_error(
        "Zstandard compression failed: " +
        std::string(ZSTD_getErrorName(compressedSize)));
  }
  const std::uint64_t storedCompressedSize = compressedSize;
  out.write(reinterpret_cast<const char*>(&storedCompressedSize), sizeof(storedCompressedSize));
  out.write(reinterpret_cast<const char*>(compressed.data()), static_cast<std::streamsize>(compressedSize));
  if (!out) {
    throw std::runtime_error("Failed to append compressed experiment data.");
  }
}

////////////////////////////////////////////////////////////
/// @brief Reads and validates one size-prefixed Zstandard frame.
/// @param in Binary input stream positioned at a size prefix.
/// @param payload Destination cleared before reading and filled with decoded bytes.
/// @return False if the initial peek reports EOF; true after decoding a complete frame.
/// @throws std::runtime_error For invalid sizes, a malformed frame, or decompression failure.
////////////////////////////////////////////////////////////
bool ReadCompressedPayload(
    std::istream& in,
    std::vector<std::uint8_t>& payload) {
  payload.clear();
  if (in.peek() == std::char_traits<char>::eof()) {
    return false;
  }

  std::uint64_t storedCompressedSize = 0;
  in.read(reinterpret_cast<char*>(&storedCompressedSize), sizeof(storedCompressedSize));
  if (!in) {
    throw std::runtime_error(
        "Compressed experiment data contains a truncated frame-size prefix.");
  }
  if (storedCompressedSize == 0 ||
      storedCompressedSize > std::numeric_limits<std::size_t>::max() ||
      storedCompressedSize > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max())) {
    throw std::runtime_error(
        "Compressed experiment data contains an invalid frame size.");
  }

  std::vector<std::uint8_t> compressed(static_cast<std::size_t>(storedCompressedSize));
  in.read(
      reinterpret_cast<char*>(compressed.data()),
      static_cast<std::streamsize>(compressed.size()));
  if (!in) {
    throw std::runtime_error(
        "Compressed experiment data contains a truncated Zstandard frame.");
  }
  const std::size_t actualFrameSize = ZSTD_findFrameCompressedSize(
      compressed.data(),
      compressed.size());
  if (ZSTD_isError(actualFrameSize) || actualFrameSize != compressed.size()) {
    throw std::runtime_error(
        "Compressed experiment data contains an invalid Zstandard frame.");
  }
  const unsigned long long decompressedSize = ZSTD_getFrameContentSize(
      compressed.data(),
      compressed.size());
  if (decompressedSize == ZSTD_CONTENTSIZE_ERROR ||
      decompressedSize == ZSTD_CONTENTSIZE_UNKNOWN ||
      decompressedSize > std::numeric_limits<std::size_t>::max()) {
    throw std::runtime_error(
        "Compressed experiment data does not contain a valid payload size.");
  }

  payload.resize(static_cast<std::size_t>(decompressedSize));
  const std::size_t decodedSize = ZSTD_decompress(
      payload.data(),
      payload.size(),
      compressed.data(),
      compressed.size());
  if (ZSTD_isError(decodedSize) || decodedSize != payload.size()) {
    throw std::runtime_error(
        "Zstandard decompression failed: " +
        std::string(ZSTD_getErrorName(decodedSize)));
  }
  return true;
}

////////////////////////////////////////////////////////////
/// @brief Rejects bytes remaining after the expected payload has been decoded.
/// @param payload Decoded byte buffer.
/// @param offset Cursor expected to equal the payload size.
/// @throws std::runtime_error If the cursor is not at the payload end.
////////////////////////////////////////////////////////////
void RequirePayloadEnd(
    const std::vector<std::uint8_t>& payload,
    const std::size_t offset) {
  if (offset != payload.size()) {
    throw std::runtime_error(
        "Compressed experiment data contains trailing payload bytes.");
  }
}

}  // namespace

std::filesystem::path TrialStorageFile(const std::string& backend,
    std::size_t faultCount, const std::string& suffix) {
  if (backend == "StabilizerState") {
    return std::to_string(faultCount) + "_" + suffix;
  }
  return std::filesystem::path("Direct") /
      (suffix == "cumulative_stats.bin" ? suffix : "trials_" + suffix);
}

void WriteCompressedTrialDataBatch(
    std::ostream& out,
    const std::vector<TrialData>& trialData) {
  std::vector<std::uint8_t> payload;
  AppendVarUint(payload, trialData.size());
  for (const auto& trial : trialData) {
    AppendPod(payload, trial.randomSeed);
    AppendPod(payload, trial.trialWeight);
    AppendPod(payload, trial.trialExpectation);
    AppendPod(payload, trial.configurationAcceptanceProbability);
    AppendVarUint(payload, trial.trialFaultConfiguration.size());
    for (const auto& faultConfiguration : trial.trialFaultConfiguration) {
      AppendCompactFaultConfiguration(payload, faultConfiguration);
    }
  }
  WriteCompressedPayload(out, payload);
}

bool ReadCompressedTrialDataBatch(
    std::istream& in,
    std::vector<TrialData>& trialData) {
  trialData.clear();
  std::vector<std::uint8_t> payload;
  if (!ReadCompressedPayload(in, payload)) {
    return false;
  }
  std::size_t offset = 0;
  const std::size_t trialCount = ReadSize(payload, offset, "trial count");
  if (trialCount > payload.size() - offset) {
    throw std::runtime_error(
        "Compressed experiment data contains an impossible trial count.");
  }
  trialData.reserve(trialCount);
  for (std::size_t index = 0; index < trialCount; ++index) {
    TrialData trial;
    trial.randomSeed = ReadPod<std::uint64_t>(payload, offset, "trial seed");
    trial.trialWeight = ReadPod<double>(payload, offset, "trial weight");
    trial.trialExpectation = ReadPod<double>(payload, offset, "trial expectation");
    trial.configurationAcceptanceProbability = ReadPod<double>(
        payload,
        offset,
        "configuration acceptance probability");
    const std::size_t configurationCount = ReadSize(
        payload,
        offset,
        "trial fault-configuration count");
    if (configurationCount > payload.size() - offset) {
      throw std::runtime_error(
          "Compressed experiment data contains an impossible trial configuration count.");
    }
    trial.trialFaultConfiguration.reserve(configurationCount);
    for (std::size_t configurationIndex = 0;
         configurationIndex < configurationCount;
         ++configurationIndex) {
      trial.trialFaultConfiguration.push_back(
          ReadCompactFaultConfiguration(payload, offset));
    }
    trialData.push_back(std::move(trial));
  }
  RequirePayloadEnd(payload, offset);
  return true;
}

void WriteCompressedRejectedConfigurationBatch(
    std::ostream& out,
    const std::vector<RejectedTrialData>& configurations) {
  std::vector<std::uint8_t> payload;
  AppendVarUint(payload, configurations.size());
  for (const auto& configuration : configurations) {
    AppendPod(payload, configuration.randomSeed);
    AppendCompactFaultConfiguration(payload, configuration.faultConfiguration);
  }
  WriteCompressedPayload(out, payload);
}

bool ReadCompressedRejectedConfigurationBatch(
    std::istream& in,
    std::vector<RejectedTrialData>& configurations) {
  configurations.clear();
  std::vector<std::uint8_t> payload;
  if (!ReadCompressedPayload(in, payload)) {
    return false;
  }
  std::size_t offset = 0;
  const std::size_t configurationCount = ReadSize(
      payload,
      offset,
      "rejected-configuration count");
  if (configurationCount > payload.size() - offset) {
    throw std::runtime_error(
        "Compressed experiment data contains an impossible rejected-configuration count.");
  }
  configurations.reserve(configurationCount);
  for (std::size_t index = 0; index < configurationCount; ++index) {
    const auto seed = ReadPod<std::uint64_t>(payload, offset, "rejected trial seed");
    configurations.push_back({ReadCompactFaultConfiguration(payload, offset), seed});
  }
  RequirePayloadEnd(payload, offset);
  return true;
}

void AccumulateExperimentStats(
    ExperimentStats& stats,
    const double trialWeight,
    const double trialExpectation,
    const double trialCountContribution,
    const double configurationAttemptContribution) {
  stats.totalWeightSum += trialWeight;
  stats.totalSqrWeightSum += trialWeight * trialWeight;
  stats.totalWeightExpectSum += trialWeight * trialExpectation;
  stats.totalSqrWeightExpectSum += trialWeight * trialWeight * trialExpectation;
  stats.totalSqrWeightSqrExpectSum +=
      trialWeight * trialWeight * trialExpectation * trialExpectation;
  stats.totalNumTrials += trialCountContribution;
  stats.totalExpectationSum += trialExpectation * trialCountContribution;
  stats.totalConfigurationAttempts += configurationAttemptContribution;
}

void WriteExperimentStatsToFile(
    const std::filesystem::path& path,
    const ExperimentStats& data) {
  std::ofstream fout(path, std::ios::binary);
  if (!fout.is_open()) {
    throw std::runtime_error("WriteExperimentStatsToFile - Failed to open file: " + path.string());
  }

  fout.write(reinterpret_cast<const char*>(&data.totalWeightSum), sizeof(double));
  fout.write(reinterpret_cast<const char*>(&data.totalSqrWeightSum), sizeof(double));
  fout.write(reinterpret_cast<const char*>(&data.totalWeightExpectSum), sizeof(double));
  fout.write(reinterpret_cast<const char*>(&data.totalSqrWeightExpectSum), sizeof(double));
  fout.write(reinterpret_cast<const char*>(&data.totalSqrWeightSqrExpectSum), sizeof(double));
  fout.write(reinterpret_cast<const char*>(&data.totalNumTrials), sizeof(double));
  fout.write(reinterpret_cast<const char*>(&data.totalExpectationSum), sizeof(double));
  fout.write(reinterpret_cast<const char*>(&data.totalConfigurationAttempts), sizeof(double));
}

ExperimentStats ReadExperimentStatsFromFile(const std::filesystem::path& path) {
  std::ifstream fin(path, std::ios::binary);
  if (!fin.is_open()) {
    throw std::runtime_error("ReadExperimentStatsFromFile - Failed to open file: " + path.string());
  }

  constexpr std::uintmax_t legacyBatchStatsFileSize = 6 * sizeof(double);
  constexpr std::uintmax_t legacyConfigurationAttemptStatsFileSize = 7 * sizeof(double);
  constexpr std::uintmax_t currentStatsFileSize = 8 * sizeof(double);
  const std::uintmax_t statsFileSize = std::filesystem::file_size(path);
  if (statsFileSize != legacyBatchStatsFileSize &&
      statsFileSize != legacyConfigurationAttemptStatsFileSize &&
      statsFileSize != currentStatsFileSize) {
    throw std::runtime_error("ReadExperimentStatsFromFile - Unexpected stats file size: " + path.string());
  }

  ExperimentStats data;
  fin.read(reinterpret_cast<char*>(&data.totalWeightSum), sizeof(double));
  fin.read(reinterpret_cast<char*>(&data.totalSqrWeightSum), sizeof(double));
  fin.read(reinterpret_cast<char*>(&data.totalWeightExpectSum), sizeof(double));
  fin.read(reinterpret_cast<char*>(&data.totalSqrWeightExpectSum), sizeof(double));
  fin.read(reinterpret_cast<char*>(&data.totalSqrWeightSqrExpectSum), sizeof(double));
  fin.read(reinterpret_cast<char*>(&data.totalNumTrials), sizeof(double));
  if (statsFileSize == legacyBatchStatsFileSize) {
    data.totalExpectationSum = std::numeric_limits<double>::quiet_NaN();
  } else if (statsFileSize == legacyConfigurationAttemptStatsFileSize) {
    fin.read(reinterpret_cast<char*>(&data.totalConfigurationAttempts), sizeof(double));
    data.totalExpectationSum = std::numeric_limits<double>::quiet_NaN();
  } else if (statsFileSize == currentStatsFileSize) {
    fin.read(reinterpret_cast<char*>(&data.totalExpectationSum), sizeof(double));
    fin.read(reinterpret_cast<char*>(&data.totalConfigurationAttempts), sizeof(double));
  }
  return data;
}

ExperimentStats SumExperimentStats(
    const std::vector<ExperimentStats>& stats) {
  ExperimentStats total;
  for (const auto& stat : stats) {
    total.totalWeightSum += stat.totalWeightSum;
    total.totalSqrWeightSum += stat.totalSqrWeightSum;
    total.totalWeightExpectSum += stat.totalWeightExpectSum;
    total.totalSqrWeightExpectSum += stat.totalSqrWeightExpectSum;
    total.totalSqrWeightSqrExpectSum += stat.totalSqrWeightSqrExpectSum;
    total.totalNumTrials += stat.totalNumTrials;
    total.totalExpectationSum += stat.totalExpectationSum;
    total.totalConfigurationAttempts += stat.totalConfigurationAttempts;
  }
  return total;
}

void WriteStratifiedRejectionResults(
    const std::filesystem::path& filename,
    const std::map<std::int64_t, std::map<std::size_t, ExperimentStats>>& allResults) {
  std::ofstream out(filename, std::ios::binary);
  if (!out.is_open()) {
    throw std::runtime_error("WriteStratifiedRejectionResults: Failed to open file for writing: " + filename.string());
  }

  std::size_t outerSize = allResults.size();
  out.write(reinterpret_cast<const char*>(&outerSize), sizeof(std::size_t));

  for (const auto& [lane, faultCountMap] : allResults) {
    const double targetChannelInfidelity = RepresentativeDouble(lane);
    out.write(reinterpret_cast<const char*>(&targetChannelInfidelity), sizeof(double));

    std::size_t innerSize = faultCountMap.size();
    out.write(reinterpret_cast<const char*>(&innerSize), sizeof(std::size_t));

    for (const auto& [faultCount, stats] : faultCountMap) {
      out.write(reinterpret_cast<const char*>(&faultCount), sizeof(std::size_t));
      out.write(reinterpret_cast<const char*>(&stats.totalWeightSum), sizeof(double));
      out.write(reinterpret_cast<const char*>(&stats.totalSqrWeightSum), sizeof(double));
      out.write(reinterpret_cast<const char*>(&stats.totalWeightExpectSum), sizeof(double));
      out.write(reinterpret_cast<const char*>(&stats.totalSqrWeightExpectSum), sizeof(double));
      out.write(reinterpret_cast<const char*>(&stats.totalSqrWeightSqrExpectSum), sizeof(double));
      out.write(reinterpret_cast<const char*>(&stats.totalNumTrials), sizeof(double));
      out.write(reinterpret_cast<const char*>(&stats.totalExpectationSum), sizeof(double));
      out.write(reinterpret_cast<const char*>(&stats.totalConfigurationAttempts), sizeof(double));
    }
  }
}

bool StratifiedResultsFileMatchesStatsValueCount(
    const std::filesystem::path& filename,
    const std::size_t statsValueCount) {
  std::ifstream probe(filename, std::ios::binary);
  if (!probe.is_open()) {
    return false;
  }

  const auto fileSize = static_cast<std::streamoff>(std::filesystem::file_size(filename));
  std::size_t outerSize = 0;
  probe.read(reinterpret_cast<char*>(&outerSize), sizeof(std::size_t));
  if (!probe) {
    return false;
  }

  for (std::size_t i = 0; i < outerSize; ++i) {
    double targetChannelInfidelityFromFile = 0.0;
    std::size_t innerSize = 0;
    probe.read(reinterpret_cast<char*>(&targetChannelInfidelityFromFile), sizeof(double));
    probe.read(reinterpret_cast<char*>(&innerSize), sizeof(std::size_t));
    if (!probe) {
      return false;
    }
    const auto recordSize = static_cast<std::streamoff>(
        sizeof(std::size_t) + statsValueCount * sizeof(double));
    const auto skipSize = static_cast<std::streamoff>(innerSize) * recordSize;
    probe.seekg(skipSize, std::ios::cur);
    if (!probe) {
      return false;
    }
  }

  return probe.tellg() == fileSize;
}

std::size_t StratifiedResultsStatsValueCount(
    const std::filesystem::path& filename) {
  if (StratifiedResultsFileMatchesStatsValueCount(filename, 8)) {
    return 8;
  }
  if (StratifiedResultsFileMatchesStatsValueCount(filename, 7)) {
    return 7;
  }
  throw std::runtime_error("ReadStratifiedRejectionResults: Unexpected stats file size: " + filename.string());
}

std::map<std::int64_t, std::map<std::size_t, ExperimentStats>> ReadStratifiedRejectionResults(
    const std::filesystem::path& filename) {
  std::ifstream in(filename, std::ios::binary);
  if (!in.is_open()) {
    throw std::runtime_error("ReadStratifiedRejectionResults: Failed to open file " + filename.string());
  }

  std::map<std::int64_t, std::map<std::size_t, ExperimentStats>> allResults;
  const std::size_t statsValueCount = StratifiedResultsStatsValueCount(filename);

  std::size_t outerSize = 0;
  in.read(reinterpret_cast<char*>(&outerSize), sizeof(std::size_t));

  for (std::size_t i = 0; i < outerSize; ++i) {
    double targetChannelInfidelityFromFile = 0.0;
    in.read(reinterpret_cast<char*>(&targetChannelInfidelityFromFile), sizeof(double));
    const std::int64_t lane = QuantizeDouble(targetChannelInfidelityFromFile);

    std::size_t innerSize = 0;
    in.read(reinterpret_cast<char*>(&innerSize), sizeof(std::size_t));

    for (std::size_t j = 0; j < innerSize; ++j) {
      std::size_t faultCount = 0;
      ExperimentStats stats;

      in.read(reinterpret_cast<char*>(&faultCount), sizeof(std::size_t));
      in.read(reinterpret_cast<char*>(&stats.totalWeightSum), sizeof(double));
      in.read(reinterpret_cast<char*>(&stats.totalSqrWeightSum), sizeof(double));
      in.read(reinterpret_cast<char*>(&stats.totalWeightExpectSum), sizeof(double));
      in.read(reinterpret_cast<char*>(&stats.totalSqrWeightExpectSum), sizeof(double));
      in.read(reinterpret_cast<char*>(&stats.totalSqrWeightSqrExpectSum), sizeof(double));
      in.read(reinterpret_cast<char*>(&stats.totalNumTrials), sizeof(double));
      if (statsValueCount == 7) {
        in.read(reinterpret_cast<char*>(&stats.totalConfigurationAttempts), sizeof(double));
        stats.totalExpectationSum = std::numeric_limits<double>::quiet_NaN();
      } else {
        in.read(reinterpret_cast<char*>(&stats.totalExpectationSum), sizeof(double));
        in.read(reinterpret_cast<char*>(&stats.totalConfigurationAttempts), sizeof(double));
      }

      allResults[lane][faultCount] = stats;
    }
  }

  return allResults;
}

double EvaluateFixedAsymptoteLogistic(
    const double shiftedFaultCount,
    const double asymptoteTop,
    const double asymptoteBottom,
    const double shiftB,
    const double scaleC,
    const double steepnessG) {
  const double transitionedFaultCount = std::max(0.0, shiftedFaultCount - shiftB);
  const double transitionPower = std::pow(transitionedFaultCount / scaleC, steepnessG);
  const double logisticValue =
      asymptoteBottom + (asymptoteTop - asymptoteBottom) / (1.0 + transitionPower);
  return std::clamp(logisticValue, 0.0, 1.0);
}

void LogisticFixedAsymptotes(
    const alglib::real_1d_array& coeffs,
    const alglib::real_1d_array& abscissa,
    double& ordinate,
    void* context) {
  auto* asymptotes = static_cast<double*>(context);
  ordinate = EvaluateFixedAsymptoteLogistic(
      abscissa[0],
      asymptotes[0],
      asymptotes[1],
      coeffs[0],
      coeffs[1],
      coeffs[2]);
}

void ProjectedOrderFitContext::SetProjectedFaultDistributions(
    const std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>>& distributions) {
  decltype(preparedFaultDistributions) preparedDistributions;
  preparedDistributions.reserve(distributions.size());

  for (const auto& [channelInfidelity, faultDistribution] : distributions) {
    if (!std::isfinite(channelInfidelity)) {
      throw std::runtime_error("ProjectedOrderFitContext: non-finite channel infidelity");
    }
    if (!(channelInfidelity > 0.0)) {
      continue;
    }

    double probabilitySum = 0.0;
    double expectedFaultCount = 0.0;
    std::vector<std::pair<std::size_t, double>> nonzeroProbabilities;
    for (const auto& [faultCount, probability] : faultDistribution) {
      if (!std::isfinite(probability) || probability < 0.0) {
        throw std::runtime_error("ProjectedOrderFitContext: invalid fault probability");
      }
      if (probability == 0.0) {
        continue;
      }
      nonzeroProbabilities.emplace_back(faultCount, probability);
      probabilitySum += probability;
      expectedFaultCount += probability * faultCount;
    }

    if (!std::isfinite(probabilitySum) || std::abs(probabilitySum - 1.0) > 1e-8) {
      throw std::runtime_error("ProjectedOrderFitContext: invalid probability sum");
    }
    preparedDistributions.emplace_back(
        std::log(channelInfidelity),
        std::exp(-expectedFaultCount),
        std::move(nonzeroProbabilities));
  }

  preparedFaultDistributions = std::move(preparedDistributions);
}

void ProjectedOrderLogisticObjective(
    const alglib::real_1d_array& parameters,
    alglib::real_1d_array& values,
    void* context) {
  const auto* fitContext = static_cast<const ProjectedOrderFitContext*>(context);
  fitContext->Evaluate(parameters, values, nullptr);
}

void ProjectedOrderLogisticJacobian(
    const alglib::real_1d_array& parameters,
    alglib::real_1d_array& values,
    alglib::real_2d_array& jacobian,
    void* context) {
  const auto* fitContext = static_cast<const ProjectedOrderFitContext*>(context);
  fitContext->Evaluate(parameters, values, &jacobian);
}

void ProjectedOrderFitContext::Evaluate(
    const alglib::real_1d_array& parameters,
    alglib::real_1d_array& values,
    alglib::real_2d_array* jacobian) const {
  const auto* fitContext = this;
  const double shiftB = parameters[0];
  const double scaleC = parameters[1];
  const double steepnessG = parameters[2];

  if (!std::isfinite(shiftB) || !std::isfinite(scaleC) || !std::isfinite(steepnessG) ||
      scaleC <= 0.0 || steepnessG <= 0.0) {
    throw std::runtime_error("ProjectedOrderLogisticObjective: invalid logistic parameters");
  }

  std::vector<double> logChannelInfidelities;
  std::vector<double> logLogicalInfidelities;
  std::vector<double> orderWeights;
  logChannelInfidelities.reserve(fitContext->preparedFaultDistributions.size());
  logLogicalInfidelities.reserve(fitContext->preparedFaultDistributions.size());
  orderWeights.reserve(fitContext->preparedFaultDistributions.size());
  std::vector<double> lossFractions;
  std::vector<std::array<double, 3>> lossGradients;
  std::vector<std::array<double, 3>> logLogicalGradients;
  const double logScaleC = jacobian ? std::log(scaleC) : 0.0;
  if (jacobian) {
    logLogicalGradients.reserve(preparedFaultDistributions.size());
    for (int row = 0; row < 3; ++row) {
      for (int column = 0; column < 3; ++column) {
        (*jacobian)[row][column] = 0.0;
      }
    }
  }

  for (const auto& [logChannelInfidelity, orderWeight, faultDistribution] : fitContext->preparedFaultDistributions) {
    double logicalInfidelity = 0.0;
    std::array<double, 3> logicalGradient{};
    for (const auto& [faultCount, probability] : faultDistribution) {
      const double transitionedFaultCount = (faultCount > fitContext->shiftFaultCountLeft)
          ? std::max(0.0, faultCount - fitContext->shiftFaultCountLeft - shiftB)
          : 0.0;
      if (transitionedFaultCount > 0.0) {
        if (faultCount >= lossFractions.size()) {
          if (faultCount >= lossFractions.max_size()) {
            throw std::length_error("ProjectedOrderLogisticObjective: fault count exceeds lookup capacity");
          }
          lossFractions.resize(faultCount + 1, -1.0);
          if (jacobian) {
            lossGradients.resize(faultCount + 1);
          }
        }
        double& lossFraction = lossFractions[faultCount];
        if (lossFraction < 0.0) {
          const double transitionPower = std::pow(scaleC / transitionedFaultCount, steepnessG);
          lossFraction = 1.0 / (1.0 + transitionPower);
          if (jacobian && lossFraction > 0.0) {
            const double slopeFactor = lossFraction * (transitionPower / (1.0 + transitionPower));
            lossGradients[faultCount] = {
                -slopeFactor * (steepnessG / transitionedFaultCount),
                -slopeFactor * (steepnessG / scaleC),
                slopeFactor * (std::log(transitionedFaultCount) - logScaleC)};
          }
        }
        logicalInfidelity += probability * (fitContext->asymptoteTop - fitContext->asymptoteBottom) * lossFraction;
        if (jacobian) {
          for (int column = 0; column < 3; ++column) {
            logicalGradient[column] += probability * (asymptoteTop - asymptoteBottom) * lossGradients[faultCount][column];
          }
        }
      }
    }

    if (!std::isfinite(logicalInfidelity) || logicalInfidelity < 0.0) {
      throw std::runtime_error("ProjectedOrderLogisticObjective: invalid projected infidelity");
    }
    if (logicalInfidelity == 0.0) {
      continue;
    }
    logChannelInfidelities.push_back(logChannelInfidelity);
    logLogicalInfidelities.push_back(std::log(logicalInfidelity));
    orderWeights.push_back(orderWeight);
    if (jacobian) {
      for (double& derivative : logicalGradient) {
        derivative /= logicalInfidelity;
      }
      logLogicalGradients.push_back(logicalGradient);
    }
  }

  const double maximumOrderWeight = orderWeights.empty()
      ? 0.0
      : *std::max_element(orderWeights.begin(), orderWeights.end());
  if (maximumOrderWeight > 0.0) {
    for (double& orderWeight : orderWeights) {
      orderWeight /= maximumOrderWeight;
    }
  }

  double orderWeightSum = 0.0;
  double weightedLogChannelMean = 0.0;
  double weightedLogLogicalMean = 0.0;
  for (std::size_t laneIndex = 0; laneIndex < logChannelInfidelities.size(); ++laneIndex) {
    orderWeightSum += orderWeights[laneIndex];
    weightedLogChannelMean += orderWeights[laneIndex] * logChannelInfidelities[laneIndex];
    weightedLogLogicalMean += orderWeights[laneIndex] * logLogicalInfidelities[laneIndex];
  }

  double projectedOrder = 0.0;
  if ((logChannelInfidelities.size() >= 2) && (orderWeightSum > 0.0)) {
    weightedLogChannelMean /= orderWeightSum;
    weightedLogLogicalMean /= orderWeightSum;
    double weightedCovariance = 0.0;
    double weightedChannelVariance = 0.0;
    for (std::size_t laneIndex = 0; laneIndex < logChannelInfidelities.size(); ++laneIndex) {
      const double centeredChannel =
          logChannelInfidelities[laneIndex] - weightedLogChannelMean;
      const double centeredLogical =
          logLogicalInfidelities[laneIndex] - weightedLogLogicalMean;
      weightedCovariance += orderWeights[laneIndex] * centeredChannel * centeredLogical;
      weightedChannelVariance += orderWeights[laneIndex] * centeredChannel * centeredChannel;
    }
    if (weightedChannelVariance > std::numeric_limits<double>::epsilon()) {
      projectedOrder = weightedCovariance / weightedChannelVariance;
      if (jacobian) {
        for (std::size_t laneIndex = 0; laneIndex < logChannelInfidelities.size(); ++laneIndex) {
          const double centeredChannel = logChannelInfidelities[laneIndex] - weightedLogChannelMean;
          for (int column = 0; column < 3; ++column) {
            (*jacobian)[1][column] += orderWeights[laneIndex] * centeredChannel * logLogicalGradients[laneIndex][column];
          }
        }
        for (int column = 0; column < 3; ++column) {
          (*jacobian)[1][column] /= weightedChannelVariance * projectedOrderTolerance;
        }
      }
    }
  }

  ////////////////////////////////////////////////////////////
  /// FidelityGradient takes a fault count shifted past the ideal low-fault region and its
  /// evaluated, clamped fidelity. It returns derivatives in `{B, C, G}` order, with zeros
  /// on inactive or clipped branches.
  ////////////////////////////////////////////////////////////
  const auto FidelityGradient = [&](double shiftedFaultCount, double fidelity) {
    std::array<double, 3> gradient{};
    const double transitionedFaultCount = shiftedFaultCount - shiftB;
    if (transitionedFaultCount > 0.0 && fidelity > 0.0 && fidelity < 1.0) {
      const double transitionPower = std::pow(transitionedFaultCount / scaleC, steepnessG);
      if (std::isfinite(transitionPower)) {
        const double slopeFactor = (asymptoteTop - asymptoteBottom) *
            (transitionPower / (1.0 + transitionPower)) / (1.0 + transitionPower);
        gradient = {
            slopeFactor * (steepnessG / transitionedFaultCount),
            slopeFactor * (steepnessG / scaleC),
            -slopeFactor * (std::log(transitionedFaultCount) - logScaleC)};
      }
    }
    return gradient;
  };

  double dataObjective = 0.0;
  for (std::size_t rowIndex = 0; rowIndex < fitContext->faultCounts.size(); ++rowIndex) {
    const std::size_t faultCount = fitContext->faultCounts[rowIndex];
    const double fittedFidelity = (faultCount <= fitContext->shiftFaultCountLeft)
        ? fitContext->asymptoteTop
        : EvaluateFixedAsymptoteLogistic(
              faultCount - fitContext->shiftFaultCountLeft,
              fitContext->asymptoteTop,
              fitContext->asymptoteBottom,
              shiftB,
              scaleC,
              steepnessG);
    const double residual = fittedFidelity - fitContext->observedFidelities[rowIndex];
    dataObjective += fitContext->squaredResidualWeights[rowIndex] * residual * residual;
    if (jacobian && faultCount > shiftFaultCountLeft) {
      const auto gradient = FidelityGradient(faultCount - shiftFaultCountLeft, fittedFidelity);
      for (int column = 0; column < 3; ++column) {
        (*jacobian)[0][column] += 2.0 * squaredResidualWeights[rowIndex] * residual * gradient[column];
      }
    }
  }

  double endpointExcess = 0.0;
  const double transitionAmplitude = fitContext->asymptoteTop - fitContext->asymptoteBottom;
  if (fitContext->enforceEndpoint &&
      (std::abs(transitionAmplitude) > std::numeric_limits<double>::epsilon())) {
    const double shiftedEndpoint = (fitContext->endpointFaultCount > fitContext->shiftFaultCountLeft)
        ? fitContext->endpointFaultCount - fitContext->shiftFaultCountLeft
        : 0.0;
    const double endpointFidelity = EvaluateFixedAsymptoteLogistic(
        shiftedEndpoint,
        fitContext->asymptoteTop,
        fitContext->asymptoteBottom,
        shiftB,
        scaleC,
        steepnessG);
    endpointExcess = std::clamp(
        (endpointFidelity - fitContext->asymptoteBottom) / transitionAmplitude,
        0.0,
        1.0);
    if (jacobian && endpointExcess > 0.0 && endpointExcess < 1.0) {
      const auto gradient = FidelityGradient(shiftedEndpoint, endpointFidelity);
      for (int column = 0; column < 3; ++column) {
        (*jacobian)[2][column] = gradient[column] / transitionAmplitude / endpointExcessLimit;
      }
    }
  }

  values[0] = dataObjective;
  values[1] =
      (projectedOrder - fitContext->targetOrder) / fitContext->projectedOrderTolerance;
  values[2] = endpointExcess / fitContext->endpointExcessLimit;
  if (jacobian) {
    for (int row = 0; row < 3; ++row) {
      for (int column = 0; column < 3; ++column) {
        if (!std::isfinite((*jacobian)[row][column])) {
          throw std::runtime_error("ProjectedOrderLogisticJacobian: non-finite derivative");
        }
      }
    }
  }
}

void ValidateConfidenceBandContainsMean(
    const std::string& context,
    const std::size_t faultCount,
    const double mean,
    const double lowerCI,
    const double upperCI) {
  constexpr double tolerance = 1e-12;
  if (!std::isfinite(mean) || !std::isfinite(lowerCI) || !std::isfinite(upperCI) ||
      lowerCI > upperCI + tolerance ||
      mean < lowerCI - tolerance ||
      mean > upperCI + tolerance) {
    std::ostringstream message;
    message << context
            << ": invalid confidence band at fault count " << faultCount
            << " (mean=" << mean
            << ", lowerCI=" << lowerCI
            << ", upperCI=" << upperCI << ")";
    throw std::runtime_error(message.str());
  }
}

bool InvertInformationMatrix(
    const Eigen::Matrix3d& information,
    Eigen::Matrix3d& covariance) {
  double trace = 0.0;
  for (Eigen::Index i = 0; i < 3; ++i) {
    trace += std::max(0.0, information(i, i));
  }
  const double averageDiagonal = std::max(trace / 3.0, 1.0);
  for (const double ridgeScale : {1e-10, 1e-9, 1e-8, 1e-7, 1e-6}) {
    Eigen::Matrix3d regularized = information;
    const double ridge = ridgeScale * averageDiagonal;
    for (Eigen::Index i = 0; i < 3; ++i) {
      regularized(i, i) += ridge;
    }
    const Eigen::FullPivLU<Eigen::Matrix3d> decomposition(regularized);
    if (!decomposition.isInvertible()) {
      continue;
    }
    covariance = decomposition.inverse();
    if (covariance.allFinite()) {
      return true;
    }
  }
  return false;
}

bool IsResolvedFidelityEndpoint(
    double mean,
    double variance,
    double confidenceLevel,
    double convergenceThreshold) {
  // Inspect IEEE exponent bits because fast-math may assume std::isfinite is always true.
  const auto IsFinite = [](double value) {
    return (std::bit_cast<std::uint64_t>(value) & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
  };
  if (!IsFinite(mean) || mean < 0.0 || mean > 1.0 ||
      !IsFinite(variance) || variance < 0.0) {
    return false;
  }
  const double halfCI = NormalDistributionQuantile(confidenceLevel) * std::sqrt(variance);
  const double scale = std::max(std::min(mean, 1.0 - mean), CONVERGENCE_RELATIVE_FLOOR);
  return halfCI <= convergenceThreshold ||
      (convergenceThreshold > 0.0 && halfCI / scale <= convergenceThreshold);
}

std::optional<double> ComputeUnweightedFidelity(const ExperimentStats& stats) {
  const auto IsFinite = [](double value) {
    return (std::bit_cast<std::uint64_t>(value) & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
  };
  if (!IsFinite(stats.totalNumTrials) || stats.totalNumTrials <= 0.0 ||
      !IsFinite(stats.totalExpectationSum)) {
    return std::nullopt;
  }
  const double mean = stats.totalExpectationSum / stats.totalNumTrials;
  if (!IsFinite(mean) || mean < 0.0 || mean > 1.0) {
    return std::nullopt;
  }
  return mean;
}

int ClassifyFaultStratum(
    const double mean,
    const double variance,
    const double idealLogicalSuccess,
    const bool canonicalEndpointOnly) {
  const double varianceTolerance = VARIANCE_GIVE_UP_CEILING;
  constexpr double pinTolerance = 1e-6;
  constexpr double idealTolerance = 1e-3;
  constexpr double highVarianceFraction = 0.25;

  const bool lowVariance = variance < varianceTolerance;
  if (canonicalEndpointOnly) {
    const bool nearZero = std::abs(mean) <= ANCHOR_MEAN_MATCH_TOLERANCE;
    const bool nearHalf = std::abs(mean - 0.5) <= ANCHOR_MEAN_MATCH_TOLERANCE;
    const bool nearOne = std::abs(mean - 1.0) <= ANCHOR_MEAN_MATCH_TOLERANCE;
    if (lowVariance && (nearZero || nearOne)) {
      return 1;
    }
    if (lowVariance && nearHalf) {
      return 2;
    }
    return 3;
  }

  const bool pinnedAtZeroOrOne = mean < pinTolerance || mean > 1.0 - pinTolerance;
  if (lowVariance && pinnedAtZeroOrOne) {
    return 1;
  }
  if (!lowVariance && pinnedAtZeroOrOne) {
    return 3;
  }

  const bool nearIdeal = std::abs(mean - idealLogicalSuccess) < idealTolerance;
  if (lowVariance && nearIdeal) {
    return 2;
  }

  const double binomialScale = mean * (1.0 - mean);
  if (!pinnedAtZeroOrOne && binomialScale > 0.0 &&
      variance > highVarianceFraction * binomialScale) {
    return 3;
  }

  if (lowVariance && !pinnedAtZeroOrOne) {
    return 2;
  }

  return 0;
}

double StratifiedMean(
    const std::function<std::tuple<double, double>(std::size_t)>& predictor,
    const std::vector<std::pair<std::size_t, double>>& faultDistribution) {
  auto sortedFaultDistribution = faultDistribution;
  std::sort(sortedFaultDistribution.begin(), sortedFaultDistribution.end(),
      [](const auto& left, const auto& right) { return left.second > right.second; });

  double stratifiedMean = 0.0;
  for (const auto& [faultCount, faultProbability] : sortedFaultDistribution) {
    const auto [faultCountMean, faultCountVariance] = predictor(faultCount);
    (void)(faultCountVariance);
    stratifiedMean += faultCountMean * faultProbability;
  }
  return stratifiedMean;
}

bool MeanMatchesAnchor(
    const double mean,
    const double variance,
    const double anchorMean,
    const double anchorVariance,
    const double confidenceLevel,
    const double convergenceThreshold,
    const bool anchorAssumed) {
  if (anchorAssumed) {
    const double zScore = NormalDistributionQuantile(confidenceLevel);
    const double halfCI = zScore * std::sqrt(std::max(0.0, variance));
    return mean - halfCI <= anchorMean && anchorMean <= mean + halfCI;
  }

  const double absoluteChange = std::abs(mean - anchorMean);
  const double uncertaintyChange = NormalDistributionQuantile(confidenceLevel) *
      (std::sqrt(std::max(0.0, variance)) + std::sqrt(std::max(0.0, anchorVariance)));
  const double relativeScale = std::max(
      std::max(std::abs(mean), std::abs(anchorMean)),
      CONVERGENCE_RELATIVE_FLOOR);
  return absoluteChange <= ANCHOR_MEAN_MATCH_TOLERANCE ||
      absoluteChange <= uncertaintyChange ||
      absoluteChange / relativeScale <= convergenceThreshold;
}

std::pair<bool, std::size_t> LargestNonMatchingFaultCountBelowHigh(
    const std::map<std::size_t, std::tuple<double, double>>& faultData,
    const std::set<std::size_t>& sampledFaultCounts,
    const std::size_t highFaultCount,
    const double anchorMean,
    const double anchorVariance,
    const double confidenceLevel,
    const double convergenceThreshold,
    const bool anchorAssumed) {
  bool found = false;
  std::size_t largestNonMatching = 0;
  for (const std::size_t faultCount : sampledFaultCounts) {
    if (faultCount >= highFaultCount) {
      continue;
    }
    const auto faultIt = faultData.find(faultCount);
    if (faultIt == faultData.end()) {
      continue;
    }
    const auto [mean, variance] = faultIt->second;
    if (!MeanMatchesAnchor(mean, variance, anchorMean, anchorVariance, confidenceLevel, convergenceThreshold, anchorAssumed) &&
        (!found || faultCount > largestNonMatching)) {
      found = true;
      largestNonMatching = faultCount;
    }
  }
  return {found, largestNonMatching};
}

std::pair<bool, std::size_t> SmallestMatchingFaultCountBelowHigh(
    const std::map<std::size_t, std::tuple<double, double>>& faultData,
    const std::set<std::size_t>& sampledFaultCounts,
    const std::size_t highFaultCount,
    const double anchorMean,
    const double anchorVariance,
    const double confidenceLevel,
    const double convergenceThreshold,
    const bool anchorAssumed) {
  bool found = false;
  std::size_t smallestMatching = 0;
  for (const std::size_t faultCount : sampledFaultCounts) {
    if (faultCount >= highFaultCount) {
      continue;
    }
    const auto faultIt = faultData.find(faultCount);
    if (faultIt == faultData.end()) {
      continue;
    }
    const auto [mean, variance] = faultIt->second;
    if (MeanMatchesAnchor(mean, variance, anchorMean, anchorVariance, confidenceLevel, convergenceThreshold, anchorAssumed) &&
        (!found || faultCount < smallestMatching)) {
      found = true;
      smallestMatching = faultCount;
    }
  }
  return {found, smallestMatching};
}

void AccumulateTrialStats(
    ExperimentStats& stats,
    const double trialWeight,
    const double trialExpectation,
    const double trialCountContribution) {
  AccumulateExperimentStats(
      stats,
      trialWeight,
      trialExpectation,
      trialCountContribution);
}

void AppendImportTrialBatch(
    std::vector<TrialData>& trialBatch,
    const bool hasRejectTargets,
    const std::size_t rejectCount,
    const std::vector<double>& rejectTargets,
    const double& referanceNoiseParameter,
    const LocalizationBase& localization,
    const Noise& noise,
    std::vector<double>& trialWeight,
    std::vector<double>& trialExpectation,
    std::vector<std::uint8_t>& configurationAccepted,
    std::vector<double>& referenceEventLogProbabilities,
    std::vector<double>& targetEventLogProbabilitiesFlat) {
  if (trialBatch.empty()) {
    return;
  }
  const std::size_t baseRow = trialWeight.size();
  const std::size_t batchRows = trialBatch.size();
  trialWeight.resize(baseRow + batchRows);
  trialExpectation.resize(baseRow + batchRows);
  configurationAccepted.resize(baseRow + batchRows, 1);
  if (hasRejectTargets) {
    referenceEventLogProbabilities.resize(baseRow + batchRows);
    targetEventLogProbabilitiesFlat.resize((baseRow + batchRows) * rejectCount);
  }

  double referenceAllIdentityLogProbability = 1.0;
  std::vector<double> targetAllIdentityLogProbabilities;
  if (hasRejectTargets) {
    referenceAllIdentityLogProbability =
        localization.GetAllIdentityLogProbability(noise, referanceNoiseParameter);
    targetAllIdentityLogProbabilities.resize(rejectCount);
    for (std::size_t j = 0; j < rejectCount; ++j) {
      targetAllIdentityLogProbabilities[j] =
          localization.GetAllIdentityLogProbability(noise, rejectTargets[j]);
    }
  }

  std::vector<std::size_t> rowIndex(batchRows);
  std::iota(rowIndex.begin(), rowIndex.end(), 0);
  std::for_each(std::execution::par_unseq, rowIndex.begin(), rowIndex.end(), [&](const std::size_t localRow) {
    const std::size_t row = baseRow + localRow;
    const TrialData& trial = trialBatch[localRow];
    trialWeight[row] = trial.trialWeight;
    trialExpectation[row] = trial.trialExpectation;
    if (!hasRejectTargets) {
      return;
    }
    referenceEventLogProbabilities[row] = localization.GetEventLogProbability(
        noise,
        referanceNoiseParameter,
        trial,
        referenceAllIdentityLogProbability);
    for (std::size_t j = 0; j < rejectCount; ++j) {
      targetEventLogProbabilitiesFlat[row * rejectCount + j] =
          localization.GetEventLogProbability(
              noise,
              rejectTargets[j],
              trial,
              targetAllIdentityLogProbabilities[j]);
    }
  });
  trialBatch.clear();
}

void AppendImportRejectedConfigurationBatch(
    std::vector<RejectedTrialData>& configurationBatch,
    const std::size_t rejectCount,
    const std::vector<double>& rejectTargets,
    const double& referanceNoiseParameter,
    const LocalizationBase& localization,
    const Noise& noise,
    std::vector<double>& trialWeight,
    std::vector<double>& trialExpectation,
    std::vector<std::uint8_t>& configurationAccepted,
    std::vector<double>& referenceEventLogProbabilities,
    std::vector<double>& targetEventLogProbabilitiesFlat) {
  if (configurationBatch.empty()) {
    return;
  }
  const std::size_t baseRow = trialWeight.size();
  const std::size_t batchRows = configurationBatch.size();
  trialWeight.resize(baseRow + batchRows, 0.0);
  trialExpectation.resize(baseRow + batchRows, 0.0);
  configurationAccepted.resize(baseRow + batchRows, 0);
  referenceEventLogProbabilities.resize(baseRow + batchRows);
  targetEventLogProbabilitiesFlat.resize((baseRow + batchRows) * rejectCount);

  const double referenceAllIdentityLogProbability =
      localization.GetAllIdentityLogProbability(noise, referanceNoiseParameter);
  std::vector<double> targetAllIdentityLogProbabilities(rejectCount);
  for (std::size_t j = 0; j < rejectCount; ++j) {
    targetAllIdentityLogProbabilities[j] =
        localization.GetAllIdentityLogProbability(noise, rejectTargets[j]);
  }

  std::vector<std::size_t> rowIndex(batchRows);
  std::iota(rowIndex.begin(), rowIndex.end(), 0);
  std::for_each(std::execution::par_unseq, rowIndex.begin(), rowIndex.end(), [&](const std::size_t localRow) {
    const std::size_t row = baseRow + localRow;
    const auto& configuration = configurationBatch[localRow].faultConfiguration;
    referenceEventLogProbabilities[row] = localization.GetEventLogProbability(
        noise,
        referanceNoiseParameter,
        configuration,
        referenceAllIdentityLogProbability);
    for (std::size_t j = 0; j < rejectCount; ++j) {
      targetEventLogProbabilitiesFlat[row * rejectCount + j] =
          localization.GetEventLogProbability(
              noise,
              rejectTargets[j],
              configuration,
              targetAllIdentityLogProbabilities[j]);
    }
  });
  configurationBatch.clear();
}

std::vector<double> ComputeImportRejectionCutoffs(
    const std::size_t rowCount,
    const std::size_t rejectCount,
    const double massCoverage,
    const std::vector<double>& referenceEventLogProbabilities,
    const std::vector<double>& targetEventLogProbabilitiesFlat) {
  std::vector<double> logImportRejectionCutoffs(rejectCount, -std::numeric_limits<double>::infinity());
  std::vector<std::size_t> targetIndex(rejectCount);
  std::iota(targetIndex.begin(), targetIndex.end(), 0);

  std::for_each(std::execution::par_unseq, targetIndex.begin(), targetIndex.end(), [&](const std::size_t j) {
    std::vector<double> logWeights;
    logWeights.reserve(rowCount);
    double maxLogW = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < rowCount; ++i) {
      const double referenceLogProbability =
          referenceEventLogProbabilities[i];
      const double targetLogProbability =
          targetEventLogProbabilitiesFlat[i * rejectCount + j];
      if (referenceLogProbability ==
              -std::numeric_limits<double>::infinity() ||
          targetLogProbability ==
              -std::numeric_limits<double>::infinity()) {
        continue;
      }
      const double lw =
          targetLogProbability - referenceLogProbability;
      logWeights.push_back(lw);
      maxLogW = std::max(maxLogW, lw);
    }
    if (logWeights.empty()) {
      return;
    }
    std::sort(logWeights.begin(), logWeights.end());
    double sumW = 0.0;
    std::vector<double> stableW(logWeights.size());
    for (std::size_t i = 0; i < logWeights.size(); ++i) {
      stableW[i] = std::exp(logWeights[i] - maxLogW);
      sumW += stableW[i];
    }
    if (!(sumW > 0.0)) {
      return;
    }
    double cumulative = 0.0;
    for (std::size_t i = 0; i < logWeights.size(); ++i) {
      cumulative += stableW[i] / sumW;
      if (cumulative >= massCoverage) {
        logImportRejectionCutoffs[j] = logWeights[i];
        return;
      }
    }
    logImportRejectionCutoffs[j] = logWeights.back();
  });

  return logImportRejectionCutoffs;
}

std::vector<ExperimentStats> AccumulateImportRejectionStats(
    const std::size_t rowCount,
    const std::size_t rejectCount,
    const std::vector<double>& logImportRejectionCutoffs,
    const std::vector<double>& referenceEventLogProbabilities,
    const std::vector<double>& targetEventLogProbabilitiesFlat,
    const std::vector<double>& trialWeight,
    const std::vector<double>& trialExpectation,
    const std::vector<std::uint8_t>& configurationAccepted,
    const bool countConfigurationAttempts) {
  std::vector<ExperimentStats> rejectStats(rejectCount);
  std::vector<std::size_t> targetIndex(rejectCount);
  std::iota(targetIndex.begin(), targetIndex.end(), 0);

  std::for_each(std::execution::par_unseq, targetIndex.begin(), targetIndex.end(), [&](const std::size_t j) {
    if (logImportRejectionCutoffs[j] ==
        -std::numeric_limits<double>::infinity()) {
      return;
    }
    ////////////////////////////////////////////////////////////
    /// @brief Per-thread random stream for accepting reference records at target parameters.
    ////////////////////////////////////////////////////////////
    thread_local std::mt19937_64 rng([] {
      std::random_device rd;
      return std::mt19937_64(rd());
    }());
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    ExperimentStats localStats;
    for (std::size_t i = 0; i < rowCount; ++i) {
      const double referenceLogProbability =
          referenceEventLogProbabilities[i];
      const double targetLogProbability =
          targetEventLogProbabilitiesFlat[i * rejectCount + j];
      if (referenceLogProbability ==
              -std::numeric_limits<double>::infinity() ||
          targetLogProbability ==
              -std::numeric_limits<double>::infinity()) {
        continue;
      }
      const double logW =
          targetLogProbability - referenceLogProbability;
      if (logW > logImportRejectionCutoffs[j]) {
        continue;
      }
      const double acceptProbability = std::exp(logW - logImportRejectionCutoffs[j]);
      if (uniform(rng) <= acceptProbability) {
        if (configurationAccepted[i] != 0) {
          AccumulateExperimentStats(
              localStats,
              trialWeight[i],
              trialExpectation[i],
              1.0,
              countConfigurationAttempts ? 1.0 : 0.0);
        } else if (countConfigurationAttempts) {
          localStats.totalConfigurationAttempts += 1.0;
        }
      }
    }
    rejectStats[j] = localStats;
  });

  return rejectStats;
}
