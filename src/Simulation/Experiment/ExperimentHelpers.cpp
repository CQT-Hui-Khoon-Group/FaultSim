////////////////////////////////////////////////////////////
/// @file ExperimentHelpers.cpp
/// @brief Internal helper routines used by Experiment implementation.
///
/// Collects trial persistence, fault-distribution and estimator utilities used
/// by experiments. Compressed record access, reference-point reuse and bootstrap
/// helpers share statistical conventions with collation and seeded replay.
/// Implements distribution validation, shared scaling metadata, and bounded logistic
/// objectives with analytic derivatives for constituent-specific fault-count fits.
/// Shape-information checks and constrained Gaussian sampling propagate uncertainty
/// while retaining the physical bounds and validating chain diagnostics.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Experiment/Experiment.hpp>
#include <Simulation/Experiment/ExperimentHelpers.hpp>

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
#include <string>
#include <zstd.h>

////////////////////////////////////////////////////////////
/// @brief Compression level for accepted-trial and rejection-configuration frames.
////////////////////////////////////////////////////////////
constexpr int zstandardCompressionLevel = 9;

void ExperimentHelpersAppendVarUint(std::vector<std::uint8_t>& payload, std::uint64_t value) {
  while (value >= 0x80) {
    payload.push_back(static_cast<std::uint8_t>(value) | 0x80);
    value >>= 7;
  }
  payload.push_back(static_cast<std::uint8_t>(value));
}

std::uint64_t ExperimentHelpersReadVarUint(
    const std::vector<std::uint8_t>& payload,
    std::size_t& offset,
    const std::string& fieldName) {
  std::uint64_t value = 0;
  for (unsigned shift = 0; shift < 64; shift += 7) {
    if (offset >= payload.size()) {
      throw std::runtime_error("Compressed experiment data ends while reading " + std::string(fieldName) + ".");
    }
    const std::uint8_t byte = payload[offset++];
    if (shift == 63 && (byte & 0x7f) > 1) {
      throw std::runtime_error("Compressed experiment data contains an overflowing " + std::string(fieldName) + ".");
    }
    value |= static_cast<std::uint64_t>(byte & 0x7f) << shift;
    if ((byte & 0x80) == 0) {
      return value;
    }
  }
  throw std::runtime_error("Compressed experiment data contains an invalid " + std::string(fieldName) + ".");
}

std::size_t ExperimentHelpersReadSize(
    const std::vector<std::uint8_t>& payload,
    std::size_t& offset,
    const std::string& fieldName) {
  const std::uint64_t value = ExperimentHelpersReadVarUint(payload, offset, fieldName);
  if (value > std::numeric_limits<std::size_t>::max()) {
    throw std::runtime_error("Compressed experiment data contains an oversized " + std::string(fieldName) + ".");
  }
  return static_cast<std::size_t>(value);
}

void ExperimentHelpersAppendCompactCycleFaults(
    std::vector<std::uint8_t>& payload,
    const std::pair<std::vector<std::size_t>, std::vector<std::uint16_t>>& cycleFaults) {
  if (cycleFaults.first.size() != cycleFaults.second.size()) {
    throw std::runtime_error("Cannot serialize a fault configuration with mismatched location and label counts.");
  }
  std::vector<std::pair<std::size_t, std::uint16_t>> orderedFaults;
  orderedFaults.reserve(cycleFaults.first.size());
  for (std::size_t index = 0; index < cycleFaults.first.size(); ++index) {
    orderedFaults.emplace_back(cycleFaults.first[index], cycleFaults.second[index]);
  }
  std::sort(orderedFaults.begin(), orderedFaults.end());

  ExperimentHelpersAppendVarUint(payload, orderedFaults.size());
  std::size_t previousScheduleIndex = 0;
  for (std::size_t index = 0; index < orderedFaults.size(); ++index) {
    const auto [scheduleIndex, labelIndex] = orderedFaults[index];
    const std::size_t scheduleDelta = ((index == 0) ? scheduleIndex : scheduleIndex - previousScheduleIndex);
    ExperimentHelpersAppendVarUint(payload, scheduleDelta);
    ExperimentHelpersAppendVarUint(payload, labelIndex);
    previousScheduleIndex = scheduleIndex;
  }
}

void ExperimentHelpersAppendCompactFaultConfiguration(
    std::vector<std::uint8_t>& payload,
    const SampledFaultConfiguration& faultConfiguration) {
  std::vector<std::uint64_t> cycleIndices;
  cycleIndices.reserve(faultConfiguration.size());
  for (const auto& [cycleIndex, cycleFaults] : faultConfiguration) {
    (void)cycleFaults;
    cycleIndices.push_back(cycleIndex);
  }
  std::sort(cycleIndices.begin(), cycleIndices.end());

  ExperimentHelpersAppendVarUint(payload, cycleIndices.size());
  std::uint64_t previousCycleIndex = 0;
  for (std::size_t index = 0; index < cycleIndices.size(); ++index) {
    const std::uint64_t cycleIndex = cycleIndices[index];
    const std::uint64_t cycleDelta = ((index == 0) ? cycleIndex : cycleIndex - previousCycleIndex);
    ExperimentHelpersAppendVarUint(payload, cycleDelta);
    const auto& cycleFaults = faultConfiguration.at(cycleIndex);
    ExperimentHelpersAppendCompactCycleFaults(payload, cycleFaults.first);
    ExperimentHelpersAppendCompactCycleFaults(payload, cycleFaults.second);
    previousCycleIndex = cycleIndex;
  }
}

std::pair<std::vector<std::size_t>, std::vector<std::uint16_t>> ExperimentHelpersReadCompactCycleFaults(
    const std::vector<std::uint8_t>& payload,
    std::size_t& offset,
    bool materialize) {
  const std::size_t faultCount = ExperimentHelpersReadSize(payload, offset, "cycle fault count");
  if (faultCount > payload.size() - offset) {
    throw std::runtime_error("Compressed experiment data contains an impossible cycle fault count.");
  }
  std::pair<std::vector<std::size_t>, std::vector<std::uint16_t>> cycleFaults;
  if (materialize)
    cycleFaults.first.reserve(faultCount);
  if (materialize)
    cycleFaults.second.reserve(faultCount);
  std::size_t previousScheduleIndex = 0;
  for (std::size_t index = 0; index < faultCount; ++index) {
    const std::size_t scheduleDelta = ExperimentHelpersReadSize(payload, offset, "fault schedule delta");
    if (index != 0 && scheduleDelta > std::numeric_limits<std::size_t>::max() - previousScheduleIndex) {
      throw std::runtime_error("Compressed experiment data contains an overflowing fault schedule index.");
    }
    const std::size_t scheduleIndex = ((index == 0) ? scheduleDelta : previousScheduleIndex + scheduleDelta);
    const std::uint64_t labelIndex = ExperimentHelpersReadVarUint(payload, offset, "fault label index");
    if (labelIndex > std::numeric_limits<std::uint16_t>::max()) {
      throw std::runtime_error("Compressed experiment data contains an oversized fault label index.");
    }
    if (materialize) {
      cycleFaults.first.push_back(scheduleIndex);
      cycleFaults.second.push_back(static_cast<std::uint16_t>(labelIndex));
    }
    previousScheduleIndex = scheduleIndex;
  }
  return cycleFaults;
}

SampledFaultConfiguration ExperimentHelpersReadCompactFaultConfiguration(
    const std::vector<std::uint8_t>& payload,
    std::size_t& offset,
    bool materialize) {
  const std::size_t cycleCount = ExperimentHelpersReadSize(payload, offset, "fault-configuration cycle count");
  if (cycleCount > payload.size() - offset) {
    throw std::runtime_error("Compressed experiment data contains an impossible cycle count.");
  }
  SampledFaultConfiguration faultConfiguration;
  if (materialize)
    faultConfiguration.reserve(cycleCount);
  std::uint64_t previousCycleIndex = 0;
  for (std::size_t index = 0; index < cycleCount; ++index) {
    const std::uint64_t cycleDelta = ExperimentHelpersReadVarUint(payload, offset, "fault cycle delta");
    if (index != 0 && cycleDelta > std::numeric_limits<std::uint64_t>::max() - previousCycleIndex) {
      throw std::runtime_error("Compressed experiment data contains an overflowing fault cycle index.");
    }
    const std::uint64_t cycleIndex = ((index == 0) ? cycleDelta : previousCycleIndex + cycleDelta);
    auto preCycleFaults = ExperimentHelpersReadCompactCycleFaults(payload, offset, materialize);
    auto postCycleFaults = ExperimentHelpersReadCompactCycleFaults(payload, offset, materialize);
    if ((index && cycleDelta == 0) ||
        (materialize &&
         !faultConfiguration.emplace(cycleIndex, std::make_pair(std::move(preCycleFaults), std::move(postCycleFaults)))
              .second)) {
      throw std::runtime_error("Compressed experiment data contains a duplicate fault cycle.");
    }
    previousCycleIndex = cycleIndex;
  }
  return faultConfiguration;
}

void ExperimentHelpersWriteCompressedPayload(std::ostream& out, const std::vector<std::uint8_t>& payload) {
  std::vector<std::uint8_t> compressed(ZSTD_compressBound(payload.size()));
  const std::size_t compressedSize =
      ZSTD_compress(compressed.data(), compressed.size(), payload.data(), payload.size(), zstandardCompressionLevel);
  if (ZSTD_isError(compressedSize)) {
    throw std::runtime_error("Zstandard compression failed: " + std::string(ZSTD_getErrorName(compressedSize)));
  }
  const std::uint64_t storedCompressedSize = compressedSize;
  out.write(reinterpret_cast<const char*>(&storedCompressedSize), sizeof(storedCompressedSize));
  out.write(reinterpret_cast<const char*>(compressed.data()), static_cast<std::streamsize>(compressedSize));
  if (!out) {
    throw std::runtime_error("Failed to append compressed experiment data.");
  }
}

bool ExperimentHelpersReadCompressedPayload(std::istream& in, std::vector<std::uint8_t>& payload) {
  payload.clear();
  if (in.peek() == std::char_traits<char>::eof()) {
    return false;
  }

  std::uint64_t storedCompressedSize = 0;
  in.read(reinterpret_cast<char*>(&storedCompressedSize), sizeof(storedCompressedSize));
  if (!in) {
    throw std::runtime_error("Compressed experiment data contains a truncated frame-size prefix.");
  }
  if (storedCompressedSize == 0 || storedCompressedSize > std::numeric_limits<std::size_t>::max() ||
      storedCompressedSize > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max())) {
    throw std::runtime_error("Compressed experiment data contains an invalid frame size.");
  }

  std::vector<std::uint8_t> compressed(static_cast<std::size_t>(storedCompressedSize));
  in.read(reinterpret_cast<char*>(compressed.data()), static_cast<std::streamsize>(compressed.size()));
  if (!in) {
    throw std::runtime_error("Compressed experiment data contains a truncated Zstandard frame.");
  }
  const std::size_t actualFrameSize = ZSTD_findFrameCompressedSize(compressed.data(), compressed.size());
  if (ZSTD_isError(actualFrameSize) || actualFrameSize != compressed.size()) {
    throw std::runtime_error("Compressed experiment data contains an invalid Zstandard frame.");
  }
  const unsigned long long decompressedSize = ZSTD_getFrameContentSize(compressed.data(), compressed.size());
  if (decompressedSize == ZSTD_CONTENTSIZE_ERROR || decompressedSize == ZSTD_CONTENTSIZE_UNKNOWN ||
      decompressedSize > std::numeric_limits<std::size_t>::max()) {
    throw std::runtime_error("Compressed experiment data does not contain a valid payload size.");
  }

  payload.resize(static_cast<std::size_t>(decompressedSize));
  const std::size_t decodedSize = ZSTD_decompress(payload.data(), payload.size(), compressed.data(), compressed.size());
  if (ZSTD_isError(decodedSize) || decodedSize != payload.size()) {
    throw std::runtime_error("Zstandard decompression failed: " + std::string(ZSTD_getErrorName(decodedSize)));
  }
  return true;
}

void ExperimentHelpersRequirePayloadEnd(const std::vector<std::uint8_t>& payload, const std::size_t offset) {
  if (offset != payload.size()) {
    throw std::runtime_error("Compressed experiment data contains trailing payload bytes.");
  }
}

std::filesystem::path TrialStorageFile(const std::string& backend, std::size_t faultCount, const std::string& suffix) {
  if (backend == "StabilizerState") {
    return std::to_string(faultCount) + "_" + suffix;
  }
  return std::filesystem::path("Direct") / ((suffix == "cumulative_stats.bin") ? suffix : "trials_" + suffix);
}

void WriteCompressedTrialDataBatch(std::ostream& out, const std::vector<TrialData>& trialData) {
  std::vector<std::uint8_t> payload;
  ExperimentHelpersAppendVarUint(payload, trialData.size());
  for (const auto& trial : trialData) {
    AppendPod(payload, trial.randomSeed);
    AppendPod(payload, trial.trialWeight);
    AppendPod(payload, trial.trialExpectation);
    AppendPod(payload, trial.configurationAcceptanceProbability);
    ExperimentHelpersAppendVarUint(payload, trial.trialFaultConfiguration.size());
    for (const auto& faultConfiguration : trial.trialFaultConfiguration) {
      ExperimentHelpersAppendCompactFaultConfiguration(payload, faultConfiguration);
    }
  }
  ExperimentHelpersWriteCompressedPayload(out, payload);
}

bool ReadCompressedTrialDataBatch(
    std::istream& in,
    std::vector<TrialData>& trialData,
    const std::vector<std::size_t>* selected,
    std::size_t* recordCount) {
  trialData.clear();
  std::vector<std::uint8_t> payload;
  if (!ExperimentHelpersReadCompressedPayload(in, payload)) {
    return false;
  }
  std::size_t offset = 0;
  const std::size_t trialCount = ExperimentHelpersReadSize(payload, offset, "trial count");
  if (trialCount > payload.size() - offset) {
    throw std::runtime_error("Compressed experiment data contains an impossible trial count.");
  }
  if (recordCount)
    *recordCount = trialCount;
  if (selected &&
      (!std::is_sorted(selected->begin(), selected->end()) ||
       std::adjacent_find(selected->begin(), selected->end()) != selected->end() ||
       (!selected->empty() && selected->back() >= trialCount)))
    throw std::invalid_argument("Invalid selected trial indices.");
  trialData.reserve(selected ? selected->size() : trialCount);
  for (std::size_t index = 0; index < trialCount; ++index) {
    const bool materialize = (!selected || std::binary_search(selected->begin(), selected->end(), index));
    TrialData trial;
    trial.randomSeed = ReadPod<std::uint64_t>(payload, offset, "trial seed");
    trial.trialWeight = ReadPod<double>(payload, offset, "trial weight");
    trial.trialExpectation = ReadPod<double>(payload, offset, "trial expectation");
    trial.configurationAcceptanceProbability = ReadPod<double>(payload, offset, "configuration acceptance probability");
    const std::size_t configurationCount =
        ExperimentHelpersReadSize(payload, offset, "trial fault-configuration count");
    if (configurationCount > payload.size() - offset) {
      throw std::runtime_error("Compressed experiment data contains an impossible trial configuration count.");
    }
    if (materialize)
      trial.trialFaultConfiguration.reserve(configurationCount);
    for (std::size_t configurationIndex = 0; configurationIndex < configurationCount; ++configurationIndex) {
      auto configuration = ExperimentHelpersReadCompactFaultConfiguration(payload, offset, materialize);
      if (materialize)
        trial.trialFaultConfiguration.push_back(std::move(configuration));
    }
    if (materialize)
      trialData.push_back(std::move(trial));
  }
  ExperimentHelpersRequirePayloadEnd(payload, offset);
  return true;
}

void WriteCompressedRejectedConfigurationBatch(
    std::ostream& out,
    const std::vector<RejectedTrialData>& configurations) {
  std::vector<std::uint8_t> payload;
  ExperimentHelpersAppendVarUint(payload, configurations.size());
  for (const auto& configuration : configurations) {
    AppendPod(payload, configuration.randomSeed);
    ExperimentHelpersAppendCompactFaultConfiguration(payload, configuration.faultConfiguration);
  }
  ExperimentHelpersWriteCompressedPayload(out, payload);
}

bool ReadCompressedRejectedConfigurationBatch(
    std::istream& in,
    std::vector<RejectedTrialData>& configurations,
    const std::vector<std::size_t>* selected,
    std::size_t* recordCount) {
  configurations.clear();
  std::vector<std::uint8_t> payload;
  if (!ExperimentHelpersReadCompressedPayload(in, payload)) {
    return false;
  }
  std::size_t offset = 0;
  const std::size_t configurationCount = ExperimentHelpersReadSize(payload, offset, "rejected-configuration count");
  if (configurationCount > payload.size() - offset) {
    throw std::runtime_error("Compressed experiment data contains an impossible rejected-configuration count.");
  }
  if (recordCount)
    *recordCount = configurationCount;
  if (selected &&
      (!std::is_sorted(selected->begin(), selected->end()) ||
       std::adjacent_find(selected->begin(), selected->end()) != selected->end() ||
       (!selected->empty() && selected->back() >= configurationCount)))
    throw std::invalid_argument("Invalid selected rejected-trial indices.");
  configurations.reserve(selected ? selected->size() : configurationCount);
  for (std::size_t index = 0; index < configurationCount; ++index) {
    const auto seed = ReadPod<std::uint64_t>(payload, offset, "rejected trial seed");
    const bool materialize = (!selected || std::binary_search(selected->begin(), selected->end(), index));
    auto faults = ExperimentHelpersReadCompactFaultConfiguration(payload, offset, materialize);
    if (materialize)
      configurations.push_back({std::move(faults), seed});
  }
  ExperimentHelpersRequirePayloadEnd(payload, offset);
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
  stats.totalSqrWeightSqrExpectSum += trialWeight * trialWeight * trialExpectation * trialExpectation;
  stats.totalNumTrials += trialCountContribution;
  stats.totalExpectationSum += trialExpectation * trialCountContribution;
  stats.totalConfigurationAttempts += configurationAttemptContribution;
  if (trialCountContribution > 0.0) {
    stats.minimumTrialExpectation = std::min(stats.minimumTrialExpectation, trialExpectation);
    stats.maximumTrialExpectation = std::max(stats.maximumTrialExpectation, trialExpectation);
  }
}

std::optional<double> GetConstantTrialExpectation(const ExperimentStats& stats) {
  if (stats.totalNumTrials > 0.0 && stats.minimumTrialExpectation == stats.maximumTrialExpectation &&
      (std::bit_cast<std::uint64_t>(stats.minimumTrialExpectation) & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL) {
    return stats.minimumTrialExpectation;
  }
  return std::nullopt;
}

std::tuple<double, double, double, double> ComputeNISEstimators(const ExperimentStats& stats, double confidenceLevel) {
  if (const auto constant = GetConstantTrialExpectation(stats)) {
    return {*constant, 0.0, *constant, *constant};
  }
  return ComputeNISEstimators(stats.totalWeightSum, stats.totalWeightExpectSum, stats.totalSqrWeightExpectSum,
                              stats.totalSqrWeightSqrExpectSum, stats.totalSqrWeightSum, confidenceLevel);
}

void WriteExperimentStatsToFile(const std::filesystem::path& path, const ExperimentStats& data) {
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
  fout.write(reinterpret_cast<const char*>(&data.minimumTrialExpectation), sizeof(double));
  fout.write(reinterpret_cast<const char*>(&data.maximumTrialExpectation), sizeof(double));
}

ExperimentStats ReadExperimentStatsFromFile(const std::filesystem::path& path) {
  std::ifstream fin(path, std::ios::binary);
  if (!fin.is_open()) {
    throw std::runtime_error("ReadExperimentStatsFromFile - Failed to open file: " + path.string());
  }

  constexpr std::uintmax_t currentStatsFileSize = 10 * sizeof(double);
  const std::uintmax_t statsFileSize = std::filesystem::file_size(path);
  if (statsFileSize != currentStatsFileSize) {
    throw std::runtime_error("ReadExperimentStatsFromFile - Unexpected stats file size: " + path.string());
  }

  ExperimentStats data;
  fin.read(reinterpret_cast<char*>(&data.totalWeightSum), sizeof(double));
  fin.read(reinterpret_cast<char*>(&data.totalSqrWeightSum), sizeof(double));
  fin.read(reinterpret_cast<char*>(&data.totalWeightExpectSum), sizeof(double));
  fin.read(reinterpret_cast<char*>(&data.totalSqrWeightExpectSum), sizeof(double));
  fin.read(reinterpret_cast<char*>(&data.totalSqrWeightSqrExpectSum), sizeof(double));
  fin.read(reinterpret_cast<char*>(&data.totalNumTrials), sizeof(double));
  fin.read(reinterpret_cast<char*>(&data.totalExpectationSum), sizeof(double));
  fin.read(reinterpret_cast<char*>(&data.totalConfigurationAttempts), sizeof(double));
  fin.read(reinterpret_cast<char*>(&data.minimumTrialExpectation), sizeof(double));
  fin.read(reinterpret_cast<char*>(&data.maximumTrialExpectation), sizeof(double));
  return data;
}

ExperimentStats SumExperimentStats(const std::vector<ExperimentStats>& stats) {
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
    if (stat.totalNumTrials > 0.0) {
      total.minimumTrialExpectation = std::min(total.minimumTrialExpectation, stat.minimumTrialExpectation);
      total.maximumTrialExpectation = std::max(total.maximumTrialExpectation, stat.maximumTrialExpectation);
    }
  }
  return total;
}

std::string GetTrialDataSourceState(
    const std::filesystem::path& directory,
    const std::string& backend,
    std::size_t faultCount) {
  std::ostringstream state;
  for (const auto suffix : {"data.bin.zst", "cumulative_stats.bin", "rejected_configurations.bin.zst"}) {
    const auto file = directory / TrialStorageFile(backend, faultCount, suffix);
    state << suffix << ':';
    if (std::filesystem::exists(file)) {
      state << std::filesystem::file_size(file) << ':'
            << std::filesystem::last_write_time(file).time_since_epoch().count();
      if (std::string_view(suffix) == "cumulative_stats.bin") {
        std::ifstream input(file, std::ios::binary);
        if (!input)
          throw std::runtime_error("GetTrialDataSourceState: cannot read " + file.string());
        char byte;
        while (input.get(byte))
          state << ':' << static_cast<unsigned int>(static_cast<unsigned char>(byte));
        if (!input.eof())
          throw std::runtime_error("GetTrialDataSourceState: incomplete read of " + file.string());
      }
    } else {
      state << "missing";
    }
    state << ';';
  }
  return state.str();
}

void WriteStratifiedRejectionResults(
    const std::filesystem::path& filename,
    const std::map<std::int64_t, std::map<std::size_t, ExperimentStats>>& allResults) {
  if (!filename.parent_path().empty())
    std::filesystem::create_directories(filename.parent_path());
  const std::filesystem::path temporaryFile = filename.string() + ".tmp";
  std::ofstream out(temporaryFile, std::ios::binary);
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
      out.write(reinterpret_cast<const char*>(&stats.minimumTrialExpectation), sizeof(double));
      out.write(reinterpret_cast<const char*>(&stats.maximumTrialExpectation), sizeof(double));
    }
  }
  out.close();
  if (!out) {
    throw std::runtime_error("WriteStratifiedRejectionResults: failed to write " + temporaryFile.string());
  }
  std::filesystem::rename(temporaryFile, filename);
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
    const auto recordSize = static_cast<std::streamoff>(sizeof(std::size_t) + statsValueCount * sizeof(double));
    const auto skipSize = static_cast<std::streamoff>(innerSize) * recordSize;
    probe.seekg(skipSize, std::ios::cur);
    if (!probe) {
      return false;
    }
  }

  return probe.tellg() == fileSize;
}

std::size_t StratifiedResultsStatsValueCount(const std::filesystem::path& filename) {
  if (StratifiedResultsFileMatchesStatsValueCount(filename, 10)) {
    return 10;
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
  StratifiedResultsStatsValueCount(filename);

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
      in.read(reinterpret_cast<char*>(&stats.totalExpectationSum), sizeof(double));
      in.read(reinterpret_cast<char*>(&stats.totalConfigurationAttempts), sizeof(double));
      in.read(reinterpret_cast<char*>(&stats.minimumTrialExpectation), sizeof(double));
      in.read(reinterpret_cast<char*>(&stats.maximumTrialExpectation), sizeof(double));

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
  const double logisticValue = asymptoteBottom + (asymptoteTop - asymptoteBottom) / (1.0 + transitionPower);
  return std::clamp(logisticValue, 0.0, 1.0);
}

void LogisticFixedAsymptotes(
    const alglib::real_1d_array& coeffs,
    const alglib::real_1d_array& abscissa,
    double& ordinate,
    void* context) {
  auto* asymptotes = static_cast<double*>(context);
  ordinate = EvaluateFixedAsymptoteLogistic(abscissa[0], asymptotes[0], asymptotes[1], coeffs[0], coeffs[1], coeffs[2]);
}

double GetFaultProbabilityScalingExponent(
    const std::vector<std::pair<double, std::vector<std::pair<std::size_t, double>>>>& projectedFaultDistributions) {
  std::vector<double> logChannelInfidelities;
  std::vector<double> logExpectedFaultCounts;
  std::vector<double> laneWeights;
  logChannelInfidelities.reserve(projectedFaultDistributions.size());
  logExpectedFaultCounts.reserve(projectedFaultDistributions.size());
  laneWeights.reserve(projectedFaultDistributions.size());

  for (const auto& [channelInfidelity, faultDistribution] : projectedFaultDistributions) {
    if (!std::isfinite(channelInfidelity) || channelInfidelity < 0.0) {
      throw std::runtime_error("GetFaultProbabilityScalingExponent: invalid channel infidelity");
    }
    if (!(channelInfidelity > 0.0)) {
      continue;
    }

    double expectedFaultCount = 0.0;
    double probabilitySum = 0.0;
    for (const auto& [faultCount, probability] : faultDistribution) {
      if (!std::isfinite(probability) || probability < 0.0) {
        throw std::runtime_error("GetFaultProbabilityScalingExponent: invalid fault probability");
      }
      expectedFaultCount += faultCount * probability;
      probabilitySum += probability;
    }
    if (!std::isfinite(expectedFaultCount) || std::abs(probabilitySum - 1.0) > 1e-8) {
      throw std::runtime_error("GetFaultProbabilityScalingExponent: distribution must be normalized");
    }
    if (!(expectedFaultCount > 0.0)) {
      continue;
    }

    const double laneWeight = std::exp(-expectedFaultCount);
    logChannelInfidelities.push_back(std::log(channelInfidelity));
    logExpectedFaultCounts.push_back(std::log(expectedFaultCount));
    laneWeights.push_back(laneWeight);
  }

  if (logChannelInfidelities.size() < 2) {
    return 0.0;
  }

  const double maximumLaneWeight = *std::max_element(laneWeights.begin(), laneWeights.end());
  if (!(maximumLaneWeight > 0.0)) {
    return 0.0;
  }
  for (double& laneWeight : laneWeights) {
    laneWeight /= maximumLaneWeight;
  }

  const double laneWeightSum = std::accumulate(laneWeights.begin(), laneWeights.end(), 0.0);
  if (!(laneWeightSum > 0.0)) {
    return 0.0;
  }

  double weightedLogChannelMean = 0.0;
  double weightedLogFaultMean = 0.0;
  for (std::size_t laneIndex = 0; laneIndex < laneWeights.size(); ++laneIndex) {
    weightedLogChannelMean += laneWeights[laneIndex] * logChannelInfidelities[laneIndex];
    weightedLogFaultMean += laneWeights[laneIndex] * logExpectedFaultCounts[laneIndex];
  }
  weightedLogChannelMean /= laneWeightSum;
  weightedLogFaultMean /= laneWeightSum;

  double weightedCovariance = 0.0;
  double weightedChannelVariance = 0.0;
  for (std::size_t laneIndex = 0; laneIndex < laneWeights.size(); ++laneIndex) {
    const double centeredChannel = logChannelInfidelities[laneIndex] - weightedLogChannelMean;
    const double centeredFaultCount = logExpectedFaultCounts[laneIndex] - weightedLogFaultMean;
    weightedCovariance += laneWeights[laneIndex] * centeredChannel * centeredFaultCount;
    weightedChannelVariance += laneWeights[laneIndex] * centeredChannel * centeredChannel;
  }

  if (!(weightedChannelVariance > std::numeric_limits<double>::epsilon())) {
    return 0.0;
  }

  const double scalingExponent = weightedCovariance / weightedChannelVariance;
  return (std::isfinite(scalingExponent) && (scalingExponent > 0.0)) ? scalingExponent : 0.0;
}

double LogisticPeakSlope(const double steepness) {
  if (!std::isfinite(steepness) || steepness <= 1.0) {
    throw std::runtime_error("LogisticPeakSlope: steepness must be finite and greater than one");
  }
  const double ratio = (steepness - 1.0) / (steepness + 1.0);
  return (steepness + 1.0) * (steepness + 1.0) / (4.0 * steepness) *
         std::pow(ratio, (steepness - 1.0) / steepness);
}

void BoundedLogisticObjective(
    const alglib::real_1d_array& parameters,
    alglib::real_1d_array& values,
    void* context) {
  const auto* fitContext = static_cast<const BoundedLogisticFitContext*>(context);
  fitContext->Evaluate(parameters, values, nullptr);
}

void BoundedLogisticJacobian(
    const alglib::real_1d_array& parameters,
    alglib::real_1d_array& values,
    alglib::real_2d_array& jacobian,
    void* context) {
  const auto* fitContext = static_cast<const BoundedLogisticFitContext*>(context);
  fitContext->Evaluate(parameters, values, &jacobian);
}

void BoundedLogisticFitContext::Evaluate(
    const alglib::real_1d_array& parameters,
    alglib::real_1d_array& values,
    alglib::real_2d_array* jacobian) const {
  const auto* fitContext = this;
  const double shiftB = parameters[0];
  const double scaleC = parameters[1];
  const double steepnessG = parameters[2];

  if (!std::isfinite(shiftB) || !std::isfinite(scaleC) || !std::isfinite(steepnessG) || scaleC <= 0.0 ||
      steepnessG <= 0.0) {
    throw std::runtime_error("BoundedLogisticObjective: invalid logistic parameters");
  }

  if (faultCounts.size() != observedFidelities.size() ||
      faultCounts.size() != squaredResidualWeights.size() ||
      !std::isfinite(minimumScaleFactor) || minimumScaleFactor < 0.0 ||
      !std::isfinite(endpointExcessLimit) || endpointExcessLimit <= 0.0) {
    throw std::runtime_error("BoundedLogisticObjective: invalid fit inputs");
  }
  if (jacobian) {
    for (int row = 0; row < 3; ++row) {
      for (int column = 0; column < 3; ++column) {
        (*jacobian)[row][column] = 0.0;
      }
    }
  }
  const double minimumScale =
      ((minimumScaleFactor > 0.0) ? minimumScaleFactor * LogisticPeakSlope(steepnessG) : 0.0);
  if (jacobian && minimumScaleFactor > 0.0) {
    (*jacobian)[1][1] = -minimumScale / (scaleC * scaleC);
    (*jacobian)[1][2] =
        minimumScale / scaleC *
        (1.0 / steepnessG +
         std::log((steepnessG - 1.0) / (steepnessG + 1.0)) / (steepnessG * steepnessG));
  }

  double dataObjective = 0.0;
  for (std::size_t rowIndex = 0; rowIndex < fitContext->faultCounts.size(); ++rowIndex) {
    const std::size_t faultCount = fitContext->faultCounts[rowIndex];
    const double fittedFidelity =
        ((faultCount <= fitContext->idealFaultCount) ? fitContext->asymptoteTop
                                                         : EvaluateFixedAsymptoteLogistic(
                                                               faultCount - fitContext->idealFaultCount,
                                                               fitContext->asymptoteTop,
                                                               fitContext->asymptoteBottom,
                                                               shiftB,
                                                               scaleC,
                                                               steepnessG));
    const double residual = fittedFidelity - fitContext->observedFidelities[rowIndex];
    dataObjective += fitContext->squaredResidualWeights[rowIndex] * residual * residual;
    if (jacobian && faultCount > idealFaultCount) {
      const auto gradient = GetLogisticGradient(*this, faultCount, Eigen::Vector3d(shiftB, scaleC, steepnessG));
      for (int column = 0; column < 3; ++column) {
        (*jacobian)[0][column] += 2.0 * squaredResidualWeights[rowIndex] * residual * gradient[column];
      }
    }
  }

  double endpointExcess = 0.0;
  const double transitionAmplitude = fitContext->asymptoteTop - fitContext->asymptoteBottom;
  if (fitContext->enforceEndpoint && (std::abs(transitionAmplitude) > std::numeric_limits<double>::epsilon())) {
    const double shiftedEndpoint =
        ((fitContext->endpointFaultCount > fitContext->idealFaultCount)
             ? fitContext->endpointFaultCount - fitContext->idealFaultCount
             : 0.0);
    const double endpointFidelity = EvaluateFixedAsymptoteLogistic(
        shiftedEndpoint, fitContext->asymptoteTop, fitContext->asymptoteBottom, shiftB, scaleC, steepnessG);
    endpointExcess = std::clamp((endpointFidelity - fitContext->asymptoteBottom) / transitionAmplitude, 0.0, 1.0);
    if (jacobian && endpointExcess > 0.0 && endpointExcess < 1.0) {
      const auto gradient = GetLogisticGradient(*this, endpointFaultCount, Eigen::Vector3d(shiftB, scaleC, steepnessG));
      for (int column = 0; column < 3; ++column) {
        (*jacobian)[2][column] = gradient[column] / transitionAmplitude / endpointExcessLimit;
      }
    }
  }

  values[0] = dataObjective;
  values[1] = minimumScale / scaleC;
  values[2] = endpointExcess / fitContext->endpointExcessLimit;
  if (jacobian) {
    for (int row = 0; row < 3; ++row) {
      for (int column = 0; column < 3; ++column) {
        if (!std::isfinite((*jacobian)[row][column])) {
          throw std::runtime_error("BoundedLogisticJacobian: non-finite derivative");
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
  if (!std::isfinite(mean) || !std::isfinite(lowerCI) || !std::isfinite(upperCI) || lowerCI > upperCI + tolerance ||
      mean < lowerCI - tolerance || mean > upperCI + tolerance) {
    std::ostringstream message;
    message << context << ": invalid confidence band at fault count " << faultCount << " (mean=" << mean
            << ", lowerCI=" << lowerCI << ", upperCI=" << upperCI << ")";
    throw std::runtime_error(message.str());
  }
}

bool InvertInformationMatrix(const Eigen::Matrix3d& information, Eigen::Matrix3d& covariance) {
  covariance.setZero();
  for (Eigen::Index i = 0; i < information.size(); ++i) {
    if ((std::bit_cast<std::uint64_t>(information.data()[i]) & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) {
      return false;
    }
  }
  if (!information.allFinite() || (information.diagonal().array() < 0.0).any()) {
    return false;
  }
  Eigen::Vector3d scales = Eigen::Vector3d::Ones();
  for (Eigen::Index i = 0; i < 3; ++i) {
    if (information(i, i) > 0.0) {
      scales[i] = 1.0 / std::sqrt(information(i, i));
    }
  }
  const Eigen::Matrix3d normalized = scales.asDiagonal() *
      (0.5 * (information + information.transpose())) * scales.asDiagonal();
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(normalized);
  if (solver.info() != Eigen::Success) {
    return false;
  }
  const double precisionFloor = 1e-12 * std::max(1.0, solver.eigenvalues().maxCoeff());
  if (solver.eigenvalues().minCoeff() < -precisionFloor) {
    return false;
  }
  covariance = scales.asDiagonal() * solver.eigenvectors() *
      solver.eigenvalues().cwiseMax(precisionFloor).cwiseInverse().asDiagonal() *
      solver.eigenvectors().transpose() * scales.asDiagonal();
  covariance = (0.5 * (covariance + covariance.transpose())).eval();
  return covariance.allFinite();
}

Eigen::Vector3d GetLogisticGradient(
    const BoundedLogisticFitContext& context, std::size_t faultCount, const Eigen::Vector3d& parameters) {
  const double x = static_cast<double>(faultCount) - context.idealFaultCount - parameters[0];
  if (!(x > 0.0) || !(parameters[1] > 0.0) || !(parameters[2] > 0.0)) {
    return Eigen::Vector3d::Zero();
  }
  const double logRatio = std::log(x / parameters[1]);
  const double power = parameters[2] * logRatio;
  const double e = std::exp(-std::abs(power));
  const double fraction = (power >= 0.0 ? e / (1.0 + e) : 1.0 / (1.0 + e));
  const double fidelity = context.asymptoteBottom +
      (context.asymptoteTop - context.asymptoteBottom) * fraction;
  if (!(fidelity > 0.0 && fidelity < 1.0)) {
    return Eigen::Vector3d::Zero();
  }
  const double sensitivity = (context.asymptoteTop - context.asymptoteBottom) * e / ((1.0 + e) * (1.0 + e));
  return Eigen::Vector3d(sensitivity * parameters[2] / x,
                         sensitivity * parameters[2] / parameters[1], -sensitivity * logRatio);
}

Eigen::Matrix3d GetFitInformation(const LogisticFitResult& fit, std::size_t& informativeStrata) {
  informativeStrata = 0;
  Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
  const Eigen::Vector3d parameters(fit.shiftB, fit.scaleC, fit.steepnessG);
  const Eigen::Vector3d scales = parameters.cwiseAbs().cwiseMax(1.0);
  std::set<std::size_t> included;
  for (std::size_t row = 0; row < fit.fittedFaultCounts.size(); ++row) {
    const auto k = fit.fittedFaultCounts[row];
    if ((fit.endpointAnchorAssumed && k == fit.endpointFaultCount) ||
        !std::isfinite(fit.informationWeights.at(row)) || !(fit.informationWeights[row] > 0.0) ||
        !included.insert(k).second) {
      continue;
    }
    const Eigen::Vector3d gradient = GetLogisticGradient(fit.context, k, parameters);
    if (!gradient.allFinite() || gradient.cwiseProduct(scales).norm() <= 1e-10) {
      continue;
    }
    ++informativeStrata;
    information.noalias() += fit.informationWeights[row] * gradient * gradient.transpose();
  }
  return information;
}

double GetMinimumFitShift(std::optional<std::size_t> correctableFaultCount, double scalingExponent) {
  if (!std::isfinite(scalingExponent) || scalingExponent < 0.0) {
    throw std::runtime_error("GetMinimumFitShift: invalid fault scaling exponent");
  }
  if (!correctableFaultCount || scalingExponent == 0.0) return 0.0;
  const double targetOrder = *correctableFaultCount + 1.0;
  if (targetOrder * (1.0 - scalingExponent) <= 1e-3) return 0.0;
  return std::max(0.0, std::ceil(targetOrder / scalingExponent) - targetOrder);
}

std::pair<double, double> BoundedLogisticFitContext::GetConditionalParameterBounds(
    std::size_t parameter, const Eigen::Vector3d& parameters) const {
  if (parameter >= 3 || !parameters.allFinite()) {
    throw std::runtime_error("GetConditionalParameterBounds: invalid coordinate or shape");
  }
  double lower = lowerBounds[parameter];
  double upper = upperBounds[parameter];
  const double b = parameters[0], c = parameters[1], g = parameters[2];
  if (minimumScaleFactor > 0.0) {
    if (parameter == 1) {
      lower = std::max(lower, minimumScaleFactor * LogisticPeakSlope(g));
    } else if (parameter == 2) {
      // The calibrated domain G >= 1.9 is on the increasing branch of h(G).
      if (lower < 1.9 || !std::isfinite(upper)) {
        throw std::runtime_error("GetConditionalParameterBounds: unsupported width-constraint domain");
      }
      if (minimumScaleFactor * LogisticPeakSlope(lower) > c) {
        throw std::runtime_error("GetConditionalParameterBounds: empty width interval");
      }
      if (minimumScaleFactor * LogisticPeakSlope(upper) > c) {
        double lo = lower, hi = upper;
        for (int i = 0; i < 64; ++i) {
          const double mid = 0.5 * (lo + hi);
          if (minimumScaleFactor * LogisticPeakSlope(mid) <= c) lo = mid;
          else hi = mid;
        }
        upper = lo;
      }
    }
  }
  if (enforceEndpoint) {
    if (!(endpointExcessLimit > 0.0 && endpointExcessLimit < 0.5)) {
      throw std::runtime_error("GetConditionalParameterBounds: invalid endpoint excess");
    }
    const double endpoint = static_cast<double>(endpointFaultCount) - idealFaultCount;
    const double logTail = std::log(1.0 / endpointExcessLimit - 1.0);
    if (parameter == 0) {
      upper = std::min(upper, endpoint - c * std::exp(logTail / g));
    } else if (parameter == 1) {
      upper = std::min(upper, (endpoint - b) * std::exp(-logTail / g));
    } else {
      const double ratio = (endpoint - b) / c;
      if (!(ratio > 1.0)) {
        throw std::runtime_error("GetConditionalParameterBounds: infeasible endpoint tail");
      }
      lower = std::max(lower, logTail / std::log(ratio));
    }
  }
  if (!(lower < upper)) {
    throw std::runtime_error("GetConditionalParameterBounds: empty conditional interval");
  }
  return {lower, upper};
}

bool IsResolvedFidelityEndpoint(double mean, double variance, double confidenceLevel, double convergenceThreshold) {
  // Inspect IEEE exponent bits because fast-math may assume std::isfinite is always true.
  const auto IsFinite = [](double value) {
    return (std::bit_cast<std::uint64_t>(value) & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
  };
  if (!IsFinite(mean) || mean < 0.0 || mean > 1.0 || !IsFinite(variance) || variance < 0.0) {
    return false;
  }
  const double halfCI = NormalDistributionQuantile(confidenceLevel) * std::sqrt(variance);
  const double scale = std::max(std::min(mean, 1.0 - mean), CONVERGENCE_RELATIVE_FLOOR);
  return halfCI <= convergenceThreshold || (convergenceThreshold > 0.0 && halfCI / scale <= convergenceThreshold);
}

std::vector<Eigen::VectorXd> SampleBoundedFitParameters(
    const Eigen::VectorXd& mean,
    const Eigen::MatrixXd& covariance,
    const Eigen::VectorXd& lowerBounds,
    const Eigen::VectorXd& upperBounds,
    bool boxOnly,
    const std::function<std::pair<double, double>(std::size_t, const Eigen::VectorXd&)>& conditionalBounds,
    std::size_t minimumSampleCount,
    std::mt19937& rng) {
  if (minimumSampleCount == 0 || mean.size() < 2 || covariance.rows() != mean.size() ||
      covariance.cols() != mean.size() || lowerBounds.size() != mean.size() ||
      upperBounds.size() != mean.size() || !conditionalBounds || !mean.allFinite() || !covariance.allFinite()) {
    throw std::runtime_error("SampleBoundedFitParameters: invalid input");
  }
  const Eigen::MatrixXd symmetric = 0.5 * (covariance + covariance.transpose());
  Eigen::LLT<Eigen::MatrixXd> decomposition(symmetric);
  if (decomposition.info() != Eigen::Success) {
    throw std::runtime_error("SampleConstrainedFitParameters: covariance is not positive definite");
  }
  const Eigen::MatrixXd precision = decomposition.solve(Eigen::MatrixXd::Identity(mean.size(), mean.size()));
  const Eigen::MatrixXd directions = decomposition.matrixL();
  std::array<Eigen::VectorXd, 4> current;
  std::array<std::vector<Eigen::VectorXd>, 4> chains;
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  for (std::size_t chain = 0; chain < chains.size(); ++chain) {
    bool initialized = false;
    for (std::size_t attempt = 0; attempt < 4096 && !initialized; ++attempt) {
      Eigen::VectorXd start = mean;
      for (int coordinate = 0; coordinate < mean.size(); ++coordinate) {
        if (coordinate == 1) continue;
        const double lower = lowerBounds[coordinate];
        const double upper = upperBounds[coordinate];
        start[coordinate] = (std::isfinite(upper) ? lower + (upper - lower) * uniform(rng)
            : SampleTruncatedNormal(mean[coordinate], std::sqrt(symmetric(coordinate, coordinate)), lower, upper, rng));
      }
      try {
        const auto [lower, upper] = conditionalBounds(1, start);
        start[1] = SampleTruncatedNormal(mean[1], std::sqrt(symmetric(1, 1)), lower, upper, rng);
        for (int coordinate = 0; coordinate < mean.size(); ++coordinate) {
          const auto interval = conditionalBounds(coordinate, start);
          if (start[coordinate] < interval.first || start[coordinate] > interval.second) {
            throw std::runtime_error("infeasible start");
          }
        }
        current[chain] = start;
        initialized = true;
      } catch (const std::runtime_error&) {
        // Initial points are proposals only; no infeasible point enters a chain.
      }
    }
    if (!initialized) {
      throw std::runtime_error("SampleConstrainedFitParameters: no feasible dispersed start");
    }
  }
  const auto Sweep = [&](Eigen::VectorXd& value) {
    if (boxOnly) {
      // Box constraints stay linear in whitened coordinates. Conditional Gibbs
      // along covariance-aligned directions avoids almost immobile B/C/G updates
      // on narrow Gaussian ridges; the original parameter bounds remain exact.
      for (int coordinate = 0; coordinate < mean.size(); ++coordinate) {
        const Eigen::VectorXd direction = directions.col(coordinate);
        double lower = -std::numeric_limits<double>::infinity();
        double upper = std::numeric_limits<double>::infinity();
        for (int axis = 0; axis < mean.size(); ++axis) {
          if (direction[axis] == 0.0) continue;
          const double a = (lowerBounds[axis] - value[axis]) / direction[axis];
          const double b = (upperBounds[axis] - value[axis]) / direction[axis];
          lower = std::max(lower, std::min(a, b));
          upper = std::min(upper, std::max(a, b));
        }
        const double inverseVariance = direction.dot(precision * direction);
        const double conditionalMean = -direction.dot(precision * (value - mean)) / inverseVariance;
        value += direction * SampleTruncatedNormal(
            conditionalMean, 1.0 / std::sqrt(inverseVariance), lower, upper, rng);
      }
      return;
    }
    for (int coordinate = 0; coordinate < mean.size(); ++coordinate) {
      double conditionalMean = mean[coordinate];
      for (int other = 0; other < mean.size(); ++other) {
        if (other != coordinate) {
          conditionalMean -= precision(coordinate, other) * (value[other] - mean[other]) /
              precision(coordinate, coordinate);
        }
      }
      const auto [lower, upper] = conditionalBounds(coordinate, value);
      const double deviation = 1.0 / std::sqrt(precision(coordinate, coordinate));
      if (uniform(rng) < 0.125) {
        value[coordinate] = SampleTruncatedNormal(conditionalMean, deviation, lower, upper, rng);
      } else {
        // Ordered overrelaxation is a reversible conditional-Gibbs update: reflect
        // the old value's rank among seven independent conditional draws and itself.
        // It reduces random walks along correlated ridges without changing the target.
        std::array<double, 8> candidates;
        candidates[0] = value[coordinate];
        std::size_t rank = 0;
        for (std::size_t i = 1; i < candidates.size(); ++i) {
          candidates[i] = SampleTruncatedNormal(conditionalMean, deviation, lower, upper, rng);
          rank += (candidates[i] < value[coordinate]);
        }
        std::sort(candidates.begin(), candidates.end());
        value[coordinate] = candidates[candidates.size() - 1U - rank];
      }
    }
  };
  for (auto& value : current) {
    for (std::size_t warmup = 0; warmup < 1024; ++warmup) Sweep(value);
  }
  double worstRhat = 0.0, minimumEffective = 0.0, worstTailDifference = 0.0;
  for (std::size_t length = 1024; length <= 1048576; length *= 2) {
    for (std::size_t chain = 0; chain < chains.size(); ++chain) {
      while (chains[chain].size() < length) {
        Sweep(current[chain]);
        chains[chain].push_back(current[chain]);
      }
    }
    worstRhat = 1.0;
    minimumEffective = std::numeric_limits<double>::infinity();
    worstTailDifference = 0.0;
    // Extend discarded warm-up with the run: fixed short warm-up can contaminate
    // extreme quantiles long after the means agree on a highly correlated ridge.
    const std::size_t retainedLength = length / 2;
    for (int coordinate = 0; coordinate < mean.size(); ++coordinate) {
      std::array<double, 8> means{}, variances{};
      std::array<std::array<double, 2>, 8> tails{};
      const std::size_t half = retainedLength / 2;
      double totalBatchVariance = 0.0;
      const std::size_t batchSize = std::max<std::size_t>(16, std::sqrt(half));
      const std::size_t batches = half / batchSize;
      for (std::size_t segment = 0; segment < 8; ++segment) {
        std::vector<double> values;
        values.reserve(half);
        for (std::size_t i = 0; i < half; ++i) {
          values.push_back(chains[segment / 2][retainedLength + (segment % 2) * half + i][coordinate]);
        }
        means[segment] = std::accumulate(values.begin(), values.end(), 0.0) / half;
        for (const double value : values) variances[segment] += std::pow(value - means[segment], 2);
        variances[segment] /= half - 1;
        double batchVariance = 0.0;
        for (std::size_t batch = 0; batch < batches; ++batch) {
          const auto begin = values.begin() + batch * batchSize;
          const double batchMean = std::accumulate(begin, begin + batchSize, 0.0) / batchSize;
          batchVariance += std::pow(batchMean - means[segment], 2);
        }
        totalBatchVariance += batchSize * batchVariance / (batches - 1);
        std::sort(values.begin(), values.end());
        tails[segment] = {values[static_cast<std::size_t>(0.005 * (half - 1))],
                          values[static_cast<std::size_t>(0.995 * (half - 1))]};
      }
      const double within = std::accumulate(variances.begin(), variances.end(), 0.0) / 8.0;
      const double grand = std::accumulate(means.begin(), means.end(), 0.0) / 8.0;
      double between = 0.0;
      for (const double value : means) between += std::pow(value - grand, 2);
      between *= static_cast<double>(half) / 7.0;
      if (!(within > 0.0)) {
        throw std::runtime_error("SampleConstrainedFitParameters: chain has no measurable variation");
      }
      worstRhat = std::max(worstRhat, std::sqrt((1.0 - 1.0 / half) + between / (half * within)));
      minimumEffective = std::min(minimumEffective,
          4.0 * retainedLength * within / std::max(within, totalBatchVariance / 8.0));
      for (int tail = 0; tail < 2; ++tail) {
        double first = 0.0, second = 0.0;
        for (std::size_t chain = 0; chain < 4; ++chain) {
          first += tails[2 * chain][tail] / 4.0;
          second += tails[2 * chain + 1][tail] / 4.0;
        }
        worstTailDifference = std::max(worstTailDifference, std::abs(first - second) / std::sqrt(within));
      }
    }
    if (worstRhat <= 1.03 && minimumEffective >= 2.0 * minimumSampleCount && worstTailDifference <= 0.15) {
      std::vector<Eigen::VectorXd> draws;
      draws.reserve(minimumSampleCount);
      std::uniform_int_distribution<std::size_t> select(0, chains.size() * retainedLength - 1U);
      std::set<std::size_t> selected;
      while (draws.size() < minimumSampleCount) {
        const std::size_t index = select(rng);
        if (!selected.insert(index).second) continue;
        const auto& value = chains[index / retainedLength][retainedLength + index % retainedLength];
        draws.push_back(value);
      }
      // Uniform sampling without replacement preserves pairing without copying entire chains.
      return draws;
    }
  }
  std::ostringstream message;
  message << "SampleConstrainedFitParameters: diagnostics failed (split Rhat=" << worstRhat
          << ", effective draws=" << minimumEffective << ", tail drift=" << worstTailDifference
          << "; mean=" << mean.transpose() << "; covariance=" << symmetric << ')';
  throw std::runtime_error(message.str());
}


std::vector<std::array<double, 3>> SampleConstrainedFitParameters(
    const Eigen::Vector3d& mean,
    const Eigen::Matrix3d& covariance,
    const BoundedLogisticFitContext& context,
    std::size_t minimumSampleCount,
    std::mt19937& rng) {
  const auto draws = SampleBoundedFitParameters(
      mean, covariance, context.lowerBounds, context.upperBounds,
      context.minimumScaleFactor == 0.0 && !context.enforceEndpoint,
      [&](std::size_t coordinate, const Eigen::VectorXd& value) {
        return context.GetConditionalParameterBounds(coordinate, value);
      }, minimumSampleCount, rng);
  std::vector<std::array<double, 3>> result;
  result.reserve(draws.size());
  for (const auto& draw : draws) result.push_back({draw[0], draw[1], draw[2]});
  return result;
}

std::optional<double> ComputeUnweightedFidelity(const ExperimentStats& stats) {
  const auto IsFinite = [](double value) {
    return (std::bit_cast<std::uint64_t>(value) & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
  };
  if (!IsFinite(stats.totalNumTrials) || stats.totalNumTrials <= 0.0 || !IsFinite(stats.totalExpectationSum)) {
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
    const bool canonicalEndpointOnly,
    const double confidenceLevel,
    const double convergenceThreshold) {
  const double varianceTolerance = VARIANCE_GIVE_UP_CEILING;
  constexpr double pinTolerance = 1e-6;
  constexpr double idealTolerance = 1e-3;
  constexpr double highVarianceFraction = 0.25;

  const bool lowVariance = (variance < varianceTolerance);
  if (!std::isfinite(mean) || !std::isfinite(variance) || variance < 0.0 || mean < 0.0 || mean > 1.0)
    return 3;
  if (canonicalEndpointOnly) {
    const bool nearZero = (std::abs(mean) <= ANCHOR_MEAN_MATCH_TOLERANCE);
    const bool nearHalf = (std::abs(mean - 0.5) <= ANCHOR_MEAN_MATCH_TOLERANCE);
    const bool nearOne = (std::abs(mean - 1.0) <= ANCHOR_MEAN_MATCH_TOLERANCE);
    if (lowVariance && (nearZero || nearOne)) {
      return 1;
    }
    if (lowVariance && nearHalf) {
      return 2;
    }
    return 3;
  }

  const bool pinnedAtZeroOrOne = (mean < pinTolerance || mean > 1.0 - pinTolerance);
  const double halfWidth = NormalDistributionQuantile(confidenceLevel) * std::sqrt(variance);
  if (convergenceThreshold > 0.0 &&
      halfWidth <= convergenceThreshold * std::max(std::abs(mean), std::abs(1.0 - mean)))
    return pinnedAtZeroOrOne ? 1 : 2;
  if (lowVariance && pinnedAtZeroOrOne) {
    return 1;
  }
  if (!lowVariance && pinnedAtZeroOrOne) {
    return 3;
  }

  const bool nearIdeal = (std::abs(mean - idealLogicalSuccess) < idealTolerance);
  if (lowVariance && nearIdeal) {
    return 2;
  }

  const double binomialScale = mean * (1.0 - mean);
  if (!pinnedAtZeroOrOne && binomialScale > 0.0 && variance > highVarianceFraction * binomialScale) {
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
  std::sort(sortedFaultDistribution.begin(), sortedFaultDistribution.end(), [](const auto& left, const auto& right) {
    return left.second > right.second;
  });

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
  const double relativeScale = std::max(std::max(std::abs(mean), std::abs(anchorMean)), CONVERGENCE_RELATIVE_FLOOR);
  return absoluteChange <= ANCHOR_MEAN_MATCH_TOLERANCE || absoluteChange <= uncertaintyChange ||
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
    if (!MeanMatchesAnchor(
            mean, variance, anchorMean, anchorVariance, confidenceLevel, convergenceThreshold, anchorAssumed) &&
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
    if (MeanMatchesAnchor(
            mean, variance, anchorMean, anchorVariance, confidenceLevel, convergenceThreshold, anchorAssumed) &&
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
  AccumulateExperimentStats(stats, trialWeight, trialExpectation, trialCountContribution);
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
    std::vector<double>& targetEventLogProbabilitiesFlat,
    std::vector<double>& targetTrialWeightsFlat) {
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
    targetTrialWeightsFlat.resize((baseRow + batchRows) * rejectCount);
  }

  double referenceAllIdentityLogProbability = 1.0;
  std::vector<double> targetAllIdentityLogProbabilities;
  if (hasRejectTargets) {
    referenceAllIdentityLogProbability = localization.GetAllIdentityLogProbability(noise, referanceNoiseParameter);
    targetAllIdentityLogProbabilities.resize(rejectCount);
    for (std::size_t j = 0; j < rejectCount; ++j) {
      targetAllIdentityLogProbabilities[j] = localization.GetAllIdentityLogProbability(noise, rejectTargets[j]);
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
    referenceEventLogProbabilities[row] =
        localization.GetEventLogProbability(noise, referanceNoiseParameter, trial, referenceAllIdentityLogProbability);
    for (std::size_t j = 0; j < rejectCount; ++j) {
      targetEventLogProbabilitiesFlat[row * rejectCount + j] =
          localization.GetEventLogProbability(noise, rejectTargets[j], trial, targetAllIdentityLogProbabilities[j]);
      targetTrialWeightsFlat[row * rejectCount + j] =
          localization.GetNormalizedTrialWeight(noise, rejectTargets[j], trial);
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
    std::vector<double>& targetEventLogProbabilitiesFlat,
    std::vector<double>& targetTrialWeightsFlat) {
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
  targetTrialWeightsFlat.resize((baseRow + batchRows) * rejectCount, 0.0);

  const double referenceAllIdentityLogProbability =
      localization.GetAllIdentityLogProbability(noise, referanceNoiseParameter);
  std::vector<double> targetAllIdentityLogProbabilities(rejectCount);
  for (std::size_t j = 0; j < rejectCount; ++j) {
    targetAllIdentityLogProbabilities[j] = localization.GetAllIdentityLogProbability(noise, rejectTargets[j]);
  }

  std::vector<std::size_t> rowIndex(batchRows);
  std::iota(rowIndex.begin(), rowIndex.end(), 0);
  std::for_each(std::execution::par_unseq, rowIndex.begin(), rowIndex.end(), [&](const std::size_t localRow) {
    const std::size_t row = baseRow + localRow;
    const auto& configuration = configurationBatch[localRow].faultConfiguration;
    referenceEventLogProbabilities[row] = localization.GetEventLogProbability(
        noise, referanceNoiseParameter, configuration, referenceAllIdentityLogProbability);
    for (std::size_t j = 0; j < rejectCount; ++j) {
      targetEventLogProbabilitiesFlat[row * rejectCount + j] = localization.GetEventLogProbability(
          noise, rejectTargets[j], configuration, targetAllIdentityLogProbabilities[j]);
    }
  });
  configurationBatch.clear();
}

std::vector<ExperimentStats> AccumulateImportRejectionStats(
    const std::size_t rowCount,
    const std::size_t rejectCount,
    const std::vector<double>& logImportRejectionCutoffs,
    const std::vector<double>& referenceEventLogProbabilities,
    const std::vector<double>& targetEventLogProbabilitiesFlat,
    const std::vector<double>& targetTrialWeightsFlat,
    const std::vector<double>& trialExpectation,
    const std::vector<std::uint8_t>& configurationAccepted,
    const bool countConfigurationAttempts) {
  if (targetTrialWeightsFlat.size() != rowCount * rejectCount) {
    throw std::invalid_argument("Import target weight buffer has incorrect dimensions.");
  }
  for (std::size_t j = 0; j < rejectCount; ++j) {
    if (std::isnan(logImportRejectionCutoffs[j]) || logImportRejectionCutoffs[j] == std::numeric_limits<double>::infinity()) {
      throw std::invalid_argument("Import requires a finite rejection envelope or an empty target stratum.");
    }
    for (std::size_t i = 0; i < rowCount; ++i) {
      const double logW = targetEventLogProbabilitiesFlat[i * rejectCount + j] - referenceEventLogProbabilities[i];
      const double tolerance = 1e-10 * std::max(1.0, std::abs(logImportRejectionCutoffs[j]));
      if (std::isfinite(logW) && (logImportRejectionCutoffs[j] == -std::numeric_limits<double>::infinity() ||
          logW > logImportRejectionCutoffs[j] + tolerance)) {
        throw std::runtime_error("Import configuration exceeds the rejection envelope.");
      }
    }
  }
  std::vector<ExperimentStats> rejectStats(rejectCount);
  std::vector<std::size_t> targetIndex(rejectCount);
  std::iota(targetIndex.begin(), targetIndex.end(), 0);

  std::for_each(std::execution::par_unseq, targetIndex.begin(), targetIndex.end(), [&](const std::size_t j) {
    if (logImportRejectionCutoffs[j] == -std::numeric_limits<double>::infinity()) {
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
      const double referenceLogProbability = referenceEventLogProbabilities[i];
      const double targetLogProbability = targetEventLogProbabilitiesFlat[i * rejectCount + j];
      if (referenceLogProbability == -std::numeric_limits<double>::infinity() ||
          targetLogProbability == -std::numeric_limits<double>::infinity()) {
        continue;
      }
      const double logW = targetLogProbability - referenceLogProbability;
      const double acceptProbability = std::exp(std::min(0.0, logW - logImportRejectionCutoffs[j]));
      if (uniform(rng) <= acceptProbability) {
        if (configurationAccepted[i] != 0) {
          AccumulateExperimentStats(
              localStats, targetTrialWeightsFlat[i * rejectCount + j], trialExpectation[i], 1.0, countConfigurationAttempts ? 1.0 : 0.0);
        } else if (countConfigurationAttempts) {
          localStats.totalConfigurationAttempts += 1.0;
        }
      }
    }
    rejectStats[j] = localStats;
  });

  return rejectStats;
}
