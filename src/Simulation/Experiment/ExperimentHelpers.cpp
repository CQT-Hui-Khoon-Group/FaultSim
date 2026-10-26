////////////////////////////////////////////////////////////
/// @file ExperimentHelpers.cpp
/// @brief Internal helper routines used by Experiment implementation.
///
/// Collects trial persistence, fault-distribution and estimator utilities used
/// by experiments. Compressed record access and reference-point reuse share
/// statistical conventions with collation and seeded replay. Numerical fitting
/// models, derivatives and bounded sampling belong to FidelityFitting.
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
#include <nlohmann/json.hpp>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <zstd.h>

std::optional<std::map<std::pair<std::string, std::string>, double>> ReadSharedComponentCovariance(
    const std::map<std::string, std::filesystem::path>& componentDirectories,
    const std::map<std::string, double>& expectedMeans,
    const std::string& simulatorIdentifier,
    std::size_t faultCount) {
  using Proposal = std::map<std::string, std::uint64_t>;
  std::vector<std::vector<Proposal>> groups;
  std::map<std::string, std::map<std::uint64_t, double>> accepted;
  std::map<std::string, std::set<std::uint64_t>> rejected;
  std::map<std::string, double> counts;
  std::map<std::string, double> means;
  bool first = true;
  for (const auto& [context, directory] : componentDirectories) {
    std::ifstream membership(directory / TrialStorageFile(simulatorIdentifier, faultCount, "proposal_groups.jsonl"));
    if (!membership) {
      return std::nullopt;
    }
    std::vector<std::vector<Proposal>> contextGroups;
    std::string line;
    while (std::getline(membership, line)) {
      contextGroups.push_back(nlohmann::json::parse(line).get<std::vector<Proposal>>());
    }
    if (first) {
      groups = std::move(contextGroups);
      first = false;
    } else if (groups != contextGroups) {
      return std::nullopt;
    }
    std::ifstream input(
        directory / TrialStorageFile(simulatorIdentifier, faultCount, "data.bin.zst"), std::ios::binary);
    if (!input) {
      return std::nullopt;
    }
    std::vector<TrialData> trials;
    while (ReadCompressedTrialDataBatch(input, trials)) {
      for (const auto& trial : trials) {
        if (trial.trialWeight != 1.0 ||
            !accepted[context].emplace(trial.randomSeed, 1.0 - trial.trialExpectation).second) {
          return std::nullopt;
        }
        means[context] += 1.0 - trial.trialExpectation;
        counts[context] += 1.0;
      }
    }
    if (counts[context] < 2) {
      return std::nullopt;
    }
    means[context] /= counts[context];
    if (std::abs(means[context] - expectedMeans.at(context)) > 1e-9) {
      return std::nullopt;
    }
    std::ifstream rejectionInput(
        directory / TrialStorageFile(simulatorIdentifier, faultCount, "rejected_configurations.bin.zst"),
        std::ios::binary);
    if (rejectionInput) {
      std::vector<RejectedTrialData> rows;
      while (ReadCompressedRejectedConfigurationBatch(rejectionInput, rows)) {
        for (const auto& row : rows) {
          if (accepted[context].contains(row.randomSeed) || !rejected[context].insert(row.randomSeed).second) {
            return std::nullopt;
          }
        }
      }
    }
  }
  if (groups.size() < 2) {
    return std::nullopt;
  }
  std::map<std::pair<std::string, std::string>, double> covariance;
  for (const auto& group : groups) {
    std::map<std::string, double> influence;
    for (const auto& [context, directory] : componentDirectories) {
      (void)directory;
      influence[context] = 0.0;
      for (const auto& proposal : group) {
        if (!proposal.contains(context)) {
          return std::nullopt;
        }
        const auto seed = proposal.at(context);
        const auto found = accepted[context].find(seed);
        if (found != accepted[context].end()) {
          influence[context] += (found->second - means.at(context)) / counts.at(context);
          accepted[context].erase(found);
        } else if (rejected[context].erase(seed) == 0) {
          return std::nullopt;
        }
      }
    }
    for (const auto& [left, a] : influence) {
      for (const auto& [right, b] : influence) {
        covariance[{left, right}] += a * b;
      }
    }
  }
  for (const auto& [context, directory] : componentDirectories) {
    if (!accepted[context].empty() || !rejected[context].empty()) {
      return std::nullopt;
    }
  }
  for (auto& [pair, value] : covariance) {
    value *= static_cast<double>(groups.size()) / (groups.size() - 1);
  }
  return covariance;
}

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
  if (materialize) {
    cycleFaults.first.reserve(faultCount);
  }
  if (materialize) {
    cycleFaults.second.reserve(faultCount);
  }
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
  if (materialize) {
    faultConfiguration.reserve(cycleCount);
  }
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
  if (recordCount) {
    *recordCount = trialCount;
  }
  if (selected &&
      (!std::is_sorted(selected->begin(), selected->end()) ||
       std::adjacent_find(selected->begin(), selected->end()) != selected->end() ||
       (!selected->empty() && selected->back() >= trialCount))) {
    throw std::invalid_argument("Invalid selected trial indices.");
  }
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
    if (materialize) {
      trial.trialFaultConfiguration.reserve(configurationCount);
    }
    for (std::size_t configurationIndex = 0; configurationIndex < configurationCount; ++configurationIndex) {
      auto configuration = ExperimentHelpersReadCompactFaultConfiguration(payload, offset, materialize);
      if (materialize) {
        trial.trialFaultConfiguration.push_back(std::move(configuration));
      }
    }
    if (materialize) {
      trialData.push_back(std::move(trial));
    }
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
  if (recordCount) {
    *recordCount = configurationCount;
  }
  if (selected &&
      (!std::is_sorted(selected->begin(), selected->end()) ||
       std::adjacent_find(selected->begin(), selected->end()) != selected->end() ||
       (!selected->empty() && selected->back() >= configurationCount))) {
    throw std::invalid_argument("Invalid selected rejected-trial indices.");
  }
  configurations.reserve(selected ? selected->size() : configurationCount);
  for (std::size_t index = 0; index < configurationCount; ++index) {
    const auto seed = ReadPod<std::uint64_t>(payload, offset, "rejected trial seed");
    const bool materialize = (!selected || std::binary_search(selected->begin(), selected->end(), index));
    auto faults = ExperimentHelpersReadCompactFaultConfiguration(payload, offset, materialize);
    if (materialize) {
      configurations.push_back({std::move(faults), seed});
    }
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
  return ComputeNISEstimators(
      stats.totalWeightSum,
      stats.totalWeightExpectSum,
      stats.totalSqrWeightExpectSum,
      stats.totalSqrWeightSqrExpectSum,
      stats.totalSqrWeightSum,
      confidenceLevel);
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
  state << std::filesystem::weakly_canonical(directory).string() << ':';
  for (const auto suffix : {"data.bin.zst", "cumulative_stats.bin", "rejected_configurations.bin.zst"}) {
    const auto file = directory / TrialStorageFile(backend, faultCount, suffix);
    state << suffix << ':';
    if (std::filesystem::exists(file)) {
      state << std::filesystem::file_size(file) << ':'
            << std::filesystem::last_write_time(file).time_since_epoch().count();
      std::ifstream input(file, std::ios::binary);
      if (!input) {
        throw std::runtime_error("GetTrialDataSourceState: cannot read " + file.string());
      }
      state << ':' << CalculateImportCacheChecksum(input);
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
  if (!filename.parent_path().empty()) {
    std::filesystem::create_directories(filename.parent_path());
  }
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

std::uint64_t CalculateImportCacheChecksum(std::istream& input) {
  std::uint64_t checksum = 14695981039346656037ULL;
  char buffer[65536];
  while (input.read(buffer, sizeof(buffer)) || input.gcount()) {
    for (std::streamsize index = 0; index < input.gcount(); ++index) {
      checksum ^= static_cast<unsigned char>(buffer[index]);
      checksum *= 1099511628211ULL;
    }
  }
  if (input.bad() || !input.eof()) {
    throw std::runtime_error("Cannot finish import-cache checksum.");
  }
  return checksum;
}

std::optional<std::map<std::int64_t, std::map<std::size_t, ExperimentStats>>> ReadMatchingImportCache(
    const std::filesystem::path& directory,
    const std::string& expectedIdentity,
    const std::set<std::int64_t>& targetLanes,
    const std::set<std::size_t>& faultCounts) {
  const auto metadataPath = directory / "identity.json";
  const auto payloadPath = directory / "results.bin";
  if (!std::filesystem::exists(metadataPath) || !std::filesystem::exists(payloadPath)) {
    return std::nullopt;
  }
  if (std::filesystem::file_size(metadataPath) > 6 * expectedIdentity.size() + 4096) {
    return std::nullopt;
  }
  std::ifstream metadataInput(metadataPath);
  if (!metadataInput) {
    throw std::runtime_error("Cannot open import-cache metadata: " + metadataPath.string());
  }
  nlohmann::json metadata;
  try {
    metadata = nlohmann::json::parse(metadataInput);
    if (metadata.at("identity").get<std::string>() != expectedIdentity ||
        !metadata.at("checksum").is_number_unsigned()) {
      return std::nullopt;
    }
  } catch (const nlohmann::json::exception&) {
    if (metadataInput.bad()) {
      throw std::runtime_error("Cannot read import-cache metadata.");
    }
    return std::nullopt;
  }
  if (metadataInput.bad()) {
    throw std::runtime_error("Cannot read import-cache metadata.");
  }
  constexpr std::uintmax_t recordSize = sizeof(std::size_t) + 10 * sizeof(double);
  constexpr std::uintmax_t targetHeaderSize = sizeof(double) + sizeof(std::size_t);
  const auto maximumSize = std::numeric_limits<std::uintmax_t>::max();
  if (faultCounts.size() > (maximumSize - targetHeaderSize) / recordSize) {
    return std::nullopt;
  }
  const auto targetSize = targetHeaderSize + recordSize * faultCounts.size();
  if (targetLanes.size() > (maximumSize - sizeof(std::size_t)) / targetSize) {
    return std::nullopt;
  }
  const auto expectedSize = sizeof(std::size_t) + targetLanes.size() * targetSize;
  if (std::filesystem::file_size(payloadPath) != expectedSize) {
    return std::nullopt;
  }
  std::ifstream input(payloadPath, std::ios::binary);
  if (!input) {
    throw std::runtime_error("Cannot open import-cache payload: " + payloadPath.string());
  }
  if (CalculateImportCacheChecksum(input) != metadata.at("checksum").get<std::uint64_t>()) {
    return std::nullopt;
  }
  input.clear();
  input.seekg(0);
  std::size_t count = 0;
  input.read(reinterpret_cast<char*>(&count), sizeof(count));
  if (count != targetLanes.size()) {
    return std::nullopt;
  }
  for (const auto lane : targetLanes) {
    double target = 0.;
    std::size_t strata = 0;
    input.read(reinterpret_cast<char*>(&target), sizeof(target));
    input.read(reinterpret_cast<char*>(&strata), sizeof(strata));
    // Bit tests remain valid under the release build's fast-math flags.
    if ((std::bit_cast<std::uint64_t>(target) & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL ||
        target != RepresentativeDouble(lane) || strata != faultCounts.size()) {
      return std::nullopt;
    }
    for (const auto faultCount : faultCounts) {
      std::size_t storedFaultCount = 0;
      input.read(reinterpret_cast<char*>(&storedFaultCount), sizeof(storedFaultCount));
      if (storedFaultCount != faultCount) {
        return std::nullopt;
      }
      input.seekg(10 * sizeof(double), std::ios::cur);
    }
  }
  if (!input) {
    throw std::runtime_error("Cannot read complete import-cache payload.");
  }
  // Counts, ordered keys, length and checksum have been checked before the stratified-results parser runs.
  return ReadStratifiedRejectionResults(payloadPath);
}

void WriteImportCache(
    const std::filesystem::path& directory,
    const std::string& identity,
    const std::map<std::int64_t, std::map<std::size_t, ExperimentStats>>& results) {
  std::set<std::int64_t> targets;
  std::set<std::size_t> strata;
  if (!results.empty()) {
    for (const auto& [faultCount, stats] : results.begin()->second) {
      strata.insert(faultCount);
    }
  }
  for (const auto& [lane, values] : results) {
    targets.insert(lane);
    std::set<std::size_t> keys;
    for (const auto& [faultCount, stats] : values) {
      keys.insert(faultCount);
    }
    if (keys != strata) {
      throw std::runtime_error("Import-cache targets must have identical strata.");
    }
  }
  if (ReadMatchingImportCache(directory, identity, targets, strata)) {
    return;
  }
  std::filesystem::create_directories(directory.parent_path());
  std::random_device random;
  std::filesystem::path staging;
  do {
    staging = directory.string() + ".staging-" + std::to_string(random()) + "-" + std::to_string(random());
  } while (!std::filesystem::create_directory(staging));
  const auto payload = staging / "results.bin";
  WriteStratifiedRejectionResults(payload, results);
  std::ifstream payloadInput(payload, std::ios::binary);
  if (!payloadInput) {
    throw std::runtime_error("Cannot verify written import-cache payload.");
  }
  const auto checksum = CalculateImportCacheChecksum(payloadInput);
  std::ofstream metadataOutput(staging / "identity.json");
  metadataOutput << nlohmann::json{{"identity", identity}, {"checksum", checksum}}.dump();
  metadataOutput.flush();
  if (!metadataOutput) {
    throw std::runtime_error("Cannot write import-cache metadata.");
  }
  metadataOutput.close();
  if (!metadataOutput || !ReadMatchingImportCache(staging, identity, targets, strata)) {
    throw std::runtime_error("Cannot validate written import-cache entry.");
  }
  if (std::filesystem::exists(directory)) {
    if (ReadMatchingImportCache(directory, identity, targets, strata)) {
      return;
    }
    const auto metadataPath = directory / "identity.json";
    if (std::filesystem::exists(metadataPath)) {
      std::ifstream input(metadataPath);
      if (!input) {
        throw std::runtime_error("Cannot inspect existing import-cache identity.");
      }
      const auto previous = nlohmann::json::parse(input, nullptr, false);
      if (input.bad()) {
        throw std::runtime_error("Cannot read existing import-cache identity.");
      }
      if (previous.is_object() && previous.contains("identity") && previous["identity"] != identity) {
        throw std::runtime_error("Import-cache identity collision; existing entry preserved.");
      }
    }
    // Preserve unusable evidence in separate files.
    std::filesystem::rename(directory, staging.string() + ".previous");
  }
  std::error_code error;
  std::filesystem::rename(staging, directory, error);
  if (error && !ReadMatchingImportCache(directory, identity, targets, strata)) {
    throw std::filesystem::filesystem_error("Cannot publish import-cache entry", staging, directory, error);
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
  if (!std::isfinite(mean) || !std::isfinite(variance) || variance < 0.0 || mean < 0.0 || mean > 1.0) {
    return 3;
  }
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
      halfWidth <= convergenceThreshold * std::max(std::abs(mean), std::abs(1.0 - mean))) {
    return pinnedAtZeroOrOne ? 1 : 2;
  }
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
    if (std::isnan(logImportRejectionCutoffs[j]) ||
        logImportRejectionCutoffs[j] == std::numeric_limits<double>::infinity()) {
      throw std::invalid_argument("Import requires a finite rejection envelope or an empty target stratum.");
    }
    for (std::size_t i = 0; i < rowCount; ++i) {
      const double logW = targetEventLogProbabilitiesFlat[i * rejectCount + j] - referenceEventLogProbabilities[i];
      const double tolerance = 1e-10 * std::max(1.0, std::abs(logImportRejectionCutoffs[j]));
      if (std::isfinite(logW) &&
          (logImportRejectionCutoffs[j] == -std::numeric_limits<double>::infinity() ||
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
              localStats,
              targetTrialWeightsFlat[i * rejectCount + j],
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
