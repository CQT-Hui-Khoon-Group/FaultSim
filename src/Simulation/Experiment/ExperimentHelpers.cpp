////////////////////////////////////////////////////////////
/// @file ExperimentHelpers.cpp
/// @brief Trial storage, statistics and adaptive-search helpers shared by experiments, collation and replay.
///
/// Collects trial persistence, fault-distribution and estimator utilities used
/// by experiments. Compressed record access and reference-point reuse share
/// statistical conventions with collation and seeded replay. Numerical fitting
/// models, derivatives and bounded sampling belong to FidelityFitting.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "ExperimentHelpers.hpp"

#include <Simulation/Experiment/Experiment.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <execution>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <syncstream>
#include <sys/file.h>
#include <sys/stat.h>
#include <tuple>
#include <unistd.h>
#include <zstd.h>

////////////////////////////////////////////////////////////
/// @brief Largest difference between a component's mean over shared proposals and its stored mean for the shared
///        records to be used.
////////////////////////////////////////////////////////////
static constexpr double SHARED_COMPONENT_MEAN_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Compression level for accepted-trial and rejection-configuration frames.
////////////////////////////////////////////////////////////
static constexpr int ZSTANDARD_COMPRESSION_LEVEL = 9;

////////////////////////////////////////////////////////////
/// @brief Largest import-cache identity file accepted, as a multiple of the expected identity length.
////////////////////////////////////////////////////////////
static constexpr std::uintmax_t IMPORT_CACHE_IDENTITY_SIZE_FACTOR = 6;

////////////////////////////////////////////////////////////
/// @brief Bytes allowed in an import-cache identity file beyond IMPORT_CACHE_IDENTITY_SIZE_FACTOR times the identity.
////////////////////////////////////////////////////////////
static constexpr std::uintmax_t IMPORT_CACHE_IDENTITY_SIZE_SLACK_BYTES = 4096;

////////////////////////////////////////////////////////////
/// @brief Relative slack, scaled by max(1, |envelope|), before a log weight counts as above its rejection envelope.
////////////////////////////////////////////////////////////
static constexpr double IMPORT_REJECTION_ENVELOPE_TOLERANCE = 1e-10;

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
  try {
    for (const auto& [context, directory] : componentDirectories) {
      const auto proposalFile = directory / TrialStorageFile(simulatorIdentifier, faultCount, "proposal_groups.jsonl");
      if (!std::filesystem::exists(proposalFile)) {
        return std::nullopt;
      }
      const auto committed = GetCommittedStoredTrialLengths(directory, simulatorIdentifier, faultCount);
      std::vector<std::vector<Proposal>> contextGroups;
      try {
        contextGroups = ReadCommittedProposalGroups(proposalFile, committed.proposalBytes);
      } catch (const std::runtime_error&) {
        DiscardDamagedStratumStatistics(
            directory / TrialStorageFile(simulatorIdentifier, faultCount, "cumulative_stats.bin"));
        return std::nullopt;
      }
      if (first) {
        groups = std::move(contextGroups);
        first = false;
      } else if (groups != contextGroups) {
        return std::nullopt;
      }
      bool consistent = true;
      try {
        ReadCommittedFrames<TrialData>(
            directory / TrialStorageFile(simulatorIdentifier, faultCount, "data.bin.zst"),
            committed.trialBytes,
            [&](std::vector<TrialData>& trials) {
              for (const auto& trial : trials) {
                if (trial.trialWeight != 1.0 ||
                    !accepted[context].emplace(trial.randomSeed, 1.0 - trial.trialExpectation).second) {
                  consistent = false;
                }
                means[context] += 1.0 - trial.trialExpectation;
                counts[context] += 1.0;
              }
            });
        ReadCommittedFrames<RejectedTrialData>(
            directory / TrialStorageFile(simulatorIdentifier, faultCount, "rejected_configurations.bin.zst"),
            committed.rejectedBytes,
            [&](std::vector<RejectedTrialData>& rows) {
              for (const auto& row : rows) {
                if (accepted[context].contains(row.randomSeed) || !rejected[context].insert(row.randomSeed).second) {
                  consistent = false;
                }
              }
            });
      } catch (const std::runtime_error&) {
        DiscardDamagedStratumStatistics(
            directory / TrialStorageFile(simulatorIdentifier, faultCount, "cumulative_stats.bin"));
        return std::nullopt;
      }
      if (!consistent || counts[context] < 2) {
        return std::nullopt;
      }
      means[context] /= counts[context];
      if (std::abs(means[context] - expectedMeans.at(context)) > SHARED_COMPONENT_MEAN_TOLERANCE) {
        return std::nullopt;
      }
    }
  } catch (const std::runtime_error&) {
    return std::nullopt;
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
      ZSTD_compress(compressed.data(), compressed.size(), payload.data(), payload.size(), ZSTANDARD_COMPRESSION_LEVEL);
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

ExperimentFolderWriteLock::ExperimentFolderWriteLock(const std::filesystem::path& experimentFolder) {
  const std::filesystem::path lockPath = experimentFolder / EXPERIMENT_WRITE_LOCK_FILENAME;
  fileDescriptor =
      ::open(lockPath.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, S_IRUSR | S_IWUSR | S_IRGRP | S_IWGRP | S_IROTH | S_IWOTH);
  if (fileDescriptor < 0) {
    throw std::runtime_error("Cannot open the write lock " + lockPath.string() + ": " + std::strerror(errno) + ".");
  }
  int result = 0;
  do {
    result = ::flock(fileDescriptor, LOCK_EX | LOCK_NB);
  } while (result != 0 && errno == EINTR);
  if (result == 0) {
    return;
  }
  const int error = errno;
  // Some network and cluster file systems reject flock; refusing to run there would block every simulation.
  constexpr std::array unsupportedLockErrors{ENOLCK, ENOSYS, ENOTSUP, EOPNOTSUPP};
  if (std::ranges::find(unsupportedLockErrors, error) != unsupportedLockErrors.end()) {
    if (Verbose()) {
      std::osyncstream(std::cerr) << "Note: the file system of " << experimentFolder.string()
                                  << " does not support file locks, so another run writing it would go undetected.\n";
    }
    return;
  }
  ::close(fileDescriptor);
  if (error == EWOULDBLOCK) {
    throw std::runtime_error(
        "Another FaultSim run is writing " + experimentFolder.string() +
        "; wait for it to finish before writing the same experiment.");
  }
  throw std::runtime_error("Cannot lock " + lockPath.string() + ": " + std::strerror(error) + ".");
}

ExperimentFolderWriteLock::~ExperimentFolderWriteLock() {
  ::close(fileDescriptor);
}

std::shared_ptr<ExperimentFolderWriteLock> AcquireExperimentFolderWriteLock(
    const std::filesystem::path& experimentFolder) {
  // A flock lock belongs to one open file, so a second open in this process would be refused by the first;
  // experiments in one process therefore share a single lock per folder.
  static std::mutex heldLocksMutex;
  static std::map<std::filesystem::path, std::weak_ptr<ExperimentFolderWriteLock>> heldLocks;
  std::filesystem::create_directories(experimentFolder);
  const std::filesystem::path folder = std::filesystem::weakly_canonical(experimentFolder);
  const std::lock_guard<std::mutex> lock(heldLocksMutex);
  if (auto held = heldLocks[folder].lock()) {
    return held;
  }
  auto acquired = std::make_shared<ExperimentFolderWriteLock>(folder);
  heldLocks[folder] = acquired;
  return acquired;
}

void ClearStoredExperimentRecords(const std::filesystem::path& experimentFolder) {
  std::vector<std::filesystem::path> storedEntries;
  for (const auto& entry : std::filesystem::directory_iterator(experimentFolder)) {
    if (entry.path().filename() != EXPERIMENT_WRITE_LOCK_FILENAME) {
      storedEntries.push_back(entry.path());
    }
  }
  for (const auto& storedEntry : storedEntries) {
    std::filesystem::remove_all(storedEntry);
  }
  if (Verbose()) {
    std::osyncstream(std::cerr) << "Note: cleared the stored trials of " << experimentFolder.string()
                                << ", which were made with a different replay setup.\n";
  }
}

void RemoveStoredStratum(
    const std::filesystem::path& directory,
    const std::string& backend,
    const std::size_t faultCount) {
  for (const auto suffix :
       {"data.bin.zst", "rejected_configurations.bin.zst", "proposal_groups.jsonl", "cumulative_stats.bin"}) {
    const std::filesystem::path file = directory / TrialStorageFile(backend, faultCount, suffix);
    std::filesystem::remove(file);
    std::filesystem::remove(file.string() + ".diagram-index");
  }
  if (Verbose()) {
    std::osyncstream(std::cerr) << "Note: deleted unreadable stored trials of stratum " << faultCount << " in "
                                << directory.string() << "; the stratum starts fresh.\n";
  }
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

std::uintmax_t GetCompleteCompressedFrameLength(const std::filesystem::path& file, const std::uintmax_t limit) {
  if (!std::filesystem::exists(file)) {
    return 0;
  }
  std::ifstream input(file, std::ios::binary);
  if (!input.is_open()) {
    throw std::runtime_error("Cannot open stored trials: " + file.string());
  }
  const std::uintmax_t examinedBytes = std::min(limit, std::filesystem::file_size(file));
  std::uintmax_t completeLength = 0;
  std::uint64_t frameSize = 0;
  while (examinedBytes - completeLength >= sizeof(frameSize)) {
    input.seekg(static_cast<std::streamoff>(completeLength));
    input.read(reinterpret_cast<char*>(&frameSize), sizeof(frameSize));
    if (!input) {
      throw std::runtime_error("Cannot read stored trials: " + file.string());
    }
    const std::uintmax_t remainingBytes = examinedBytes - completeLength - sizeof(frameSize);
    if (frameSize == 0 || frameSize > remainingBytes) {
      break;
    }
    completeLength += sizeof(frameSize) + frameSize;
  }
  return completeLength;
}

std::uintmax_t GetCompleteLineLength(const std::filesystem::path& file, const std::uintmax_t limit) {
  if (!std::filesystem::exists(file)) {
    return 0;
  }
  std::ifstream input(file, std::ios::binary);
  if (!input.is_open()) {
    throw std::runtime_error("Cannot open stored lines: " + file.string());
  }
  constexpr std::size_t scanBlockBytes = 4096;
  std::array<char, scanBlockBytes> block{};
  std::uintmax_t blockEnd = std::min(limit, std::filesystem::file_size(file));
  while (blockEnd > 0) {
    const std::uintmax_t blockBytes = std::min<std::uintmax_t>(blockEnd, block.size());
    input.seekg(static_cast<std::streamoff>(blockEnd - blockBytes));
    input.read(block.data(), static_cast<std::streamsize>(blockBytes));
    if (!input) {
      throw std::runtime_error("Cannot read stored lines: " + file.string());
    }
    for (std::uintmax_t index = blockBytes; index > 0; --index) {
      if (block[index - 1] == '\n') {
        return blockEnd - blockBytes + index;
      }
    }
    blockEnd -= blockBytes;
  }
  return 0;
}

std::filesystem::path GetStratumFileBesideStatistics(
    const std::filesystem::path& statisticsFile,
    const std::string& suffix) {
  const std::string statisticsName = "cumulative_stats.bin";
  const std::string sampledStatisticsName = "_" + statisticsName;
  const std::string name = statisticsFile.filename().string();
  if (name == statisticsName) {
    return statisticsFile.parent_path() / ("trials_" + suffix);
  }
  if (name.size() > sampledStatisticsName.size() && name.ends_with(sampledStatisticsName)) {
    return statisticsFile.parent_path() / (name.substr(0, name.size() - statisticsName.size()) + suffix);
  }
  return {};
}

StoredTrialLengths GetCompleteStoredTrialLengths(
    const std::filesystem::path& directory,
    const std::string& backend,
    const std::size_t faultCount) {
  return {
      GetCompleteCompressedFrameLength(directory / TrialStorageFile(backend, faultCount, "data.bin.zst")),
      GetCompleteCompressedFrameLength(
          directory / TrialStorageFile(backend, faultCount, "rejected_configurations.bin.zst")),
      GetCompleteLineLength(directory / TrialStorageFile(backend, faultCount, "proposal_groups.jsonl"))};
}

std::filesystem::path GetStatisticsFileBesideStratumFile(const std::filesystem::path& stratumFile) {
  const std::string directPrefix = "trials_";
  const std::string name = stratumFile.filename().string();
  if (name.starts_with(directPrefix)) {
    return stratumFile.parent_path() / "cumulative_stats.bin";
  }
  const auto separator = name.find('_');
  if (separator == std::string::npos || separator == 0 ||
      !std::all_of(
          name.begin(), name.begin() + separator, [](unsigned char character) { return std::isdigit(character); })) {
    return {};
  }
  return stratumFile.parent_path() / (name.substr(0, separator) + "_cumulative_stats.bin");
}

StoredTrialLengths GetCommittedStoredTrialLengths(
    const std::filesystem::path& directory,
    const std::string& backend,
    const std::size_t faultCount) {
  return GetCommittedStoredTrialLengths(directory / TrialStorageFile(backend, faultCount, "cumulative_stats.bin"));
}

StoredTrialLengths GetCommittedStoredTrialLengths(const std::filesystem::path& statisticsFile) {
  if (std::filesystem::exists(statisticsFile)) {
    try {
      StoredTrialLengths committedLengths;
      ReadExperimentStatsFromFile(statisticsFile, &committedLengths);
      return committedLengths;
    } catch (const std::runtime_error&) {
      // An unreadable statistics file commits nothing beyond the complete records.
    }
  }
  return {
      GetCompleteCompressedFrameLength(GetStratumFileBesideStatistics(statisticsFile, "data.bin.zst")),
      GetCompleteCompressedFrameLength(
          GetStratumFileBesideStatistics(statisticsFile, "rejected_configurations.bin.zst")),
      GetCompleteLineLength(GetStratumFileBesideStatistics(statisticsFile, "proposal_groups.jsonl"))};
}

void DiscardDamagedStratumStatistics(const std::filesystem::path& statisticsFile) {
  if (statisticsFile.empty()) {
    return;
  }
  std::error_code ignored;
  std::filesystem::remove(statisticsFile, ignored);
}

template <typename Record>
void ReadCommittedFrames(
    const std::filesystem::path& file,
    const std::uint64_t committedBytes,
    const std::function<void(std::vector<Record>&)>& consume) {
  if (committedBytes == 0) {
    return;
  }
  std::ifstream input(file, std::ios::binary);
  if (!input.is_open()) {
    throw std::runtime_error("Cannot open stored trials: " + file.string());
  }
  const auto Position = [&input] { return static_cast<std::uint64_t>(static_cast<std::streamoff>(input.tellg())); };
  std::vector<Record> batch;
  while (Position() < committedBytes) {
    bool read = false;
    if constexpr (std::is_same_v<Record, TrialData>) {
      read = ReadCompressedTrialDataBatch(input, batch);
    } else {
      read = ReadCompressedRejectedConfigurationBatch(input, batch);
    }
    if (!read) {
      break;
    }
    consume(batch);
  }
  if (Position() != committedBytes) {
    throw std::runtime_error("Stored trials do not end at their committed length: " + file.string());
  }
}

////////////////////////////////////////////////////////////
/// @cond EXPLICIT_INSTANTIATIONS
////////////////////////////////////////////////////////////
template void ReadCommittedFrames<TrialData>(
    const std::filesystem::path& file,
    std::uint64_t committedBytes,
    const std::function<void(std::vector<TrialData>&)>& consume);

template void ReadCommittedFrames<RejectedTrialData>(
    const std::filesystem::path& file,
    std::uint64_t committedBytes,
    const std::function<void(std::vector<RejectedTrialData>&)>& consume);

////////////////////////////////////////////////////////////
/// @endcond
////////////////////////////////////////////////////////////

std::vector<std::vector<std::map<std::string, std::uint64_t>>> ReadCommittedProposalGroups(
    const std::filesystem::path& file,
    const std::uint64_t committedBytes) {
  std::vector<std::vector<std::map<std::string, std::uint64_t>>> groups;
  if (committedBytes == 0) {
    return groups;
  }
  std::ifstream input(file, std::ios::binary);
  std::string committedLines(committedBytes, '\0');
  input.read(committedLines.data(), static_cast<std::streamsize>(committedLines.size()));
  if (!input) {
    throw std::runtime_error("Stored proposal groups are shorter than their committed length: " + file.string());
  }
  std::istringstream lines(committedLines);
  std::string line;
  while (std::getline(lines, line)) {
    try {
      groups.push_back(nlohmann::json::parse(line).get<std::vector<std::map<std::string, std::uint64_t>>>());
    } catch (const nlohmann::json::exception&) {
      throw std::runtime_error("Stored proposal group does not parse: " + file.string());
    }
  }
  return groups;
}

bool TrimStoredStratum(
    const std::filesystem::path& directory,
    const std::string& backend,
    const std::size_t faultCount,
    const StoredTrialLengths& committedLengths) {
  const std::array<std::pair<const char*, std::uint64_t>, 3> files{{
      {"data.bin.zst", committedLengths.trialBytes},
      {"rejected_configurations.bin.zst", committedLengths.rejectedBytes},
      {"proposal_groups.jsonl", committedLengths.proposalBytes},
  }};
  for (const auto& [suffix, committedBytes] : files) {
    const auto file = directory / TrialStorageFile(backend, faultCount, suffix);
    const std::uintmax_t fileBytes = (std::filesystem::exists(file) ? std::filesystem::file_size(file) : 0);
    if (fileBytes < committedBytes) {
      return false;
    }
    if (fileBytes > committedBytes) {
      std::filesystem::resize_file(file, committedBytes);
      if (Verbose()) {
        std::osyncstream(std::cerr) << "Note: removed " << (fileBytes - committedBytes)
                                    << " uncommitted bytes left by an interrupted run from " << file.string() << '\n';
      }
    }
  }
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
  if (stats.totalNumTrials > 0.0 && stats.minimumTrialExpectation == stats.maximumTrialExpectation) {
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
  const std::array values{
      data.totalWeightSum,
      data.totalSqrWeightSum,
      data.totalWeightExpectSum,
      data.totalSqrWeightExpectSum,
      data.totalSqrWeightSqrExpectSum,
      data.totalNumTrials,
      data.totalExpectationSum,
      data.totalConfigurationAttempts,
      data.minimumTrialExpectation,
      data.maximumTrialExpectation};
  const auto CurrentBytes = [&path](const std::string& suffix) -> std::uint64_t {
    const auto file = GetStratumFileBesideStatistics(path, suffix);
    return ((!file.empty() && std::filesystem::exists(file)) ? std::filesystem::file_size(file) : 0);
  };
  const StoredTrialLengths committedLengths{
      CurrentBytes("data.bin.zst"),
      CurrentBytes("rejected_configurations.bin.zst"),
      CurrentBytes("proposal_groups.jsonl")};
  WriteFileAtomically(path, [&](std::ostream& output) {
    output.write(reinterpret_cast<const char*>(values.data()), sizeof(values));
    output.write(reinterpret_cast<const char*>(&committedLengths), sizeof(committedLengths));
  });
}

ExperimentStats ReadExperimentStatsFromFile(const std::filesystem::path& path, StoredTrialLengths* committedLengths) {
  std::ifstream fin(path, std::ios::binary);
  if (!fin.is_open()) {
    throw std::runtime_error("ReadExperimentStatsFromFile - Failed to open file: " + path.string());
  }

  std::array<double, EXPERIMENT_STATS_VALUE_COUNT> values{};
  StoredTrialLengths lengths;
  if (std::filesystem::file_size(path) != sizeof(values) + sizeof(lengths)) {
    throw std::runtime_error("ReadExperimentStatsFromFile - Unexpected stats file size: " + path.string());
  }
  fin.read(reinterpret_cast<char*>(values.data()), sizeof(values));
  fin.read(reinterpret_cast<char*>(&lengths), sizeof(lengths));
  if (!fin) {
    throw std::runtime_error("ReadExperimentStatsFromFile - Failed to read file: " + path.string());
  }

  ExperimentStats data;
  data.totalWeightSum = values[0];
  data.totalSqrWeightSum = values[1];
  data.totalWeightExpectSum = values[2];
  data.totalSqrWeightExpectSum = values[3];
  data.totalSqrWeightSqrExpectSum = values[4];
  data.totalNumTrials = values[5];
  data.totalExpectationSum = values[6];
  data.totalConfigurationAttempts = values[7];
  data.minimumTrialExpectation = values[8];
  data.maximumTrialExpectation = values[9];
  if (committedLengths) {
    *committedLengths = lengths;
  }
  return data;
}

ExperimentStats RebuildExperimentStatsFromTrialFiles(
    const std::filesystem::path& trialFile,
    const std::filesystem::path& rejectedFile,
    const StoredTrialLengths& lengths,
    const bool tracksConfigurationAcceptance) {
  ExperimentStats stats;
  ReadCommittedFrames<TrialData>(trialFile, lengths.trialBytes, [&](std::vector<TrialData>& trials) {
    for (const auto& trial : trials) {
      AccumulateExperimentStats(
          stats, trial.trialWeight, trial.trialExpectation, 1.0, tracksConfigurationAcceptance ? 1.0 : 0.0);
    }
  });
  if (tracksConfigurationAcceptance) {
    ReadCommittedFrames<RejectedTrialData>(
        rejectedFile, lengths.rejectedBytes, [&](std::vector<RejectedTrialData>& configurations) {
          stats.totalConfigurationAttempts += static_cast<double>(configurations.size());
        });
  }
  return stats;
}

StoredStratum LoadStoredStratum(
    const std::filesystem::path& directory,
    const std::string& backend,
    const std::size_t faultCount,
    const bool tracksConfigurationAcceptance) {
  const auto statisticsFile = directory / TrialStorageFile(backend, faultCount, "cumulative_stats.bin");
  const auto trialFile = directory / TrialStorageFile(backend, faultCount, "data.bin.zst");
  const auto rejectedFile = directory / TrialStorageFile(backend, faultCount, "rejected_configurations.bin.zst");
  const auto proposalFile = directory / TrialStorageFile(backend, faultCount, "proposal_groups.jsonl");
  StoredStratum stored;
  try {
    const bool statisticsExist = std::filesystem::exists(statisticsFile);
    const auto ReadStatistics = [&]() -> std::optional<ExperimentStats> {
      try {
        return ReadExperimentStatsFromFile(statisticsFile, &stored.committedLengths);
      } catch (const std::runtime_error&) {
        return std::nullopt;
      }
    };
    if (statisticsExist) {
      if (const auto statistics = ReadStatistics()) {
        const auto& committed = stored.committedLengths;
        if (GetCompleteCompressedFrameLength(trialFile, committed.trialBytes) != committed.trialBytes ||
            GetCompleteCompressedFrameLength(rejectedFile, committed.rejectedBytes) != committed.rejectedBytes ||
            GetCompleteLineLength(proposalFile, committed.proposalBytes) != committed.proposalBytes) {
          return StoredStratum{{}, {}, true};
        }
        stored.stats = *statistics;
        return stored;
      }
    }
    stored.committedLengths = GetCompleteStoredTrialLengths(directory, backend, faultCount);
    stored.stats = RebuildExperimentStatsFromTrialFiles(
        trialFile, rejectedFile, stored.committedLengths, tracksConfigurationAcceptance);
    // Parsed only to find damage: the statistics do not count proposal groups.
    ReadCommittedProposalGroups(proposalFile, stored.committedLengths.proposalBytes);
    if (statisticsExist && Verbose()) {
      std::osyncstream(std::cerr) << "Note: rebuilt unreadable " << statisticsFile.string()
                                  << " from the stored trials; the next export rewrites it.\n";
    }
  } catch (const std::runtime_error&) {
    return StoredStratum{{}, {}, true};
  }
  return stored;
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
  WriteFileAtomically(filename, [&](std::ostream& out) {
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
  });
}

std::uint64_t CalculateImportCacheChecksum(std::istream& input) {
  return HashFnv1a64(input);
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
  if (std::filesystem::file_size(metadataPath) >
      IMPORT_CACHE_IDENTITY_SIZE_FACTOR * expectedIdentity.size() + IMPORT_CACHE_IDENTITY_SIZE_SLACK_BYTES) {
    return std::nullopt;
  }
  std::ifstream metadataInput(metadataPath);
  if (!metadataInput) {
    return std::nullopt;
  }
  nlohmann::json metadata;
  try {
    metadata = nlohmann::json::parse(metadataInput);
    if (metadata.at("identity").get<std::string>() != expectedIdentity ||
        !metadata.at("checksum").is_number_unsigned()) {
      return std::nullopt;
    }
  } catch (const nlohmann::json::exception&) {
    return std::nullopt;
  }
  if (metadataInput.bad()) {
    return std::nullopt;
  }
  constexpr std::uintmax_t recordSize = sizeof(std::size_t) + EXPERIMENT_STATS_VALUE_COUNT * sizeof(double);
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
    return std::nullopt;
  }
  try {
    if (CalculateImportCacheChecksum(input) != metadata.at("checksum").get<std::uint64_t>()) {
      return std::nullopt;
    }
  } catch (const std::runtime_error&) {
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
    if ((std::bit_cast<std::uint64_t>(target) & DOUBLE_EXPONENT_FIELD) == DOUBLE_EXPONENT_FIELD ||
        target != RepresentativeDouble(lane) || strata != faultCounts.size()) {
      return std::nullopt;
    }
    for (const auto faultCount : faultCounts) {
      std::size_t storedFaultCount = 0;
      input.read(reinterpret_cast<char*>(&storedFaultCount), sizeof(storedFaultCount));
      if (storedFaultCount != faultCount) {
        return std::nullopt;
      }
      input.seekg(EXPERIMENT_STATS_VALUE_COUNT * sizeof(double), std::ios::cur);
    }
  }
  if (!input) {
    return std::nullopt;
  }
  // Counts, ordered keys, length and checksum have been checked before the stratified parser runs.
  try {
    return ReadStratifiedRejectionResults(payloadPath);
  } catch (const std::runtime_error&) {
    return std::nullopt;
  }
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
  try {
    const auto payload = staging / "results.bin";
    WriteStratifiedRejectionResults(payload, results);
    std::ifstream payloadInput(payload, std::ios::binary);
    if (!payloadInput) {
      throw std::runtime_error("Cannot verify written import-cache payload in " + staging.string() + ".");
    }
    const auto checksum = CalculateImportCacheChecksum(payloadInput);
    std::ofstream metadataOutput(staging / "identity.json");
    metadataOutput << nlohmann::json{{"identity", identity}, {"checksum", checksum}}.dump();
    metadataOutput.flush();
    if (!metadataOutput) {
      throw std::runtime_error("Cannot write import-cache metadata in " + staging.string() + ".");
    }
    metadataOutput.close();
    if (!metadataOutput || !ReadMatchingImportCache(staging, identity, targets, strata)) {
      throw std::runtime_error("Cannot validate written import-cache entry in " + staging.string() + ".");
    }
    if (std::filesystem::exists(directory)) {
      if (ReadMatchingImportCache(directory, identity, targets, strata)) {
        std::filesystem::remove_all(staging);
        return;
      }
      std::filesystem::remove_all(directory);
    }
    std::error_code error;
    std::filesystem::rename(staging, directory, error);
    if (error) {
      // Another process may have published the same entry first.
      if (!ReadMatchingImportCache(directory, identity, targets, strata)) {
        throw std::filesystem::filesystem_error("Cannot publish import-cache entry", staging, directory, error);
      }
      std::filesystem::remove_all(staging);
    }
  } catch (...) {
    std::error_code ignored;
    std::filesystem::remove_all(staging, ignored);
    throw;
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

std::map<std::int64_t, std::map<std::size_t, ExperimentStats>> ReadStratifiedRejectionResults(
    const std::filesystem::path& filename) {
  std::ifstream in(filename, std::ios::binary);
  if (!in.is_open()) {
    throw std::runtime_error("ReadStratifiedRejectionResults: Failed to open file " + filename.string());
  }

  std::map<std::int64_t, std::map<std::size_t, ExperimentStats>> allResults;
  if (!StratifiedResultsFileMatchesStatsValueCount(filename, EXPERIMENT_STATS_VALUE_COUNT)) {
    throw std::runtime_error("ReadStratifiedRejectionResults: Unexpected stats file size: " + filename.string());
  }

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
    return (std::bit_cast<std::uint64_t>(value) & DOUBLE_EXPONENT_FIELD) != DOUBLE_EXPONENT_FIELD;
  };
  if (!IsFinite(stats.totalNumTrials) || stats.totalNumTrials <= 0.0 || !IsFinite(stats.totalExpectationSum)) {
    return std::nullopt;
  }
  constexpr double roundingTolerance = 1e-12;
  const double mean = stats.totalExpectationSum / stats.totalNumTrials;
  if (!IsFinite(mean) || mean < -roundingTolerance || mean > 1.0 + roundingTolerance) {
    return std::nullopt;
  }
  return std::clamp(mean, 0.0, 1.0);
}

FaultStratumClassification ClassifyFaultStratum(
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
    return FaultStratumClassification::HIGH_VARIANCE;
  }
  if (canonicalEndpointOnly) {
    const bool nearZero = (std::abs(mean) <= ANCHOR_MEAN_MATCH_TOLERANCE);
    const bool nearHalf = (std::abs(mean - 0.5) <= ANCHOR_MEAN_MATCH_TOLERANCE);
    const bool nearOne = (std::abs(mean - 1.0) <= ANCHOR_MEAN_MATCH_TOLERANCE);
    if (lowVariance && (nearZero || nearOne)) {
      return FaultStratumClassification::PINNED;
    }
    if (lowVariance && nearHalf) {
      return FaultStratumClassification::PLATEAU;
    }
    return FaultStratumClassification::HIGH_VARIANCE;
  }

  const bool pinnedAtZeroOrOne = (mean < pinTolerance || mean > 1.0 - pinTolerance);
  const double halfWidth = NormalDistributionQuantile(confidenceLevel) * std::sqrt(variance);
  if (convergenceThreshold > 0.0 &&
      halfWidth <= convergenceThreshold * std::max(std::abs(mean), std::abs(1.0 - mean))) {
    return pinnedAtZeroOrOne ? FaultStratumClassification::PINNED : FaultStratumClassification::PLATEAU;
  }
  if (lowVariance && pinnedAtZeroOrOne) {
    return FaultStratumClassification::PINNED;
  }
  if (!lowVariance && pinnedAtZeroOrOne) {
    return FaultStratumClassification::HIGH_VARIANCE;
  }

  const bool nearIdeal = (std::abs(mean - idealLogicalSuccess) < idealTolerance);
  if (lowVariance && nearIdeal) {
    return FaultStratumClassification::PLATEAU;
  }

  const double binomialScale = mean * (1.0 - mean);
  if (!pinnedAtZeroOrOne && binomialScale > 0.0 && variance > highVarianceFraction * binomialScale) {
    return FaultStratumClassification::HIGH_VARIANCE;
  }

  if (lowVariance && !pinnedAtZeroOrOne) {
    return FaultStratumClassification::PLATEAU;
  }

  return FaultStratumClassification::INFORMATIVE;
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

void AppendImportTrialBatch(
    std::vector<TrialData>& trialBatch,
    const std::size_t rejectCount,
    const std::vector<double>& rejectTargets,
    const double& referanceNoiseParameter,
    const LocalizationBase& localization,
    const Noise& noise,
    std::vector<double>& trialExpectation,
    std::vector<std::uint8_t>& configurationAccepted,
    std::vector<double>& referenceEventLogProbabilities,
    std::vector<double>& targetEventLogProbabilitiesFlat,
    std::vector<double>& targetTrialWeightsFlat) {
  if (trialBatch.empty()) {
    return;
  }
  const std::size_t baseRow = trialExpectation.size();
  const std::size_t batchRows = trialBatch.size();
  trialExpectation.resize(baseRow + batchRows);
  configurationAccepted.resize(baseRow + batchRows, 1);
  referenceEventLogProbabilities.resize(baseRow + batchRows);
  targetEventLogProbabilitiesFlat.resize((baseRow + batchRows) * rejectCount);
  targetTrialWeightsFlat.resize((baseRow + batchRows) * rejectCount);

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
    const TrialData& trial = trialBatch[localRow];
    trialExpectation[row] = trial.trialExpectation;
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
    std::vector<double>& trialExpectation,
    std::vector<std::uint8_t>& configurationAccepted,
    std::vector<double>& referenceEventLogProbabilities,
    std::vector<double>& targetEventLogProbabilitiesFlat,
    std::vector<double>& targetTrialWeightsFlat) {
  if (configurationBatch.empty()) {
    return;
  }
  const std::size_t baseRow = trialExpectation.size();
  const std::size_t batchRows = configurationBatch.size();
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
      const double tolerance =
          IMPORT_REJECTION_ENVELOPE_TOLERANCE * std::max(1.0, std::abs(logImportRejectionCutoffs[j]));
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

  // par, not par_unseq: iterations share a thread_local random generator, which unsequenced execution could interleave.
  std::for_each(std::execution::par, targetIndex.begin(), targetIndex.end(), [&](const std::size_t j) {
    if (logImportRejectionCutoffs[j] == -std::numeric_limits<double>::infinity()) {
      return;
    }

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
