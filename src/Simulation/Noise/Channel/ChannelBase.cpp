////////////////////////////////////////////////////////////
/// @file ChannelBase.cpp
/// @brief Implementation of the ChannelBase class for quantum noise channel implementations.
///
/// WRST denotes the worst-case channel infidelity, PTM the Pauli transfer matrix, CPTP completely positive and
/// trace-preserving, and QuEST the Quantum Exact Simulation Toolkit.
///
/// This file contains the implementation of the ChannelBase class, which serves as the
/// foundational abstract base class for all quantum noise channel implementations used
/// within FaultSim. ChannelBase manages caching,
/// file-based storage, infidelity computations, Kraus operator management, and
/// optimized sampling distribution construction.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "ChannelBase.hpp"

#include <Simulation/Noise/Localization/LocalizationBase.hpp>

#include <cstring>
#include <mutex>
#include <numeric>
#include <set>
#include <syncstream>

////////////////////////////////////////////////////////////
/// @brief Initial WRST infidelity used to propose a stable support.
////////////////////////////////////////////////////////////
static constexpr double STABLE_DISTRIBUTION_REFERENCE_INFIDELITY = 1e-3;

////////////////////////////////////////////////////////////
/// @brief Number of initial logarithmic validation points.
////////////////////////////////////////////////////////////
static constexpr std::size_t STABLE_DISTRIBUTION_VALIDATION_RESOLUTION = 33;

////////////////////////////////////////////////////////////
/// @brief Relative normalized-weight cutoff when proposing reduced support.
////////////////////////////////////////////////////////////
static constexpr double STABLE_DISTRIBUTION_RELATIVE_CANDIDATE_THRESHOLD = 1e-3;

////////////////////////////////////////////////////////////
/// @brief Minimum absolute nonidentity coefficient divided by 1-c_I at a reference.
////////////////////////////////////////////////////////////
static constexpr double STABLE_DISTRIBUTION_MINIMUM_NORMALIZED_MAGNITUDE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Allowed multiplicative increase over minimum conditional negativity.
////////////////////////////////////////////////////////////
static constexpr double STABLE_DISTRIBUTION_NEGATIVITY_FACTOR = 1.05;

////////////////////////////////////////////////////////////
/// @brief Log-ratio tolerance for refining stable-region boundaries.
////////////////////////////////////////////////////////////
static constexpr double STABLE_DISTRIBUTION_BOUNDARY_LOG_TOLERANCE = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Maximum relative reconstruction error for the normalized nonidentity channel.
////////////////////////////////////////////////////////////
static constexpr double STABLE_DISTRIBUTION_NORMALIZED_RECONSTRUCTION_TOLERANCE = 1e-7;

////////////////////////////////////////////////////////////
/// @brief Largest arity whose PTM cache byte count, 8 * 16^n, fits in a signed 64-bit stream size.
////////////////////////////////////////////////////////////
static constexpr std::size_t CHANNEL_CACHE_MAXIMUM_QUBITS = 14;

////////////////////////////////////////////////////////////
/// @brief Channel cache index files in CacheIndex order, followed by the strength log.
////////////////////////////////////////////////////////////
static constexpr std::array<const char*, CHANNEL_CACHE_INDEX_FILE_COUNT> CHANNEL_CACHE_INDEX_FILES = {
    "kraus_cache.bin",
    "ptm_cache.bin",
    "quasi_dist_cache.bin",
    "sampling_dist_cache.bin",
    "channel_strength_cache.bin"};

////////////////////////////////////////////////////////////
/// @brief Channel cache folders whose contents are derived from the channel definition.
////////////////////////////////////////////////////////////
static constexpr std::array<const char*, 8> CHANNEL_DERIVED_CACHE_FOLDERS = {
    "Kraus",
    "PTM",
    "QuasiDistributions",
    "ApproximateQuasiDistributions",
    "SamplingDistributions",
    "ApproximateSamplingDistributions",
    "StableDistributionRegions",
    "PhysicalMetrics"};

////////////////////////////////////////////////////////////
/// @brief Upper bound on adaptively inserted bridge regions, on adaptive interior splits, and on the region count a
///        stable-region cache file may hold.
////////////////////////////////////////////////////////////
static constexpr std::size_t STABLE_DISTRIBUTION_MAXIMUM_ADAPTIVE_COUNT = STABLE_DISTRIBUTION_VALIDATION_RESOLUTION * 4;

////////////////////////////////////////////////////////////
/// @brief Number of WRST infidelities checked before the lowest stable region is extended to a lower endpoint.
////////////////////////////////////////////////////////////
static constexpr std::size_t STABLE_DISTRIBUTION_LOWER_EXTENSION_POINT_COUNT = 17;

////////////////////////////////////////////////////////////
/// @brief Number of logarithmically spaced interior probes added to each region's validation grid.
////////////////////////////////////////////////////////////
static constexpr std::size_t STABLE_DISTRIBUTION_INTERIOR_PROBE_COUNT = 4;

////////////////////////////////////////////////////////////
/// @brief Absolute slack added to a conditional-negativity bound before a candidate distribution is compared with it.
////////////////////////////////////////////////////////////
static constexpr double STABLE_DISTRIBUTION_NEGATIVITY_SLACK = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Proxy negativity at or below which a cached unrestricted distribution counts as nonnegative.
////////////////////////////////////////////////////////////
static constexpr double STABLE_DISTRIBUTION_ZERO_NEGATIVITY_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Allowed deviation from one of a loaded region reference's coefficient sum.
////////////////////////////////////////////////////////////
static constexpr double STABLE_DISTRIBUTION_NORMALIZATION_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Relative precision with which a loaded exact region reference must reconstruct its channel's PTM.
////////////////////////////////////////////////////////////
static constexpr double STABLE_DISTRIBUTION_RECONSTRUCTION_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Rounding allowance below zero for sampling probabilities derived from a loaded region reference.
////////////////////////////////////////////////////////////
static constexpr double STABLE_DISTRIBUTION_SAMPLING_ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Relative distance from the identity PTM below which a weak channel residual is amplified before solving.
////////////////////////////////////////////////////////////
static constexpr double WEAK_RESIDUAL_RELATIVE_IDENTITY_DISTANCE = 1e-5;

////////////////////////////////////////////////////////////
/// @brief Relative identity distance, and nominal infidelity passed to the solver, of an amplified weak residual.
////////////////////////////////////////////////////////////
static constexpr double WEAK_RESIDUAL_AMPLIFIED_SCALE = 1e-3;

////////////////////////////////////////////////////////////
/// @brief Multiple of machine epsilon, scaled by the PTM norm, subtracted from a normalized reconstruction error as
///        rounding.
////////////////////////////////////////////////////////////
static constexpr double RECONSTRUCTION_ROUNDOFF_EPSILON_MULTIPLE = 8.0;

////////////////////////////////////////////////////////////
/// @brief Singular-value threshold of the rank test that decides whether a label enlarges a support's PTM span.
////////////////////////////////////////////////////////////
static constexpr double SPAN_RANK_THRESHOLD = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Sampling envelope at or below which an exact region's reference basis is not enlarged.
////////////////////////////////////////////////////////////
static constexpr double STABLE_DISTRIBUTION_ENVELOPE_EXPANSION_THRESHOLD = 1.05;

////////////////////////////////////////////////////////////
/// @brief Amount by which an enlarged reference basis must lower the sampling envelope to replace the original.
////////////////////////////////////////////////////////////
static constexpr double STABLE_DISTRIBUTION_ENVELOPE_IMPROVEMENT_MARGIN = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Largest per-label and total deviation of a stored approximate sampling distribution from the one computed
///        from the current quasi-distribution.
////////////////////////////////////////////////////////////
static constexpr double STORED_SAMPLING_DISTRIBUTION_MATCH_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Magnitude below which a negative resolved WRST infidelity is rounding and is set to zero.
////////////////////////////////////////////////////////////
static constexpr double NEGATIVE_INFIDELITY_ROUNDOFF = 1e-12;

bool ChannelBaseHasOnlyFiniteDoubles(const std::string& bytes, std::size_t firstByte) {
  if (firstByte > bytes.size() || (bytes.size() - firstByte) % sizeof(double) != 0) {
    return false;
  }
  for (std::size_t offset = firstByte; offset < bytes.size(); offset += sizeof(double)) {
    double value = 0.0;
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    if (!IsFiniteDistributionDouble(value)) {
      return false;
    }
  }
  return true;
}

bool ChannelBaseHasStableReferenceCoefficientMagnitudes(const std::unordered_map<std::string, double>& distribution) {
  const auto identityIt = distribution.find("I");
  if (identityIt == distribution.end()) {
    return false;
  }
  const double gamma = 1.0 - identityIt->second;
  if (!(gamma > 0.0) || !IsFiniteDistributionDouble(gamma)) {
    return false;
  }
  for (const auto& [label, coefficient] : distribution) {
    if (label != "I" &&
        (!IsFiniteDistributionDouble(coefficient) ||
         std::abs(coefficient / gamma) < STABLE_DISTRIBUTION_MINIMUM_NORMALIZED_MAGNITUDE)) {
      return false;
    }
  }
  return true;
}

std::unordered_map<std::string, double> ChannelBaseLoadDistributionMap(const std::filesystem::path& filePath) {
  const std::string bytes = ChannelBaseReadFileBytes(filePath);
  std::istringstream file(bytes, std::ios::binary);
  constexpr std::size_t minimumEntryBytes = sizeof(std::size_t) + sizeof(char) + sizeof(double);

  std::size_t mapSize = 0;
  if (!file.read(reinterpret_cast<char*>(&mapSize), sizeof(std::size_t)) ||
      mapSize > bytes.size() / minimumEntryBytes) {
    throw std::runtime_error("LoadDistributionMap: invalid entry count in " + filePath.string() + ".");
  }

  std::unordered_map<std::string, double> distribution;
  distribution.reserve(mapSize);
  for (std::size_t entryIndex = 0; entryIndex < mapSize; ++entryIndex) {
    std::size_t nameLength = 0;
    if (!file.read(reinterpret_cast<char*>(&nameLength), sizeof(std::size_t)) || nameLength == 0 ||
        nameLength > bytes.size()) {
      throw std::runtime_error("LoadDistributionMap: invalid label length in " + filePath.string() + ".");
    }

    std::string name(nameLength, ' ');
    if (!file.read(name.data(), CheckedIntegerCast<std::streamsize>(nameLength, "LoadDistributionMap label length"))) {
      throw std::runtime_error("LoadDistributionMap: truncated label in " + filePath.string() + ".");
    }

    double value = 0.0;
    if (!file.read(reinterpret_cast<char*>(&value), sizeof(double)) || !IsFiniteDistributionDouble(value)) {
      throw std::runtime_error("LoadDistributionMap: invalid value in " + filePath.string() + ".");
    }

    if (!distribution.emplace(std::move(name), value).second) {
      throw std::runtime_error("LoadDistributionMap: duplicate label in " + filePath.string() + ".");
    }
  }

  char trailingByte = 0;
  if (file.read(&trailingByte, 1)) {
    throw std::runtime_error("LoadDistributionMap: unexpected trailing data in " + filePath.string() + ".");
  }
  if (!file.eof()) {
    throw std::runtime_error("LoadDistributionMap: failed while validating " + filePath.string() + ".");
  }

  return distribution;
}

void ChannelBaseSaveDistributionMap(
    const std::filesystem::path& filePath,
    const std::unordered_map<std::string, double>& distribution) {
  std::ostringstream bytes(std::ios::binary);
  const std::size_t mapSize = distribution.size();
  bytes.write(reinterpret_cast<const char*>(&mapSize), sizeof(std::size_t));
  for (const auto& [name, value] : distribution) {
    if (name.empty() || !IsFiniteDistributionDouble(value)) {
      throw std::runtime_error("SaveDistributionMap: invalid distribution entry.");
    }

    const std::size_t nameLength = name.size();
    bytes.write(reinterpret_cast<const char*>(&nameLength), sizeof(std::size_t));
    bytes.write(name.data(), CheckedIntegerCast<std::streamsize>(nameLength, "SaveDistributionMap label length"));
    bytes.write(reinterpret_cast<const char*>(&value), sizeof(double));
  }
  WriteFileAtomically(filePath, [&](std::ostream& file) { file << bytes.str(); });
}

std::string ChannelBaseReadFileBytes(const std::filesystem::path& filePath) {
  std::ifstream file(filePath, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Unable to open channel file " + filePath.string() + ".");
  }
  file.seekg(0, std::ios::end);
  const std::streamoff byteCount = file.tellg();
  if (!file || byteCount < 0) {
    throw std::runtime_error("Unable to measure channel file " + filePath.string() + ".");
  }
  std::string bytes(CheckedIntegerCast<std::size_t>(byteCount, "Channel file byte count"), '\0');
  file.seekg(0, std::ios::beg);
  if (!file.read(bytes.data(), CheckedIntegerCast<std::streamsize>(byteCount, "Channel file read size"))) {
    throw std::runtime_error("Unable to read channel file " + filePath.string() + " completely.");
  }
  return bytes;
}

void ChannelBaseAppendCacheRecord(
    const std::filesystem::path& path,
    std::size_t numQubits,
    std::initializer_list<double> values) {
  const std::uint64_t cachedNumQubits = numQubits;
  std::string record(reinterpret_cast<const char*>(&cachedNumQubits), sizeof(cachedNumQubits));
  for (const double value : values) {
    record.append(reinterpret_cast<const char*>(&value), sizeof(value));
  }

  std::ofstream file(path, std::ios::binary | std::ios::app);
  if (!file) {
    throw std::runtime_error("Failed to open channel cache record file " + path.string() + ".");
  }
  // One write keeps the record contiguous when several processes append to the same file.
  file.write(record.data(), CheckedIntegerCast<std::streamsize>(record.size(), "Channel cache record size"));
  if (!file) {
    throw std::runtime_error("Failed to append a record to channel cache file " + path.string() + ".");
  }
  file.close();
  if (!file) {
    throw std::runtime_error("Failed to append a record to channel cache file " + path.string() + ".");
  }
}

std::vector<double> ChannelBaseDrawSimplexWeights(std::size_t count, std::mt19937_64& engine) {
  if (count == 0) {
    throw std::invalid_argument("ChannelBaseDrawSimplexWeights: count must be positive.");
  }
  std::vector<double> weights(count, 1.0);
  bool positive = (count == 1);
  while (!positive) {
    std::vector<double> cuts(count - 1);
    for (double& cut : cuts) {
      cut = DrawUnitInterval(engine);
    }
    std::sort(cuts.begin(), cuts.end());
    double previousCut = 0.0;
    double assignedWeight = 0.0;
    positive = true;
    for (std::size_t weightIndex = 0; weightIndex + 1 < count; ++weightIndex) {
      weights[weightIndex] = cuts[weightIndex] - previousCut;
      previousCut = cuts[weightIndex];
      assignedWeight += weights[weightIndex];
      positive = (positive && weights[weightIndex] > 0.0);
    }
    weights.back() = 1.0 - assignedWeight;
    positive = (positive && weights.back() > 0.0);
  }
  return weights;
}

void ChannelBaseShuffleLabels(std::vector<std::string>& labels, std::mt19937_64& engine) {
  for (std::size_t remaining = labels.size(); remaining > 1; --remaining) {
    std::swap(labels[remaining - 1], labels[DrawIndex(engine, remaining)]);
  }
}

////////////////////////////////////////////////////////////
/// @brief Serializes Kraus, Pauli-transfer-matrix (PTM), distribution-map, and resolved-strength cache writes
///        within the process.
////////////////////////////////////////////////////////////
static std::mutex channelCacheWriteMutex;

std::shared_ptr<const ChannelBase::ChannelCacheIndexes> ChannelBase::ParseCacheIndexes(
    std::array<std::string, CHANNEL_CACHE_INDEX_FILE_COUNT> serializedFiles) {
  auto indexes = std::make_shared<ChannelCacheIndexes>();
  indexes->serializedFiles = std::move(serializedFiles);
  constexpr std::size_t membershipRecordSize = sizeof(std::uint64_t) + sizeof(double);
  for (std::size_t index = 0; index < indexes->membership.size(); ++index) {
    const auto& bytes = indexes->serializedFiles[index];
    for (std::size_t offset = 0; offset + membershipRecordSize <= bytes.size(); offset += membershipRecordSize) {
      std::uint64_t cachedNumQubits;
      double infidelity;
      std::memcpy(&cachedNumQubits, bytes.data() + offset, sizeof(cachedNumQubits));
      std::memcpy(&infidelity, bytes.data() + offset + sizeof(cachedNumQubits), sizeof(infidelity));
      const auto numQubits = CheckedIntegerCast<std::size_t>(cachedNumQubits, "Channel cache qubit count");
      indexes->membership[index][numQubits].insert(QuantizeDouble(infidelity));
    }
  }
  constexpr std::size_t strengthRecordSize = membershipRecordSize + sizeof(double);
  const auto& bytes = indexes->serializedFiles.back();
  for (std::size_t offset = 0; offset + strengthRecordSize <= bytes.size(); offset += strengthRecordSize) {
    std::uint64_t cachedNumQubits;
    double infidelity;
    double strength;
    std::memcpy(&cachedNumQubits, bytes.data() + offset, sizeof(cachedNumQubits));
    std::memcpy(&infidelity, bytes.data() + offset + sizeof(cachedNumQubits), sizeof(infidelity));
    std::memcpy(&strength, bytes.data() + offset + membershipRecordSize, sizeof(strength));
    const auto numQubits = CheckedIntegerCast<std::size_t>(cachedNumQubits, "Channel strength cache qubit count");
    indexes->strengths[numQubits][QuantizeDouble(infidelity)] = strength;
  }
  return indexes;
}

std::shared_ptr<const ChannelBase::ChannelCacheIndexes> ChannelBase::LoadCacheIndexes(
    const std::filesystem::path& directory) {
  std::scoped_lock cacheReadLock(channelCacheWriteMutex);

  ////////////////////////////////////////////////////////////
  /// @brief Directory for the single retained reusable snapshot.
  ////////////////////////////////////////////////////////////
  static std::filesystem::path cachedDirectory;

  ////////////////////////////////////////////////////////////
  /// @brief Last parsed snapshot; live channel instances retain their own shared ownership.
  ////////////////////////////////////////////////////////////
  static std::shared_ptr<const ChannelCacheIndexes> cachedIndexes;
  const auto resolvedDirectory = std::filesystem::weakly_canonical(directory);
  constexpr std::size_t membershipRecordSize = sizeof(std::uint64_t) + sizeof(double);
  constexpr std::size_t strengthRecordSize = membershipRecordSize + sizeof(double);
  std::array<std::string, CHANNEL_CACHE_INDEX_FILES.size()> serializedFiles;
  for (std::size_t index = 0; index < CHANNEL_CACHE_INDEX_FILES.size(); ++index) {
    const auto path = resolvedDirectory / CHANNEL_CACHE_INDEX_FILES[index];
    if (!std::filesystem::exists(path)) {
      continue;
    }
    std::string bytes;
    bool valid = true;
    try {
      bytes = ChannelBaseReadFileBytes(path);
    } catch (const std::runtime_error&) {
      valid = false;
    }
    const std::size_t recordSize =
        ((index + 1 == CHANNEL_CACHE_INDEX_FILES.size()) ? strengthRecordSize : membershipRecordSize);
    // Arity words are small integers, whose bit patterns are finite doubles, so one scan covers every field.
    if (!valid || bytes.size() % recordSize != 0 || !ChannelBaseHasOnlyFiniteDoubles(bytes, 0)) {
      std::filesystem::remove(path);
      continue;
    }
    serializedFiles[index] = std::move(bytes);
  }
  if (cachedIndexes && cachedDirectory == resolvedDirectory && cachedIndexes->serializedFiles == serializedFiles) {
    return cachedIndexes;
  }
  auto indexes = ParseCacheIndexes(std::move(serializedFiles));
  cachedDirectory = resolvedDirectory;
  cachedIndexes = std::move(indexes);
  return cachedIndexes;
}

bool ChannelBase::HasCachedIndex(CacheIndex index, std::size_t numQubits, std::int64_t infidelityLane) const {
  const auto indexValue = static_cast<std::size_t>(index);
  const auto& overrides = cacheMembershipOverrides[indexValue];
  const auto localQubitIt = overrides.find(numQubits);
  if (localQubitIt != overrides.end()) {
    const auto localEntryIt = localQubitIt->second.find(infidelityLane);
    if (localEntryIt != localQubitIt->second.end()) {
      return localEntryIt->second;
    }
  }
  if (!sharedCacheIndexes) {
    return false;
  }
  const auto& membership = sharedCacheIndexes->membership[indexValue];
  const auto sharedQubitIt = membership.find(numQubits);
  return sharedQubitIt != membership.end() && sharedQubitIt->second.contains(infidelityLane);
}

void ChannelBase::SetCachedIndex(CacheIndex index, std::size_t numQubits, std::int64_t infidelityLane, bool available)
    const {
  cacheMembershipOverrides[static_cast<std::size_t>(index)][numQubits][infidelityLane] = available;
}

void ChannelBase::ClearCacheIndexes() const {
  sharedCacheIndexes.reset();
  for (auto& overrides : cacheMembershipOverrides) {
    overrides.clear();
  }
  cachedChannelStrengths.clear();
}

std::vector<std::filesystem::path> ChannelBase::FindChannelFamilyPaths(const std::string& familyIdentifier) {
  const auto token = SanitizeFilenameToken(familyIdentifier);
  std::vector<std::filesystem::path> paths;
  if (std::filesystem::exists(GetChannelDir())) {
    for (const auto& entry : std::filesystem::directory_iterator(GetChannelDir())) {
      const auto name = entry.path().filename().string();
      const auto position = name.find(token);
      if (position != std::string::npos && (position == 0 || name[position - 1] == '_')) {
        paths.push_back(entry.path());
      }
    }
  }
  return paths;
}

void ChannelBase::ClearChannelFamilyCaches(const std::string& familyIdentifier) const {
  ////////////////////////////////////////////////////////////
  /// @brief Serializes family clearing by concurrent channel constructors.
  ////////////////////////////////////////////////////////////
  static std::mutex clearedFamiliesMutex;

  ////////////////////////////////////////////////////////////
  /// @brief Channel directory and family identifier of every family already cleared in this process.
  ////////////////////////////////////////////////////////////
  static std::set<std::pair<std::string, std::string>> clearedFamilies;

  const std::lock_guard lock(clearedFamiliesMutex);
  const std::pair<std::string, std::string> familyKey = {
      std::filesystem::absolute(GetChannelDir()).lexically_normal().string(), familyIdentifier};
  if (clearedFamilies.contains(familyKey)) {
    return;
  }
  for (const auto& path : FindChannelFamilyPaths(familyIdentifier)) {
    ClearCachePath(path);
  }
  ClearChannelDependentLocalizationCaches(familyIdentifier);
  ClearCacheIndexes();
  clearedFamilies.insert(familyKey);
}

void ChannelBase::ClearRequestedFamilyCaches(const std::string& baseIdentifier) const {
  if (ShouldInvalidateDataCache("Channel", baseIdentifier)) {
    ClearChannelFamilyCaches(baseIdentifier);
  } else if (ShouldInvalidateDataCache("Channel", GetChannelIdentifier(false))) {
    ClearChannelFamilyCaches(GetChannelIdentifier(false));
  }
}

std::pair<std::vector<StableChannelDistributionRegion>, bool>
ChannelBase::LoadOrConstructStableChannelDistributionRegions(std::size_t numQubits) const {
  try {
    return {LoadStableChannelDistributionRegionsFromFile(numQubits), false};
  } catch (const std::exception&) {
    // The file is left in place: it may hold the regions of a candidate accepted later, and the accepted
    // candidate's regions replace it otherwise.
  }
  return {ConstructStableChannelDistributionRegions(numQubits), true};
}

ChannelBase::ChannelBase(
    const std::string& channelIdentifier,
    const std::tuple<double, double, std::size_t>& noiseRange)
    : channelIdentifier(channelIdentifier), channelInfidelityRange(noiseRange) {
  std::filesystem::path dir = GetChannelDir() / GetChannelIdentifier(true);
  // Cleared even when the folder is absent, so the paths count as cleared and caches written later in this process
  // survive the next construction.
  if (ShouldInvalidateCache() || ShouldInvalidateDataCache("Channel", GetChannelIdentifier(false))) {
    RemoveCacheArtifacts(
        dir,
        {CHANNEL_CACHE_INDEX_FILES.begin(), CHANNEL_CACHE_INDEX_FILES.end()},
        {CHANNEL_DERIVED_CACHE_FOLDERS.begin(), CHANNEL_DERIVED_CACHE_FOLDERS.end()});
  }
  if (!std::filesystem::exists(dir)) {
    std::filesystem::create_directories(dir);
    return;
  }

  sharedCacheIndexes = LoadCacheIndexes(dir);
}

std::vector<Eigen::MatrixXcd> ChannelBase::GetKrausOperators(double channelInfidelity, std::size_t numQubits) const {
  const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
  auto& cachedOperatorsForQubitCount = cachedKrausOperators[numQubits];
  if (cachedOperatorsForQubitCount.contains(infidelityLane)) {
    return cachedOperatorsForQubitCount.at(infidelityLane);
  }

  if (HasCachedIndex(CacheIndex::KRAUS, numQubits, infidelityLane)) {
    try {
      auto krausOps = LoadKrausFromFile(channelInfidelity, numQubits);
      cachedOperatorsForQubitCount[infidelityLane] = krausOps;
      return krausOps;
    } catch (const std::runtime_error&) {
      SetCachedIndex(CacheIndex::KRAUS, numQubits, infidelityLane, false);
    }
  }

  const double channelStrength = GetStrength(channelInfidelity, numQubits);
  auto krausOps = GenerateKrausOperators(channelStrength, numQubits);

  SaveKrausToFile(channelInfidelity, numQubits, krausOps);
  SetCachedIndex(CacheIndex::KRAUS, numQubits, infidelityLane, true);
  cachedOperatorsForQubitCount[infidelityLane] = krausOps;

  return krausOps;
}

double ChannelBase::GetMaximumStrength(std::size_t numQubits) const {
  (void)numQubits;
  return IsUnitary() ? M_PI : 1.0;
}

std::shared_ptr<const KrausPauliExpansion> ChannelBase::GetKrausPauliExpansion(
    const double channelInfidelity,
    const std::size_t numQubits) const {
  auto& entries = cachedKrausPauliExpansions[numQubits];
  const auto key = QuantizeDouble(channelInfidelity);
  if (const auto it = entries.find(key); it != entries.end()) {
    return it->second;
  }
  auto expansion = std::make_shared<const KrausPauliExpansion>(
      ExpandKrausOperators(GetKrausOperators(channelInfidelity, numQubits), numQubits));
  entries.emplace(key, expansion);
  return expansion;
}

bool ChannelBase::IsUnitary() const {
  return false;
}

bool ChannelBase::HasParameterIndependentConditionalDistribution(std::size_t numQubits) const {
  (void)numQubits;
  return false;
}

bool ChannelBase::ComputesQuasiDistributionDirectly(std::size_t numQubits) const {
  (void)numQubits;
  return false;
}

const KrausMap& ChannelBase::GetQuestKrausMap(const double channelInfidelity, const std::size_t numQubits) const {
  const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
  auto& cachedMapsForQubitCount = cachedQuestKrausMaps[numQubits];
  if (cachedMapsForQubitCount.contains(infidelityLane)) {
    return *cachedMapsForQubitCount.at(infidelityLane);
  }

  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  const auto krausOperators = GetKrausOperators(channelInfidelity, numQubits);
  auto mapOwner = QuestKrausMapPtr(
      new KrausMap(ConvertEigenKrausOperatorsToQuestKrausMap(krausOperators, numQubits)), [](KrausMap* questMap) {
        if (questMap != nullptr) {
          destroyKrausMap(*questMap);
          delete questMap;
        }
      });
  const int questNumQubits = CheckedIntegerCast<int>(numQubits, "QuEST Kraus target count");
  std::vector<int> targets(numQubits);
  std::iota(targets.begin(), targets.end(), 0);
  // Resolve QuEST's non-atomic lazy CPTP flag before this payload can be shared by worker copies.
  Qureg validationRegister = createDensityQureg(questNumQubits);
  try {
    initZeroState(validationRegister);
    mixKrausMap(validationRegister, targets, *mapOwner);
  } catch (...) {
    destroyQureg(validationRegister);
    throw;
  }
  destroyQureg(validationRegister);
  return *cachedMapsForQubitCount.emplace(infidelityLane, std::move(mapOwner)).first->second;
}

const std::vector<std::shared_ptr<CompMatr>>& ChannelBase::GetQuestKrausMatrices(
    const double channelInfidelity,
    const std::size_t numQubits) const {
  const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
  auto& cachedMatrices = cachedQuestKrausMatrices[numQubits];
  if (cachedMatrices.contains(infidelityLane)) {
    return cachedMatrices.at(infidelityLane);
  }
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  if (numQubits == 0 || numQubits >= std::numeric_limits<int>::digits) {
    throw std::overflow_error("ChannelBase::GetQuestKrausMatrices: invalid target count");
  }
  const int questNumQubits = CheckedIntegerCast<int>(numQubits, "QuEST Kraus target count");
  const int dimension = 1 << questNumQubits;
  const auto krausOperators = GetKrausOperators(channelInfidelity, numQubits);
  ValidateKrausOperators(krausOperators, numQubits);
  std::vector<QuestCompMatrPtr> matrices;
  matrices.reserve(krausOperators.size());
  for (const auto& op : krausOperators) {
    auto matrix = QuestCompMatrPtr(new CompMatr(createCompMatr(questNumQubits)), [](CompMatr* value) {
      destroyCompMatr(*value);
      delete value;
    });
    std::vector<std::vector<qcomp>> values(dimension, std::vector<qcomp>(dimension));
    for (int row = 0; row < dimension; ++row) {
      for (int col = 0; col < dimension; ++col) {
        values[row][col] = qcomp(op(row, col).real(), op(row, col).imag());
      }
    }
    setCompMatr(*matrix, values);
    matrices.push_back(std::move(matrix));
  }
  if (matrices.size() == 1) {
    std::vector<int> targets(numQubits);
    std::iota(targets.begin(), targets.end(), 0);
    // Only the single-operator path uses unitary application and its lazy validation flag.
    Qureg validationRegister = createQureg(questNumQubits);
    try {
      initZeroState(validationRegister);
      applyCompMatr(validationRegister, targets, *matrices.front());
    } catch (...) {
      destroyQureg(validationRegister);
      throw;
    }
    destroyQureg(validationRegister);
  }
  return cachedMatrices.emplace(infidelityLane, std::move(matrices)).first->second;
}

const CompMatr& ChannelBase::GetQuestCompMatr(const double channelInfidelity, const std::size_t numQubits) const {
  const auto& operators = GetQuestKrausMatrices(channelInfidelity, numQubits);
  if (operators.size() != 1) {
    throw std::runtime_error("ChannelBase::GetQuestCompMatr: expected one Kraus operator");
  }
  return *operators.front();
}

void ChannelBase::ClearKrausCaches() const {
  cachedKrausOperators.clear();
  cachedKrausPauliExpansions.clear();
  cachedQuestKrausMaps.clear();
  cachedQuestKrausMatrices.clear();
}

Eigen::MatrixXd ChannelBase::GetPauliTransferMatrix(double channelInfidelity, std::size_t numQubits) const {
  const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
  if (HasCachedIndex(CacheIndex::PTM, numQubits, infidelityLane)) {
    try {
      return LoadPTMFromFile(channelInfidelity, numQubits);
    } catch (const std::runtime_error&) {
      SetCachedIndex(CacheIndex::PTM, numQubits, infidelityLane, false);
    }
  }

  auto krausOperators = GetKrausOperators(channelInfidelity, numQubits);
  auto channelPTM = ComputePauliTransferMatrix(krausOperators);

  SavePTMToFile(channelInfidelity, numQubits, channelPTM);
  SetCachedIndex(CacheIndex::PTM, numQubits, infidelityLane, true);

  return channelPTM;
}

std::unordered_map<std::string, double> ChannelBase::GetQuasiDistribution(
    double channelInfidelity,
    std::size_t numQubits,
    double approximationTolerance) const {
  if (!IsFiniteDistributionDouble(approximationTolerance) || approximationTolerance < 0.0 ||
      approximationTolerance > 1.0) {
    throw std::invalid_argument(
        "ChannelBase::GetQuasiDistribution: approximation tolerance must be finite and in [0, 1].");
  }
  if (approximationTolerance > 0.0) {
    if (numQubits > 2) {
      throw std::invalid_argument(
          "ChannelBase::GetQuasiDistribution: a positive approximation tolerance supports one- and two-qubit "
          "channels only.");
    }
    const std::int64_t toleranceLane = QuantizeDouble(approximationTolerance);
    const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
    auto& approximateCache = cachedApproximateQuasiDistributions[toleranceLane][numQubits];
    const auto cachedIt = approximateCache.find(infidelityLane);
    if (cachedIt != approximateCache.end()) {
      return cachedIt->second;
    }
    const auto exactIncumbent = this->GetQuasiDistribution(channelInfidelity, numQubits, 0.0);
    const Eigen::MatrixXd channelPTM = GetPauliTransferMatrix(channelInfidelity, numQubits);
    const auto ValidateApproximateDistribution = [&](const std::unordered_map<std::string, double>& quasiDistribution) {
      return CertifyApproximateDistribution(
          quasiDistribution,
          CalculateDistributionProxyNegativity(exactIncumbent),
          GetStabilizerChannelPTMs(numQubits),
          channelPTM,
          channelInfidelity,
          approximationTolerance);
    };
    try {
      auto storedDistribution =
          LoadApproximateQuasiDistributionFromFile(channelInfidelity, numQubits, approximationTolerance);
      if (ValidateApproximateDistribution(storedDistribution)) {
        approximateCache[infidelityLane] = storedDistribution;
        return storedDistribution;
      }
    } catch (const std::runtime_error&) {
    }

    std::unordered_map<std::string, double> distribution;
    if (infidelityLane > 0) {
      try {
        const auto& regions = GetStableChannelDistributionRegions(
            numQubits,
            std::max(MINIMUM_STABLE_DISTRIBUTION_UPPER_INFIDELITY, channelInfidelity),
            approximationTolerance,
            std::min(MINIMUM_STABLE_DISTRIBUTION_INFIDELITY, channelInfidelity));
        const auto region = std::find_if(regions.begin(), regions.end(), [infidelityLane](const auto& entry) {
          return infidelityLane >= entry.minimumChannelInfidelityLane &&
              infidelityLane < entry.maximumChannelInfidelityLaneExclusive;
        });
        if (region != regions.end()) {
          const auto& allBasis = GetStabilizerChannelPTMs(numQubits);
          std::unordered_map<std::string, Eigen::MatrixXd> basis;
          for (const auto& [label, coefficient] : region->referenceDistribution) {
            basis.emplace(label, allBasis.at(label));
          }
          const double bound = CalculateDistributionProxyNegativity(exactIncumbent);
          auto scaledReference = region->referenceDistribution;
          const double scale = channelInfidelity / RepresentativeDouble(region->referenceChannelInfidelityLane);
          double nonidentitySum = 0.0;
          for (auto& [label, weight] : scaledReference) {
            if (label != "I") {
              weight *= scale;
              nonidentitySum += weight;
            }
          }
          scaledReference["I"] = 1.0 - nonidentitySum;
          if (ValidateApproximateDistribution(scaledReference)) {
            SaveApproximateQuasiDistributionToFile(
                channelInfidelity, numQubits, approximationTolerance, scaledReference);
            approximateCache[infidelityLane] = scaledReference;
            return scaledReference;
          }
          distribution = CalculateRestrictedApproximateChannelDistribution(
              channelPTM, channelInfidelity, approximationTolerance, region->referenceDistribution, bound, basis);
          if (ValidateApproximateDistribution(distribution)) {
            const auto approximatePTM = ReconstructDistributionPTM(distribution, basis, channelPTM.rows());
            auto continued = ChannelCalculationsStabilizeRestrictedDistributionByContinuation(
                approximatePTM, distribution, region->referenceDistribution, basis);
            if (ValidateApproximateDistribution(continued)) {
              distribution = std::move(continued);
            }
            SaveApproximateQuasiDistributionToFile(channelInfidelity, numQubits, approximationTolerance, distribution);
            approximateCache[infidelityLane] = distribution;
            return distribution;
          }
        }
      } catch (const std::runtime_error&) {
      }
    }
    try {
      const auto& allBasis = GetStabilizerChannelPTMs(numQubits);
      std::unordered_map<std::string, Eigen::MatrixXd> basis;
      for (const auto& [label, coefficient] : exactIncumbent) {
        basis.emplace(label, allBasis.at(label));
      }
      distribution =
          CalculateApproximateChannelDistribution(channelPTM, channelInfidelity, approximationTolerance, basis);
    } catch (const std::exception&) {
      distribution = exactIncumbent;
    }
    try {
      if (QuantizeDouble(channelInfidelity) > 0) {
        const auto& regions = GetStableChannelDistributionRegions(
            numQubits,
            std::max(MINIMUM_STABLE_DISTRIBUTION_UPPER_INFIDELITY, channelInfidelity),
            approximationTolerance,
            std::min(MINIMUM_STABLE_DISTRIBUTION_INFIDELITY, channelInfidelity));
        const auto region = std::find_if(regions.begin(), regions.end(), [infidelityLane](const auto& entry) {
          return infidelityLane >= entry.minimumChannelInfidelityLane &&
              infidelityLane < entry.maximumChannelInfidelityLaneExclusive;
        });
        if (region != regions.end()) {
          const auto& stabilizerPTMs = GetStabilizerChannelPTMs(numQubits);
          std::unordered_map<std::string, Eigen::MatrixXd> basis;
          for (const auto& [label, coefficient] : region->referenceDistribution) {
            (void)coefficient;
            basis.emplace(label, stabilizerPTMs.at(label));
          }
          const double bound =
              CalculateDistributionProxyNegativity(distribution) + STABLE_DISTRIBUTION_NEGATIVITY_SLACK;
          auto restricted = CalculateRestrictedApproximateChannelDistribution(
              channelPTM, channelInfidelity, approximationTolerance, distribution, bound, basis);
          if (CertifyApproximateDistribution(
                  restricted, bound, stabilizerPTMs, channelPTM, channelInfidelity, approximationTolerance)) {
            distribution = std::move(restricted);
            const auto approximatePTM = ReconstructDistributionPTM(distribution, stabilizerPTMs, channelPTM.rows());
            auto continued = ChannelCalculationsStabilizeRestrictedDistributionByContinuation(
                approximatePTM, distribution, region->referenceDistribution, basis);
            if (CertifyApproximateDistribution(
                    continued, bound, stabilizerPTMs, channelPTM, channelInfidelity, approximationTolerance)) {
              distribution = std::move(continued);
            }
          }
        }
      }
    } catch (const std::exception&) {
    }
    if (!ValidateApproximateDistribution(distribution)) {
      distribution = exactIncumbent;
    }
    SaveApproximateQuasiDistributionToFile(channelInfidelity, numQubits, approximationTolerance, distribution);
    approximateCache[infidelityLane] = distribution;
    return distribution;
  }
  const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
  if (infidelityLane == QuantizeDouble(0.0)) {
    return {{"I", 1.0}};
  }

  const std::vector<StableChannelDistributionRegion>* stableRegions = nullptr;
  if (numQubits <= 2 && infidelityLane > 0) {
    stableRegions = &GetStableChannelDistributionRegions(
        numQubits,
        std::max(MINIMUM_STABLE_DISTRIBUTION_UPPER_INFIDELITY, channelInfidelity),
        0.0,
        std::min(MINIMUM_STABLE_DISTRIBUTION_INFIDELITY, channelInfidelity));
  }
  const bool usesStableRegion =
      (stableRegions != nullptr && infidelityLane < stableRegions->back().maximumChannelInfidelityLaneExclusive);

  if (HasCachedIndex(CacheIndex::QUASI_DISTRIBUTION, numQubits, infidelityLane)) {
    try {
      auto cachedDistribution = LoadQuasiDistributionFromFile(channelInfidelity, numQubits);
      if (!usesStableRegion) {
        return cachedDistribution;
      }
      const auto regionIt = std::find_if(
          stableRegions->begin(),
          stableRegions->end(),
          [infidelityLane](const StableChannelDistributionRegion& region) {
            return infidelityLane >= region.minimumChannelInfidelityLane &&
                infidelityLane < region.maximumChannelInfidelityLaneExclusive;
          });
      bool supportMatches =
          (regionIt != stableRegions->end() && cachedDistribution.size() == regionIt->referenceDistribution.size());
      if (supportMatches) {
        for (const auto& [label, coefficient] : cachedDistribution) {
          (void)(coefficient);
          if (!regionIt->referenceDistribution.contains(label)) {
            supportMatches = false;
            break;
          }
        }
      }
      if (supportMatches) {
        return cachedDistribution;
      }
      SetCachedIndex(CacheIndex::QUASI_DISTRIBUTION, numQubits, infidelityLane, false);
    } catch (const std::runtime_error&) {
      SetCachedIndex(CacheIndex::QUASI_DISTRIBUTION, numQubits, infidelityLane, false);
    }
  }

  const Eigen::MatrixXd channelPTM = GetPauliTransferMatrix(channelInfidelity, numQubits);
  std::unordered_map<std::string, double> distribution;
  if (usesStableRegion) {
    const auto regionIt = std::find_if(
        stableRegions->begin(), stableRegions->end(), [infidelityLane](const StableChannelDistributionRegion& region) {
          return infidelityLane >= region.minimumChannelInfidelityLane &&
              infidelityLane < region.maximumChannelInfidelityLaneExclusive;
        });
    if (regionIt == stableRegions->end()) {
      throw std::runtime_error(
          "ChannelBase::GetQuasiDistribution: no stable channel-distribution region owns infidelity lane " +
          std::to_string(infidelityLane) + ".");
    }

    if (infidelityLane == regionIt->referenceChannelInfidelityLane) {
      distribution = regionIt->referenceDistribution;
    } else {
      try {
        distribution =
            CalculateRestrictedChannelDistribution(channelPTM, channelInfidelity, regionIt->referenceDistribution);
      } catch (const std::runtime_error& error) {
        throw std::runtime_error(
            "ChannelBase::GetQuasiDistribution: stable region [" +
            std::to_string(regionIt->minimumChannelInfidelityLane) + ", " +
            std::to_string(regionIt->maximumChannelInfidelityLaneExclusive) + ") failed at infidelity " +
            ToScientificString(channelInfidelity) + ": " + error.what());
      }
    }
  } else if (numQubits == 2) {
    distribution = CalculateChannelDistribution(channelPTM, channelInfidelity);
  } else {
    distribution = CalculateSparseChannelDistribution(channelPTM, channelInfidelity);
  }
  SaveQuasiDistributionToFile(channelInfidelity, numQubits, distribution);
  SetCachedIndex(CacheIndex::QUASI_DISTRIBUTION, numQubits, infidelityLane, true);

  return distribution;
}

////////////////////////////////////////////////////////////
/// @brief Returns the path of a channel's stable-region cache file.
///
/// @param channelDirectory Cache folder of the channel.
/// @param numQubits Channel arity.
/// @param approximationTolerance Relative transfer-matrix allowance; zero selects the exact-region file.
/// @return `StableDistributionRegions/<n>q.bin` inside @p channelDirectory, with a `Tolerance_<lane>` folder before
///         the file name when @p approximationTolerance is positive.
////////////////////////////////////////////////////////////
static std::filesystem::path ChannelBaseStableRegionFilePath(
    const std::filesystem::path& channelDirectory,
    std::size_t numQubits,
    double approximationTolerance) {
  return channelDirectory / "StableDistributionRegions" /
      ((approximationTolerance > 0.0) ? "Tolerance_" + std::to_string(QuantizeDouble(approximationTolerance)) : "") /
      (std::to_string(numQubits) + "q.bin");
}

const std::vector<StableChannelDistributionRegion>& ChannelBase::GetStableChannelDistributionRegions(
    std::size_t numQubits,
    double maximumChannelInfidelity,
    double approximationTolerance,
    double minimumChannelInfidelity) const {
  if (numQubits == 0 || numQubits > 2) {
    throw std::invalid_argument(
        "ChannelBase::GetStableChannelDistributionRegions: stable regions are supported only for one- and two-qubit "
        "channels.");
  }
  if (!IsFiniteDistributionDouble(maximumChannelInfidelity) || !IsFiniteDistributionDouble(minimumChannelInfidelity) ||
      QuantizeDouble(minimumChannelInfidelity) <= 0 || maximumChannelInfidelity < minimumChannelInfidelity) {
    throw std::invalid_argument(
        "ChannelBase::GetStableChannelDistributionRegions: maximum channel infidelity must be finite and at least the "
        "stable-domain minimum.");
  }
  maximumChannelInfidelity = std::max(maximumChannelInfidelity, MINIMUM_STABLE_DISTRIBUTION_UPPER_INFIDELITY);

  const std::int64_t requiredMaximumLane = QuantizeDouble(maximumChannelInfidelity);

  if (!IsFiniteDistributionDouble(approximationTolerance) || approximationTolerance < 0.0 ||
      approximationTolerance > 1.0) {
    throw std::invalid_argument("ChannelBase::GetStableChannelDistributionRegions: invalid approximation tolerance.");
  }
  auto& cache = cachedStableChannelDistributionRegions[QuantizeDouble(approximationTolerance)];
  const auto cachedIt = cache.find(numQubits);
  if (cachedIt != cache.end() &&
      cachedIt->second.front().minimumChannelInfidelityLane <= QuantizeDouble(minimumChannelInfidelity) &&
      cachedIt->second.back().maximumChannelInfidelityLaneExclusive > requiredMaximumLane) {
    return cachedIt->second;
  }

  std::vector<StableChannelDistributionRegion> regions;
  try {
    regions =
        ((cachedIt != cache.end()) ? cachedIt->second
                                   : LoadStableChannelDistributionRegionsFromFile(
                                         numQubits,
                                         approximationTolerance,
                                         std::max(MINIMUM_STABLE_DISTRIBUTION_INFIDELITY, minimumChannelInfidelity)));
  } catch (const std::exception& error) {
    // Any failure to read or validate the file, whatever its type, makes it unreadable; the rebuilt regions replace
    // it. Only a file that was present is reported, because an absent file is the ordinary first use.
    const std::filesystem::path filePath = ChannelBaseStableRegionFilePath(
        GetChannelDir() / GetChannelIdentifier(true), numQubits, approximationTolerance);
    std::error_code existsError;
    const bool filePresent = std::filesystem::exists(filePath, existsError);
    regions = ConstructStableChannelDistributionRegions(
        numQubits, maximumChannelInfidelity, approximationTolerance, minimumChannelInfidelity);
    SaveStableChannelDistributionRegionsToFile(numQubits, regions, approximationTolerance);
    if (Verbose() && filePresent) {
      std::osyncstream(std::cerr) << "Note: rebuilt unreadable " << filePath.string() << ": " << error.what() << '\n';
    }
  }

  if (regions.back().maximumChannelInfidelityLaneExclusive <= requiredMaximumLane) {
    const auto firstNewLane = regions.back().maximumChannelInfidelityLaneExclusive;
    auto upperRegions = ConstructStableChannelDistributionRegions(
        numQubits, maximumChannelInfidelity, approximationTolerance, RepresentativeDouble(firstNewLane));
    regions.insert(regions.end(), upperRegions.begin(), upperRegions.end());
    SaveStableChannelDistributionRegionsToFile(numQubits, regions, approximationTolerance);
  }

  if (regions.front().minimumChannelInfidelityLane > QuantizeDouble(minimumChannelInfidelity)) {
    const auto oldLowerLane = regions.front().minimumChannelInfidelityLane;
    const auto& reference = regions.front().referenceDistribution;
    bool extends = true;
    for (const double infidelity : GenerateRange(
             minimumChannelInfidelity,
             RepresentativeDouble(oldLowerLane),
             STABLE_DISTRIBUTION_LOWER_EXTENSION_POINT_COUNT,
             true)) {
      try {
        const auto ptm = GetPauliTransferMatrix(infidelity, numQubits);
        if (approximationTolerance == 0.0) {
          (void)CalculateRestrictedChannelDistribution(ptm, infidelity, reference);
        } else {
          auto candidate = reference;
          const double scale = infidelity / RepresentativeDouble(regions.front().referenceChannelInfidelityLane);
          double nonidentitySum = 0.0;
          for (auto& [label, coefficient] : candidate) {
            if (label != "I") {
              coefficient *= scale;
              nonidentitySum += coefficient;
            }
          }
          candidate["I"] = 1.0 - nonidentitySum;
          if (!CertifyApproximateDistribution(
                  candidate,
                  CalculateDistributionProxyNegativity(reference) + STABLE_DISTRIBUTION_NEGATIVITY_SLACK,
                  GetStabilizerChannelPTMs(numQubits),
                  ptm,
                  infidelity,
                  approximationTolerance)) {
            extends = false;
          }
        }
      } catch (const std::runtime_error&) {
        extends = false;
      }
      if (!extends) {
        break;
      }
    }
    if (extends) {
      regions.front().minimumChannelInfidelityLane = QuantizeDouble(minimumChannelInfidelity);
    } else {
      auto lowerRegions = ConstructStableChannelDistributionRegions(
          numQubits, RepresentativeDouble(oldLowerLane - 1), approximationTolerance, minimumChannelInfidelity);
      lowerRegions.back().maximumChannelInfidelityLaneExclusive = oldLowerLane;
      regions.insert(regions.begin(), lowerRegions.begin(), lowerRegions.end());
    }
    SaveStableChannelDistributionRegionsToFile(numQubits, regions, approximationTolerance);
  }
  return cache.insert_or_assign(numQubits, std::move(regions)).first->second;
}

std::vector<StableChannelDistributionRegion> ChannelBase::LoadStableChannelDistributionRegionsFromFile(
    std::size_t numQubits,
    double approximationTolerance,
    double minimumChannelInfidelity) const {
  const std::filesystem::path filePath =
      ChannelBaseStableRegionFilePath(GetChannelDir() / GetChannelIdentifier(true), numQubits, approximationTolerance);
  const std::string bytes = ChannelBaseReadFileBytes(filePath);
  std::istringstream file(bytes, std::ios::binary);

  std::uint64_t regionCount = 0;
  if (!file.read(reinterpret_cast<char*>(&regionCount), sizeof(regionCount)) || regionCount == 0 ||
      regionCount > STABLE_DISTRIBUTION_MAXIMUM_ADAPTIVE_COUNT) {
    throw std::runtime_error("ChannelBase::LoadStableChannelDistributionRegionsFromFile: invalid region count.");
  }

  std::vector<StableChannelDistributionRegion> regions;
  regions.reserve(CheckedIntegerCast<std::size_t>(regionCount, "stable channel-distribution region count"));
  for (std::uint64_t regionIndex = 0; regionIndex < regionCount; ++regionIndex) {
    StableChannelDistributionRegion region;
    std::uint64_t entryCount = 0;
    if (!file.read(
            reinterpret_cast<char*>(&region.minimumChannelInfidelityLane),
            sizeof(region.minimumChannelInfidelityLane)) ||
        !file.read(
            reinterpret_cast<char*>(&region.maximumChannelInfidelityLaneExclusive),
            sizeof(region.maximumChannelInfidelityLaneExclusive)) ||
        !file.read(
            reinterpret_cast<char*>(&region.referenceChannelInfidelityLane),
            sizeof(region.referenceChannelInfidelityLane)) ||
        !file.read(reinterpret_cast<char*>(&entryCount), sizeof(entryCount)) || entryCount == 0 ||
        entryCount > bytes.size()) {
      throw std::runtime_error("ChannelBase::LoadStableChannelDistributionRegionsFromFile: invalid region metadata.");
    }

    region.referenceDistribution.reserve(
        CheckedIntegerCast<std::size_t>(entryCount, "stable channel-distribution entry count"));
    for (std::uint64_t entryIndex = 0; entryIndex < entryCount; ++entryIndex) {
      std::uint64_t labelLength = 0;
      if (!file.read(reinterpret_cast<char*>(&labelLength), sizeof(labelLength)) || labelLength == 0 ||
          labelLength > bytes.size()) {
        throw std::runtime_error("ChannelBase::LoadStableChannelDistributionRegionsFromFile: invalid label length.");
      }
      std::string label(CheckedIntegerCast<std::size_t>(labelLength, "stable channel-distribution label length"), ' ');
      double coefficient = 0.0;
      if (!file.read(
              label.data(),
              CheckedIntegerCast<std::streamsize>(labelLength, "stable channel-distribution label bytes")) ||
          !file.read(reinterpret_cast<char*>(&coefficient), sizeof(coefficient)) ||
          !IsFiniteDistributionDouble(coefficient) ||
          !region.referenceDistribution.emplace(std::move(label), coefficient).second) {
        throw std::runtime_error(
            "ChannelBase::LoadStableChannelDistributionRegionsFromFile: invalid distribution entry.");
      }
    }
    regions.push_back(std::move(region));
  }

  char trailingByte = 0;
  if (file.read(&trailingByte, 1) || !file.eof()) {
    throw std::runtime_error("ChannelBase::LoadStableChannelDistributionRegionsFromFile: unexpected trailing data.");
  }

  const auto& stabilizerPTMs = GetStabilizerChannelPTMs(numQubits);
  const double maximumStableDistributionInfidelity = CalculateMaximumPhysicalChannelInfidelity(
      GetMaximumStrength(numQubits),
      [&](double channelStrength) { return GenerateKrausOperators(channelStrength, numQubits); });
  const std::int64_t physicalMaximumLaneExclusive = QuantizeDouble(maximumStableDistributionInfidelity) + 1;
  const std::int64_t minimumLane = QuantizeDouble(minimumChannelInfidelity);
  std::int64_t expectedMinimumLane = regions.front().minimumChannelInfidelityLane;
  if (expectedMinimumLane <= 0 || expectedMinimumLane > minimumLane) {
    throw std::runtime_error("ChannelBase::LoadStableChannelDistributionRegionsFromFile: incomplete lower domain.");
  }
  for (const auto& region : regions) {
    if (region.minimumChannelInfidelityLane != expectedMinimumLane ||
        region.maximumChannelInfidelityLaneExclusive <= region.minimumChannelInfidelityLane ||
        region.referenceChannelInfidelityLane < region.minimumChannelInfidelityLane ||
        region.referenceChannelInfidelityLane >= region.maximumChannelInfidelityLaneExclusive ||
        !region.referenceDistribution.contains("I") || region.referenceDistribution.size() > stabilizerPTMs.size()) {
      throw std::runtime_error(
          "ChannelBase::LoadStableChannelDistributionRegionsFromFile: invalid region bounds or reference "
          "distribution.");
    }

    double coefficientSum = 0.0;
    const Eigen::Index dimension = stabilizerPTMs.begin()->second.rows();
    Eigen::MatrixXd reconstructedPTM = Eigen::MatrixXd::Zero(dimension, dimension);
    const double gamma = 1.0 - region.referenceDistribution.at("I");
    if (!(gamma > 0.0) || !IsFiniteDistributionDouble(gamma)) {
      throw std::runtime_error("ChannelBase::LoadStableChannelDistributionRegionsFromFile: invalid nonidentity scale.");
    }
    if (!ChannelBaseHasStableReferenceCoefficientMagnitudes(region.referenceDistribution)) {
      throw std::runtime_error(
          "ChannelBase::LoadStableChannelDistributionRegionsFromFile: invalid stable-region coefficient.");
    }
    for (const auto& [label, coefficient] : region.referenceDistribution) {
      if (!stabilizerPTMs.contains(label) || !IsFiniteDistributionDouble(coefficient)) {
        throw std::runtime_error(
            "ChannelBase::LoadStableChannelDistributionRegionsFromFile: invalid stable-region coefficient.");
      }
      coefficientSum += coefficient;
      reconstructedPTM += coefficient * stabilizerPTMs.at(label);
    }
    if (std::abs(coefficientSum - 1.0) > STABLE_DISTRIBUTION_NORMALIZATION_TOLERANCE) {
      throw std::runtime_error(
          "ChannelBase::LoadStableChannelDistributionRegionsFromFile: reference distribution is not normalized.");
    }

    const double referenceInfidelity = RepresentativeDouble(region.referenceChannelInfidelityLane);
    const auto [krausOperators, channelStrength] = ComputeKrausOperators(referenceInfidelity, numQubits);
    (void)(channelStrength);
    const Eigen::MatrixXd referencePTM = ComputePauliTransferMatrix(krausOperators);
    if ((approximationTolerance == 0.0 &&
         !reconstructedPTM.isApprox(referencePTM, STABLE_DISTRIBUTION_RECONSTRUCTION_TOLERANCE)) ||
        (approximationTolerance > 0.0 &&
         !CertifyApproximateDistribution(
             region.referenceDistribution,
             CalculateDistributionProxyNegativity(region.referenceDistribution) + STABLE_DISTRIBUTION_NEGATIVITY_SLACK,
             stabilizerPTMs,
             referencePTM,
             referenceInfidelity,
             approximationTolerance))) {
      throw std::runtime_error(
          "ChannelBase::LoadStableChannelDistributionRegionsFromFile: reference distribution does not reconstruct its "
          "channel.");
    }
    const auto samplingDistribution = CalculateSamplingDistribution(region.referenceDistribution);
    for (const auto& [label, probability] : samplingDistribution) {
      (void)(label);
      if (!IsFiniteDistributionDouble(probability) || probability < -STABLE_DISTRIBUTION_SAMPLING_ROUNDING_TOLERANCE) {
        throw std::runtime_error(
            "ChannelBase::LoadStableChannelDistributionRegionsFromFile: invalid sampling distribution.");
      }
    }
    expectedMinimumLane = region.maximumChannelInfidelityLaneExclusive;
  }
  if (expectedMinimumLane > physicalMaximumLaneExclusive) {
    throw std::runtime_error(
        "ChannelBase::LoadStableChannelDistributionRegionsFromFile: regions do not cover the validated domain.");
  }

  return regions;
}

void ChannelBase::SaveStableChannelDistributionRegionsToFile(
    std::size_t numQubits,
    const std::vector<StableChannelDistributionRegion>& regions,
    double approximationTolerance) const {
  std::scoped_lock cacheWriteLock(channelCacheWriteMutex);
  const std::filesystem::path filePath =
      ChannelBaseStableRegionFilePath(GetChannelDir() / GetChannelIdentifier(true), numQubits, approximationTolerance);
  std::ostringstream file(std::ios::binary);
  const std::uint64_t regionCount =
      CheckedIntegerCast<std::uint64_t>(regions.size(), "stable channel-distribution region count");
  file.write(reinterpret_cast<const char*>(&regionCount), sizeof(regionCount));
  for (const auto& region : regions) {
    file.write(
        reinterpret_cast<const char*>(&region.minimumChannelInfidelityLane),
        sizeof(region.minimumChannelInfidelityLane));
    file.write(
        reinterpret_cast<const char*>(&region.maximumChannelInfidelityLaneExclusive),
        sizeof(region.maximumChannelInfidelityLaneExclusive));
    file.write(
        reinterpret_cast<const char*>(&region.referenceChannelInfidelityLane),
        sizeof(region.referenceChannelInfidelityLane));
    std::vector<std::pair<std::string, double>> entries(
        region.referenceDistribution.begin(), region.referenceDistribution.end());
    std::sort(entries.begin(), entries.end(), [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
    const std::uint64_t entryCount =
        CheckedIntegerCast<std::uint64_t>(entries.size(), "stable channel-distribution entry count");
    file.write(reinterpret_cast<const char*>(&entryCount), sizeof(entryCount));
    for (const auto& [label, coefficient] : entries) {
      const std::uint64_t labelLength =
          CheckedIntegerCast<std::uint64_t>(label.size(), "stable channel-distribution label length");
      file.write(reinterpret_cast<const char*>(&labelLength), sizeof(labelLength));
      file.write(
          label.data(), CheckedIntegerCast<std::streamsize>(label.size(), "stable channel-distribution label bytes"));
      file.write(reinterpret_cast<const char*>(&coefficient), sizeof(coefficient));
    }
  }
  WriteFileAtomically(filePath, [&](std::ostream& output) { output << file.str(); });
}

std::vector<StableChannelDistributionRegion> ChannelBase::ConstructStableChannelDistributionRegions(
    std::size_t numQubits,
    double maximumChannelInfidelity,
    double approximationTolerance,
    double minimumChannelInfidelity) const {
  if (numQubits == 0 || numQubits > 2) {
    throw std::invalid_argument(
        "ChannelBase::ConstructStableChannelDistributionRegions: stable regions are supported only for one- and "
        "two-qubit channels.");
  }

  std::unordered_map<std::int64_t, Eigen::MatrixXd> channelPTMs;
  const auto GetChannelPTM = [&](double infidelity) -> const Eigen::MatrixXd& {
    const std::int64_t infidelityLane = QuantizeDouble(infidelity);
    const auto cachedIt = channelPTMs.find(infidelityLane);
    if (cachedIt != channelPTMs.end()) {
      return cachedIt->second;
    }

    const auto [krausOperators, channelStrength] = ComputeKrausOperators(infidelity, numQubits);
    (void)(channelStrength);
    return channelPTMs.emplace(infidelityLane, ComputePauliTransferMatrix(krausOperators)).first->second;
  };
  const auto& stabilizerPTMs = GetStabilizerChannelPTMs(numQubits);
  const double maximumStableDistributionInfidelity = std::min(
      maximumChannelInfidelity,
      CalculateMaximumPhysicalChannelInfidelity(GetMaximumStrength(numQubits), [&](double channelStrength) {
        return GenerateKrausOperators(channelStrength, numQubits);
      }));
  std::unordered_map<std::int64_t, std::unordered_map<std::string, double>> unrestrictedDistributions;
  const auto GetUnrestrictedDistribution = [&](double infidelity) -> const std::unordered_map<std::string, double>& {
    const std::int64_t lane = QuantizeDouble(infidelity);
    const auto cachedIt = unrestrictedDistributions.find(lane);
    if (cachedIt != unrestrictedDistributions.end()) {
      return cachedIt->second;
    }
    const Eigen::MatrixXd& channelPTM = GetChannelPTM(infidelity);
    if (approximationTolerance > 0.0) {
      std::vector<std::int64_t> zeroNegativityLanes;
      for (const auto& [cachedLane, cachedDistribution] : unrestrictedDistributions) {
        if (CalculateDistributionProxyNegativity(cachedDistribution) <= STABLE_DISTRIBUTION_ZERO_NEGATIVITY_TOLERANCE) {
          zeroNegativityLanes.push_back(cachedLane);
        }
      }
      std::sort(zeroNegativityLanes.begin(), zeroNegativityLanes.end(), [lane](auto left, auto right) {
        const auto leftDistance = std::abs(left - lane);
        const auto rightDistance = std::abs(right - lane);
        return (leftDistance == rightDistance) ? left < right : leftDistance < rightDistance;
      });
      for (const auto cachedLane : zeroNegativityLanes) {
        auto candidate = unrestrictedDistributions.at(cachedLane);
        const double scale = infidelity / RepresentativeDouble(cachedLane);
        double nonidentitySum = 0.0;
        for (auto& [label, weight] : candidate) {
          if (label != "I") {
            weight *= scale;
            nonidentitySum += weight;
          }
        }
        candidate["I"] = 1.0 - nonidentitySum;
        if (CertifyApproximateDistribution(
                candidate, 0.0, stabilizerPTMs, channelPTM, infidelity, approximationTolerance)) {
          return unrestrictedDistributions.emplace(lane, std::move(candidate)).first->second;
        }
      }
      const auto exact = CalculateChannelDistribution(channelPTM, infidelity, stabilizerPTMs);
      const double exactNegativity = CalculateDistributionProxyNegativity(exact);
      std::vector<std::int64_t> continuationLanes;
      for (const auto& [cachedLane, cachedDistribution] : unrestrictedDistributions) {
        if (CalculateDistributionProxyNegativity(cachedDistribution) <= exactNegativity) {
          continuationLanes.push_back(cachedLane);
        }
      }
      std::sort(continuationLanes.begin(), continuationLanes.end(), [lane](auto left, auto right) {
        const auto leftDistance = std::abs(left - lane);
        const auto rightDistance = std::abs(right - lane);
        return (leftDistance == rightDistance) ? left < right : leftDistance < rightDistance;
      });
      for (const auto cachedLane : continuationLanes) {
        auto candidate = unrestrictedDistributions.at(cachedLane);
        const double scale = infidelity / RepresentativeDouble(cachedLane);
        double nonidentitySum = 0.0;
        for (auto& [label, weight] : candidate) {
          if (label != "I") {
            weight *= scale;
            nonidentitySum += weight;
          }
        }
        candidate["I"] = 1.0 - nonidentitySum;
        if (CertifyApproximateDistribution(
                candidate, exactNegativity, stabilizerPTMs, channelPTM, infidelity, approximationTolerance)) {
          return unrestrictedDistributions.emplace(lane, std::move(candidate)).first->second;
        }
      }
      std::unordered_map<std::string, Eigen::MatrixXd> candidateBasis;
      for (const auto& [label, coefficient] : exact) {
        candidateBasis.emplace(label, stabilizerPTMs.at(label));
      }
      for (const auto& [cachedLane, cachedDistribution] : unrestrictedDistributions) {
        for (const auto& [label, coefficient] : cachedDistribution) {
          candidateBasis.emplace(label, stabilizerPTMs.at(label));
        }
      }
      auto distribution =
          CalculateApproximateChannelDistribution(channelPTM, infidelity, approximationTolerance, candidateBasis);
      if (!CertifyApproximateDistribution(
              distribution,
              CalculateDistributionProxyNegativity(exact),
              stabilizerPTMs,
              channelPTM,
              infidelity,
              approximationTolerance)) {
        distribution = exact;
      }
      distribution.try_emplace("I", 0.0);
      return unrestrictedDistributions.emplace(lane, std::move(distribution)).first->second;
    }
    const Eigen::MatrixXd& identityPTM = stabilizerPTMs.at("I");
    const double relativeIdentityDistance = (channelPTM - identityPTM).norm() / std::max(1.0, identityPTM.norm());
    const bool amplifyWeakResidual =
        (relativeIdentityDistance > 0.0 && relativeIdentityDistance < WEAK_RESIDUAL_RELATIVE_IDENTITY_DISTANCE);
    const double residualScale = (amplifyWeakResidual ? WEAK_RESIDUAL_AMPLIFIED_SCALE / relativeIdentityDistance : 1.0);
    Eigen::MatrixXd solverPTM =
        (amplifyWeakResidual ? identityPTM + residualScale * (channelPTM - identityPTM) : channelPTM);
    if (amplifyWeakResidual) {
      solverPTM(0, 0) = 1.0;
      for (Eigen::Index columnIndex = 1; columnIndex < solverPTM.cols(); ++columnIndex) {
        solverPTM(0, columnIndex) = 0.0;
      }
    }
    auto distribution =
        ((numQubits == 1)
             ? CalculateSparseChannelDistribution(
                   solverPTM, amplifyWeakResidual ? WEAK_RESIDUAL_AMPLIFIED_SCALE : infidelity, stabilizerPTMs)
             : CalculateChannelDistribution(
                   solverPTM, amplifyWeakResidual ? WEAK_RESIDUAL_AMPLIFIED_SCALE : infidelity, stabilizerPTMs));
    distribution.try_emplace("I", 0.0);
    if (amplifyWeakResidual) {
      double nonidentityWeightSum = 0.0;
      for (auto& [label, coefficient] : distribution) {
        if (label != "I") {
          coefficient /= residualScale;
          nonidentityWeightSum += coefficient;
        }
      }
      distribution["I"] = 1.0 - nonidentityWeightSum;
    }
    return unrestrictedDistributions.emplace(lane, std::move(distribution)).first->second;
  };

  const auto BuildBasis = [&](const std::unordered_map<std::string, double>& distribution) {
    std::unordered_map<std::string, Eigen::MatrixXd> basis;
    basis.reserve(distribution.size());
    for (const auto& [label, _] : distribution) {
      basis.emplace(label, stabilizerPTMs.at(label));
    }
    return basis;
  };

  // Residuals closer to identity than WEAK_RESIDUAL_RELATIVE_IDENTITY_DISTANCE are amplified to a
  // WEAK_RESIDUAL_AMPLIFIED_SCALE solve, with the trace-preserving first PTM row reset, so the solver can resolve
  // them; coefficients are scaled back afterward.
  const auto CalculateRestrictedMinimum = [&](const Eigen::MatrixXd& channelPTM,
                                              double infidelity,
                                              const std::unordered_map<std::string, Eigen::MatrixXd>& basis) {
    if (approximationTolerance > 0.0) {
      const auto& incumbent = GetUnrestrictedDistribution(infidelity);
      const double bound = CalculateDistributionProxyNegativity(incumbent);
      auto distribution = CalculateRestrictedApproximateChannelDistribution(
          channelPTM,
          infidelity,
          approximationTolerance,
          incumbent,
          bound + STABLE_DISTRIBUTION_NEGATIVITY_SLACK,
          basis);
      if (!CertifyApproximateDistribution(
              distribution,
              bound + STABLE_DISTRIBUTION_NEGATIVITY_SLACK,
              stabilizerPTMs,
              channelPTM,
              infidelity,
              approximationTolerance)) {
        throw std::runtime_error("Restricted approximation exceeds the unrestricted negativity allowance.");
      }
      for (const auto& [label, ptm] : basis) {
        distribution.try_emplace(label, 0.0);
      }
      return distribution;
    }
    const Eigen::MatrixXd& identityPTM = basis.at("I");
    const double relativeIdentityDistance = (channelPTM - identityPTM).norm() / std::max(1.0, identityPTM.norm());
    if (!(relativeIdentityDistance > 0.0) || relativeIdentityDistance >= WEAK_RESIDUAL_RELATIVE_IDENTITY_DISTANCE) {
      auto distribution = CalculateChannelDistribution(channelPTM, infidelity, basis);
      for (const auto& [label, ptm] : basis) {
        distribution.try_emplace(label, 0.0);
      }
      return distribution;
    }

    const double residualScale = WEAK_RESIDUAL_AMPLIFIED_SCALE / relativeIdentityDistance;
    Eigen::MatrixXd amplifiedPTM = identityPTM + residualScale * ProjectNumericalChannelResidual(channelPTM, basis);
    amplifiedPTM(0, 0) = 1.0;
    for (Eigen::Index columnIndex = 1; columnIndex < amplifiedPTM.cols(); ++columnIndex) {
      amplifiedPTM(0, columnIndex) = 0.0;
    }
    auto distribution = CalculateChannelDistribution(amplifiedPTM, WEAK_RESIDUAL_AMPLIFIED_SCALE, basis, true);
    distribution.try_emplace("I", 0.0);
    double nonidentityWeightSum = 0.0;
    for (auto& [label, coefficient] : distribution) {
      if (label != "I") {
        coefficient /= residualScale;
        nonidentityWeightSum += coefficient;
      }
    }
    distribution["I"] = 1.0 - nonidentityWeightSum;
    for (const auto& [label, ptm] : basis) {
      distribution.try_emplace(label, 0.0);
    }
    return distribution;
  };

  const auto MinimumNormalizedMagnitude = [](const std::unordered_map<std::string, double>& distribution) {
    const double gamma = 1.0 - distribution.at("I");
    double minimumMagnitude = std::numeric_limits<double>::infinity();
    for (const auto& [label, weight] : distribution) {
      if (label != "I") {
        minimumMagnitude = std::min(minimumMagnitude, std::abs(weight / gamma));
      }
    }
    return minimumMagnitude;
  };
  const auto NormalizedReconstructionError = [&](const std::unordered_map<std::string, double>& distribution,
                                                 const Eigen::MatrixXd& channelPTM) {
    if (approximationTolerance > 0.0) {
      const auto reconstructed = ReconstructDistributionPTM(distribution, stabilizerPTMs, channelPTM.rows());
      return (reconstructed - channelPTM).norm() / std::max(1.0, channelPTM.norm()) / approximationTolerance *
          STABLE_DISTRIBUTION_NORMALIZED_RECONSTRUCTION_TOLERANCE;
    }
    const double gamma = 1.0 - distribution.at("I");
    if (!(gamma > 0.0) || !IsFiniteDistributionDouble(gamma)) {
      return std::numeric_limits<double>::infinity();
    }
    Eigen::MatrixXd reconstructedResidual = Eigen::MatrixXd::Zero(channelPTM.rows(), channelPTM.cols());
    for (const auto& [label, coefficient] : distribution) {
      if (label != "I") {
        reconstructedResidual += (coefficient / gamma) * stabilizerPTMs.at(label);
      }
    }
    const Eigen::MatrixXd targetResidual = (channelPTM - distribution.at("I") * stabilizerPTMs.at("I")) / gamma;
    const double roundoff = RECONSTRUCTION_ROUNDOFF_EPSILON_MULTIPLE * std::numeric_limits<double>::epsilon() *
        std::max(1.0, channelPTM.norm()) / gamma;
    return std::max(0.0, (reconstructedResidual - targetResidual).norm() - roundoff) /
        std::max(1.0, targetResidual.norm());
  };

  const auto TryRemoveNumericallyZeroReferenceLabels = [&](double infidelity,
                                                           std::unordered_map<std::string, double> distribution)
      -> std::optional<std::unordered_map<std::string, double>> {
    const Eigen::MatrixXd& channelPTM = GetChannelPTM(infidelity);
    const auto& unrestricted = GetUnrestrictedDistribution(infidelity);
    const double unrestrictedNegativity = CalculateDistributionProxyNegativity(unrestricted);

    while (!ChannelBaseHasStableReferenceCoefficientMagnitudes(distribution)) {
      const double gamma = 1.0 - distribution.at("I");
      std::vector<std::pair<std::string, double>> numericallyZeroLabels;
      for (const auto& [label, coefficient] : distribution) {
        if (label != "I" && std::abs(coefficient / gamma) < STABLE_DISTRIBUTION_MINIMUM_NORMALIZED_MAGNITUDE) {
          numericallyZeroLabels.emplace_back(label, std::abs(coefficient / gamma));
        }
      }
      std::sort(numericallyZeroLabels.begin(), numericallyZeroLabels.end(), [](const auto& lhs, const auto& rhs) {
        if (lhs.second != rhs.second) {
          return lhs.second < rhs.second;
        }
        return lhs.first < rhs.first;
      });

      const auto TryReducedSupport = [&](const std::unordered_map<std::string, double>& reducedSupport)
          -> std::optional<std::unordered_map<std::string, double>> {
        if (reducedSupport.size() <= 1) {
          return std::nullopt;
        }
        try {
          if (NormalizedReconstructionError(reducedSupport, channelPTM) <=
                  STABLE_DISTRIBUTION_NORMALIZED_RECONSTRUCTION_TOLERANCE &&
              CalculateDistributionProxyNegativity(reducedSupport) <=
                  STABLE_DISTRIBUTION_NEGATIVITY_FACTOR * unrestrictedNegativity +
                      STABLE_DISTRIBUTION_NEGATIVITY_SLACK &&
              (approximationTolerance == 0.0 ||
               CertifyApproximateDistribution(
                   reducedSupport,
                   STABLE_DISTRIBUTION_NEGATIVITY_FACTOR * unrestrictedNegativity +
                       STABLE_DISTRIBUTION_NEGATIVITY_SLACK,
                   stabilizerPTMs,
                   channelPTM,
                   infidelity,
                   approximationTolerance))) {
            return reducedSupport;
          }
          if (approximationTolerance > 0.0) {
            auto normalized = reducedSupport;
            double nonidentitySum = 0.0;
            for (const auto& [label, coefficient] : normalized) {
              if (label != "I") {
                nonidentitySum += coefficient;
              }
            }
            normalized["I"] = 1.0 - nonidentitySum;
            if (auto calibrated = CalibrateApproximateDistributionInfidelity(
                    normalized,
                    STABLE_DISTRIBUTION_NEGATIVITY_FACTOR * unrestrictedNegativity +
                        STABLE_DISTRIBUTION_NEGATIVITY_SLACK,
                    stabilizerPTMs,
                    channelPTM,
                    infidelity,
                    approximationTolerance)) {
              return *calibrated;
            }
          }
          auto reducedDistribution =
              ((approximationTolerance > 0.0)
                   ? CalculateRestrictedChannelDistribution(
                         ReconstructDistributionPTM(distribution, stabilizerPTMs, channelPTM.rows()),
                         infidelity,
                         reducedSupport,
                         stabilizerPTMs)
                   : CalculateRestrictedMinimum(channelPTM, infidelity, BuildBasis(reducedSupport)));
          const double reducedNegativity = CalculateDistributionProxyNegativity(reducedDistribution);
          if (NormalizedReconstructionError(reducedDistribution, channelPTM) <=
                  STABLE_DISTRIBUTION_NORMALIZED_RECONSTRUCTION_TOLERANCE &&
              reducedNegativity <= STABLE_DISTRIBUTION_NEGATIVITY_FACTOR * unrestrictedNegativity +
                      STABLE_DISTRIBUTION_NEGATIVITY_SLACK &&
              (approximationTolerance == 0.0 ||
               CertifyApproximateDistribution(
                   reducedDistribution,
                   STABLE_DISTRIBUTION_NEGATIVITY_FACTOR * unrestrictedNegativity +
                       STABLE_DISTRIBUTION_NEGATIVITY_SLACK,
                   stabilizerPTMs,
                   channelPTM,
                   infidelity,
                   approximationTolerance))) {
            return reducedDistribution;
          }
        } catch (const std::runtime_error&) {
        }
        return std::nullopt;
      };

      auto reducedSupport = distribution;
      for (const auto& [label, magnitude] : numericallyZeroLabels) {
        (void)magnitude;
        reducedSupport.erase(label);
      }
      if (auto reducedDistribution = TryReducedSupport(reducedSupport)) {
        distribution = std::move(*reducedDistribution);
        continue;
      }

      bool removedLabel = false;
      for (const auto& [label, magnitude] : numericallyZeroLabels) {
        (void)magnitude;
        reducedSupport = distribution;
        reducedSupport.erase(label);
        if (auto reducedDistribution = TryReducedSupport(reducedSupport)) {
          distribution = std::move(*reducedDistribution);
          removedLabel = true;
          break;
        }
      }
      if (!removedLabel) {
        return std::nullopt;
      }
    }
    return distribution;
  };

  const auto ConstructCompactReference = [&](double infidelity) {
    const auto& unrestricted = GetUnrestrictedDistribution(infidelity);
    if (approximationTolerance > 0.0) {
      if (auto reference = TryRemoveNumericallyZeroReferenceLabels(infidelity, unrestricted)) {
        return *reference;
      }
    }
    const double gamma = 1.0 - unrestricted.at("I");
    if (!(gamma > 0.0) || !IsFiniteDistributionDouble(gamma)) {
      throw std::runtime_error(
          "ChannelBase::ConstructStableChannelDistributionRegions: invalid nonidentity scale at infidelity " +
          ToScientificString(infidelity) + ".");
    }
    double maximumMagnitude = 0.0;
    for (const auto& [label, weight] : unrestricted) {
      if (label != "I") {
        maximumMagnitude = std::max(maximumMagnitude, std::abs(weight / gamma));
      }
    }
    if (!(maximumMagnitude > 0.0)) {
      throw std::runtime_error(
          "ChannelBase::ConstructStableChannelDistributionRegions: unrestricted distribution has no nonidentity "
          "support.");
    }

    std::vector<std::pair<std::string, double>> rankedLabels;
    rankedLabels.reserve(unrestricted.size());
    for (const auto& [label, weight] : unrestricted) {
      if (label == "I") {
        continue;
      }
      rankedLabels.emplace_back(label, std::abs(weight / gamma));
    }
    std::sort(rankedLabels.begin(), rankedLabels.end(), [](const auto& lhs, const auto& rhs) {
      if (lhs.second != rhs.second) {
        return lhs.second > rhs.second;
      }
      return lhs.first < rhs.first;
    });

    const Eigen::MatrixXd& channelPTM = GetChannelPTM(infidelity);
    std::unordered_map<std::string, double> candidate{{"I", unrestricted.at("I")}};
    for (const auto& [label, magnitude] : rankedLabels) {
      if (magnitude >= STABLE_DISTRIBUTION_RELATIVE_CANDIDATE_THRESHOLD * maximumMagnitude) {
        candidate[label] = unrestricted.at(label);
      }
    }

    std::unordered_map<std::string, double> exactCandidate;
    std::size_t rankedLabelIndex = 0;
    std::string lastFailure;
    while (true) {
      if (candidate.size() == unrestricted.size() &&
          NormalizedReconstructionError(unrestricted, channelPTM) <=
              STABLE_DISTRIBUTION_NORMALIZED_RECONSTRUCTION_TOLERANCE) {
        exactCandidate = unrestricted;
        break;
      }
      try {
        auto solvedCandidate = CalculateRestrictedMinimum(channelPTM, infidelity, BuildBasis(candidate));
        const double unrestrictedNegativity = CalculateDistributionProxyNegativity(unrestricted);
        const double candidateNegativity = CalculateDistributionProxyNegativity(solvedCandidate);
        const double normalizedReconstructionError = NormalizedReconstructionError(solvedCandidate, channelPTM);
        if (normalizedReconstructionError <= STABLE_DISTRIBUTION_NORMALIZED_RECONSTRUCTION_TOLERANCE &&
            candidateNegativity <=
                STABLE_DISTRIBUTION_NEGATIVITY_FACTOR * unrestrictedNegativity + STABLE_DISTRIBUTION_NEGATIVITY_SLACK) {
          exactCandidate = std::move(solvedCandidate);
          break;
        }
        lastFailure =
            "restricted candidate failed validation; normalized_reconstruction_error=" +
            ToScientificString(normalizedReconstructionError) +
            "; candidate_negativity=" + ToScientificString(candidateNegativity) + "; allowed_negativity=" +
            ToScientificString(
                STABLE_DISTRIBUTION_NEGATIVITY_FACTOR * unrestrictedNegativity + STABLE_DISTRIBUTION_NEGATIVITY_SLACK);
      } catch (const std::runtime_error& error) {
        lastFailure = error.what();
      }
      while (rankedLabelIndex < rankedLabels.size() && candidate.contains(rankedLabels[rankedLabelIndex].first)) {
        ++rankedLabelIndex;
      }
      if (rankedLabelIndex >= rankedLabels.size()) {
        throw std::runtime_error(
            "ChannelBase::ConstructStableChannelDistributionRegions: unable to construct a validated compact support "
            "at infidelity " +
            ToScientificString(infidelity) + "; unrestricted_normalized_reconstruction_error=" +
            ToScientificString(NormalizedReconstructionError(unrestricted, channelPTM)) +
            "; unrestricted_size=" + std::to_string(unrestricted.size()) +
            "; candidate_size=" + std::to_string(candidate.size()) + "; last_failure=" + lastFailure + ".");
      }
      candidate[rankedLabels[rankedLabelIndex].first] = unrestricted.at(rankedLabels[rankedLabelIndex].first);
      ++rankedLabelIndex;
    }

    const double unrestrictedNegativity = CalculateDistributionProxyNegativity(unrestricted);
    bool removedLabel = true;
    while (removedLabel) {
      removedLabel = false;
      const double candidateGamma = 1.0 - exactCandidate.at("I");
      std::vector<std::pair<std::string, double>> removable;
      double maximumCandidateMagnitude = 0.0;
      for (const auto& [label, weight] : exactCandidate) {
        if (label != "I") {
          maximumCandidateMagnitude = std::max(maximumCandidateMagnitude, std::abs(weight / candidateGamma));
          removable.emplace_back(label, std::abs(weight / candidateGamma));
        }
      }
      std::sort(removable.begin(), removable.end(), [](const auto& lhs, const auto& rhs) {
        if (lhs.second != rhs.second) {
          return lhs.second < rhs.second;
        }
        return lhs.first < rhs.first;
      });
      for (const auto& [label, magnitude] : removable) {
        if (magnitude >= STABLE_DISTRIBUTION_RELATIVE_CANDIDATE_THRESHOLD * maximumCandidateMagnitude) {
          break;
        }
        auto reduced = exactCandidate;
        reduced.erase(label);
        try {
          const auto reducedDistribution = CalculateRestrictedMinimum(channelPTM, infidelity, BuildBasis(reduced));
          const double reducedNegativity = CalculateDistributionProxyNegativity(reducedDistribution);
          if (NormalizedReconstructionError(reducedDistribution, channelPTM) <=
                  STABLE_DISTRIBUTION_NORMALIZED_RECONSTRUCTION_TOLERANCE &&
              reducedNegativity <= STABLE_DISTRIBUTION_NEGATIVITY_FACTOR * unrestrictedNegativity +
                      STABLE_DISTRIBUTION_NEGATIVITY_SLACK) {
            exactCandidate = reducedDistribution;
            removedLabel = true;
          }
        } catch (const std::runtime_error&) {
        }
      }
    }
    auto cleanedCandidate = TryRemoveNumericallyZeroReferenceLabels(infidelity, std::move(exactCandidate));
    if (!cleanedCandidate) {
      throw std::runtime_error(
          "ChannelBase::ConstructStableChannelDistributionRegions: unable to remove numerically zero reference labels "
          "at infidelity " +
          ToScientificString(infidelity) + ".");
    }
    return std::move(*cleanedCandidate);
  };

  std::vector<double> validationInfidelities = GenerateRange(
      minimumChannelInfidelity, maximumStableDistributionInfidelity, STABLE_DISTRIBUTION_VALIDATION_RESOLUTION, true);
  for (double& infidelity : validationInfidelities) {
    infidelity = RepresentativeDouble(QuantizeDouble(infidelity));
  }
  const std::int64_t referenceLane = QuantizeDouble(STABLE_DISTRIBUTION_REFERENCE_INFIDELITY);
  bool containsReference = false;
  for (const double infidelity : validationInfidelities) {
    if (QuantizeDouble(infidelity) == referenceLane) {
      containsReference = true;
      break;
    }
  }
  if (!containsReference && STABLE_DISTRIBUTION_REFERENCE_INFIDELITY >= minimumChannelInfidelity &&
      STABLE_DISTRIBUTION_REFERENCE_INFIDELITY <= maximumStableDistributionInfidelity) {
    validationInfidelities.push_back(STABLE_DISTRIBUTION_REFERENCE_INFIDELITY);
    std::sort(validationInfidelities.begin(), validationInfidelities.end());
  }

  ////////////////////////////////////////////////////////////
  /// @struct RegionDraft
  /// @brief Candidate contiguous validation region before final reference selection.
  ////////////////////////////////////////////////////////////
  struct RegionDraft {
      ////////////////////////////////////////////////////////////
      /// @brief Indices into the sorted validation-infidelity grid covered by this draft.
      ////////////////////////////////////////////////////////////
      std::vector<std::size_t> validationIndices;

      ////////////////////////////////////////////////////////////
      /// @brief Quantized infidelity at which the draft's reference coefficients were solved.
      ////////////////////////////////////////////////////////////
      std::int64_t referenceLane = 0;

      ////////////////////////////////////////////////////////////
      /// @brief Signed reference coefficients defining the draft's restricted support.
      ////////////////////////////////////////////////////////////
      std::unordered_map<std::string, double> referenceDistribution;
  };
  const auto SolveWithReference = [&](double infidelity, const std::unordered_map<std::string, double>& reference) {
    if (approximationTolerance > 0.0) {
      try {
        const double referenceNegativity = CalculateDistributionProxyNegativity(reference);
        const auto reconstructed =
            ReconstructDistributionPTM(reference, stabilizerPTMs, GetChannelPTM(infidelity).rows());
        const double referenceInfidelity = CalculateChannelInfidelity(reconstructed);
        if (referenceInfidelity > 0.0) {
          auto candidate = reference;
          double nonidentity = 0.0;
          for (auto& [label, weight] : candidate) {
            if (label != "I") {
              weight *= infidelity / referenceInfidelity;
              nonidentity += weight;
            }
          }
          candidate["I"] = 1.0 - nonidentity;
          const double bound =
              ((referenceNegativity == 0.0)
                   ? 0.0
                   : CalculateDistributionProxyNegativity(GetUnrestrictedDistribution(infidelity)) +
                       STABLE_DISTRIBUTION_NEGATIVITY_SLACK);
          if (CertifyApproximateDistribution(
                  candidate, bound, stabilizerPTMs, GetChannelPTM(infidelity), infidelity, approximationTolerance)) {
            return candidate;
          }
        }
      } catch (const std::exception&) {
      }
      auto distribution = CalculateRestrictedMinimum(GetChannelPTM(infidelity), infidelity, BuildBasis(reference));
      try {
        const auto approximatePTM =
            ReconstructDistributionPTM(distribution, stabilizerPTMs, GetChannelPTM(infidelity).rows());
        auto continued = ChannelCalculationsStabilizeRestrictedDistributionByContinuation(
            approximatePTM, distribution, reference, BuildBasis(reference));
        const double bound = CalculateDistributionProxyNegativity(GetUnrestrictedDistribution(infidelity));
        if (CertifyApproximateDistribution(
                continued,
                bound + STABLE_DISTRIBUTION_NEGATIVITY_SLACK,
                stabilizerPTMs,
                GetChannelPTM(infidelity),
                infidelity,
                approximationTolerance)) {
          return continued;
        }
      } catch (const std::runtime_error&) {
      }
      return distribution;
    }
    return CalculateRestrictedChannelDistribution(GetChannelPTM(infidelity), infidelity, reference, stabilizerPTMs);
  };
  const auto SolveTarget = [&](std::size_t validationIndex,
                               std::int64_t continuationReferenceLane,
                               const std::unordered_map<std::string, double>& reference) {
    const double infidelity = validationInfidelities.at(validationIndex);
    if (QuantizeDouble(infidelity) == continuationReferenceLane) {
      return reference;
    }
    return SolveWithReference(infidelity, reference);
  };
  const auto EnlargesResidualSpan = [&](const std::unordered_map<std::string, double>& support,
                                        const std::string& label) {
    const Eigen::MatrixXd& identityPTM = stabilizerPTMs.at("I");
    Eigen::MatrixXd columns(
        identityPTM.size(), CheckedIntegerCast<Eigen::Index>(support.size() + 1, "stable support span column count"));
    Eigen::Index columnCount = 0;
    for (const auto& [supportLabel, coefficient] : support) {
      if (supportLabel != "I") {
        columns.col(columnCount++) = (stabilizerPTMs.at(supportLabel) - identityPTM).reshaped();
      }
    }
    if (columnCount == 0) {
      return true;
    }
    const auto SpanRank = [](const Eigen::MatrixXd& spanColumns) {
      auto decomposition = spanColumns.completeOrthogonalDecomposition();
      decomposition.setThreshold(SPAN_RANK_THRESHOLD);
      return decomposition.rank();
    };
    const Eigen::Index supportRank = SpanRank(columns.leftCols(columnCount));
    columns.col(columnCount) = (stabilizerPTMs.at(label) - identityPTM).reshaped();
    return SpanRank(columns.leftCols(columnCount + 1)) > supportRank;
  };
  const auto TryExtend = [&](RegionDraft& draft,
                             std::size_t validationIndex,
                             std::int64_t& continuationReferenceLane,
                             std::unordered_map<std::string, double>& continuationReferenceDistribution) {
    try {
      continuationReferenceDistribution =
          SolveTarget(validationIndex, continuationReferenceLane, continuationReferenceDistribution);
      continuationReferenceLane = QuantizeDouble(validationInfidelities.at(validationIndex));
      draft.validationIndices.push_back(validationIndex);
      std::sort(draft.validationIndices.begin(), draft.validationIndices.end());
      return true;
    } catch (const std::runtime_error&) {
    }

    const double targetInfidelity = validationInfidelities.at(validationIndex);
    auto expandedLabels = draft.referenceDistribution;
    const auto& witnessDistribution = GetUnrestrictedDistribution(targetInfidelity);
    const double witnessGamma = 1.0 - witnessDistribution.at("I");
    double maximumWitnessMagnitude = 0.0;
    std::vector<std::pair<std::string, double>> absentWitnessLabels;
    for (const auto& [label, coefficient] : witnessDistribution) {
      if (label == "I") {
        continue;
      }
      const double magnitude = std::abs(coefficient / witnessGamma);
      maximumWitnessMagnitude = std::max(maximumWitnessMagnitude, magnitude);
      if (!expandedLabels.contains(label)) {
        absentWitnessLabels.emplace_back(label, magnitude);
      }
    }
    std::sort(absentWitnessLabels.begin(), absentWitnessLabels.end(), [](const auto& lhs, const auto& rhs) {
      if (lhs.second != rhs.second) {
        return lhs.second > rhs.second;
      }
      return lhs.first < rhs.first;
    });
    std::size_t nextWitnessIndex = 0;
    while (nextWitnessIndex < absentWitnessLabels.size() &&
           absentWitnessLabels[nextWitnessIndex].second >=
               STABLE_DISTRIBUTION_RELATIVE_CANDIDATE_THRESHOLD * maximumWitnessMagnitude) {
      const std::string& label = absentWitnessLabels[nextWitnessIndex].first;
      if (EnlargesResidualSpan(expandedLabels, label)) {
        expandedLabels[label] = witnessDistribution.at(label);
      }
      ++nextWitnessIndex;
    }
    const auto TryExpandedSupport = [&]() {
      const std::size_t seedIndex = draft.validationIndices.at(draft.validationIndices.size() / 2);
      const double seedInfidelity = validationInfidelities.at(seedIndex);
      auto coherentReference =
          CalculateRestrictedMinimum(GetChannelPTM(seedInfidelity), seedInfidelity, BuildBasis(expandedLabels));
      std::vector<std::size_t> indices = draft.validationIndices;
      indices.push_back(validationIndex);
      std::sort(indices.begin(), indices.end());
      std::unordered_map<std::string, double> targetDistribution;
      for (const std::size_t index : indices) {
        auto solvedDistribution = SolveTarget(index, QuantizeDouble(seedInfidelity), coherentReference);
        if (index == validationIndex) {
          targetDistribution = std::move(solvedDistribution);
        }
      }
      draft.referenceDistribution = std::move(coherentReference);
      draft.referenceLane = QuantizeDouble(seedInfidelity);
      draft.validationIndices = std::move(indices);
      continuationReferenceLane = QuantizeDouble(targetInfidelity);
      continuationReferenceDistribution = std::move(targetDistribution);
      return true;
    };
    while (true) {
      try {
        if (TryExpandedSupport()) {
          return true;
        }
      } catch (const std::runtime_error&) {
      }
      bool enlargedSpan = false;
      while (!enlargedSpan && nextWitnessIndex < absentWitnessLabels.size()) {
        const std::string& label = absentWitnessLabels[nextWitnessIndex].first;
        if (EnlargesResidualSpan(expandedLabels, label)) {
          expandedLabels[label] = witnessDistribution.at(label);
          enlargedSpan = true;
        }
        ++nextWitnessIndex;
      }
      if (!enlargedSpan) {
        return false;
      }
    }
  };

  std::vector<bool> covered(validationInfidelities.size(), false);
  std::vector<RegionDraft> drafts;
  while (std::find(covered.begin(), covered.end(), false) != covered.end()) {
    std::size_t firstUncovered = 0;
    while (covered[firstUncovered]) {
      ++firstUncovered;
    }
    std::size_t lastUncovered = firstUncovered;
    while (lastUncovered + 1 < covered.size() && !covered[lastUncovered + 1]) {
      ++lastUncovered;
    }
    std::size_t seedIndex = (firstUncovered + lastUncovered) / 2;
    if (drafts.empty()) {
      const auto referenceIt =
          std::min_element(validationInfidelities.begin(), validationInfidelities.end(), [](double lhs, double rhs) {
            return std::abs(std::log(lhs / STABLE_DISTRIBUTION_REFERENCE_INFIDELITY)) <
                std::abs(std::log(rhs / STABLE_DISTRIBUTION_REFERENCE_INFIDELITY));
          });
      seedIndex = CheckedIntegerCast<std::size_t>(
          std::distance(validationInfidelities.begin(), referenceIt), "stable region seed index");
    } else {
      const std::size_t referenceIndex = CheckedIntegerCast<std::size_t>(
          std::distance(
              validationInfidelities.begin(),
              std::min_element(
                  validationInfidelities.begin(),
                  validationInfidelities.end(),
                  [](double lhs, double rhs) {
                    return std::abs(std::log(lhs / STABLE_DISTRIBUTION_REFERENCE_INFIDELITY)) <
                        std::abs(std::log(rhs / STABLE_DISTRIBUTION_REFERENCE_INFIDELITY));
                  })),
          "stable region reference index");
      seedIndex = ((lastUncovered < referenceIndex) ? lastUncovered : firstUncovered);
    }
    if (drafts.empty() && approximationTolerance > 0.0) {
      seedIndex = firstUncovered;
    }
    const double seedInfidelity = validationInfidelities.at(seedIndex);
    std::unordered_map<std::string, double> seedDistribution;
    if (!drafts.empty()) {
      const auto nearestDraftIt =
          std::min_element(drafts.begin(), drafts.end(), [seedIndex](const RegionDraft& lhs, const RegionDraft& rhs) {
            const std::size_t lhsDistance =
                ((seedIndex < lhs.validationIndices.front()) ? lhs.validationIndices.front() - seedIndex
                                                             : seedIndex - lhs.validationIndices.back());
            const std::size_t rhsDistance =
                ((seedIndex < rhs.validationIndices.front()) ? rhs.validationIndices.front() - seedIndex
                                                             : seedIndex - rhs.validationIndices.back());
            return lhsDistance < rhsDistance;
          });
      try {
        seedDistribution = CalculateRestrictedMinimum(
            GetChannelPTM(seedInfidelity), seedInfidelity, BuildBasis(nearestDraftIt->referenceDistribution));
      } catch (const std::runtime_error&) {
      }
    }
    if (seedDistribution.empty()) {
      seedDistribution = ConstructCompactReference(seedInfidelity);
    }
    RegionDraft draft{{seedIndex}, QuantizeDouble(seedInfidelity), std::move(seedDistribution)};
    covered[seedIndex] = true;
    std::int64_t lowerContinuationLane = draft.referenceLane;
    auto lowerContinuationDistribution = draft.referenceDistribution;
    for (std::size_t index = seedIndex; index > firstUncovered;) {
      --index;
      if (!TryExtend(draft, index, lowerContinuationLane, lowerContinuationDistribution)) {
        break;
      }
      covered[index] = true;
    }
    std::int64_t upperContinuationLane = draft.referenceLane;
    auto upperContinuationDistribution = draft.referenceDistribution;
    for (std::size_t index = seedIndex + 1; index <= lastUncovered; ++index) {
      if (covered[index]) {
        continue;
      }
      if (!TryExtend(draft, index, upperContinuationLane, upperContinuationDistribution)) {
        break;
      }
      covered[index] = true;
    }
    drafts.push_back(std::move(draft));
  }

  std::sort(drafts.begin(), drafts.end(), [](const RegionDraft& lhs, const RegionDraft& rhs) {
    return lhs.validationIndices.front() < rhs.validationIndices.front();
  });

  ////////////////////////////////////////////////////////////
  /// @struct ReferenceCandidate
  /// @brief Possible reference ranked by normalized support magnitude and negativity.
  ////////////////////////////////////////////////////////////
  struct ReferenceCandidate {
      ////////////////////////////////////////////////////////////
      /// @brief Quantized WRST infidelity for this candidate.
      ////////////////////////////////////////////////////////////
      std::int64_t lane = 0;

      ////////////////////////////////////////////////////////////
      /// @brief Smallest absolute normalized nonidentity coefficient.
      ////////////////////////////////////////////////////////////
      double minimumMagnitude = 0.0;

      ////////////////////////////////////////////////////////////
      /// @brief Worst conditional sampling ratio over the regional target grid.
      ////////////////////////////////////////////////////////////
      double samplingEnvelope = 1.0;

      ////////////////////////////////////////////////////////////
      /// @brief Conditional nonidentity quasiprobability negativity.
      ////////////////////////////////////////////////////////////
      double negativity = 0.0;

      ////////////////////////////////////////////////////////////
      /// @brief Signed coefficients solved at the candidate lane.
      ////////////////////////////////////////////////////////////
      std::unordered_map<std::string, double> distribution;
  };
  const auto SamplingEnvelope = [](const auto& reference, const auto& target) {
    double referenceSum = 0.0;
    double targetSum = 0.0;
    for (const auto& [label, weight] : reference) {
      if (label != "I") {
        referenceSum += std::abs(weight);
      }
    }
    for (const auto& [label, weight] : target) {
      if (label != "I") {
        targetSum += std::abs(weight);
      }
    }
    double envelope = 1.0;
    for (const auto& [label, weight] : target) {
      if (label == "I" || weight == 0.0) {
        continue;
      }
      const double referenceWeight = (reference.contains(label) ? std::abs(reference.at(label)) : 0.0);
      if (!(referenceWeight > 0.0)) {
        return std::numeric_limits<double>::infinity();
      }
      envelope = std::max(envelope, std::abs(weight) / targetSum * referenceSum / referenceWeight);
    }
    return envelope;
  };
  const auto ImproveRegionalSampling = [&](RegionDraft& draft) {
    if (approximationTolerance > 0.0) {
      return;
    }
    try {
      std::vector<std::unordered_map<std::string, double>> originalTargets;
      double originalEnvelope = 1.0;
      for (const auto index : draft.validationIndices) {
        originalTargets.push_back(SolveTarget(index, draft.referenceLane, draft.referenceDistribution));
        originalEnvelope =
            std::max(originalEnvelope, SamplingEnvelope(draft.referenceDistribution, originalTargets.back()));
      }
      if (originalEnvelope <= STABLE_DISTRIBUTION_ENVELOPE_EXPANSION_THRESHOLD) {
        return;
      }
      auto expanded = draft.referenceDistribution;
      const auto count = draft.validationIndices.size();
      for (const auto offset : {std::size_t{0}, count / 2, count - 1}) {
        const auto& witness =
            GetUnrestrictedDistribution(validationInfidelities.at(draft.validationIndices.at(offset)));
        double maximumMagnitude = 0.0;
        for (const auto& [label, coefficient] : witness) {
          if (label != "I") {
            maximumMagnitude = std::max(maximumMagnitude, std::abs(coefficient));
          }
        }
        for (const auto& [label, coefficient] : witness) {
          if (label == "I" ||
              std::abs(coefficient) >= STABLE_DISTRIBUTION_RELATIVE_CANDIDATE_THRESHOLD * maximumMagnitude) {
            expanded.try_emplace(label, coefficient);
          }
        }
      }
      const auto basis = BuildBasis(expanded);
      const double referenceInfidelity = RepresentativeDouble(draft.referenceLane);
      const auto& referencePTM = GetChannelPTM(referenceInfidelity);
      auto minimum = CalculateRestrictedMinimum(referencePTM, referenceInfidelity, basis);
      const double bound = STABLE_DISTRIBUTION_NEGATIVITY_FACTOR *
              CalculateDistributionProxyNegativity(GetUnrestrictedDistribution(referenceInfidelity)) +
          STABLE_DISTRIBUTION_NEGATIVITY_SLACK;
      if (CalculateDistributionProxyNegativity(minimum) > bound) {
        return;
      }
      std::vector<std::unordered_map<std::string, double>> targets;
      for (std::size_t offset = 0; offset < count; ++offset) {
        const double infidelity = validationInfidelities.at(draft.validationIndices.at(offset));
        auto distribution = CalculateRestrictedMinimum(GetChannelPTM(infidelity), infidelity, basis);
        if (CalculateDistributionProxyNegativity(distribution) >
            STABLE_DISTRIBUTION_NEGATIVITY_FACTOR * CalculateDistributionProxyNegativity(originalTargets[offset]) +
                STABLE_DISTRIBUTION_NEGATIVITY_SLACK) {
          return;
        }
        targets.push_back(std::move(distribution));
      }
      auto reference = CalculateRestrictedReferenceChannelDistribution(referencePTM, minimum, targets, bound, basis);
      std::erase_if(reference, [&](const auto& entry) {
        return entry.first != "I" && entry.second == 0.0 &&
            std::all_of(targets.begin(), targets.end(), [&](const auto& target) {
                 return !target.contains(entry.first) || target.at(entry.first) == 0.0;
               });
      });
      if (!ChannelBaseHasStableReferenceCoefficientMagnitudes(reference)) {
        return;
      }
      double candidateEnvelope = 1.0;
      for (std::size_t offset = 0; offset < count; ++offset) {
        const auto target = SolveTarget(draft.validationIndices[offset], draft.referenceLane, reference);
        if (CalculateDistributionProxyNegativity(target) >
            STABLE_DISTRIBUTION_NEGATIVITY_FACTOR * CalculateDistributionProxyNegativity(originalTargets[offset]) +
                STABLE_DISTRIBUTION_NEGATIVITY_SLACK) {
          return;
        }
        candidateEnvelope = std::max(candidateEnvelope, SamplingEnvelope(reference, target));
      }
      if (candidateEnvelope + STABLE_DISTRIBUTION_ENVELOPE_IMPROVEMENT_MARGIN < originalEnvelope) {
        draft.referenceDistribution = std::move(reference);
      }
    } catch (const std::runtime_error&) {
    }
  };
  const auto TrySelectStableReference = [&](RegionDraft& draft) {
    std::vector<ReferenceCandidate> candidates;
    for (const std::size_t index : draft.validationIndices) {
      try {
        auto distribution = SolveTarget(index, draft.referenceLane, draft.referenceDistribution);
        candidates.push_back(
            {QuantizeDouble(validationInfidelities.at(index)),
             MinimumNormalizedMagnitude(distribution),
             1.0,
             CalculateDistributionProxyNegativity(distribution),
             std::move(distribution)});
      } catch (const std::runtime_error&) {
      }
    }
    if (approximationTolerance > 0.0 && !candidates.empty()) {
      std::unordered_map<std::string, double> sharedProbabilities;
      for (const auto& candidate : candidates) {
        double total = 0.0;
        for (const auto& [label, weight] : candidate.distribution) {
          if (label != "I") {
            total += std::abs(weight);
          }
        }
        for (const auto& [label, weight] : candidate.distribution) {
          if (label != "I") {
            sharedProbabilities[label] += std::abs(weight) / total / static_cast<double>(candidates.size());
          }
        }
      }
      for (auto& candidate : candidates) {
        const double gamma = 1.0 - candidate.distribution.at("I");
        std::unordered_map<std::string, double> mixture{{"I", 1.0 - gamma}};
        for (const auto& [label, probability] : sharedProbabilities) {
          if (probability > 0.0) {
            mixture[label] = gamma * probability;
          }
        }
        const double infidelity = RepresentativeDouble(candidate.lane);
        if (auto calibrated = CalibrateApproximateDistributionInfidelity(
                mixture, 0.0, stabilizerPTMs, GetChannelPTM(infidelity), infidelity, approximationTolerance)) {
          candidate.distribution = std::move(*calibrated);
          candidate.minimumMagnitude = MinimumNormalizedMagnitude(candidate.distribution);
          candidate.negativity = 0.0;
        }
      }
    }
    for (auto& candidate : candidates) {
      for (const auto& target : candidates) {
        candidate.samplingEnvelope =
            std::max(candidate.samplingEnvelope, SamplingEnvelope(candidate.distribution, target.distribution));
      }
    }
    std::sort(candidates.begin(), candidates.end(), [](const ReferenceCandidate& lhs, const ReferenceCandidate& rhs) {
      if (lhs.samplingEnvelope != rhs.samplingEnvelope) {
        return lhs.samplingEnvelope < rhs.samplingEnvelope;
      }
      if (lhs.minimumMagnitude != rhs.minimumMagnitude) {
        return lhs.minimumMagnitude > rhs.minimumMagnitude;
      }
      if (lhs.negativity != rhs.negativity) {
        return lhs.negativity < rhs.negativity;
      }
      const std::int64_t referenceLane = QuantizeDouble(STABLE_DISTRIBUTION_REFERENCE_INFIDELITY);
      const auto lhsDistance = std::abs(lhs.lane - referenceLane);
      const auto rhsDistance = std::abs(rhs.lane - referenceLane);
      if (lhsDistance != rhsDistance) {
        return lhsDistance < rhsDistance;
      }
      return lhs.lane < rhs.lane;
    });
    for (auto& candidate : candidates) {
      try {
        auto cleanedDistribution = TryRemoveNumericallyZeroReferenceLabels(
            RepresentativeDouble(candidate.lane), std::move(candidate.distribution));
        if (!cleanedDistribution) {
          continue;
        }
        candidate.distribution = std::move(*cleanedDistribution);
        for (const std::size_t index : draft.validationIndices) {
          (void)SolveTarget(index, candidate.lane, candidate.distribution);
        }
        draft.referenceDistribution = std::move(candidate.distribution);
        draft.referenceLane = candidate.lane;
        return true;
      } catch (const std::runtime_error&) {
      }
    }
    return false;
  };

  for (std::size_t draftIndex = 0; draftIndex < drafts.size();) {
    ImproveRegionalSampling(drafts[draftIndex]);
    if (TrySelectStableReference(drafts[draftIndex])) {
      ++draftIndex;
      continue;
    }

    const auto& validationIndices = drafts[draftIndex].validationIndices;
    if (validationIndices.size() == 1) {
      const double infidelity = validationInfidelities.at(validationIndices.front());
      try {
        drafts[draftIndex].referenceDistribution = ConstructCompactReference(infidelity);
        drafts[draftIndex].referenceLane = QuantizeDouble(infidelity);
      } catch (const std::runtime_error& error) {
        throw std::runtime_error(
            "ChannelBase::ConstructStableChannelDistributionRegions: no numerically stable reference distribution "
            "exists at infidelity " +
            ToScientificString(infidelity) + ": " + error.what());
      }
      ++draftIndex;
      continue;
    }

    // No reference lane has stable nonzero support across the whole draft.
    // Split it and independently select a reference for each contiguous half.
    const std::size_t splitOffset = validationIndices.size() / 2;
    RegionDraft rightDraft = drafts[draftIndex];
    rightDraft.validationIndices.assign(
        validationIndices.begin() + CheckedIntegerCast<std::ptrdiff_t>(splitOffset, "stable reference split offset"),
        validationIndices.end());
    drafts[draftIndex].validationIndices.erase(
        drafts[draftIndex].validationIndices.begin() +
            CheckedIntegerCast<std::ptrdiff_t>(splitOffset, "stable reference split offset"),
        drafts[draftIndex].validationIndices.end());
    drafts.insert(
        drafts.begin() + CheckedIntegerCast<std::ptrdiff_t>(draftIndex + 1, "stable reference split insertion index"),
        std::move(rightDraft));
  }

  std::vector<std::int64_t> boundaries;
  std::size_t insertedBridgeCount = 0;
  while (true) {
    boundaries.clear();
    boundaries.reserve(drafts.size() + 1);
    boundaries.push_back(QuantizeDouble(minimumChannelInfidelity));
    bool insertedBridge = false;
    for (std::size_t draftIndex = 0; draftIndex + 1 < drafts.size(); ++draftIndex) {
      std::int64_t compatibleLane =
          QuantizeDouble(validationInfidelities.at(drafts[draftIndex].validationIndices.back()));
      std::int64_t incompatibleLane =
          QuantizeDouble(validationInfidelities.at(drafts[draftIndex + 1].validationIndices.front()));
      while (incompatibleLane > compatibleLane + 1) {
        const std::int64_t midpointLane = compatibleLane + (incompatibleLane - compatibleLane) / 2;
        const double midpoint = RepresentativeDouble(midpointLane);
        try {
          (void)SolveWithReference(midpoint, drafts[draftIndex].referenceDistribution);
          compatibleLane = midpointLane;
        } catch (const std::runtime_error&) {
          incompatibleLane = midpointLane;
        }
      }
      const std::int64_t boundaryLane = compatibleLane + 1;
      bool rightRegionCoversBoundary = (boundaryLane == drafts[draftIndex + 1].referenceLane);
      if (!rightRegionCoversBoundary) {
        try {
          (void)SolveWithReference(RepresentativeDouble(boundaryLane), drafts[draftIndex + 1].referenceDistribution);
          rightRegionCoversBoundary = true;
        } catch (const std::runtime_error&) {
        }
      }
      if (!rightRegionCoversBoundary) {
        if (++insertedBridgeCount > STABLE_DISTRIBUTION_MAXIMUM_ADAPTIVE_COUNT) {
          throw std::runtime_error(
              "ChannelBase::ConstructStableChannelDistributionRegions: adaptive bridge construction did not converge.");
        }
        const double bridgeInfidelity = RepresentativeDouble(boundaryLane);
        const std::int64_t bridgeLane = QuantizeDouble(bridgeInfidelity);
        const auto insertionIt =
            std::lower_bound(validationInfidelities.begin(), validationInfidelities.end(), bridgeInfidelity);
        const std::size_t insertionIndex = CheckedIntegerCast<std::size_t>(
            std::distance(validationInfidelities.begin(), insertionIt), "stable bridge validation index");
        if (insertionIt != validationInfidelities.end() && QuantizeDouble(*insertionIt) == bridgeLane) {
          throw std::runtime_error(
              "ChannelBase::ConstructStableChannelDistributionRegions: an uncovered boundary coincides with an "
              "existing validation lane.");
        }
        validationInfidelities.insert(insertionIt, bridgeInfidelity);
        for (auto& draft : drafts) {
          for (std::size_t& validationIndex : draft.validationIndices) {
            if (validationIndex >= insertionIndex) {
              ++validationIndex;
            }
          }
        }
        auto bridgeCandidate = drafts[draftIndex].referenceDistribution;
        for (const auto& [label, coefficient] : drafts[draftIndex + 1].referenceDistribution) {
          bridgeCandidate.try_emplace(label, coefficient);
        }
        std::unordered_map<std::string, double> bridgeDistribution;
        try {
          bridgeDistribution = SolveWithReference(bridgeInfidelity, bridgeCandidate);
          if (NormalizedReconstructionError(bridgeDistribution, GetChannelPTM(bridgeInfidelity)) >
              STABLE_DISTRIBUTION_NORMALIZED_RECONSTRUCTION_TOLERANCE) {
            throw std::runtime_error("bridge basis does not reconstruct the normalized residual");
          }
          auto cleanedBridgeDistribution =
              TryRemoveNumericallyZeroReferenceLabels(bridgeInfidelity, std::move(bridgeDistribution));
          if (!cleanedBridgeDistribution) {
            throw std::runtime_error("bridge basis has numerically zero reference labels");
          }
          bridgeDistribution = std::move(*cleanedBridgeDistribution);
        } catch (const std::runtime_error&) {
          bridgeDistribution = ConstructCompactReference(bridgeInfidelity);
        }
        drafts.insert(
            drafts.begin() + CheckedIntegerCast<std::ptrdiff_t>(draftIndex + 1, "stable bridge draft index"),
            RegionDraft{{insertionIndex}, bridgeLane, std::move(bridgeDistribution)});
        insertedBridge = true;
        break;
      }
      boundaries.push_back(boundaryLane);
    }
    if (!insertedBridge) {
      boundaries.push_back(QuantizeDouble(maximumStableDistributionInfidelity) + 1);
      break;
    }
  }

  std::vector<StableChannelDistributionRegion> regions;
  regions.reserve(drafts.size());
  for (std::size_t draftIndex = 0; draftIndex < drafts.size(); ++draftIndex) {
    const auto& draft = drafts[draftIndex];
    regions.push_back(
        {boundaries[draftIndex], boundaries[draftIndex + 1], draft.referenceLane, draft.referenceDistribution});
  }

  std::size_t adaptiveValidationSplitCount = 0;
  while (true) {
    bool splitRegion = false;
    for (std::size_t regionIndex = 0; regionIndex < regions.size(); ++regionIndex) {
      auto& region = regions[regionIndex];
      const double lowerValue = RepresentativeDouble(region.minimumChannelInfidelityLane);
      const double upperValue = RepresentativeDouble(region.maximumChannelInfidelityLaneExclusive - 1);
      std::vector<double> probes{
          lowerValue,
          upperValue,
          RepresentativeDouble(region.referenceChannelInfidelityLane),
          std::sqrt(lowerValue * upperValue)};
      for (const double validationInfidelity : validationInfidelities) {
        const std::int64_t lane = QuantizeDouble(validationInfidelity);
        if (lane >= region.minimumChannelInfidelityLane && lane < region.maximumChannelInfidelityLaneExclusive) {
          probes.push_back(validationInfidelity);
        }
      }
      for (std::size_t probeIndex = 1; probeIndex <= STABLE_DISTRIBUTION_INTERIOR_PROBE_COUNT; ++probeIndex) {
        const double fraction =
            static_cast<double>(probeIndex) / static_cast<double>(STABLE_DISTRIBUTION_INTERIOR_PROBE_COUNT + 1);
        probes.push_back(std::exp(std::log(lowerValue) + fraction * (std::log(upperValue) - std::log(lowerValue))));
      }
      for (double& probe : probes) {
        probe = RepresentativeDouble(QuantizeDouble(probe));
      }
      std::sort(probes.begin(), probes.end());
      probes.erase(
          std::unique(
              probes.begin(),
              probes.end(),
              [](double lhs, double rhs) { return QuantizeDouble(lhs) == QuantizeDouble(rhs); }),
          probes.end());

      double precedingCompatibleValue = lowerValue;
      for (const double probe : probes) {
        const std::int64_t probeLane = QuantizeDouble(probe);
        bool compatible = (probeLane == region.referenceChannelInfidelityLane);
        if (!compatible) {
          try {
            (void)SolveWithReference(probe, region.referenceDistribution);
            compatible = true;
          } catch (const std::runtime_error&) {
          }
        }
        if (compatible) {
          precedingCompatibleValue = probe;
          continue;
        }

        if (++adaptiveValidationSplitCount > STABLE_DISTRIBUTION_MAXIMUM_ADAPTIVE_COUNT) {
          throw std::runtime_error(
              "ChannelBase::ConstructStableChannelDistributionRegions: adaptive interior validation did not converge "
              "at " +
              ToScientificString(probe) + ".");
        }
        if (probeLane <= region.referenceChannelInfidelityLane) {
          const double replacementInfidelity = lowerValue;
          region.referenceChannelInfidelityLane = QuantizeDouble(replacementInfidelity);
          region.referenceDistribution = ConstructCompactReference(replacementInfidelity);
          splitRegion = true;
          break;
        }

        double compatibleValue = precedingCompatibleValue;
        double incompatibleValue = probe;
        while (std::abs(std::log(incompatibleValue / compatibleValue)) > STABLE_DISTRIBUTION_BOUNDARY_LOG_TOLERANCE) {
          const double midpoint = std::sqrt(compatibleValue * incompatibleValue);
          try {
            (void)SolveWithReference(midpoint, region.referenceDistribution);
            compatibleValue = midpoint;
          } catch (const std::runtime_error&) {
            incompatibleValue = midpoint;
          }
        }
        const std::int64_t splitLane = QuantizeDouble(compatibleValue) + 1;
        if (splitLane <= region.minimumChannelInfidelityLane ||
            splitLane >= region.maximumChannelInfidelityLaneExclusive) {
          throw std::runtime_error(
              "ChannelBase::ConstructStableChannelDistributionRegions: interior validation produced an invalid region "
              "boundary.");
        }
        const std::int64_t previousMaximumLane = region.maximumChannelInfidelityLaneExclusive;
        region.maximumChannelInfidelityLaneExclusive = splitLane;
        const double newReferenceInfidelity = RepresentativeDouble(splitLane);
        regions.insert(
            regions.begin() +
                CheckedIntegerCast<std::ptrdiff_t>(regionIndex + 1, "stable validation split region index"),
            StableChannelDistributionRegion{
                splitLane, previousMaximumLane, splitLane, ConstructCompactReference(newReferenceInfidelity)});
        splitRegion = true;
        break;
      }
      if (splitRegion) {
        break;
      }
    }
    if (!splitRegion) {
      break;
    }
  }

  return regions;
}

const std::unordered_map<std::string, double>& ChannelBase::GetSamplingDistribution(
    double channelInfidelity,
    std::size_t numQubits,
    double approximationTolerance) const {
  if (!IsFiniteDistributionDouble(approximationTolerance) || approximationTolerance < 0.0 ||
      approximationTolerance > 1.0) {
    throw std::invalid_argument(
        "ChannelBase::GetSamplingDistribution: approximation tolerance must be finite and in [0, 1].");
  }
  if (approximationTolerance > 0.0) {
    const std::int64_t toleranceLane = QuantizeDouble(approximationTolerance);
    const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
    auto& approximateCache = cachedApproximateSamplingDistributions[toleranceLane][numQubits];
    const auto cachedIt = approximateCache.find(infidelityLane);
    if (cachedIt != approximateCache.end()) {
      return cachedIt->second;
    }
    const auto expectedSamplingDistribution =
        CalculateSamplingDistribution(GetQuasiDistribution(channelInfidelity, numQubits, approximationTolerance));
    const auto SamplingDistributionMatches =
        [&expectedSamplingDistribution](const std::unordered_map<std::string, double>& candidate) {
          if (candidate.size() != expectedSamplingDistribution.size()) {
            return false;
          }
          double probabilitySum = 0.0;
          for (const auto& [label, probability] : candidate) {
            const auto expectedIt = expectedSamplingDistribution.find(label);
            if (expectedIt == expectedSamplingDistribution.end() || !IsFiniteDistributionDouble(probability) ||
                probability < 0.0 ||
                std::abs(probability - expectedIt->second) > STORED_SAMPLING_DISTRIBUTION_MATCH_TOLERANCE) {
              return false;
            }
            probabilitySum += probability;
          }
          return std::abs(probabilitySum - 1.0) <= STORED_SAMPLING_DISTRIBUTION_MATCH_TOLERANCE;
        };
    try {
      auto storedDistribution =
          LoadApproximateSamplingDistributionFromFile(channelInfidelity, numQubits, approximationTolerance);
      if (SamplingDistributionMatches(storedDistribution)) {
        return approximateCache.insert_or_assign(infidelityLane, std::move(storedDistribution)).first->second;
      }
    } catch (const std::runtime_error&) {
    }
    SaveApproximateSamplingDistributionToFile(
        channelInfidelity, numQubits, approximationTolerance, expectedSamplingDistribution);
    return approximateCache.insert_or_assign(infidelityLane, expectedSamplingDistribution).first->second;
  }
  const std::int64_t infidelityLane = QuantizeDouble(channelInfidelity);
  const auto cachedQubitIt = cachedSamplingDistributions.find(numQubits);
  if (cachedQubitIt != cachedSamplingDistributions.end()) {
    const auto cachedDistributionIt = cachedQubitIt->second.find(infidelityLane);
    if (cachedDistributionIt != cachedQubitIt->second.end()) {
      return cachedDistributionIt->second;
    }
  }

  const bool computesDirectly = ComputesQuasiDistributionDirectly(numQubits);
  const std::vector<StableChannelDistributionRegion>* stableRegions = nullptr;
  if (numQubits <= 2 && infidelityLane > 0 && !computesDirectly) {
    stableRegions = &GetStableChannelDistributionRegions(
        numQubits,
        std::max(MINIMUM_STABLE_DISTRIBUTION_UPPER_INFIDELITY, channelInfidelity),
        0.0,
        std::min(MINIMUM_STABLE_DISTRIBUTION_INFIDELITY, channelInfidelity));
  }
  const bool checksQuasiSupport =
      ((computesDirectly && numQubits <= 2 && infidelityLane > 0) ||
       (stableRegions != nullptr && infidelityLane < stableRegions->back().maximumChannelInfidelityLaneExclusive));
  const auto SupportMatchesQuasi = [&](const std::unordered_map<std::string, double>& distribution) {
    if (!checksQuasiSupport) {
      return true;
    }
    const auto quasiDistribution = GetQuasiDistribution(channelInfidelity, numQubits, approximationTolerance);
    if (distribution.size() != quasiDistribution.size()) {
      return false;
    }
    for (const auto& [label, probability] : distribution) {
      (void)(probability);
      if (!quasiDistribution.contains(label)) {
        return false;
      }
    }
    return true;
  };
  auto& cachedDistributionsForQubitCount = cachedSamplingDistributions[numQubits];
  if (HasCachedIndex(CacheIndex::SAMPLING_DISTRIBUTION, numQubits, infidelityLane)) {
    try {
      auto samplingDistribution = LoadSamplingDistributionFromFile(channelInfidelity, numQubits);
      if (SupportMatchesQuasi(samplingDistribution)) {
        auto cachedIt =
            cachedDistributionsForQubitCount.insert_or_assign(infidelityLane, std::move(samplingDistribution)).first;
        return cachedIt->second;
      }
      SetCachedIndex(CacheIndex::SAMPLING_DISTRIBUTION, numQubits, infidelityLane, false);
    } catch (const std::runtime_error&) {
      SetCachedIndex(CacheIndex::SAMPLING_DISTRIBUTION, numQubits, infidelityLane, false);
    }
  }

  const auto quasiDistribution = GetQuasiDistribution(channelInfidelity, numQubits, approximationTolerance);

  auto samplingDistribution = CalculateSamplingDistribution(quasiDistribution);
  SaveSamplingDistributionToFile(channelInfidelity, numQubits, samplingDistribution);
  auto cachedIt =
      cachedDistributionsForQubitCount.insert_or_assign(infidelityLane, std::move(samplingDistribution)).first;
  SetCachedIndex(CacheIndex::SAMPLING_DISTRIBUTION, numQubits, infidelityLane, true);

  return cachedIt->second;
}

std::tuple<double, double, std::size_t> ChannelBase::GetChannelInfidelityRange() const {
  return channelInfidelityRange;
}

std::string ChannelBase::GetChannelIdentifier(bool filesystemSafe) const {
  if (!filesystemSafe) {
    return channelIdentifier;
  }
  return SanitizeFilenameToken(channelIdentifier);
}

std::tuple<std::vector<Eigen::MatrixXcd>, double> ChannelBase::ComputeKrausOperators(
    double targetInfidelity,
    std::size_t numQubits) const {
  const double channelStrength = ComputeChannelStrengthAtTargetInfidelity(targetInfidelity, numQubits);
  return {GenerateKrausOperators(channelStrength, numQubits), channelStrength};
}

double ChannelBase::ComputeChannelStrengthAtTargetInfidelity(double targetInfidelity, std::size_t numQubits) const {
  if (!IsFiniteDistributionDouble(targetInfidelity) || targetInfidelity < 0.0 || targetInfidelity > 1.0) {
    throw std::invalid_argument(
        "ChannelBase::ComputeChannelStrengthAtTargetInfidelity: target infidelity must be in [0, 1].");
  }

  const double allowedError = std::max(
      CHANNEL_STRENGTH_ABSOLUTE_METRIC_TOLERANCE, targetInfidelity * CHANNEL_STRENGTH_RELATIVE_METRIC_TOLERANCE);
  const std::string errorContext = "ChannelBase::ComputeChannelStrengthAtTargetInfidelity for " +
      GetChannelIdentifier() + " on " + std::to_string(numQubits) + " qubits using ChannelInfidelity(WRST)";

  return SolveMonotoneChannelMetric(
      targetInfidelity,
      GetMaximumStrength(numQubits),
      allowedError,
      [&](double channelStrength) -> std::optional<double> {
        std::vector<Eigen::MatrixXcd> krausOperators;
        try {
          krausOperators = GenerateKrausOperators(channelStrength, numQubits);
        } catch (const std::exception&) {
          return std::nullopt;
        }

        return CalculateChannelInfidelity(krausOperators);
      },
      errorContext);
}

double ChannelBase::ComputeChannelStrengthAtTargetAverageInfidelity(double targetInfidelity, std::size_t numQubits)
    const {
  if (!IsFiniteDistributionDouble(targetInfidelity) || targetInfidelity < 0.0 || targetInfidelity > 1.0) {
    throw std::invalid_argument(
        "ChannelBase::ComputeChannelStrengthAtTargetAverageInfidelity: target infidelity must be in [0, 1].");
  }

  const double allowedError = std::max(
      CHANNEL_STRENGTH_ABSOLUTE_METRIC_TOLERANCE, targetInfidelity * CHANNEL_STRENGTH_RELATIVE_METRIC_TOLERANCE);
  const std::string errorContext = "ChannelBase::ComputeChannelStrengthAtTargetAverageInfidelity for " +
      GetChannelIdentifier() + " on " + std::to_string(numQubits) + " qubits using ChannelInfidelity(AVG)";

  return SolveMonotoneChannelMetric(
      targetInfidelity,
      GetMaximumStrength(numQubits),
      allowedError,
      [&](double channelStrength) -> std::optional<double> {
        std::vector<Eigen::MatrixXcd> krausOperators;
        try {
          krausOperators = GenerateKrausOperators(channelStrength, numQubits);
        } catch (const std::exception&) {
          return std::nullopt;
        }

        return CalculateAverageChannelInfidelity(krausOperators);
      },
      errorContext);
}

double ChannelBase::ResolveChannelInfidelity(
    double noiseParameter,
    std::size_t numQubits,
    const std::string& physicalMetric) const {
  if (physicalMetric == "ChannelInfidelity" || physicalMetric == "ChannelInfidelity(WRST)") {
    return noiseParameter;
  }

  if (physicalMetric != "ChannelInfidelity(AVG)") {
    throw std::invalid_argument("ResolveChannelInfidelity: unsupported physicalMetric: " + physicalMetric);
  }

  const std::int64_t noiseParameterLane = QuantizeDouble(noiseParameter);
  const auto cachedMetricIt = cachedResolvedChannelInfidelities.find(physicalMetric);
  if (cachedMetricIt != cachedResolvedChannelInfidelities.end()) {
    const auto cachedQubitIt = cachedMetricIt->second.find(numQubits);
    if (cachedQubitIt != cachedMetricIt->second.end()) {
      const auto cachedInfidelityIt = cachedQubitIt->second.find(noiseParameterLane);
      if (cachedInfidelityIt != cachedQubitIt->second.end()) {
        return cachedInfidelityIt->second;
      }
    }
  }

  const std::filesystem::path cacheFilePath = LoadResolvedChannelInfidelityCache(physicalMetric);

  auto& resolvedByQubit = cachedResolvedChannelInfidelities[physicalMetric][numQubits];
  if (resolvedByQubit.contains(noiseParameterLane)) {
    return resolvedByQubit.at(noiseParameterLane);
  }

  const double channelStrength = ComputeChannelStrengthAtTargetAverageInfidelity(noiseParameter, numQubits);
  const auto krausOperators = GenerateKrausOperators(channelStrength, numQubits);
  double resolvedWrstInfidelity = CalculateChannelInfidelity(krausOperators);
  if (resolvedWrstInfidelity < 0.0 && std::abs(resolvedWrstInfidelity) < NEGATIVE_INFIDELITY_ROUNDOFF) {
    resolvedWrstInfidelity = 0.0;
  }

  resolvedByQubit[noiseParameterLane] = resolvedWrstInfidelity;
  cachedChannelStrengths[numQubits][QuantizeDouble(resolvedWrstInfidelity)] = channelStrength;
  SaveResolvedChannelInfidelityCacheEntryToFile(cacheFilePath, numQubits, noiseParameter, resolvedWrstInfidelity);

  return resolvedWrstInfidelity;
}

double ChannelBase::GetStrength(double infidelity, std::size_t numQubits) const {
  const std::int64_t infidelityLane = QuantizeDouble(infidelity);
  const auto localQubitIt = cachedChannelStrengths.find(numQubits);
  if (localQubitIt != cachedChannelStrengths.end()) {
    const auto localStrengthIt = localQubitIt->second.find(infidelityLane);
    if (localStrengthIt != localQubitIt->second.end()) {
      return localStrengthIt->second;
    }
  }
  if (sharedCacheIndexes) {
    const auto sharedQubitIt = sharedCacheIndexes->strengths.find(numQubits);
    if (sharedQubitIt != sharedCacheIndexes->strengths.end()) {
      const auto sharedStrengthIt = sharedQubitIt->second.find(infidelityLane);
      if (sharedStrengthIt != sharedQubitIt->second.end()) {
        return sharedStrengthIt->second;
      }
    }
  }

  double channelStrength = ComputeChannelStrengthAtTargetInfidelity(infidelity, numQubits);

  cachedChannelStrengths[numQubits][infidelityLane] = channelStrength;

  std::filesystem::path cacheFilePath = GetChannelDir() / GetChannelIdentifier(true) / "channel_strength_cache.bin";
  std::scoped_lock cacheWriteLock(channelCacheWriteMutex);
  std::filesystem::create_directories(cacheFilePath.parent_path());
  ChannelBaseAppendCacheRecord(cacheFilePath, numQubits, {infidelity, channelStrength});

  return channelStrength;
}

std::vector<Eigen::MatrixXcd> ChannelBase::LoadKrausFromFile(double channelInfidelity, std::size_t numQubits) const {
  const std::filesystem::path filePath = GetChannelDir() / GetChannelIdentifier(true) / "Kraus" /
      (std::to_string(numQubits) + "q_" + std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
  if (numQubits == 0 || numQubits > CHANNEL_CACHE_MAXIMUM_QUBITS) {
    throw std::runtime_error("ChannelBase::LoadKrausFromFile: unsupported arity for " + filePath.string() + ".");
  }
  const std::string bytes = ChannelBaseReadFileBytes(filePath);
  const std::uint64_t expectedDimension = std::uint64_t{1} << numQubits;
  const std::size_t matrixBytes = sizeof(std::complex<double>) * expectedDimension * expectedDimension;
  std::uint64_t serializedDimension = 0;
  if (bytes.size() >= sizeof(serializedDimension)) {
    std::memcpy(&serializedDimension, bytes.data(), sizeof(serializedDimension));
  }
  const std::size_t payloadBytes = bytes.size() - std::min(bytes.size(), sizeof(serializedDimension));
  if (serializedDimension != expectedDimension || payloadBytes == 0 || payloadBytes % matrixBytes != 0) {
    throw std::runtime_error(
        "ChannelBase::LoadKrausFromFile: " + filePath.string() + " has " + std::to_string(bytes.size()) +
        " bytes and dimension " + std::to_string(serializedDimension) + "; expected dimension " +
        std::to_string(expectedDimension) + " and one or more matrices of " + std::to_string(matrixBytes) + " bytes.");
  }
  if (!ChannelBaseHasOnlyFiniteDoubles(bytes, sizeof(serializedDimension))) {
    throw std::runtime_error("ChannelBase::LoadKrausFromFile: nonfinite entry in " + filePath.string() + ".");
  }

  const auto dimension = CheckedIntegerCast<Eigen::Index>(expectedDimension, "Kraus cache matrix dimension");
  std::vector<Eigen::MatrixXcd> krausOps;
  krausOps.reserve(payloadBytes / matrixBytes);
  for (std::size_t offset = sizeof(serializedDimension); offset < bytes.size(); offset += matrixBytes) {
    Eigen::MatrixXcd matrix(dimension, dimension);
    std::memcpy(matrix.data(), bytes.data() + offset, matrixBytes);
    krausOps.push_back(std::move(matrix));
  }
  return krausOps;
}

void ChannelBase::SaveKrausToFile(
    double channelInfidelity,
    std::size_t numQubits,
    const std::vector<Eigen::MatrixXcd>& krausOps) const {
  std::scoped_lock cacheWriteLock(channelCacheWriteMutex);
  const std::filesystem::path channelDirectory = GetChannelDir() / GetChannelIdentifier(true);
  const std::filesystem::path filePath = channelDirectory / "Kraus" /
      (std::to_string(numQubits) + "q_" + std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
  if (krausOps.empty()) {
    throw std::runtime_error("ChannelBase::SaveKrausToFile: no Kraus operators to save to " + filePath.string() + ".");
  }

  const Eigen::Index dimension = krausOps.front().rows();
  const std::uint64_t serializedDimension =
      CheckedIntegerCast<std::uint64_t>(dimension, "ChannelBase::SaveKrausToFile matrix dimension");
  std::string bytes(reinterpret_cast<const char*>(&serializedDimension), sizeof(serializedDimension));
  for (const auto& matrix : krausOps) {
    if (matrix.rows() != dimension || matrix.cols() != dimension) {
      throw std::runtime_error(
          "ChannelBase::SaveKrausToFile: Kraus operators for " + filePath.string() + " are not equal square matrices.");
    }
    bytes.append(
        reinterpret_cast<const char*>(matrix.data()),
        sizeof(std::complex<double>) * serializedDimension * serializedDimension);
  }
  WriteFileAtomically(filePath, [&](std::ostream& file) { file << bytes; });
  ChannelBaseAppendCacheRecord(channelDirectory / "kraus_cache.bin", numQubits, {channelInfidelity});
  SetCachedIndex(CacheIndex::KRAUS, numQubits, QuantizeDouble(channelInfidelity), true);
}

Eigen::MatrixXd ChannelBase::LoadPTMFromFile(double channelInfidelity, std::size_t numQubits) const {
  const std::filesystem::path filePath = GetChannelDir() / GetChannelIdentifier(true) / "PTM" /
      (std::to_string(numQubits) + "q_" + std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
  if (numQubits == 0 || numQubits > CHANNEL_CACHE_MAXIMUM_QUBITS) {
    throw std::runtime_error("ChannelBase::LoadPTMFromFile: unsupported arity for " + filePath.string() + ".");
  }
  const std::string bytes = ChannelBaseReadFileBytes(filePath);
  const std::uint64_t expectedDimension = std::uint64_t{1} << (2 * numQubits);
  const std::size_t matrixBytes = sizeof(double) * expectedDimension * expectedDimension;
  std::uint64_t serializedDimension = 0;
  if (bytes.size() >= sizeof(serializedDimension)) {
    std::memcpy(&serializedDimension, bytes.data(), sizeof(serializedDimension));
  }
  if (serializedDimension != expectedDimension || bytes.size() != sizeof(serializedDimension) + matrixBytes) {
    throw std::runtime_error(
        "ChannelBase::LoadPTMFromFile: " + filePath.string() + " has " + std::to_string(bytes.size()) +
        " bytes and dimension " + std::to_string(serializedDimension) + "; expected dimension " +
        std::to_string(expectedDimension) + " and " + std::to_string(sizeof(serializedDimension) + matrixBytes) +
        " bytes.");
  }
  if (!ChannelBaseHasOnlyFiniteDoubles(bytes, sizeof(serializedDimension))) {
    throw std::runtime_error("ChannelBase::LoadPTMFromFile: nonfinite entry in " + filePath.string() + ".");
  }

  const auto dimension = CheckedIntegerCast<Eigen::Index>(expectedDimension, "PTM cache matrix dimension");
  Eigen::MatrixXd channelPTM(dimension, dimension);
  std::memcpy(channelPTM.data(), bytes.data() + sizeof(serializedDimension), matrixBytes);
  return channelPTM;
}

void ChannelBase::SavePTMToFile(double channelInfidelity, std::size_t numQubits, const Eigen::MatrixXd& channelPTM)
    const {
  std::scoped_lock cacheWriteLock(channelCacheWriteMutex);
  const std::filesystem::path channelDirectory = GetChannelDir() / GetChannelIdentifier(true);
  const std::filesystem::path filePath = channelDirectory / "PTM" /
      (std::to_string(numQubits) + "q_" + std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
  if (channelPTM.rows() != channelPTM.cols()) {
    throw std::runtime_error("ChannelBase::SavePTMToFile: PTM for " + filePath.string() + " is not square.");
  }

  const std::uint64_t dimension =
      CheckedIntegerCast<std::uint64_t>(channelPTM.rows(), "ChannelBase::SavePTMToFile matrix dimension");
  std::string bytes(reinterpret_cast<const char*>(&dimension), sizeof(dimension));
  bytes.append(reinterpret_cast<const char*>(channelPTM.data()), sizeof(double) * dimension * dimension);
  WriteFileAtomically(filePath, [&](std::ostream& file) { file << bytes; });
  ChannelBaseAppendCacheRecord(channelDirectory / "ptm_cache.bin", numQubits, {channelInfidelity});
  SetCachedIndex(CacheIndex::PTM, numQubits, QuantizeDouble(channelInfidelity), true);
}

std::unordered_map<std::string, double> ChannelBase::LoadQuasiDistributionFromFile(
    double channelInfidelity,
    std::size_t numQubits) const {
  const std::filesystem::path distDir = GetChannelDir() / GetChannelIdentifier(true) / "QuasiDistributions";
  const std::filesystem::path filePath =
      distDir / (std::to_string(numQubits) + "q_" + std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
  return ChannelBaseLoadDistributionMap(filePath);
}

void ChannelBase::SaveQuasiDistributionToFile(
    double channelInfidelity,
    std::size_t numQubits,
    const std::unordered_map<std::string, double>& distribution) const {
  std::scoped_lock cacheWriteLock(channelCacheWriteMutex);
  std::filesystem::path filePath = GetChannelDir() / GetChannelIdentifier(true) / "QuasiDistributions" /
      (std::to_string(numQubits) + "q_" + std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
  ChannelBaseSaveDistributionMap(filePath, distribution);

  ChannelBaseAppendCacheRecord(
      GetChannelDir() / GetChannelIdentifier(true) / "quasi_dist_cache.bin", numQubits, {channelInfidelity});
  SetCachedIndex(CacheIndex::QUASI_DISTRIBUTION, numQubits, QuantizeDouble(channelInfidelity), true);
}

std::unordered_map<std::string, double> ChannelBase::LoadApproximateQuasiDistributionFromFile(
    double channelInfidelity,
    std::size_t numQubits,
    double approximationTolerance) const {
  const std::filesystem::path filePath = GetChannelDir() / GetChannelIdentifier(true) /
      "ApproximateQuasiDistributions" / ("Tolerance_" + std::to_string(QuantizeDouble(approximationTolerance))) /
      (std::to_string(numQubits) + "q_" + std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
  const auto distribution = ChannelBaseLoadDistributionMap(filePath);
  const std::string boundBytes = ChannelBaseReadFileBytes(filePath.string() + ".bound");
  // Same tolerance as the negativity check in CertifyApproximateDistribution().
  constexpr double negativityTolerance = 1e-12;
  double negativityBound = 0.0;
  if (boundBytes.size() == sizeof(negativityBound)) {
    std::memcpy(&negativityBound, boundBytes.data(), sizeof(negativityBound));
  }
  if (boundBytes.size() != sizeof(negativityBound) || !IsFiniteDistributionDouble(negativityBound) ||
      negativityBound < 0.0 ||
      CalculateDistributionProxyNegativity(distribution) > negativityBound + negativityTolerance) {
    throw std::runtime_error("Invalid cached approximate negativity bound: " + filePath.string());
  }
  return distribution;
}

void ChannelBase::SaveApproximateQuasiDistributionToFile(
    double channelInfidelity,
    std::size_t numQubits,
    double approximationTolerance,
    const std::unordered_map<std::string, double>& distribution) const {
  std::scoped_lock cacheWriteLock(channelCacheWriteMutex);
  const std::filesystem::path filePath = GetChannelDir() / GetChannelIdentifier(true) /
      "ApproximateQuasiDistributions" / ("Tolerance_" + std::to_string(QuantizeDouble(approximationTolerance))) /
      (std::to_string(numQubits) + "q_" + std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
  ChannelBaseSaveDistributionMap(filePath, distribution);
  const double negativityBound = CalculateDistributionProxyNegativity(distribution);
  WriteFileAtomically(filePath.string() + ".bound", [&](std::ostream& file) {
    file.write(reinterpret_cast<const char*>(&negativityBound), sizeof(negativityBound));
  });
}

std::unordered_map<std::string, double> ChannelBase::LoadSamplingDistributionFromFile(
    double channelInfidelity,
    std::size_t numQubits) const {
  const std::filesystem::path sampDir = GetChannelDir() / GetChannelIdentifier(true) / "SamplingDistributions";
  const std::filesystem::path filePath =
      sampDir / (std::to_string(numQubits) + "q_" + std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
  return ChannelBaseLoadDistributionMap(filePath);
}

void ChannelBase::SaveSamplingDistributionToFile(
    double channelInfidelity,
    std::size_t numQubits,
    const std::unordered_map<std::string, double>& distribution) const {
  std::scoped_lock cacheWriteLock(channelCacheWriteMutex);
  std::filesystem::path filePath = GetChannelDir() / GetChannelIdentifier(true) / "SamplingDistributions" /
      (std::to_string(numQubits) + "q_" + std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
  ChannelBaseSaveDistributionMap(filePath, distribution);

  ChannelBaseAppendCacheRecord(
      GetChannelDir() / GetChannelIdentifier(true) / "sampling_dist_cache.bin", numQubits, {channelInfidelity});
  SetCachedIndex(CacheIndex::SAMPLING_DISTRIBUTION, numQubits, QuantizeDouble(channelInfidelity), true);
}

std::unordered_map<std::string, double> ChannelBase::LoadApproximateSamplingDistributionFromFile(
    double channelInfidelity,
    std::size_t numQubits,
    double approximationTolerance) const {
  const std::filesystem::path filePath = GetChannelDir() / GetChannelIdentifier(true) /
      "ApproximateSamplingDistributions" / ("Tolerance_" + std::to_string(QuantizeDouble(approximationTolerance))) /
      (std::to_string(numQubits) + "q_" + std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
  return ChannelBaseLoadDistributionMap(filePath);
}

void ChannelBase::SaveApproximateSamplingDistributionToFile(
    double channelInfidelity,
    std::size_t numQubits,
    double approximationTolerance,
    const std::unordered_map<std::string, double>& distribution) const {
  std::scoped_lock cacheWriteLock(channelCacheWriteMutex);
  const std::filesystem::path filePath = GetChannelDir() / GetChannelIdentifier(true) /
      "ApproximateSamplingDistributions" / ("Tolerance_" + std::to_string(QuantizeDouble(approximationTolerance))) /
      (std::to_string(numQubits) + "q_" + std::to_string(QuantizeDouble(channelInfidelity)) + ".bin");
  ChannelBaseSaveDistributionMap(filePath, distribution);
}

std::filesystem::path ChannelBase::LoadResolvedChannelInfidelityCache(const std::string& physicalMetric) const {
  const std::filesystem::path cacheFilePath = GetChannelDir() / GetChannelIdentifier(true) / "PhysicalMetrics" /
      SanitizeFilenameToken(physicalMetric) / "resolved_worst_channel_infidelity.bin";
  if (!cachedResolvedChannelInfidelities.contains(physicalMetric)) {
    cachedResolvedChannelInfidelities[physicalMetric] = {};
    if (std::filesystem::exists(cacheFilePath)) {
      try {
        LoadResolvedChannelInfidelityCacheFromFile(cacheFilePath, physicalMetric);
      } catch (const std::runtime_error&) {
        // Later appends would stay misaligned behind a partial record, so the whole log is rebuilt.
        std::filesystem::remove(cacheFilePath);
      }
    }
  }
  return cacheFilePath;
}

void ChannelBase::LoadResolvedChannelInfidelityCacheFromFile(
    const std::filesystem::path& cacheFilePath,
    const std::string& physicalMetric) const {
  const std::string bytes = ChannelBaseReadFileBytes(cacheFilePath);
  constexpr std::size_t recordBytes = sizeof(std::uint64_t) + 2 * sizeof(double);
  if (bytes.size() % recordBytes != 0) {
    throw std::runtime_error(
        "ChannelBase::LoadResolvedChannelInfidelityCacheFromFile: " + cacheFilePath.string() +
        " ends in a partial record.");
  }

  std::unordered_map<std::size_t, std::unordered_map<std::int64_t, double>> loaded;
  for (std::size_t offset = 0; offset < bytes.size(); offset += recordBytes) {
    std::uint64_t cachedNumQubits = 0;
    double cachedNoiseParameter = 0.0;
    double cachedResolvedWrstInfidelity = 0.0;
    std::memcpy(&cachedNumQubits, bytes.data() + offset, sizeof(cachedNumQubits));
    std::memcpy(&cachedNoiseParameter, bytes.data() + offset + sizeof(cachedNumQubits), sizeof(double));
    std::memcpy(
        &cachedResolvedWrstInfidelity,
        bytes.data() + offset + sizeof(cachedNumQubits) + sizeof(double),
        sizeof(double));
    if (!IsFiniteDistributionDouble(cachedNoiseParameter) ||
        !IsFiniteDistributionDouble(cachedResolvedWrstInfidelity)) {
      throw std::runtime_error(
          "ChannelBase::LoadResolvedChannelInfidelityCacheFromFile: nonfinite value in " + cacheFilePath.string() +
          ".");
    }
    const std::size_t numQubits =
        CheckedIntegerCast<std::size_t>(cachedNumQubits, "Resolved channel infidelity cache qubit count");
    loaded[numQubits][QuantizeDouble(cachedNoiseParameter)] = cachedResolvedWrstInfidelity;
  }
  for (const auto& [numQubits, entries] : loaded) {
    for (const auto& [noiseParameterLane, resolvedWrstInfidelity] : entries) {
      cachedResolvedChannelInfidelities[physicalMetric][numQubits][noiseParameterLane] = resolvedWrstInfidelity;
    }
  }
}

void ChannelBase::SaveResolvedChannelInfidelityCacheEntryToFile(
    const std::filesystem::path& cacheFilePath,
    std::size_t numQubits,
    double noiseParameter,
    double resolvedWrstInfidelity) const {
  std::scoped_lock cacheWriteLock(channelCacheWriteMutex);
  std::filesystem::create_directories(cacheFilePath.parent_path());
  ChannelBaseAppendCacheRecord(cacheFilePath, numQubits, {noiseParameter, resolvedWrstInfidelity});
}

std::filesystem::path GetChannelDir() {
  return RESOURCES_PATH / "Noise/Channels";
}
