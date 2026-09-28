////////////////////////////////////////////////////////////
/// @file Paths.cpp
/// @brief Shared resource paths, cache invalidation helpers, and timestamp utilities.
///
/// Provides the configurable roots for resources, raw data, results and logs.
/// Cache-clear helpers track paths already invalidated in the current invocation
/// so later work does not repeatedly delete freshly regenerated artifacts.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Channel/Channel.hpp>
#include <Simulation/Noise/Localization/Localization.hpp>
#include <Simulation/Utility/Paths.hpp>
#include <Simulation/Utility/Strings.hpp>

#include <algorithm>
#include <chrono>
#include <ctime>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>

std::filesystem::path GetCircuitsPath() {
  return RESOURCES_PATH / "Circuits";
}

std::filesystem::path GetEncodingsPath() {
  return RESOURCES_PATH / "Encodings";
}

bool ShouldInvalidateCache() {
  return RESET_CACHE;
}

std::string ConstructDataCacheClearTargetIdentifier(const std::string& token) {
  const std::string normalizedToken = RemoveWhitespace(token);
  if (normalizedToken.empty()) {
    throw std::invalid_argument("Configurator: ClearData value cannot be empty.");
  }

  if (std::ranges::find(FAULTSIM_MODULES, normalizedToken) != FAULTSIM_MODULES.end()) {
    return normalizedToken;
  }

  const auto [submodule, args] = ParseParameterizedIdentifier(normalizedToken);
  const bool tokenIsSubmodule = (args.empty() && normalizedToken == submodule);

  if (std::ranges::find(CIRCUIT_SUBMODULES, submodule) != CIRCUIT_SUBMODULES.end()) {
    return tokenIsSubmodule ? submodule : Circuit::ConstructCircuitIdentifier(normalizedToken, false);
  }
  if (std::ranges::find(ENCODING_SUBMODULES, submodule) != ENCODING_SUBMODULES.end()) {
    return tokenIsSubmodule ? submodule : Encoding::ConstructEncodingIdentifier(normalizedToken, false);
  }
  if (std::ranges::find(CHANNEL_SUBMODULES, submodule) != CHANNEL_SUBMODULES.end()) {
    return tokenIsSubmodule ? submodule : Channel::ConstructChannelIdentifier(normalizedToken, false);
  }
  if (std::ranges::find(LOCALIZATION_SUBMODULES, submodule) != LOCALIZATION_SUBMODULES.end()) {
    return tokenIsSubmodule ? submodule : Localization::ConstructLocalizationIdentifier(normalizedToken, false);
  }
  if (std::ranges::find(DECODING_SUBMODULES, submodule) != DECODING_SUBMODULES.end()) {
    return tokenIsSubmodule ? submodule : Decoding::ConstructDecoderIdentifier(normalizedToken, false);
  }

  throw std::invalid_argument("Configurator: invalid ClearData value '" + token + "'.");
}

bool ShouldInvalidateDataCache(const std::string& module, const std::string& identifier) {
  if (std::ranges::find(FAULTSIM_MODULES, module) == FAULTSIM_MODULES.end()) {
    return false;
  }
  if (CLEAR_DATA_TARGETS.contains(module)) {
    return true;
  }
  if (identifier.empty()) {
    return false;
  }
  if (CLEAR_DATA_TARGETS.contains(identifier)) {
    return true;
  }

  const auto [submodule, args] = ParseParameterizedIdentifier(identifier);
  if (CLEAR_DATA_TARGETS.contains(submodule)) {
    return true;
  }
  if (!args.empty()) {
    std::vector<std::string> argumentTerms;
    std::string currentTerm;
    std::size_t parenthesisDepth = 0;
    std::size_t bracketDepth = 0;
    for (const char character : args) {
      if (character == '(') {
        ++parenthesisDepth;
      } else if (character == ')' && parenthesisDepth > 0) {
        --parenthesisDepth;
      } else if (character == '[') {
        ++bracketDepth;
      } else if (character == ']' && bracketDepth > 0) {
        --bracketDepth;
      }

      if (character == '|' && parenthesisDepth == 0 && bracketDepth == 0) {
        argumentTerms.push_back(currentTerm);
        currentTerm.clear();
      } else {
        currentTerm += character;
      }
    }
    argumentTerms.push_back(currentTerm);
    for (const std::string& argumentTerm : argumentTerms) {
      if (!argumentTerm.empty() && ShouldInvalidateDataCache(module, argumentTerm)) {
        return true;
      }
    }
  }
  return false;
}

bool ClearCachePath(const std::filesystem::path& path) {
  ////////////////////////////////////////////////////////////
  /// @brief Normalized absolute paths already claimed for clearing during this process.
  ////////////////////////////////////////////////////////////
  static std::unordered_set<std::string> clearedCachePaths;

  ////////////////////////////////////////////////////////////
  /// @brief Protects the check-and-insert operation on the cleared-path registry.
  ////////////////////////////////////////////////////////////
  static std::mutex clearedCachePathsMutex;

  const std::string key = std::filesystem::absolute(path).lexically_normal().string();

  {
    std::lock_guard<std::mutex> lock(clearedCachePathsMutex);
    if (clearedCachePaths.contains(key)) {
      return false;
    }
    clearedCachePaths.insert(key);
  }

  std::error_code ec;
  if (std::filesystem::is_directory(path, ec)) {
    std::filesystem::remove_all(path, ec);
  } else {
    std::filesystem::remove(path, ec);
  }

  return true;
}

void RemoveCacheArtifacts(
    const std::filesystem::path& cacheDir,
    const std::vector<std::filesystem::path>& cacheFiles,
    const std::vector<std::filesystem::path>& cacheDirs) {
  for (const auto& cacheFile : cacheFiles) {
    ClearCachePath(cacheDir / cacheFile);
  }
  for (const auto& cacheSubdir : cacheDirs) {
    ClearCachePath(cacheDir / cacheSubdir);
  }
}

bool FileTimestampMatches(const std::filesystem::path& referenceFile, const std::filesystem::path& timestampFile) {
  if (!std::filesystem::exists(referenceFile) || !std::filesystem::exists(timestampFile)) {
    return false;
  }

  auto ftime = std::filesystem::last_write_time(referenceFile);
  auto sctp = std::chrono::time_point_cast<std::chrono::system_clock::duration>(
      ftime - std::filesystem::file_time_type::clock::now() + std::chrono::system_clock::now());
  std::time_t refTimestamp = std::chrono::system_clock::to_time_t(sctp);

  std::time_t savedTimestamp;
  std::ifstream fin(timestampFile, std::ios::binary);
  if (!fin.is_open()) {
    return false;
  }
  fin.read(reinterpret_cast<char*>(&savedTimestamp), sizeof(std::time_t));
  fin.close();

  return fin.good() && refTimestamp == savedTimestamp;
}

void WriteFileTimestamp(const std::filesystem::path& referenceFile, const std::filesystem::path& timestampFile) {
  if (!std::filesystem::exists(referenceFile)) {
    throw std::runtime_error("WriteFileTimestamp: Reference file does not exist.");
  }

  auto ftime = std::filesystem::last_write_time(referenceFile);
  auto sctp = std::chrono::time_point_cast<std::chrono::system_clock::duration>(
      ftime - std::filesystem::file_time_type::clock::now() + std::chrono::system_clock::now());
  std::time_t timestamp = std::chrono::system_clock::to_time_t(sctp);

  std::filesystem::create_directories(timestampFile.parent_path());
  std::ofstream fout(timestampFile, std::ios::binary);
  if (!fout.is_open()) {
    throw std::runtime_error("WriteFileTimestamp: Failed to open timestamp file for writing.");
  }

  fout.write(reinterpret_cast<const char*>(&timestamp), sizeof(std::time_t));
  fout.close();
}
