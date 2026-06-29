////////////////////////////////////////////////////////////
/// @file Paths.cpp
/// @brief Shared resource paths, cache invalidation helpers, and timestamp utilities.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Utility/Paths.hpp>

#include <chrono>
#include <ctime>
#include <fstream>
#include <stdexcept>

std::filesystem::path GetCircuitsPath() {
  return RESOURCES_PATH / "Circuits";
}

std::filesystem::path GetEncodingsPath() {
  return RESOURCES_PATH / "Encodings";
}

bool ShouldInvalidateCache() {
  return RESET_CACHE;
}

void RemoveCacheArtifacts(
    const std::filesystem::path& cacheDir,
    const std::vector<std::filesystem::path>& cacheFiles,
    const std::vector<std::filesystem::path>& cacheDirs) {
  for (const auto& cacheFile : cacheFiles) {
    std::error_code ec;
    std::filesystem::remove(cacheDir / cacheFile, ec);
  }
  for (const auto& cacheSubdir : cacheDirs) {
    std::error_code ec;
    std::filesystem::remove_all(cacheDir / cacheSubdir, ec);
  }
}

bool FileTimestampMatches(
    const std::filesystem::path& referenceFile,
    const std::filesystem::path& timestampFile) {
  if (!std::filesystem::exists(referenceFile) || !std::filesystem::exists(timestampFile)) {
    return false;
  }

  auto ftime = std::filesystem::last_write_time(referenceFile);
  auto sctp = std::chrono::time_point_cast<std::chrono::system_clock::duration>(ftime - std::filesystem::file_time_type::clock::now() + std::chrono::system_clock::now());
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

void WriteFileTimestamp(
    const std::filesystem::path& referenceFile,
    const std::filesystem::path& timestampFile) {
  if (!std::filesystem::exists(referenceFile)) {
    throw std::runtime_error("WriteFileTimestamp: Reference file does not exist.");
  }

  auto ftime = std::filesystem::last_write_time(referenceFile);
  auto sctp = std::chrono::time_point_cast<std::chrono::system_clock::duration>(ftime - std::filesystem::file_time_type::clock::now() + std::chrono::system_clock::now());
  std::time_t timestamp = std::chrono::system_clock::to_time_t(sctp);

  std::filesystem::create_directories(timestampFile.parent_path());
  std::ofstream fout(timestampFile, std::ios::binary);
  if (!fout.is_open()) {
    throw std::runtime_error("WriteFileTimestamp: Failed to open timestamp file for writing.");
  }

  fout.write(reinterpret_cast<const char*>(&timestamp), sizeof(std::time_t));
  fout.close();
}
