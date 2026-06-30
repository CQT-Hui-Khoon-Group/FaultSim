////////////////////////////////////////////////////////////
/// @file Paths.hpp
/// @brief Shared resource paths, cache invalidation helpers, and timestamp utilities.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef PATHS_HPP
#define PATHS_HPP

#include <filesystem>
#include <vector>

////////////////////////////////////////////
/// @brief Root directory for shared simulator resources.
////////////////////////////////////////////
extern std::filesystem::path RESOURCES_PATH;

////////////////////////////////////////////
/// @brief Root directory for cached circuit data.
///
/// @return Path to the circuit resource/cache root.
////////////////////////////////////////////
std::filesystem::path GetCircuitsPath();

////////////////////////////////////////////
/// @brief Root directory for encoding resources and caches.
///
/// @return Path to the encoding resource/cache root.
////////////////////////////////////////////
std::filesystem::path GetEncodingsPath();

////////////////////////////////////////////
/// @brief Global switch to clear cached artifacts at runtime.
////////////////////////////////////////////
extern bool RESET_CACHE;

////////////////////////////////////////////
/// @brief Returns whether caches should be invalidated.
///
/// @return True if cache should be invalidated.
////////////////////////////////////////////
bool ShouldInvalidateCache();

////////////////////////////////////////////
/// @brief Removes selected cache artifacts from a cache directory.
///
/// @param cacheDir Directory containing cache artifacts.
/// @param cacheFiles Specific cache files to remove.
/// @param cacheDirs Specific cache subdirectories to remove recursively.
////////////////////////////////////////////
void RemoveCacheArtifacts(
    const std::filesystem::path& cacheDir,
    const std::vector<std::filesystem::path>& cacheFiles,
    const std::vector<std::filesystem::path>& cacheDirs);

//////////////////////////////////////////////////////////////////////////////////////////////////
/// @brief Checks if a file's timestamp matches a reference timestamp.
///
/// @param referenceFile The file whose modification time to check.
/// @param timestampFile The file containing the stored timestamp.
/// @return True if timestamps match.
//////////////////////////////////////////////////////////////////////////////////////////////////
bool FileTimestampMatches(
    const std::filesystem::path& referenceFile,
    const std::filesystem::path& timestampFile);

//////////////////////////////////////////////////////////////////////////////////////////////////
/// @brief Writes a file's modification timestamp to a timestamp file.
///
/// @param referenceFile The file whose timestamp to store.
/// @param timestampFile The file to store the timestamp in.
//////////////////////////////////////////////////////////////////////////////////////////////////
void WriteFileTimestamp(
    const std::filesystem::path& referenceFile,
    const std::filesystem::path& timestampFile);

#endif  // PATHS_HPP
