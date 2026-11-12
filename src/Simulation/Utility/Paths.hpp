////////////////////////////////////////////////////////////
/// @file Paths.hpp
/// @brief Shared resource paths and cache invalidation helpers.
///
/// Provides the resource root and its circuit and encoding folders.
/// Cache-clear helpers track paths already invalidated in the current invocation
/// so later work does not repeatedly delete freshly regenerated artifacts.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef PATHS_HPP
#define PATHS_HPP

#include <array>
#include <filesystem>
#include <string>
#include <unordered_set>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Root directory for shared simulator resources.
////////////////////////////////////////////////////////////
extern std::filesystem::path RESOURCES_PATH;

////////////////////////////////////////////////////////////
/// @brief Broad FaultSim modules accepted by the clear-data option.
////////////////////////////////////////////////////////////
inline const std::array<std::string, 8> FAULTSIM_MODULES = {
    "Data",
    "Collation",
    "Visualization",
    "Circuit",
    "Encoding",
    "Channel",
    "Localization",
    "Decoding",
};

////////////////////////////////////////////////////////////
/// @brief Root directory for cached circuit data.
///
/// @return Path to the circuit resource/cache root.
////////////////////////////////////////////////////////////
std::filesystem::path GetCircuitsPath();

////////////////////////////////////////////////////////////
/// @brief Root directory for encoding resources and caches.
///
/// @return Path to the encoding resource/cache root.
////////////////////////////////////////////////////////////
std::filesystem::path GetEncodingsPath();

////////////////////////////////////////////////////////////
/// @brief Global switch requesting removal when each eligible cache path is first accessed (`ClearCache`).
///
/// Eligible paths are regenerable derived caches of channels, localizations, encodings and decoders; simulation
/// data, collated results and figures are cleared only through `ClearData` (CLEAR_DATA_TARGETS).
////////////////////////////////////////////////////////////
extern bool RESET_CACHE;

////////////////////////////////////////////////////////////
/// @brief Clear-data modules, submodules, and identifiers requested for this run.
////////////////////////////////////////////////////////////
extern std::unordered_set<std::string> CLEAR_DATA_TARGETS;

////////////////////////////////////////////////////////////
/// @brief Returns whether caches should be invalidated.
///
/// @return True if cache should be invalidated.
////////////////////////////////////////////////////////////
bool ShouldInvalidateCache();

////////////////////////////////////////////////////////////
/// @brief Constructs the canonical clear-data target identifier for a user token.
///
/// Tokens are case-sensitive: a module of FAULTSIM_MODULES such as `Data`, a registered submodule such as `Random`
/// or `CliNR`, or a full identifier such as `Nonunitary(2|0)`, which is normalized like a configured identifier.
///
/// @param token Clear-data token from the command line or configuration file.
/// @return Canonical broad module, submodule, or full identifier string.
/// @throws std::invalid_argument If @p token is not a known clear-data target.
////////////////////////////////////////////////////////////
std::string ConstructDataCacheClearTargetIdentifier(const std::string& token);

////////////////////////////////////////////////////////////
/// @brief Returns whether data/resource artifacts for a module identifier should be cleared.
///
/// @param module Broad FaultSim module name.
/// @param identifier Canonical identifier within @p module, or empty for broad checks.
/// @return True when @p module, @p identifier, its submodule, or a nested identifier was requested.
////////////////////////////////////////////////////////////
bool ShouldInvalidateDataCache(const std::string& module, const std::string& identifier);

////////////////////////////////////////////////////////////
/// @brief Successfully clears a cache path at most once during the current process.
///
/// Paths are tracked by normalized absolute spelling. Concurrent callers are
/// serialized through removal. Failed removals are not recorded, so a caller
/// can retry after resolving the filesystem error. Directory symlinks are not followed.
///
/// @param path Cache file or directory to clear.
/// @return True after the first successful removal (including an absent path), false if already cleared.
/// @throws std::filesystem::filesystem_error If removal or path normalization fails.
////////////////////////////////////////////////////////////
bool ClearCachePath(const std::filesystem::path& path);

////////////////////////////////////////////////////////////
/// @brief Removes selected cache artifacts from a cache directory.
///
/// @param cacheDir Directory containing cache artifacts.
/// @param cacheFiles Specific cache files to remove.
/// @param cacheDirs Specific cache subdirectories to remove recursively.
////////////////////////////////////////////////////////////
void RemoveCacheArtifacts(
    const std::filesystem::path& cacheDir,
    const std::vector<std::filesystem::path>& cacheFiles,
    const std::vector<std::filesystem::path>& cacheDirs);

#endif  // PATHS_HPP
