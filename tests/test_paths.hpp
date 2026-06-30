////////////////////////////////////////////////////////////
/// @file test_paths.hpp
/// @brief Shared filesystem roots for unit tests (`Testing/Configs`, `Testing/Resources`, …).
///
/// Redirects mutable path globals (`RESULTS_PATH`, `DATA_PATH`, `NOISE_CONFIG_DIR`, …) under
/// `Testing/` with no `Configs` symlink at the test invoker's working directory.
////////////////////////////////////////////////////////////

#ifndef TEST_PATHS_HPP
#define TEST_PATHS_HPP

#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <filesystem>
#include <fstream>
#include <string>

////////////////////////////////////////////////////////////
/// @brief `Testing/Resources` relative to the test invoker's working directory.
///
/// @return Relative path to the test resources directory.
////////////////////////////////////////////////////////////
inline std::filesystem::path GetTestResourcesPath() {
  return std::filesystem::path("Testing") / "Resources";
}

////////////////////////////////////////////////////////////
/// @brief `Testing/Results` relative to the test invoker's working directory.
///
/// @return Relative path to the test results directory.
////////////////////////////////////////////////////////////
inline std::filesystem::path GetTestResultsPath() {
  return std::filesystem::path("Testing") / "Results";
}

////////////////////////////////////////////////////////////
/// @brief `Testing/Data` relative to the test invoker's working directory.
///
/// @return Relative path to the test data directory.
////////////////////////////////////////////////////////////
inline std::filesystem::path GetTestDataPath() {
  return std::filesystem::path("Testing") / "Data";
}

////////////////////////////////////////////////////////////
/// @brief `Testing/Logging` relative to the test invoker's working directory.
///
/// @return Relative path to the test logging directory.
////////////////////////////////////////////////////////////
inline std::filesystem::path GetTestLoggingPath() {
  return std::filesystem::path("Testing") / "Logging";
}

////////////////////////////////////////////////////////////
/// @brief `Testing/Configs` relative to the test invoker's working directory.
///
/// @return Relative path to the test configuration root.
////////////////////////////////////////////////////////////
inline std::filesystem::path GetTestConfigsRoot() {
  return std::filesystem::path("Testing") / "Configs";
}

////////////////////////////////////////////////////////////
/// @brief `Testing/Configs/Noise` (same as `NOISE_CONFIG_DIR` after redirection).
///
/// @return Relative path to the test noise configuration directory.
////////////////////////////////////////////////////////////
inline std::filesystem::path GetTestNoiseConfigDir() {
  return std::filesystem::path("Testing") / "Configs" / "Noise";
}

////////////////////////////////////////////////////////////
/// @brief Sets path globals under `Testing/` (including `NOISE_CONFIG_DIR`).
////////////////////////////////////////////////////////////
inline void ApplyTestPathRedirects() {
  RESOURCES_PATH = GetTestResourcesPath();
  RESULTS_PATH = GetTestResultsPath();
  DATA_PATH = GetTestDataPath();
  LOGGING_PATH = GetTestLoggingPath();
  NOISE_CONFIG_DIR = GetTestNoiseConfigDir();
  std::filesystem::create_directories(RESOURCES_PATH);
  std::filesystem::create_directories(RESULTS_PATH);
  std::filesystem::create_directories(DATA_PATH);
  std::filesystem::create_directories(LOGGING_PATH);
  std::filesystem::create_directories(NOISE_CONFIG_DIR);
}

////////////////////////////////////////////////////////////
/// @brief Writes a noise JSON file under `Testing/Configs/Noise/`.
///
/// @param filename Basename or relative path under the noise config directory.
/// @param contents Full JSON document body.
/// @return Absolute path to the file that was written.
////////////////////////////////////////////////////////////
inline std::string WriteTestNoiseConfigFile(
    const std::string& filename,
    const std::string& contents) {
  ApplyTestPathRedirects();
  const std::filesystem::path fullPath =
      std::filesystem::absolute(GetTestNoiseConfigDir() / filename);
  std::filesystem::create_directories(fullPath.parent_path());
  {
    std::ofstream configFile(fullPath);
    configFile << contents;
  }
  return fullPath.string();
}

#endif  // TEST_PATHS_HPP
