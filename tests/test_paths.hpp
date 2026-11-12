////////////////////////////////////////////////////////////
/// @file test_paths.hpp
/// @brief Shared filesystem roots for all test suites (`Testing/Configs`, `Testing/Resources`, …).
///
/// Redirects mutable path globals (`RESULTS_PATH`, `DATA_PATH`, `NOISE_CONFIG_DIR`, …) under
/// `Testing/` in the test invoker's working directory.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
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
std::filesystem::path GetTestResourcesPath();

////////////////////////////////////////////////////////////
/// @brief `Testing/Results` relative to the test invoker's working directory.
///
/// @return Relative path to the test results directory.
////////////////////////////////////////////////////////////
std::filesystem::path GetTestResultsPath();

////////////////////////////////////////////////////////////
/// @brief `Testing/Data` relative to the test invoker's working directory.
///
/// @return Relative path to the test data directory.
////////////////////////////////////////////////////////////
std::filesystem::path GetTestDataPath();

////////////////////////////////////////////////////////////
/// @brief `Testing/Logging` relative to the test invoker's working directory.
///
/// @return Relative path to the test logging directory.
////////////////////////////////////////////////////////////
std::filesystem::path GetTestLoggingPath();

////////////////////////////////////////////////////////////
/// @brief `Testing/Configs/Noise` (same as `NOISE_CONFIG_DIR` after redirection).
///
/// @return Relative path to the test noise configuration directory.
////////////////////////////////////////////////////////////
std::filesystem::path GetTestNoiseConfigDir();

////////////////////////////////////////////////////////////
/// @brief `Testing/Scratch` for per-test fixture folders, created if missing.
///
/// @return Absolute path to the scratch directory under the test invoker's working directory.
////////////////////////////////////////////////////////////
std::filesystem::path GetTestScratchPath();

////////////////////////////////////////////////////////////
/// @brief The build folder's `Testing/Fixtures`, where the build copies `tests/unit/data` and the shipped `Configs`
///        folder; every CTest entry reads it from its own working folder.
///
/// @return Absolute path to the copied read-only test inputs.
////////////////////////////////////////////////////////////
std::filesystem::path GetTestFixturesPath();

////////////////////////////////////////////////////////////
/// @brief Sets path globals under `Testing/` (including `NOISE_CONFIG_DIR`).
////////////////////////////////////////////////////////////
void ApplyTestPathRedirects();

////////////////////////////////////////////////////////////
/// @brief Re-applies the `Testing/` path redirects, then writes a noise JavaScript Object Notation (JSON) file under
///        `Testing/Configs/Noise/`.
///
/// @param filename Basename or relative path under the noise config directory.
/// @param contents Full JSON document body.
/// @return Absolute path to the file that was written.
////////////////////////////////////////////////////////////
std::string WriteTestNoiseConfigFile(const std::string& filename, const std::string& contents);

#endif  // TEST_PATHS_HPP
