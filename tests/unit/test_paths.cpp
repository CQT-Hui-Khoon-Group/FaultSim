////////////////////////////////////////////////////////////
/// @file test_paths.cpp
/// @brief Shared path definitions and filesystem redirection for tests.
///
/// Defines isolated test roots and installs them in the shared path settings.
/// The helpers keep test data, caches, results and logging under Testing rather
/// than the configured experiment destinations.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "../test_paths.hpp"

std::filesystem::path GetTestResourcesPath() {
  return std::filesystem::path("Testing") / "Resources";
}

std::filesystem::path GetTestResultsPath() {
  return std::filesystem::path("Testing") / "Results";
}

std::filesystem::path GetTestDataPath() {
  return std::filesystem::path("Testing") / "Data";
}

std::filesystem::path GetTestLoggingPath() {
  return std::filesystem::path("Testing") / "Logging";
}

std::filesystem::path GetTestNoiseConfigDir() {
  return std::filesystem::path("Testing") / "Configs" / "Noise";
}

std::filesystem::path GetTestScratchPath() {
  const std::filesystem::path scratch = std::filesystem::absolute(std::filesystem::path("Testing") / "Scratch");
  std::filesystem::create_directories(scratch);
  return scratch;
}

std::filesystem::path GetTestFixturesPath() {
  return std::filesystem::path(FAULTSIM_TEST_FIXTURES_PATH);
}

void ApplyTestPathRedirects() {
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

std::string WriteTestNoiseConfigFile(const std::string& filename, const std::string& contents) {
  ApplyTestPathRedirects();
  const std::filesystem::path fullPath = std::filesystem::absolute(GetTestNoiseConfigDir() / filename);
  std::filesystem::create_directories(fullPath.parent_path());
  {
    std::ofstream configFile(fullPath);
    configFile << contents;
  }
  return fullPath.string();
}
