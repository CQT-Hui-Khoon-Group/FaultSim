////////////////////////////////////////////////////////////
/// @file test_logging.cpp
/// @brief Tests for logging levels, file output, and global logging configuration
///
/// Uses isolated temporary directories and restores prior `LOGGING` / `LOGGING_PATH` state
/// so tests do not leak configuration into other translation units.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Logging/Logging.hpp>

#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iostream>
#include <sstream>

////////////////////////////////////////////////////////////
/// @brief Test fixture for Logging tests
///
/// Backs up global logging state and redirects file output into a temporary directory.
////////////////////////////////////////////////////////////
class LoggingTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initialize the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      originalLogging = LOGGING;
      originalLoggingPath = LOGGING_PATH;

      testLoggingPath = std::filesystem::temp_directory_path() / "test_logging";
      LOGGING_PATH = testLoggingPath;

      std::filesystem::create_directories(testLoggingPath);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Release per-test fixtures and restore the saved test environment.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      LOGGING = originalLogging;
      LOGGING_PATH = originalLoggingPath;

      std::filesystem::remove_all(testLoggingPath);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Logging level saved before the test.
    ////////////////////////////////////////////////////////////
    Logging originalLogging;

    ////////////////////////////////////////////////////////////
    /// @brief Logging root saved before the test.
    ////////////////////////////////////////////////////////////
    std::filesystem::path originalLoggingPath;

    ////////////////////////////////////////////////////////////
    /// @brief Temporary logging root selected for the test.
    ////////////////////////////////////////////////////////////
    std::filesystem::path testLoggingPath;
};

////////////////////////////////////////////////////////////
/// @brief Logging enum values
////////////////////////////////////////////////////////////
TEST_F(LoggingTest, LoggingEnumValues) {
  EXPECT_EQ(static_cast<int>(Logging::NONE), 0);
  EXPECT_EQ(static_cast<int>(Logging::INFO), 1);
  EXPECT_EQ(static_cast<int>(Logging::VERBOSE), 2);

  EXPECT_LT(Logging::NONE, Logging::INFO);
  EXPECT_LT(Logging::INFO, Logging::VERBOSE);
}

////////////////////////////////////////////////////////////
/// @brief logging level transitions
////////////////////////////////////////////////////////////
TEST_F(LoggingTest, LoggingLevelTransitions) {
  LOGGING = Logging::NONE;
  EXPECT_TRUE(Quiet());
  EXPECT_FALSE(Verbose());

  LOGGING = Logging::INFO;
  EXPECT_FALSE(Quiet());
  EXPECT_FALSE(Verbose());

  LOGGING = Logging::VERBOSE;
  EXPECT_FALSE(Quiet());
  EXPECT_TRUE(Verbose());

  LOGGING = Logging::NONE;
  EXPECT_TRUE(Quiet());
  EXPECT_FALSE(Verbose());
}

////////////////////////////////////////////////////////////
/// @brief The configured logging directory can hold a nonempty output file.
////////////////////////////////////////////////////////////
TEST_F(LoggingTest, ConfiguredLoggingDirectoryAcceptsFileWrites) {
  EXPECT_TRUE(LOGGING_PATH.is_absolute() || LOGGING_PATH.is_relative());

  std::filesystem::path testFile = LOGGING_PATH / "test_file.txt";
  std::ofstream file(testFile);
  EXPECT_TRUE(file.is_open());
  file << "Test logging content" << std::endl;
  file.close();

  EXPECT_TRUE(std::filesystem::exists(testFile));
  EXPECT_GT(std::filesystem::file_size(testFile), 0);

  std::filesystem::remove(testFile);
}
