////////////////////////////////////////////////////////////
/// @file test_logging.cpp
/// @brief Tests for logging levels and global logging configuration
///
/// Uses isolated temporary directories and restores prior `LOGGING` / `LOGGING_PATH` state
/// so tests do not leak configuration into other translation units.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Logging/Logging.hpp>

#include <filesystem>
#include <gtest/gtest.h>
#include <test_paths.hpp>

////////////////////////////////////////////////////////////
/// @class LoggingTest
/// @brief Test fixture for Logging tests
///
/// Backs up global logging state and redirects file output into a temporary directory.
////////////////////////////////////////////////////////////
class LoggingTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initializes the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      originalLogging = LOGGING;
      originalLoggingPath = LOGGING_PATH;

      testLoggingPath = GetTestScratchPath() / "test_logging";
      LOGGING_PATH = testLoggingPath;

      std::filesystem::create_directories(testLoggingPath);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Releases per-test fixtures and restores the saved test environment.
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
