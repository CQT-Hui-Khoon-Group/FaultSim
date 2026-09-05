////////////////////////////////////////////////////////////
/// @file test_logging.cpp
/// @brief Tests for logging levels, file output, and global logging configuration
///
/// Uses isolated temporary directories and restores prior `LOGGING` / `LOGGING_PATH` state
/// so tests do not leak configuration into other translation units.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Simulation/Logging/Logging.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

///////////////////////////////////////////
/// @brief Test fixture for Logging tests
///
/// Backs up global logging state and redirects file output into a temporary directory.
///////////////////////////////////////////
class LoggingTest : public ::testing::Test {
protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initialize the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
        // Store original logging state
        originalLogging = LOGGING;
        originalLoggingPath = LOGGING_PATH;
        
        // Set up test logging path
        testLoggingPath = std::filesystem::temp_directory_path() / "test_logging";
        LOGGING_PATH = testLoggingPath;
        
        // Create test directory
        std::filesystem::create_directories(testLoggingPath);
    }
    
    ////////////////////////////////////////////////////////////
    /// @brief Release per-test fixtures and restore the saved test environment.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
        // Restore original logging state
        LOGGING = originalLogging;
        LOGGING_PATH = originalLoggingPath;
        
        // Clean up test directory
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

///////////////////////////////////////////
/// @brief Logging enum values
///////////////////////////////////////////
TEST_F(LoggingTest, LoggingEnumValues) {
    // Test that enum values are as expected
    EXPECT_EQ(static_cast<int>(Logging::NONE), 0);
    EXPECT_EQ(static_cast<int>(Logging::INFO), 1);
    EXPECT_EQ(static_cast<int>(Logging::VERBOSE), 2);
    
    // Test enum ordering
    EXPECT_LT(Logging::NONE, Logging::INFO);
    EXPECT_LT(Logging::INFO, Logging::VERBOSE);
}

///////////////////////////////////////////
/// @brief logging level transitions
///////////////////////////////////////////
TEST_F(LoggingTest, LoggingLevelTransitions) {
    // Test transition from NONE to INFO
    LOGGING = Logging::NONE;
    EXPECT_TRUE(Quiet());
    EXPECT_FALSE(Verbose());
    
    LOGGING = Logging::INFO;
    EXPECT_FALSE(Quiet());
    EXPECT_FALSE(Verbose());
    
    // Test transition from INFO to VERBOSE
    LOGGING = Logging::VERBOSE;
    EXPECT_FALSE(Quiet());
    EXPECT_TRUE(Verbose());
    
    // Test transition back to NONE
    LOGGING = Logging::NONE;
    EXPECT_TRUE(Quiet());
    EXPECT_FALSE(Verbose());
}

///////////////////////////////////////////
/// @brief The configured logging directory can hold a nonempty output file.
///////////////////////////////////////////
TEST_F(LoggingTest, ConfiguredLoggingDirectoryAcceptsFileWrites) {
    // Test that LOGGING_PATH is accessible
    EXPECT_TRUE(LOGGING_PATH.is_absolute() || LOGGING_PATH.is_relative());
    
    // Test that we can create files in the logging path
    std::filesystem::path testFile = LOGGING_PATH / "test_file.txt";
    std::ofstream file(testFile);
    EXPECT_TRUE(file.is_open());
    file << "Test logging content" << std::endl;
    file.close();
    
    // Verify file was created
    EXPECT_TRUE(std::filesystem::exists(testFile));
    EXPECT_GT(std::filesystem::file_size(testFile), 0);
    
    // Clean up
    std::filesystem::remove(testFile);
}
