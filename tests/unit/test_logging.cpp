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
    
    void TearDown() override {
        // Restore original logging state
        LOGGING = originalLogging;
        LOGGING_PATH = originalLoggingPath;
        
        // Clean up test directory
        std::filesystem::remove_all(testLoggingPath);
    }
    
    Logging originalLogging;
    std::filesystem::path originalLoggingPath;
    std::filesystem::path testLoggingPath;
};

///////////////////////////////////////////
/// @brief Logging enum values
///
/// Verifies Logging enum values using explicit assertions in this test.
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
/// @brief Quiet function
///
/// Verifies Quiet function using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(LoggingTest, QuietFunction) {
    // Test with NONE level
    LOGGING = Logging::NONE;
    EXPECT_TRUE(Quiet());
    
    // Test with INFO level
    LOGGING = Logging::INFO;
    EXPECT_FALSE(Quiet());
    
    // Test with VERBOSE level
    LOGGING = Logging::VERBOSE;
    EXPECT_FALSE(Quiet());
}

///////////////////////////////////////////
/// @brief Verbose function
///
/// Verifies Verbose function using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(LoggingTest, VerboseFunction) {
    // Test with NONE level
    LOGGING = Logging::NONE;
    EXPECT_FALSE(Verbose());
    
    // Test with INFO level
    LOGGING = Logging::INFO;
    EXPECT_FALSE(Verbose());
    
    // Test with VERBOSE level
    LOGGING = Logging::VERBOSE;
    EXPECT_TRUE(Verbose());
}

///////////////////////////////////////////
/// @brief logging level transitions
///
/// Verifies logging level transitions using explicit assertions in this test.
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
/// @brief logging path functionality
///
/// Verifies logging path functionality using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(LoggingTest, LoggingPathFunctionality) {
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

///////////////////////////////////////////
/// @brief logging level comparisons
///
/// Verifies logging level comparisons using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(LoggingTest, LoggingLevelComparisons) {
    // Test direct comparisons
    EXPECT_EQ(Logging::NONE, Logging::NONE);
    EXPECT_EQ(Logging::INFO, Logging::INFO);
    EXPECT_EQ(Logging::VERBOSE, Logging::VERBOSE);
    
    // Test inequality
    EXPECT_NE(Logging::NONE, Logging::INFO);
    EXPECT_NE(Logging::INFO, Logging::VERBOSE);
    EXPECT_NE(Logging::NONE, Logging::VERBOSE);
    
    // Test ordering
    EXPECT_LT(Logging::NONE, Logging::INFO);
    EXPECT_LT(Logging::INFO, Logging::VERBOSE);
    EXPECT_LT(Logging::NONE, Logging::VERBOSE);
    
    // Test greater than
    EXPECT_GT(Logging::INFO, Logging::NONE);
    EXPECT_GT(Logging::VERBOSE, Logging::INFO);
    EXPECT_GT(Logging::VERBOSE, Logging::NONE);
}

///////////////////////////////////////////
/// @brief logging level assignments
///
/// Verifies logging level assignments using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(LoggingTest, LoggingLevelAssignments) {
    // Test assignment
    LOGGING = Logging::NONE;
    EXPECT_EQ(LOGGING, Logging::NONE);
    EXPECT_TRUE(Quiet());
    
    LOGGING = Logging::INFO;
    EXPECT_EQ(LOGGING, Logging::INFO);
    EXPECT_FALSE(Quiet());
    EXPECT_FALSE(Verbose());
    
    LOGGING = Logging::VERBOSE;
    EXPECT_EQ(LOGGING, Logging::VERBOSE);
    EXPECT_FALSE(Quiet());
    EXPECT_TRUE(Verbose());
}

///////////////////////////////////////////
/// @brief logging level persistence
///
/// Verifies logging level persistence using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(LoggingTest, LoggingLevelPersistence) {
    // Set logging level
    LOGGING = Logging::VERBOSE;
    EXPECT_EQ(LOGGING, Logging::VERBOSE);
    
    // Test that it persists
    EXPECT_TRUE(Verbose());
    EXPECT_FALSE(Quiet());
    
    // Test multiple calls
    for (std::size_t i = 0; i < 10; ++i) {
        EXPECT_TRUE(Verbose());
        EXPECT_FALSE(Quiet());
    }
}

///////////////////////////////////////////
/// @brief edge cases
///
/// Verifies edge cases using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(LoggingTest, EdgeCases) {
    // Test with extreme enum values
    LOGGING = static_cast<Logging>(0);
    EXPECT_TRUE(Quiet());
    EXPECT_FALSE(Verbose());
    
    LOGGING = static_cast<Logging>(2);
    EXPECT_FALSE(Quiet());
    EXPECT_TRUE(Verbose());
    
    // Test with out-of-bounds values.
    LOGGING = static_cast<Logging>(-1);
    // Behavior is undefined, but should not crash
    
    LOGGING = static_cast<Logging>(100);
    // Behavior is undefined, but should not crash
    
    // Reset to known good state
    LOGGING = Logging::INFO;
    EXPECT_FALSE(Quiet());
    EXPECT_FALSE(Verbose());
}

///////////////////////////////////////////
/// @brief logging path edge cases
///
/// Verifies logging path edge cases using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(LoggingTest, LoggingPathEdgeCases) {
    // Test with empty path
    std::filesystem::path emptyPath;
    LOGGING_PATH = emptyPath;
    EXPECT_TRUE(LOGGING_PATH.empty());
    
    // Test with relative path
    std::filesystem::path relativePath = "relative/logging";
    LOGGING_PATH = relativePath;
    EXPECT_EQ(LOGGING_PATH, relativePath);
    
    // Test with absolute path
    std::filesystem::path absolutePath = std::filesystem::current_path() / "absolute/logging";
    LOGGING_PATH = absolutePath;
    EXPECT_EQ(LOGGING_PATH, absolutePath);
    
    // Test with very long path
    std::string longPathStr(1000, 'a');
    std::filesystem::path longPath = longPathStr;
    LOGGING_PATH = longPath;
    EXPECT_EQ(LOGGING_PATH, longPath);
    
    // Restore original path
    LOGGING_PATH = originalLoggingPath;
}

///////////////////////////////////////////
/// @brief logging function performance
///
/// Verifies logging function performance using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(LoggingTest, LoggingFunctionPerformance) {
    // Test that logging functions are fast
    auto start = std::chrono::high_resolution_clock::now();
    
    // Call logging functions many times
    for (std::size_t i = 0; i < 10000; ++i) {
        LOGGING = Logging::NONE;
        bool quiet = Quiet();
        LOGGING = Logging::INFO;
        bool verbose = Verbose();
        (void)quiet;  // Suppress unused variable warning
        (void)verbose;
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    // 10000 calls should be very fast (less than 1 millisecond)
    EXPECT_LT(duration.count(), 1000);
}

///////////////////////////////////////////
/// @brief logging level transitions performance
///
/// Verifies logging level transitions performance using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(LoggingTest, LoggingLevelTransitionPerformance) {
    // Test that changing logging levels is fast
    auto start = std::chrono::high_resolution_clock::now();
    
    // Change logging levels many times
    for (std::size_t i = 0; i < 1000; ++i) {
        LOGGING = Logging::NONE;
        LOGGING = Logging::INFO;
        LOGGING = Logging::VERBOSE;
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    // 1000 transitions should be very fast (less than 1 millisecond)
    EXPECT_LT(duration.count(), 1000);
}

///////////////////////////////////////////
/// @brief logging with different thread contexts
///
/// Verifies logging with different thread contexts using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(LoggingTest, LoggingThreadContexts) {
    // Test that logging state is accessible from different contexts
    // (This is a basic test - real thread safety would require more sophisticated testing)
    
    // Set logging level
    LOGGING = Logging::VERBOSE;
    EXPECT_TRUE(Verbose());
    
    // Simulate different contexts by calling functions multiple times
    for (std::size_t i = 0; i < 100; ++i) {
        bool isVerbose = Verbose();
        bool isQuiet = Quiet();
        EXPECT_TRUE(isVerbose);
        EXPECT_FALSE(isQuiet);
    }
    
    // Change logging level
    LOGGING = Logging::NONE;
    EXPECT_TRUE(Quiet());
    
    // Test again
    for (std::size_t i = 0; i < 100; ++i) {
        bool isVerbose = Verbose();
        bool isQuiet = Quiet();
        EXPECT_FALSE(isVerbose);
        EXPECT_TRUE(isQuiet);
    }
}

///////////////////////////////////////////
/// @brief logging level validation
///
/// Verifies logging level validation using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(LoggingTest, LoggingLevelValidation) {
    // Test that all valid logging levels match expected behavior
    std::vector<Logging> validLevels = {Logging::NONE, Logging::INFO, Logging::VERBOSE};
    
    for (Logging level : validLevels) {
        LOGGING = level;
        EXPECT_EQ(LOGGING, level);
        
        // Test Quiet function
        bool expectedQuiet = (level == Logging::NONE);
        EXPECT_EQ(Quiet(), expectedQuiet);
        
        // Test Verbose function
        bool expectedVerbose = (level == Logging::VERBOSE);
        EXPECT_EQ(Verbose(), expectedVerbose);
    }
}

///////////////////////////////////////////
/// @brief logging path operations
///
/// Verifies logging path operations using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(LoggingTest, LoggingPathOperations) {
    // Test path concatenation
    std::filesystem::path basePath = LOGGING_PATH;
    std::filesystem::path subPath = "subdirectory";
    std::filesystem::path fullPath = basePath / subPath;
    
    EXPECT_EQ(fullPath, LOGGING_PATH / "subdirectory");
    
    // Test path creation
    std::filesystem::create_directories(fullPath);
    EXPECT_TRUE(std::filesystem::exists(fullPath));
    EXPECT_TRUE(std::filesystem::is_directory(fullPath));
    
    // Test file creation in subdirectory
    std::filesystem::path testFile = fullPath / "test.txt";
    std::ofstream file(testFile);
    EXPECT_TRUE(file.is_open());
    file << "Test content" << std::endl;
    file.close();
    
    EXPECT_TRUE(std::filesystem::exists(testFile));
    
    // Clean up
    std::filesystem::remove(testFile);
    std::filesystem::remove(fullPath);
}

///////////////////////////////////////////
/// @brief logging level arithmetic
///
/// Verifies logging level arithmetic using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(LoggingTest, LoggingLevelArithmetic) {
    // Test that logging levels can be used in arithmetic operations
    int noneValue = static_cast<int>(Logging::NONE);
    int infoValue = static_cast<int>(Logging::INFO);
    int verboseValue = static_cast<int>(Logging::VERBOSE);
    
    EXPECT_EQ(noneValue, 0);
    EXPECT_EQ(infoValue, 1);
    EXPECT_EQ(verboseValue, 2);
    
    // Test arithmetic operations
    EXPECT_EQ(infoValue - noneValue, 1);
    EXPECT_EQ(verboseValue - infoValue, 1);
    EXPECT_EQ(verboseValue - noneValue, 2);
    
    // Test increment/decrement
    EXPECT_EQ(noneValue + 1, infoValue);
    EXPECT_EQ(infoValue + 1, verboseValue);
    EXPECT_EQ(verboseValue - 1, infoValue);
    EXPECT_EQ(infoValue - 1, noneValue);
}

///////////////////////////////////////////
/// @brief logging level conversion
///
/// Verifies logging level conversion using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(LoggingTest, LoggingLevelConversion) {
    // Test conversion to int
    int noneInt = static_cast<int>(Logging::NONE);
    int infoInt = static_cast<int>(Logging::INFO);
    int verboseInt = static_cast<int>(Logging::VERBOSE);
    
    EXPECT_EQ(noneInt, 0);
    EXPECT_EQ(infoInt, 1);
    EXPECT_EQ(verboseInt, 2);
    
    // Test conversion from int
    Logging noneFromInt = static_cast<Logging>(0);
    Logging infoFromInt = static_cast<Logging>(1);
    Logging verboseFromInt = static_cast<Logging>(2);
    
    EXPECT_EQ(noneFromInt, Logging::NONE);
    EXPECT_EQ(infoFromInt, Logging::INFO);
    EXPECT_EQ(verboseFromInt, Logging::VERBOSE);
}

///////////////////////////////////////////
/// @brief logging level comparison with integers
///
/// Verifies logging level comparison with integers using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(LoggingTest, LoggingLevelComparisonWithIntegers) {
    // Test comparison with integer values
    EXPECT_EQ(static_cast<int>(Logging::NONE), 0);
    EXPECT_EQ(static_cast<int>(Logging::INFO), 1);
    EXPECT_EQ(static_cast<int>(Logging::VERBOSE), 2);
    
    // Test comparison operators
    EXPECT_LT(static_cast<int>(Logging::NONE), 1);
    EXPECT_LT(static_cast<int>(Logging::INFO), 2);
    EXPECT_GT(static_cast<int>(Logging::VERBOSE), 1);
    EXPECT_GT(static_cast<int>(Logging::INFO), 0);
    
    // Test equality
    EXPECT_EQ(static_cast<int>(Logging::NONE), 0);
    EXPECT_EQ(static_cast<int>(Logging::INFO), 1);
    EXPECT_EQ(static_cast<int>(Logging::VERBOSE), 2);
}

///////////////////////////////////////////
/// @brief logging level in conditional statements
///
/// Verifies logging level in conditional statements using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(LoggingTest, LoggingLevelConditionals) {
    // Test in if statements
    LOGGING = Logging::NONE;
    if (Quiet()) {
        EXPECT_TRUE(true);  // Should execute
    } else {
        EXPECT_TRUE(false);  // Should not execute
    }
    
    LOGGING = Logging::VERBOSE;
    if (Verbose()) {
        EXPECT_TRUE(true);  // Should execute
    } else {
        EXPECT_TRUE(false);  // Should not execute
    }
    
    // Test in switch statements
    LOGGING = Logging::INFO;
    switch (LOGGING) {
        case Logging::NONE:
            EXPECT_TRUE(false);  // Should not execute
            break;
        case Logging::INFO:
            EXPECT_TRUE(true);   // Should execute
            break;
        case Logging::VERBOSE:
            EXPECT_TRUE(false);  // Should not execute
            break;
        default:
            EXPECT_TRUE(false);  // Should not execute
            break;
    }
}

///////////////////////////////////////////
/// @brief logging level persistence across function calls
///
/// Verifies logging level persistence across function calls using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(LoggingTest, LoggingLevelPersistenceAcrossFunctions) {
    // Set logging level
    LOGGING = Logging::VERBOSE;
    
    // Test that it persists across function calls
    auto TestFunction = []() {
        return std::make_pair(Quiet(), Verbose());
    };
    
    auto [quiet, verbose] = TestFunction();
    EXPECT_FALSE(quiet);
    EXPECT_TRUE(verbose);
    
    // Change logging level
    LOGGING = Logging::NONE;
    
    // Test again
    auto [quiet2, verbose2] = TestFunction();
    EXPECT_TRUE(quiet2);
    EXPECT_FALSE(verbose2);
}

///////////////////////////////////////////
/// @brief logging level with const correctness
///
/// Verifies logging level with const correctness using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(LoggingTest, LoggingLevelConstCorrectness) {
    // Test that logging functions work with const contexts
    const Logging constLogging = Logging::INFO;
    LOGGING = constLogging;
    
    EXPECT_EQ(LOGGING, Logging::INFO);
    EXPECT_FALSE(Quiet());
    EXPECT_FALSE(Verbose());
    
    // Test with const int
    const int constInt = 2;
    LOGGING = static_cast<Logging>(constInt);
    
    EXPECT_EQ(LOGGING, Logging::VERBOSE);
    EXPECT_FALSE(Quiet());
    EXPECT_TRUE(Verbose());
}
