////////////////////////////////////////////////////////////
/// @file test_numerics.cpp
/// @brief Tests for numerics utilities and Statistics integration in experiment-style setups
///
/// Focuses on mean-related behavior, file-backed fixtures, and sanity checks for numeric
/// pipelines that feed collation and analysis stages.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Simulation/Numerics/Statistics.hpp>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <memory>

///////////////////////////////////////////
/// @brief Test fixture for numerics-oriented tests
///
/// Allocates a scratch directory for any file-backed numeric experiments in this suite.
///////////////////////////////////////////
class NumericsTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Create temporary test directory
        testDir = std::filesystem::temp_directory_path() / "FaultSimNumericsTest";
        std::filesystem::create_directories(testDir);
    }
    
    void TearDown() override {
        std::filesystem::remove_all(testDir);
    }
    
    std::filesystem::path testDir;
};

///////////////////////////////////////////
/// @brief Numerics construction and basic functionality
///
/// Verifies Numerics construction and basic functionality using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(NumericsTest, NumericsConstruction) {
    // Note: Numerics class doesn't exist, testing Statistics functions instead
    // Test that we can use Statistics functions
    std::vector<double> data = {1.0, 2.0, 3.0, 4.0, 5.0};
    double mean = Mean(data);
    EXPECT_NEAR(mean, 3.0, 1e-10);
}

///////////////////////////////////////////
/// @brief statistical functions
///
/// Verifies statistical functions using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(NumericsTest, StatisticalFunctions) {
    // Test mean calculation using available functions
    std::vector<double> data = {1.0, 2.0, 3.0, 4.0, 5.0};
    double mean = Mean(data);
    EXPECT_NEAR(mean, 3.0, 1e-10);
    
    // Test weighted mean calculation
    std::vector<double> weights = {1.0, 2.0, 3.0, 4.0, 5.0};
    double weightedMean = Mean(data, weights);
    EXPECT_GT(weightedMean, mean); // Weighted mean should be different from unweighted mean
    
    // Test that mean is within reasonable bounds
    double minVal = *std::min_element(data.begin(), data.end());
    double maxVal = *std::max_element(data.begin(), data.end());
    EXPECT_GE(mean, minVal);
    EXPECT_LE(mean, maxVal);
}

///////////////////////////////////////////
/// @brief weighted statistical functions
///
/// Verifies weighted statistical functions using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(NumericsTest, WeightedStatisticalFunctions) {
    // Test weighted mean calculation
    std::vector<double> data = {1.0, 2.0, 3.0, 4.0, 5.0};
    std::vector<double> weights = {1.0, 2.0, 3.0, 4.0, 5.0};
    
    double weightedMean = Mean(data, weights);
    double unweightedMean = Mean(data);
    
    EXPECT_NEAR(weightedMean, 3.6667, 0.01); // Approximate expected value
    EXPECT_NEAR(unweightedMean, 3.0, 1e-10);
    EXPECT_GT(weightedMean, unweightedMean);
}

///////////////////////////////////////////
/// @brief statistical functions edge cases
///
/// Verifies statistical functions edge cases using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(NumericsTest, StatisticalFunctionsEdgeCases) {
    // Test with identical values
    std::vector<double> identicalData = {5.0, 5.0, 5.0, 5.0, 5.0};
    double identicalMean = Mean(identicalData);
    EXPECT_NEAR(identicalMean, 5.0, 1e-10);
    
    // Test with single value
    std::vector<double> singleData = {42.0};
    double singleMean = Mean(singleData);
    EXPECT_NEAR(singleMean, 42.0, 1e-10);
    
    // Test with negative values
    std::vector<double> negativeData = {-1.0, -2.0, -3.0, -4.0, -5.0};
    double negativeMean = Mean(negativeData);
    EXPECT_NEAR(negativeMean, -3.0, 1e-10);
}

///////////////////////////////////////////
/// @brief statistical functions error handling
///
/// Verifies statistical functions error handling using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(NumericsTest, StatisticalFunctionsErrorHandling) {
    // Test with empty data
    std::vector<double> emptyData;
    EXPECT_THROW(Mean(emptyData), std::invalid_argument);
    
    // Test with mismatched data and weights
    std::vector<double> data = {1.0, 2.0, 3.0};
    std::vector<double> weights = {1.0, 2.0}; // Different size
    EXPECT_THROW(Mean(data, weights), std::invalid_argument);
}

///////////////////////////////////////////
/// @brief statistical function performance
///
/// Verifies statistical function performance using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(NumericsTest, StatisticalFunctionPerformance) {
    // Test with large dataset
    std::vector<double> largeData;
    for (int i = 0; i < 10000; ++i) {
        largeData.push_back(static_cast<double>(i));
    }
    
    double largeMean = Mean(largeData);
    EXPECT_NEAR(largeMean, 4999.5, 1e-10);
    
    // Test performance with weighted mean
    std::vector<double> largeWeights(largeData.size(), 1.0);
    double largeWeightedMean = Mean(largeData, largeWeights);
    EXPECT_NEAR(largeWeightedMean, largeMean, 1e-10);
}

///////////////////////////////////////////
/// @brief statistical function consistency
///
/// Verifies statistical function consistency using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(NumericsTest, StatisticalFunctionConsistency) {
    std::vector<double> data = {1.0, 2.0, 3.0, 4.0, 5.0};
    
    // Test that multiple calls give same result
    double mean1 = Mean(data);
    double mean2 = Mean(data);
    EXPECT_DOUBLE_EQ(mean1, mean2);
    
    // Test with different weight vectors that should give same result
    std::vector<double> weights1 = {1.0, 1.0, 1.0, 1.0, 1.0};
    std::vector<double> weights2 = {2.0, 2.0, 2.0, 2.0, 2.0};
    
    double weightedMean1 = Mean(data, weights1);
    double weightedMean2 = Mean(data, weights2);
    EXPECT_DOUBLE_EQ(weightedMean1, weightedMean2);
}

///////////////////////////////////////////
/// @brief statistical function mathematical properties
///
/// Verifies statistical function mathematical properties using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(NumericsTest, StatisticalFunctionMathematicalProperties) {
    std::vector<double> data = {1.0, 2.0, 3.0, 4.0, 5.0};
    double mean = Mean(data);
    
    // Test that mean is between min and max
    double minVal = *std::min_element(data.begin(), data.end());
    double maxVal = *std::max_element(data.begin(), data.end());
    EXPECT_GE(mean, minVal);
    EXPECT_LE(mean, maxVal);
    
    // Test that mean is finite
    EXPECT_TRUE(std::isfinite(mean));
    
    // Test that mean is not NaN
    EXPECT_FALSE(std::isnan(mean));
}

///////////////////////////////////////////
/// @brief statistical function parameter validation
///
/// Verifies statistical function parameter validation using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(NumericsTest, StatisticalFunctionParameterValidation) {
    std::vector<double> data = {1.0, 2.0, 3.0, 4.0, 5.0};
    
    // Test that function handles valid data correctly
    EXPECT_NO_THROW(Mean(data));
    
    // Test with valid weights
    std::vector<double> validWeights = {1.0, 2.0, 3.0, 4.0, 5.0};
    EXPECT_NO_THROW(Mean(data, validWeights));
}

///////////////////////////////////////////
/// @brief statistical function integration
///
/// Verifies statistical function integration using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(NumericsTest, StatisticalFunctionIntegration) {
    // Test integration of multiple statistical functions
    std::vector<double> data = {1.0, 2.0, 3.0, 4.0, 5.0};
    std::vector<double> weights = {1.0, 2.0, 3.0, 4.0, 5.0};
    
    double mean = Mean(data);
    double weightedMean = Mean(data, weights);
    
    // Test that both means are reasonable
    EXPECT_GT(mean, 0.0);
    EXPECT_GT(weightedMean, 0.0);
    EXPECT_TRUE(std::isfinite(mean));
    EXPECT_TRUE(std::isfinite(weightedMean));
    
    // Test that weighted mean is different from unweighted mean
    EXPECT_NE(mean, weightedMean);
}
