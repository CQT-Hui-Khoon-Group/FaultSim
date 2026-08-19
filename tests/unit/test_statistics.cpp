////////////////////////////////////////////////////////////
/// @file test_statistics.cpp
/// @brief Unit tests for `Statistics.hpp` mean and related helpers in FaultSim
///
/// Exercises unweighted and weighted means, empty-input error handling, and
/// representative numeric edge cases used by the simulation stack.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Simulation/Numerics/Statistics.hpp>
#include <vector>
#include <cmath>

///////////////////////////////////////////
/// @brief Test fixture for Statistics tests
///
/// Provides a small fixed dataset for mean computations.
///////////////////////////////////////////
class StatisticsTest : public ::testing::Test {
protected:
    void SetUp() override {
        testData = {1.0, 2.0, 3.0, 4.0, 5.0};
    }

    std::vector<double> testData;
};

///////////////////////////////////////////
/// @brief Unweighted mean over a simple increasing sequence
///
/// Verifies Unweighted mean over a simple increasing sequence using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(StatisticsTest, BasicMeanCalculation) {
    double mean = Mean(testData);
    EXPECT_NEAR(mean, 3.0, 1e-10);
}

///////////////////////////////////////////
/// @brief Weighted mean with monotone weights
///
/// Verifies Weighted mean with monotone weights using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(StatisticsTest, WeightedMeanCalculation) {
    std::vector<double> weights = {1.0, 2.0, 3.0, 4.0, 5.0};
    double weightedMean = Mean(testData, weights);
    EXPECT_GT(weightedMean, 3.0);  // Should be higher than unweighted mean
}

///////////////////////////////////////////
/// @brief Mean rejects an empty sample
///
/// Verifies Mean rejects an empty sample using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(StatisticsTest, MeanWithEmptyData) {
    std::vector<double> emptyData;
    EXPECT_THROW(Mean(emptyData), std::invalid_argument);
}

///////////////////////////////////////////
/// @brief Mean of a single-element vector
///
/// Verifies Mean of a single-element vector using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(StatisticsTest, MeanWithSingleValue) {
    std::vector<double> singleValue = {42.0};
    double mean = Mean(singleValue);
    EXPECT_DOUBLE_EQ(mean, 42.0);
}

///////////////////////////////////////////
/// @brief Mean over all-negative values
///
/// Verifies Mean over all-negative values using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(StatisticsTest, MeanWithNegativeValues) {
    std::vector<double> negativeData = {-1.0, -2.0, -3.0, -4.0, -5.0};
    double mean = Mean(negativeData);
    EXPECT_NEAR(mean, -3.0, 1e-10);
}

///////////////////////////////////////////
/// @brief Mean over symmetric positive and negative values
///
/// Verifies Mean over symmetric positive and negative values using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(StatisticsTest, MeanWithMixedValues) {
    std::vector<double> mixedData = {-2.0, -1.0, 0.0, 1.0, 2.0};
    double mean = Mean(mixedData);
    EXPECT_NEAR(mean, 0.0, 1e-10);
}

TEST_F(StatisticsTest, RelativeConfidenceIntervalWidthSymmetric) {
    const double mean = 0.5;
    const double halfCI = 0.05;
    const double rel = RelativeConfidenceIntervalWidth(mean, mean - halfCI, mean + halfCI);
    EXPECT_NEAR(rel, 0.1, 1e-12);
}

TEST_F(StatisticsTest, RelativeConfidenceIntervalWidthNearZeroMean) {
    const double mean = 1e-15;
    const double rel = RelativeConfidenceIntervalWidth(mean, -0.002, 0.002, 1e-12);
    EXPECT_GT(rel, 1.0);
}

TEST_F(StatisticsTest, RelativeConfidenceIntervalWidthNegativeMeanSmallCi) {
    const double mean = -0.024;
    const double rel = RelativeConfidenceIntervalWidth(mean, -0.026, -0.022);
    EXPECT_LT(rel, 0.2);
}

TEST_F(StatisticsTest, ISComplementUsesLogicalLossMomentsDirectly) {
    const auto [mean, variance, lowerCI, upperCI] =
        ComputeISComplementEstimators(
            2.0,
            1.0,
            3.0,
            0.25,
            2.25,
            2.0625,
            3.0,
            95.0);

    EXPECT_NEAR(mean, 0.5, 1e-12);
    EXPECT_NEAR(variance, 1.0 / 6.0, 1e-12);
    EXPECT_LT(lowerCI, mean);
    EXPECT_GT(upperCI, mean);
}

TEST_F(StatisticsTest, MinimumVarianceISSelectsDirectFidelity) {
    const auto [mean, variance, lowerCI, upperCI] =
        ComputeMinimumVarianceISEstimators(
            1.0, 3.0, 5.0, 0.0, 0.0, 0.0, 2.0, 95.0);

    EXPECT_DOUBLE_EQ(mean, 0.0);
    EXPECT_DOUBLE_EQ(variance, 0.0);
    EXPECT_DOUBLE_EQ(lowerCI, 0.0);
    EXPECT_DOUBLE_EQ(upperCI, 0.0);
}

TEST_F(StatisticsTest, MinimumVarianceISSelectsComplementaryInfidelity) {
    const auto [mean, variance, lowerCI, upperCI] =
        ComputeMinimumVarianceISEstimators(
            1.0, 3.0, 5.0, 3.0, 5.0, 5.0, 2.0, 95.0);

    EXPECT_DOUBLE_EQ(mean, 1.0);
    EXPECT_DOUBLE_EQ(variance, 0.0);
    EXPECT_DOUBLE_EQ(lowerCI, 1.0);
    EXPECT_DOUBLE_EQ(upperCI, 1.0);
}

TEST_F(StatisticsTest, MinimumVarianceISReversesComplementConfidenceBounds) {
    const auto complement = ComputeISComplementEstimators(
        2.0, 1.0, 3.0, 0.25, 2.25, 2.0625, 3.0, 95.0);
    const auto adaptive = ComputeMinimumVarianceISEstimators(
        2.0, 1.0, 3.0, 0.25, 2.25, 2.0625, 3.0, 95.0);

    EXPECT_DOUBLE_EQ(std::get<0>(adaptive), 1.0 - std::get<0>(complement));
    EXPECT_DOUBLE_EQ(std::get<1>(adaptive), std::get<1>(complement));
    EXPECT_DOUBLE_EQ(std::get<2>(adaptive), 1.0 - std::get<3>(complement));
    EXPECT_DOUBLE_EQ(std::get<3>(adaptive), 1.0 - std::get<2>(complement));
}

TEST_F(StatisticsTest, MinimumVarianceISTieRetainsDirectFidelity) {
    const auto [mean, variance, lowerCI, upperCI] =
        ComputeMinimumVarianceISEstimators(
            1.0, 4.0, 8.0, 2.0, 4.0, 4.0, 2.0, 95.0);

    EXPECT_DOUBLE_EQ(mean, 1.0);
    EXPECT_DOUBLE_EQ(variance, 0.5);
    EXPECT_LT(lowerCI, mean);
    EXPECT_GT(upperCI, mean);
}

TEST_F(StatisticsTest, RegressionISMatchesSameSampleControlVariateMoments) {
    const auto [mean, variance, lowerCI, upperCI] =
        ComputeRegressionISEstimators(
            1.0, 3.5, 5.25, 2.5, 4.25, 3.61, 3.0, 95.0);

    constexpr double expectedBeta = 8.0 / 7.0;
    const double expectedMean =
        2.5 / 3.0 - expectedBeta * (3.5 / 3.0 - 1.0);
    EXPECT_NEAR(mean, expectedMean, 1e-12);
    EXPECT_NEAR(variance, 1.0 / 3150.0, 1e-12);
    EXPECT_LT(lowerCI, mean);
    EXPECT_GT(upperCI, mean);
}

TEST_F(StatisticsTest, RegressionISFallsBackWhenWeightsAreConstant) {
    const auto regression = ComputeRegressionISEstimators(
        1.0, 4.0, 8.0, 2.0, 4.0, 4.0, 2.0, 95.0);
    const auto adaptive = ComputeMinimumVarianceISEstimators(
        1.0, 4.0, 8.0, 2.0, 4.0, 4.0, 2.0, 95.0);

    EXPECT_EQ(regression, adaptive);
}

TEST_F(StatisticsTest, RegressionISFallsBackWithOneSample) {
    const auto regression = ComputeRegressionISEstimators(
        1.0, 2.0, 4.0, 1.5, 3.0, 2.25, 1.0, 95.0);
    const auto adaptive = ComputeMinimumVarianceISEstimators(
        1.0, 2.0, 4.0, 1.5, 3.0, 2.25, 1.0, 95.0);

    EXPECT_EQ(regression, adaptive);
}

TEST_F(StatisticsTest, FitBinomialIsotonicPinsZeroAndEnforcesMonotonicity) {
    const auto predictor = FitBinomialIsotonic(
        {{0, 10.0}, {1, 8.0}, {2, 4.0}},
        {{0, 10.0}, {1, 10.0}, {2, 10.0}});
    EXPECT_NEAR(predictor(0), 1.0, 1e-12);
    EXPECT_NEAR(predictor(1), 0.8, 1e-12);
    EXPECT_GE(predictor(1), predictor(2));
    EXPECT_GE(predictor(2), predictor(5));
}

TEST_F(StatisticsTest, BuildConditionalFaultDistributionRenormalizes) {
    const std::vector<std::pair<std::size_t, double>> faultDistribution = {{0, 0.5}, {1, 0.5}};
    const auto conditional = BuildConditionalFaultDistribution(
        faultDistribution,
        [](const std::size_t faultCount) { return faultCount == 0 ? 1.0 : 0.5; });
    double massSum = 0.0;
    for (const auto& [faultCount, probability] : conditional) {
        (void)(faultCount);
        massSum += probability;
    }
    EXPECT_NEAR(massSum, 1.0, 1e-12);
    EXPECT_NEAR(conditional.front().second, 2.0 / 3.0, 1e-12);
}
