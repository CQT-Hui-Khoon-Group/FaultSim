////////////////////////////////////////////////////////////
/// @file test_statistics.cpp
/// @brief Tests for means, importance-sampling estimators, and acceptance helpers.
///
/// Covers importance-sampling (IS) and regression importance-sampling (RIS) moments and fallback behavior,
/// relative confidence widths, isotonic acceptance prediction (including gaps, block boundaries, and tail
/// extension), conditional fault-count normalization, and interval-conditioned normal sampling with moment
/// checks and extreme-tail coverage.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/Numeric.hpp>

#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values that differ from their expected value only by double-precision rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values whose computation accumulates rounding over many floating-point operations.
////////////////////////////////////////////////////////////
constexpr double ACCUMULATED_ROUNDING_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Permitted deviation of truncated-normal sample moments over 40,000 draws from their exact values.
////////////////////////////////////////////////////////////
constexpr double SAMPLED_MOMENT_TOLERANCE = 0.01;

////////////////////////////////////////////////////////////
/// @brief Truncated-normal draws preserve bounded-normal moments and extreme-tail support.
////////////////////////////////////////////////////////////
TEST(TruncatedNormalTest, MomentsAndExtremeIntervals) {
  std::mt19937_64 rng(8243);
  double sum = 0.0;
  double square = 0.0;
  constexpr std::size_t count = 40000;
  for (std::size_t i = 0; i < count; ++i) {
    const double x = SampleTruncatedNormal(0.0, 1.0, -1.0, 1.0, rng);
    ASSERT_GE(x, -1.0);
    ASSERT_LE(x, 1.0);
    sum += x;
    square += x * x;
  }
  EXPECT_NEAR(sum / count, 0.0, SAMPLED_MOMENT_TOLERANCE);
  EXPECT_NEAR(square / count, 0.2911250948, SAMPLED_MOMENT_TOLERANCE);
  for (const auto& bounds : {std::pair{30.0, 31.0}, std::pair{-41.0, -40.0}, std::pair{8.0, 8.00000001}}) {
    for (int i = 0; i < 100; ++i) {
      const double x = SampleTruncatedNormal(0.0, 1.0, bounds.first, bounds.second, rng);
      EXPECT_GE(x, bounds.first);
      EXPECT_LE(x, bounds.second);
    }
  }
  EXPECT_THROW(SampleTruncatedNormal(0.0, 1.0, 1.0, 1.0, rng), std::runtime_error);
  EXPECT_THROW(SampleTruncatedNormal(0.0, 0.0, -1.0, 1.0, rng), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Truncated-normal draws stay inside their bounds and equal, bit for bit, the draws recorded here, which were
///        computed independently from the same draw order, for the normal, exponential-tail (both signs) and
///        narrow-interval branches.
////////////////////////////////////////////////////////////
TEST(TruncatedNormalTest, MatchesRecordedDrawsExactly) {
  ////////////////////////////////////////////////////////////
  /// @struct ReferenceInterval
  /// @brief One interval and its first four recorded draws.
  ////////////////////////////////////////////////////////////
  struct ReferenceInterval {
      ////////////////////////////////////////////////////////////
      /// @brief Lower bound of the standard normal's interval.
      ////////////////////////////////////////////////////////////
      double lower;

      ////////////////////////////////////////////////////////////
      /// @brief Upper bound of the standard normal's interval.
      ////////////////////////////////////////////////////////////
      double upper;

      ////////////////////////////////////////////////////////////
      /// @brief First draws from an engine seeded with DeriveSeed("truncated normal").
      ////////////////////////////////////////////////////////////
      std::array<double, 4> draws;
  };
  const std::array<ReferenceInterval, 5> references = {{
      {-1.0, 1.0, {0x1.4a97a582482d5p-1, -0x1.1a38fc93befddp-1, -0x1.dbef2f78fc958p-1, -0x1.df2ffff675287p-2}},
      {30.0, 31.0, {0x1.e0e43988a3474p+4, 0x1.e007fa66d8b6bp+4, 0x1.e0d2f90d0d15ep+4, 0x1.e01a702063b8fp+4}},
      {-41.0, -40.0, {-0x1.4055a0335819bp+5, -0x1.4002fe45a7b53p+5, -0x1.404f273761c40p+5, -0x1.4009eb473f8f8p+5}},
      {8.0, 8.00000001, {0x1.000000045c8c9p+3, 0x1.000000004e17ep+3, 0x1.0000000439c7cp+3, 0x1.00000000f2322p+3}},
      {0.5,
       std::numeric_limits<double>::infinity(),
       {0x1.ce7b53d0c0584p+0, 0x1.b5329db5cb939p+0, 0x1.4d7e783368418p-1, 0x1.47bc6e5596ed4p+0}},
  }};
  for (const auto& reference : references) {
    std::mt19937_64 rng(DeriveSeed("truncated normal"));
    for (const double expected : reference.draws) {
      const double value = SampleTruncatedNormal(0.0, 1.0, reference.lower, reference.upper, rng);
      EXPECT_GE(value, reference.lower);
      EXPECT_LE(value, reference.upper);
      EXPECT_EQ(value, expected) << reference.lower << " " << reference.upper;
    }
  }
}

////////////////////////////////////////////////////////////
/// @class StatisticsTest
/// @brief Test fixture for Statistics tests
///
/// Provides a small fixed dataset for mean computations.
////////////////////////////////////////////////////////////
class StatisticsTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initializes the fixed dataset used by the mean tests.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      testData = {1.0, 2.0, 3.0, 4.0, 5.0};
    }

    ////////////////////////////////////////////////////////////
    /// @brief Scalar observations used by statistics tests.
    ////////////////////////////////////////////////////////////
    std::vector<double> testData;
};

////////////////////////////////////////////////////////////
/// @brief Unweighted mean over a simple increasing sequence
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, BasicMeanCalculation) {
  double mean = Mean(testData);
  EXPECT_NEAR(mean, 3.0, ACCUMULATED_ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Weighted mean matches the hand-calculated ratio for increasing weights.
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, WeightedMeanCalculation) {
  std::vector<double> weights = {1.0, 2.0, 3.0, 4.0, 5.0};
  double weightedMean = Mean(testData, weights);
  EXPECT_NEAR(weightedMean, 55.0 / 15.0, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Mean rejects an empty sample
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, MeanWithEmptyData) {
  std::vector<double> emptyData;
  EXPECT_THROW(Mean(emptyData), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Mean of a single-element vector
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, MeanWithSingleValue) {
  std::vector<double> singleValue = {42.0};
  double mean = Mean(singleValue);
  EXPECT_DOUBLE_EQ(mean, 42.0);
}

////////////////////////////////////////////////////////////
/// @brief Median takes the middle value, or the mean of the two middle values, and rejects an empty sample
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, MedianOddEvenAndEmpty) {
  EXPECT_DOUBLE_EQ(Median({5.0, 1.0, 3.0}), 3.0);
  EXPECT_DOUBLE_EQ(Median({4.0, 1.0, 3.0, 2.0}), 2.5);
  EXPECT_THROW(Median({}), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Mean over all-negative values
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, MeanWithNegativeValues) {
  std::vector<double> negativeData = {-1.0, -2.0, -3.0, -4.0, -5.0};
  double mean = Mean(negativeData);
  EXPECT_NEAR(mean, -3.0, ACCUMULATED_ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Mean over symmetric positive and negative values
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, MeanWithMixedValues) {
  std::vector<double> mixedData = {-2.0, -1.0, 0.0, 1.0, 2.0};
  double mean = Mean(mixedData);
  EXPECT_NEAR(mean, 0.0, ACCUMULATED_ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Verifies that symmetric relative width equals the half-width divided by the mean.
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, RelativeConfidenceIntervalWidthSymmetric) {
  const double mean = 0.5;
  const double halfCI = 0.05;
  const double rel = RelativeConfidenceIntervalWidth(mean, mean - halfCI, mean + halfCI);
  EXPECT_NEAR(rel, 0.1, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Verifies that a near-zero mean produces a large relative confidence width.
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, RelativeConfidenceIntervalWidthNearZeroMean) {
  const double mean = 1e-15;
  const double rel = RelativeConfidenceIntervalWidth(mean, -0.002, 0.002, 1e-12);
  EXPECT_GT(rel, 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Verifies that a negative mean uses its magnitude when scaling confidence width.
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, RelativeConfidenceIntervalWidthNegativeMeanSmallCi) {
  const double mean = -0.024;
  const double rel = RelativeConfidenceIntervalWidth(mean, -0.026, -0.022);
  EXPECT_LT(rel, 0.2);
}

////////////////////////////////////////////////////////////
/// @brief Verifies IS complement uses logical loss moments directly.
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, ISComplementUsesLogicalLossMomentsDirectly) {
  const auto [mean, variance, lowerCI, upperCI] =
      ComputeISComplementEstimators(2.0, 1.0, 3.0, 0.25, 2.25, 2.0625, 3.0, 95.0);

  EXPECT_NEAR(mean, 0.5, ROUNDING_TOLERANCE);
  EXPECT_NEAR(variance, 1.0 / 6.0, ROUNDING_TOLERANCE);
  EXPECT_LT(lowerCI, mean);
  EXPECT_GT(upperCI, mean);
}

////////////////////////////////////////////////////////////
/// @brief Verifies minimum variance IS selects direct fidelity.
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, MinimumVarianceISSelectsDirectFidelity) {
  const auto [mean, variance, lowerCI, upperCI] =
      ComputeMinimumVarianceISEstimators(1.0, 3.0, 5.0, 0.0, 0.0, 0.0, 2.0, 95.0);

  EXPECT_DOUBLE_EQ(mean, 0.0);
  EXPECT_DOUBLE_EQ(variance, 0.0);
  EXPECT_DOUBLE_EQ(lowerCI, 0.0);
  EXPECT_DOUBLE_EQ(upperCI, 0.0);
}

////////////////////////////////////////////////////////////
/// @brief Verifies minimum variance IS selects complementary infidelity.
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, MinimumVarianceISSelectsComplementaryInfidelity) {
  const auto [mean, variance, lowerCI, upperCI] =
      ComputeMinimumVarianceISEstimators(1.0, 3.0, 5.0, 3.0, 5.0, 5.0, 2.0, 95.0);

  EXPECT_DOUBLE_EQ(mean, 1.0);
  EXPECT_DOUBLE_EQ(variance, 0.0);
  EXPECT_DOUBLE_EQ(lowerCI, 1.0);
  EXPECT_DOUBLE_EQ(upperCI, 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Verifies minimum variance IS reverses complement confidence bounds.
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, MinimumVarianceISReversesComplementConfidenceBounds) {
  const auto complement = ComputeISComplementEstimators(2.0, 1.0, 3.0, 0.25, 2.25, 2.0625, 3.0, 95.0);
  const auto adaptive = ComputeMinimumVarianceISEstimators(2.0, 1.0, 3.0, 0.25, 2.25, 2.0625, 3.0, 95.0);

  EXPECT_DOUBLE_EQ(std::get<0>(adaptive), 1.0 - std::get<0>(complement));
  EXPECT_DOUBLE_EQ(std::get<1>(adaptive), std::get<1>(complement));
  EXPECT_DOUBLE_EQ(std::get<2>(adaptive), 1.0 - std::get<3>(complement));
  EXPECT_DOUBLE_EQ(std::get<3>(adaptive), 1.0 - std::get<2>(complement));
}

////////////////////////////////////////////////////////////
/// @brief Verifies minimum variance IS tie retains direct fidelity.
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, MinimumVarianceISTieRetainsDirectFidelity) {
  const auto [mean, variance, lowerCI, upperCI] =
      ComputeMinimumVarianceISEstimators(1.0, 4.0, 8.0, 2.0, 4.0, 4.0, 2.0, 95.0);

  EXPECT_DOUBLE_EQ(mean, 1.0);
  EXPECT_DOUBLE_EQ(variance, 0.5);
  EXPECT_LT(lowerCI, mean);
  EXPECT_GT(upperCI, mean);
}

////////////////////////////////////////////////////////////
/// @brief Verifies regression IS matches same sample control variate moments.
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, RegressionISMatchesSameSampleControlVariateMoments) {
  const auto [mean, variance, lowerCI, upperCI] =
      ComputeRegressionISEstimators(1.0, 3.5, 5.25, 2.5, 4.25, 3.61, 3.0, 95.0);

  constexpr double expectedBeta = 8.0 / 7.0;
  const double expectedMean = 2.5 / 3.0 - expectedBeta * (3.5 / 3.0 - 1.0);
  EXPECT_NEAR(mean, expectedMean, ROUNDING_TOLERANCE);
  EXPECT_NEAR(variance, 1.0 / 3150.0, ROUNDING_TOLERANCE);
  const double halfWidth = 1.959963984540054 * std::sqrt(1.0 / 3150.0);
  EXPECT_NEAR(lowerCI, expectedMean - halfWidth, ACCUMULATED_ROUNDING_TOLERANCE);
  EXPECT_NEAR(upperCI, expectedMean + halfWidth, ACCUMULATED_ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Verifies regression IS falls back when weights are constant.
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, RegressionISFallsBackWhenWeightsAreConstant) {
  const auto regression = ComputeRegressionISEstimators(1.0, 4.0, 8.0, 2.0, 4.0, 4.0, 2.0, 95.0);
  const auto adaptive = ComputeMinimumVarianceISEstimators(1.0, 4.0, 8.0, 2.0, 4.0, 4.0, 2.0, 95.0);

  EXPECT_EQ(regression, adaptive);
}

////////////////////////////////////////////////////////////
/// @brief Verifies regression IS falls back with one sample.
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, RegressionISFallsBackWithOneSample) {
  const auto regression = ComputeRegressionISEstimators(1.0, 2.0, 4.0, 1.5, 3.0, 2.25, 1.0, 95.0);
  const auto adaptive = ComputeMinimumVarianceISEstimators(1.0, 2.0, 4.0, 1.5, 3.0, 2.25, 1.0, 95.0);

  EXPECT_EQ(regression, adaptive);
}

////////////////////////////////////////////////////////////
/// @brief Verifies isotonic acceptance preserves monotone input and bounds tail predictions.
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, FitBinomialIsotonicPreservesMonotoneAcceptanceAndBoundsTail) {
  const auto predictor = FitBinomialIsotonic({{0, 10.0}, {1, 8.0}, {2, 4.0}}, {{0, 10.0}, {1, 10.0}, {2, 10.0}});
  EXPECT_NEAR(predictor(0), 1.0, ROUNDING_TOLERANCE);
  EXPECT_NEAR(predictor(1), 0.8, ROUNDING_TOLERANCE);
  EXPECT_GE(predictor(1), predictor(2));
  EXPECT_GE(predictor(2), predictor(5));
}

////////////////////////////////////////////////////////////
/// @brief Verifies build conditional fault distribution renormalizes.
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, BuildConditionalFaultDistributionRenormalizes) {
  const std::vector<std::pair<std::size_t, double>> faultDistribution = {{0, 0.5}, {1, 0.5}};
  const auto conditional = BuildConditionalFaultDistribution(
      faultDistribution, [](const std::size_t faultCount) { return (faultCount == 0) ? 1.0 : 0.5; });
  double massSum = 0.0;
  for (const auto& [faultCount, probability] : conditional) {
    (void)(faultCount);
    massSum += probability;
  }
  EXPECT_NEAR(massSum, 1.0, ROUNDING_TOLERANCE);
  EXPECT_NEAR(conditional.front().second, 2.0 / 3.0, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Acceptance lookup preserves step boundaries, gaps, pooled blocks, and the final tail.
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, IsotonicAcceptanceLookupMatchesAllStepIntervals) {
  const auto predictor = FitBinomialIsotonic({{2, 8}, {5, 2}, {8, 6}, {12, 1}}, {{2, 10}, {5, 10}, {8, 10}, {12, 10}});
  for (std::size_t k = 0; k < 30; ++k) {
    const double expected = ((k < 2) ? 1.0 : (k < 5) ? 0.8 : (k < 12) ? 0.4 : 0.1);
    EXPECT_DOUBLE_EQ(predictor(k), expected) << "k=" << k;
  }
  const auto emptyPredictor = FitBinomialIsotonic({}, {});
  EXPECT_DOUBLE_EQ(emptyPredictor(0), 1.0);
  EXPECT_DOUBLE_EQ(emptyPredictor(100), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Violating acceptance rates pool by attempt counts, with zero faults pinned independently of input.
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, IsotonicAcceptancePoolsUnequalWeightsAndPinsZero) {
  const auto predictor = FitBinomialIsotonic({{3, 1}, {2, 8}, {0, 0}, {1, 1}}, {{2, 10}, {0, 10}, {3, 10}, {1, 2}});
  EXPECT_DOUBLE_EQ(predictor(0), 1);
  EXPECT_NEAR(predictor(1), 9.0 / 12.0, ROUNDING_TOLERANCE);
  EXPECT_NEAR(predictor(2), 9.0 / 12.0, ROUNDING_TOLERANCE);
  EXPECT_NEAR(predictor(3), 0.1, ROUNDING_TOLERANCE);
  EXPECT_NEAR(predictor(100), 0.1, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Normalized importance-sampling (NIS) moments reproduce a direct residual calculation and are invariant to
/// uniform weight scaling.
////////////////////////////////////////////////////////////
TEST_F(StatisticsTest, NISMatchesRawResidualVarianceAndWeightScaling) {
  const std::vector<double> values = {-0.4, 0.2, 0.9};
  const std::vector<double> weights = {0.5, 1, 2};
  constexpr double expectedMean = 1.8 / 3.5;
  double expectedVariance = 0;
  for (std::size_t i = 0; i < values.size(); ++i) {
    const double residual = weights[i] * (values[i] - expectedMean) / 3.5;
    expectedVariance += residual * residual;
  }
  for (const double scale : {1.0, 7.0}) {
    double weightSum = 0;
    double weightExpectSum = 0;
    double sqrWeightExpectSum = 0;
    double sqrWeightSqrExpectSum = 0;
    double sqrWeightSum = 0;
    for (std::size_t i = 0; i < values.size(); ++i) {
      const double w = scale * weights[i];
      const double x = values[i];
      weightSum += w;
      weightExpectSum += w * x;
      sqrWeightExpectSum += w * w * x;
      sqrWeightSqrExpectSum += w * w * x * x;
      sqrWeightSum += w * w;
    }
    const auto [mean, variance, lower, upper] =
        ComputeNISEstimators(weightSum, weightExpectSum, sqrWeightExpectSum, sqrWeightSqrExpectSum, sqrWeightSum, 95);
    EXPECT_NEAR(mean, expectedMean, ROUNDING_TOLERANCE);
    EXPECT_NEAR(variance, expectedVariance, ROUNDING_TOLERANCE);
    const double halfWidth = 1.959963984540054 * std::sqrt(expectedVariance);
    EXPECT_NEAR(lower, expectedMean - halfWidth, ACCUMULATED_ROUNDING_TOLERANCE);
    EXPECT_NEAR(upper, expectedMean + halfWidth, ACCUMULATED_ROUNDING_TOLERANCE);
  }
  EXPECT_THROW(ComputeNISEstimators(0, 0, 0, 0, 0, 95), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Checks binomial point masses at probabilities zero and one.
////////////////////////////////////////////////////////////
TEST(BinomialEndpoint, BinomialEndpointsArePointMasses) {
  for (double p : {0.0, 0.25, 1.0}) {
    EXPECT_EQ(BinomialPMF(0, p), std::vector<double>{1.0});
  }
  for (double p : {0.0, 1.0}) {
    auto values = BinomialPMF(3, p);
    for (std::size_t k = 0; k < values.size(); ++k) {
      std::cout << "binomial p=" << p << " k=" << k << " probability=" << values[k] << '\n';
      EXPECT_DOUBLE_EQ(values[k], (k == ((p == 0) ? 0U : 3U)) ? 1.0 : 0.0);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Checks normalization and finite probabilities near binomial endpoints.
////////////////////////////////////////////////////////////
TEST(BinomialEndpoint, BinomialNearEndpointsNormalizes) {
  for (double p : {1e-12, 0.3, 1.0 - 1e-12}) {
    const auto pmf = BinomialPMF(30, p);
    EXPECT_NEAR(std::accumulate(pmf.begin(), pmf.end(), 0.0), 1.0, ROUNDING_TOLERANCE);
    for (double value : pmf) {
      EXPECT_TRUE(std::isfinite(value));
    }
  }
}
