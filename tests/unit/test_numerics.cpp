////////////////////////////////////////////////////////////
/// @file test_numerics.cpp
/// @brief Additional arithmetic-mean properties and input-size validation.
///
/// Complements test_statistics.cpp with repeated values, mismatched weights,
/// uniform-weight scaling, and a 10,000-value sequence. No scratch files are needed.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Numerics/Statistics.hpp>

#include <gtest/gtest.h>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values whose computation accumulates rounding over many floating-point operations.
////////////////////////////////////////////////////////////
constexpr double ACCUMULATED_ROUNDING_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief The mean of identical observations is that observation value.
////////////////////////////////////////////////////////////
TEST(NumericsTest, MeanOfIdenticalValues) {
  const std::vector<double> data = {5.0, 5.0, 5.0, 5.0, 5.0};
  EXPECT_NEAR(Mean(data), 5.0, ACCUMULATED_ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Weighted mean rejects mismatched observation and weight counts.
////////////////////////////////////////////////////////////
TEST(NumericsTest, WeightedMeanRejectsMismatchedSizes) {
  const std::vector<double> data = {1.0, 2.0, 3.0};
  const std::vector<double> weights = {1.0, 2.0};
  EXPECT_THROW(Mean(data, weights), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Uniform weights preserve the mean of a 10,000-value sequence.
////////////////////////////////////////////////////////////
TEST(NumericsTest, MeanOfTenThousandValuesMatchesUniformlyWeightedMean) {
  std::vector<double> data;
  for (std::size_t i = 0; i < 10000; ++i) {
    data.push_back(i);
  }
  const double mean = Mean(data);
  EXPECT_NEAR(mean, 4999.5, ACCUMULATED_ROUNDING_TOLERANCE);
  const std::vector<double> weights(data.size(), 1.0);
  EXPECT_NEAR(Mean(data, weights), mean, ACCUMULATED_ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief The mean of 1 to 5 is 3, with uniform weights or uniformly scaled weights.
////////////////////////////////////////////////////////////
TEST(NumericsTest, MeanIsInvariantToUniformWeightScaling) {
  const std::vector<double> data = {1.0, 2.0, 3.0, 4.0, 5.0};
  EXPECT_DOUBLE_EQ(Mean(data), 3.0);
  const std::vector<double> weights = {1.0, 1.0, 1.0, 1.0, 1.0};
  const std::vector<double> scaledWeights = {2.0, 2.0, 2.0, 2.0, 2.0};
  EXPECT_DOUBLE_EQ(Mean(data, weights), 3.0);
  EXPECT_DOUBLE_EQ(Mean(data, scaledWeights), 3.0);
}
