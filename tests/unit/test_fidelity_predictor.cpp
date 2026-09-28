////////////////////////////////////////////////////////////
/// @file test_fidelity_predictor.cpp
/// @brief Regression checks for encoding-selected fidelity models and precision.
///
/// Covers bounded exponential behavior, estimator-driven parameter recovery,
/// paired uncertainty draws and informative estimates near both physical limits.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Numerics/FidelityFitting.hpp>
#include <gtest/gtest.h>

////////////////////////////////////////////////////////////
/// @brief Useful near-zero and near-one estimates override variance heuristics.
////////////////////////////////////////////////////////////
TEST(FidelityPredictorTest, BoundaryPrecisionUsesMaximumScale) {
  EXPECT_EQ(ClassifyFaultStratum(1.0, 0.000960, 1.0, false, 99.0, 0.1), 1);
  EXPECT_EQ(ClassifyFaultStratum(0.0, 0.000960, 1.0, false, 99.0, 0.1), 1);
  EXPECT_EQ(ClassifyFaultStratum(1.0, 1.0, 1.0, false, 99.0, 0.1), 3);
  EXPECT_EQ(ClassifyFaultStratum(1.1, 1e-12, 1.0, false, 99.0, 0.1), 3);
  EXPECT_EQ(ClassifyFaultStratum(0.5, 0.0001, 1.0, false, 99.0, 0.1), 2);
}

////////////////////////////////////////////////////////////
/// @brief Model and gradient remain finite at k=0 and agree with numerical derivatives.
////////////////////////////////////////////////////////////
TEST(FidelityPredictorTest, ExponentialValuesAndGradient) {
  EXPECT_DOUBLE_EQ(EvaluateStretchedExponential(0, 1, 3, 1.4), 1);
  EXPECT_EQ(GetStretchedExponentialGradient(0, 1, 3, 1.4), Eigen::Vector2d::Zero());
  EXPECT_NEAR(EvaluateStretchedExponential(2, 1, -std::log(3.0), 1), std::exp(-2.0 / 3.0), 1e-14);
  const double a = -1.4 * std::log(3.0);
  const auto gradient = GetStretchedExponentialGradient(2, 1, a, 1.4);
  constexpr double h = 1e-5;
  EXPECT_NEAR(gradient[0], (EvaluateStretchedExponential(2, 1, a+h, 1.4) -
                           EvaluateStretchedExponential(2, 1, a-h, 1.4)) / (2*h), 1e-8);
  EXPECT_NEAR(gradient[1], (EvaluateStretchedExponential(2, 1, a, 1.4+h) -
                           EvaluateStretchedExponential(2, 1, a, 1.4-h)) / (2*h), 1e-8);
}

////////////////////////////////////////////////////////////
/// @brief Both non-correcting encodings fit the configured observations without a synthetic endpoint.
////////////////////////////////////////////////////////////
TEST(FidelityPredictorTest, NoneAndCliNRRecoverStretchedExponential) {
  FidelityFitRequest request;
  request.assumeEndpoint = true;
  request.explicitEndpointFaultCount = {20, true};
  for (std::size_t k = 1; k <= 20; ++k) {
    request.faultData[k] = {EvaluateStretchedExponential(k, 1, -1.4 * std::log(3.0), 1.4), 0.0001};
    request.faultCounts.push_back(k);
  }
  for (const std::string encoding : {"None", "CliNR(2|1)"}) {
    const auto predictor = Encoding::GetFidelityPredictor(encoding, request);
    ASSERT_EQ(predictor.parameterCIs.size(), 2U);
    EXPECT_NEAR(std::get<0>(predictor.parameterCIs[0]), -1.4 * std::log(3.0), 0.01);
    EXPECT_NEAR(std::get<0>(predictor.parameterCIs[1]), 1.4, 0.01);
    EXPECT_DOUBLE_EQ(predictor.mean(0), 1);
    EXPECT_LT(predictor.mean(20), 1e-4);
    ASSERT_EQ(predictor.sampleCount, ESTIMATOR_UNCERTAINTY_SAMPLE_COUNT);
    for (std::size_t draw = 0; draw < predictor.sampleCount; ++draw) {
      EXPECT_GE(predictor.sample(1, draw), predictor.sample(2, draw));
      EXPECT_GE(predictor.sample(2, draw), 0);
      EXPECT_LE(predictor.sample(1, draw), 1);
      EXPECT_DOUBLE_EQ(predictor.sample(0, draw), 1);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Correction-code dispatch retains the shared logistic endpoint and ideal prefix.
////////////////////////////////////////////////////////////
TEST(FidelityPredictorTest, CorrectionCodesRetainLogisticPolicy) {
  FidelityFitRequest request;
  request.correctableFaultCount = 1;
  request.explicitEndpointFaultCount = {100, true};
  request.faultCounts = {0, 1, 2, 4, 100, 100000};
  request.faultData = {{2, {0.92, 1e-5}}, {4, {0.75, 1e-5}},
                       {8, {0.60, 1e-5}}, {100, {0.55, 0.0}}};
  const auto reference = GetLogisticFidelityPredictor(request);
  for (const std::string encoding : {
           "SteaneCode(1|3)", "RotatedSurfaceCode(3)", "RepetitionCode(Z|3)", "FourTwoTwoCode"}) {
    const auto predictor = Encoding::GetFidelityPredictor(encoding, request);
    EXPECT_EQ(predictor.parameterCIs.size(), 3U);
    EXPECT_DOUBLE_EQ(predictor.mean(1), 1.0);
    EXPECT_NEAR(predictor.mean(100000), 0.55, 1e-5);
    for (const auto k : request.faultCounts)
      EXPECT_DOUBLE_EQ(predictor.mean(k), reference.mean(k));
  }
}

////////////////////////////////////////////////////////////
/// @brief Nearly flat observations fit in log-rate coordinates without an enormous scale search.
////////////////////////////////////////////////////////////
TEST(FidelityPredictorTest, FlatDataAndNominalOnlyRequestsRemainUsable) {
  FidelityFitRequest request;
  request.faultData = {{1, {0.75, 1e-6}}, {2, {0.75, 1e-6}}};
  const auto nominal = Encoding::GetFidelityPredictor("None", request);
  EXPECT_EQ(nominal.sampleCount, 0U);
  EXPECT_NEAR(nominal.mean(1), 0.75, 1e-5);
  EXPECT_NEAR(nominal.mean(2), 0.75, 1e-5);
  request.faultCounts = {0, 1, 2, 20};
  const auto uncertain = Encoding::GetFidelityPredictor("None", request);
  EXPECT_EQ(uncertain.sampleCount, ESTIMATOR_UNCERTAINTY_SAMPLE_COUNT);
  EXPECT_NEAR(uncertain.mean(1), nominal.mean(1), 1e-12);
  for (std::size_t draw = 0; draw < uncertain.sampleCount; ++draw)
    EXPECT_GE(uncertain.sample(1, draw), uncertain.sample(20, draw));
}
