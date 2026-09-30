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
           "SteaneCode(1|3)", "RotatedSurfaceCode(3)", "RepetitionCode(Z|3)"}) {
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

////////////////////////////////////////////////////////////
/// @brief Protection, density suppression and the asymptote preserve the intended weak order.
////////////////////////////////////////////////////////////
TEST(FidelityPredictorTest, ProtectedCurveScalingAndLimits) {
  ProtectedFidelityFitContext context;
  context.meanFaultProbability = 0.03;
  for (double alpha : {0.5, 1.0}) {
    context.scalingExponent = alpha;
    double previous = 1.0;
    for (std::size_t k = 0; k < 100; ++k) {
      const double value = EvaluateProtectedFidelity(k, std::log(4.0), 1.5, context);
      EXPECT_LE(value, previous);
      EXPECT_GE(value, 0.5);
      if (k <= 1) { EXPECT_DOUBLE_EQ(value, 1.0); }
      previous = value;
    }
  }
  context.scalingExponent = 0.5;
  context.meanFaultProbability = 1e-3;
  const double first = 1-EvaluateProtectedFidelity(2, 0, 1, context);
  context.meanFaultProbability *= 0.1;
  const double second = 1-EvaluateProtectedFidelity(2, 0, 1, context);
  EXPECT_NEAR(second/first, 0.01, 1e-6);
  EXPECT_DOUBLE_EQ(EvaluateProtectedFidelity(10000, -5, 4, context), 0.5);
  context.meanFaultProbability = 0;
  context.scalingExponent = 0;
  EXPECT_DOUBLE_EQ(EvaluateProtectedFidelity(10, 0, 1, context), 1.0);
  context.meanFaultProbability = 0.1;
  EXPECT_THROW(EvaluateProtectedFidelity(10, 0, 1, context), std::invalid_argument);
  context.scalingExponent = 1;
  EXPECT_THROW(EvaluateProtectedFidelity(-1, 0, 1, context), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief The robust objective retains boundary means and is linear-quadratic near agreement.
////////////////////////////////////////////////////////////
TEST(FidelityPredictorTest, ProtectedResidualsPreserveEstimatorObservations) {
  ProtectedFidelityFitContext context;
  context.meanFaultProbability = 0.1;
  context.logScaleCenter = 0.0;
  context.observations = {{1, 1.01, 0.02, 1.0}, {1, 1001, 0.01, 0.1}};
  alglib::real_1d_array parameters = "[0,1.5]", residuals;
  residuals.setlength(4);
  ProtectedFidelityCallback(parameters, residuals, &context);
  EXPECT_NEAR(residuals[0]*residuals[0], 5*std::log1p(0.25/4), 1e-12);
  EXPECT_NEAR(residuals[1]*residuals[1], 0.5*std::log1p(1e10/4), 1e-10);
  EXPECT_EQ(std::get<1>(context.observations.front()), 1.01);
  EXPECT_DOUBLE_EQ(residuals[2], 0);
  EXPECT_DOUBLE_EQ(residuals[3], 0);
}

////////////////////////////////////////////////////////////
/// @brief FourTwoTwo alone selects protected fitting, including paired monotone uncertainty curves.
////////////////////////////////////////////////////////////
TEST(FidelityPredictorTest, FourTwoTwoProtectedRecoveryAndPairedDraws) {
  FidelityFitRequest request;
  request.meanFaultProbability = 0.1;
  request.confidenceLevel = 101;
  EXPECT_THROW(GetProtectedFidelityPredictor(request, 1), std::invalid_argument);
  request.confidenceLevel = 99;
  request.faultCounts = {0, 1, 2, 4, 8, 20, 1000};
  ProtectedFidelityFitContext context;
  context.meanFaultProbability = 0.1;
  for (std::size_t k = 1; k <= 20; ++k)
    request.faultData[k] = {EvaluateProtectedFidelity(k, std::log(4.0), 1.5, context), 1e-4};
  request.faultData[1] = {1.01, 0.001};
  const auto original = request.faultData;
  const auto predictor = Encoding::GetFidelityPredictor("FourTwoTwoCode", request);
  ASSERT_EQ(predictor.parameterCIs.size(), 2U);
  EXPECT_NEAR(std::get<0>(predictor.parameterCIs[0]), std::log(4.0), 0.005);
  EXPECT_NEAR(std::get<0>(predictor.parameterCIs[1]), 1.5, 0.005);
  ASSERT_EQ(predictor.sampleCount, ESTIMATOR_UNCERTAINTY_SAMPLE_COUNT);
  EXPECT_EQ(request.faultData, original);
  double minimum = 1.0, maximum = 0.0;
  for (std::size_t draw = 0; draw < predictor.sampleCount; ++draw) {
    EXPECT_DOUBLE_EQ(predictor.sample(1, draw), 1);
    EXPECT_GE(predictor.sample(2, draw), predictor.sample(4, draw));
    EXPECT_GE(predictor.sample(4, draw), predictor.sample(20, draw));
    EXPECT_GE(predictor.sample(1000, draw), 0.5);
    minimum = std::min(minimum, predictor.sample(4, draw));
    maximum = std::max(maximum, predictor.sample(4, draw));
  }
  EXPECT_GT(maximum-minimum, 0.001);
}

////////////////////////////////////////////////////////////
/// @brief Endpoints choose only supported zero or assumed half; no synthetic exact endpoint is inserted.
////////////////////////////////////////////////////////////
TEST(FidelityPredictorTest, ProtectedEndpointsAndMissingMetadata) {
  FidelityFitRequest request;
  request.faultData = {{1, {1, 0}}, {2, {0.8, 0.001}}, {20, {1, 0}}};
  request.explicitEndpointFaultCount = {20, true};
  EXPECT_THROW(GetProtectedFidelityPredictor(request, 1), std::invalid_argument);
  request.meanFaultProbability = 0.1;
  auto predictor = GetProtectedFidelityPredictor(request, 1);
  EXPECT_LT(predictor.mean(20), 1.0);
  EXPECT_NEAR(predictor.mean(1000000000), 0.5, 1e-12);
  request.faultData[20] = {0, 0};
  predictor = GetProtectedFidelityPredictor(request, 1);
  EXPECT_DOUBLE_EQ(predictor.mean(1000000000), 0.0);
  request.faultData[20] = {0, 1};
  predictor = GetProtectedFidelityPredictor(request, 1);
  EXPECT_NEAR(predictor.mean(1000000000), 0.5, 1e-12);
  request.faultData[20] = {0, 0};
  request.assumeEndpoint = true;
  predictor = GetProtectedFidelityPredictor(request, 1);
  EXPECT_NEAR(predictor.mean(1000000000), 0.5, 1e-12);
  request.meanFaultProbability = 0;
  request.faultScalingExponent = 0;
  predictor = GetProtectedFidelityPredictor(request, 1);
  EXPECT_DOUBLE_EQ(predictor.mean(100), 1);
}

////////////////////////////////////////////////////////////
/// @brief Area-weighted integration agrees under refinement without zero-width covariance fallbacks.
////////////////////////////////////////////////////////////
TEST(FidelityPredictorTest, ProtectedQuadratureRefinement) {
  ProtectedFidelityFitContext context;
  context.meanFaultProbability = 0.1;
  context.logScaleCenter = std::log(4.0);
  const Eigen::Vector2d mode(std::log(4.0), 1.5);
  for (std::size_t k : {2, 3, 4, 8, 12})
    context.observations.emplace_back(k, EvaluateProtectedFidelity(k, mode[0], mode[1], context), 0.02, 1.0);
  const auto coarse = GetProtectedFidelityParameterSamples(context, mode, 64);
  const auto fine = GetProtectedFidelityParameterSamples(context, mode, 128);
  for (std::size_t k : {2, 4, 8, 20}) {
    double a = 0, b = 0;
    for (std::size_t i = 0; i < coarse.size(); ++i) {
      a += EvaluateProtectedFidelity(k, coarse[i][0], coarse[i][1], context);
      b += EvaluateProtectedFidelity(k, fine[i][0], fine[i][1], context);
    }
    EXPECT_NEAR(a/coarse.size(), b/fine.size(), 0.002);
  }
}
