////////////////////////////////////////////////////////////
/// @file test_fidelity_predictor.cpp
/// @brief Checks for encoding-selected fidelity models and precision.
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

#include <cmath>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <map>
#include <nlohmann/json.hpp>
#include <numeric>
#include <test_paths.hpp>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values that differ from their expected value only by double-precision rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Relative tolerance for values that differ from their expected value only by double-precision rounding.
////////////////////////////////////////////////////////////
constexpr double RELATIVE_ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for a squared residual of order 100 that differs from its expected value only by rounding.
////////////////////////////////////////////////////////////
constexpr double LARGE_RESIDUAL_ROUNDING_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance on the infidelity ratio after a tenfold drop in fault probability.
///
/// The ratio is 0.01 only to leading order in the fault probability.
////////////////////////////////////////////////////////////
constexpr double QUADRATIC_SCALING_TOLERANCE = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for protected-model parameters recovered from noisy strata.
////////////////////////////////////////////////////////////
constexpr double PARAMETER_RECOVERY_TOLERANCE = 0.005;

////////////////////////////////////////////////////////////
/// @brief Largest difference between mean curves integrated on 64 and on 128 grid intervals per axis.
////////////////////////////////////////////////////////////
constexpr double QUADRATURE_REFINEMENT_TOLERANCE = 0.002;

////////////////////////////////////////////////////////////
/// @brief Relative slack allowed above the cap on the first decay step.
////////////////////////////////////////////////////////////
constexpr double DECAY_CAP_RELATIVE_SLACK = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Relative tolerance for hazard ratios recovered from fitted fidelities through a logarithm.
////////////////////////////////////////////////////////////
constexpr double HAZARD_RATIO_RELATIVE_TOLERANCE = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Tolerance for hazards recovered from protected fidelities, relative to the leading power of k in the hazard.
////////////////////////////////////////////////////////////
constexpr double HAZARD_RELATIVE_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for a free-rate fit through resolved flat strata at one.
////////////////////////////////////////////////////////////
constexpr double FREE_RATE_PLATEAU_TOLERANCE = 1e-4;

////////////////////////////////////////////////////////////
/// @brief Largest standard error at which a measured stratum is compared with its own estimate.
////////////////////////////////////////////////////////////
constexpr double MEASURED_STANDARD_ERROR_CEILING = 0.02;

////////////////////////////////////////////////////////////
/// @brief Standard errors allowed between the fit and a measured stratum's estimate.
////////////////////////////////////////////////////////////
constexpr double MEASURED_STRATUM_STANDARD_ERRORS = 4.0;

////////////////////////////////////////////////////////////
/// @brief Absolute slack added to the measured-stratum tolerance.
////////////////////////////////////////////////////////////
constexpr double MEASURED_STRATUM_ABSOLUTE_SLACK = 1e-3;

////////////////////////////////////////////////////////////
/// @brief Absolute part of the tolerance between the fit and a recorded expected fidelity.
////////////////////////////////////////////////////////////
constexpr double GOLDEN_ABSOLUTE_TOLERANCE = 2e-4;

////////////////////////////////////////////////////////////
/// @brief Part of the tolerance between the fit and a recorded expected fidelity, relative to its infidelity.
////////////////////////////////////////////////////////////
constexpr double GOLDEN_INFIDELITY_RELATIVE_TOLERANCE = 0.01;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for the fitted curve at a fault count far into its one-half tail.
////////////////////////////////////////////////////////////
constexpr double TAIL_TOLERANCE = 1e-3;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for fitted values against the synthetic truth the strata were drawn from.
////////////////////////////////////////////////////////////
constexpr double TRUTH_RECOVERY_TOLERANCE = 0.02;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for fitted values beyond the guaranteed counts, which start from the measured F(1).
////////////////////////////////////////////////////////////
constexpr double DECAY_BEYOND_GUARANTEE_TOLERANCE = 0.03;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for monotone-fit values pooled to a weighted mean of strata.
////////////////////////////////////////////////////////////
constexpr double POOLED_FIT_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for a pooled variance of order 1e-4 that differs from its expected value only by rounding.
////////////////////////////////////////////////////////////
constexpr double POOLED_VARIANCE_ROUNDING_TOLERANCE = 1e-15;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for the fitted weak-noise log-log slope of logical infidelity against fault probability.
////////////////////////////////////////////////////////////
constexpr double WEAK_NOISE_SLOPE_TOLERANCE = 0.05;

////////////////////////////////////////////////////////////
/// @brief Useful near-zero and near-one estimates override variance heuristics.
////////////////////////////////////////////////////////////
TEST(FidelityPredictorTest, BoundaryPrecisionUsesMaximumScale) {
  EXPECT_EQ(ClassifyFaultStratum(1.0, 0.000960, 1.0, false, 99.0, 0.1), FaultStratumClassification::PINNED);
  EXPECT_EQ(ClassifyFaultStratum(0.0, 0.000960, 1.0, false, 99.0, 0.1), FaultStratumClassification::PINNED);
  EXPECT_EQ(ClassifyFaultStratum(1.0, 1.0, 1.0, false, 99.0, 0.1), FaultStratumClassification::HIGH_VARIANCE);
  EXPECT_EQ(ClassifyFaultStratum(1.1, 1e-12, 1.0, false, 99.0, 0.1), FaultStratumClassification::HIGH_VARIANCE);
  EXPECT_EQ(ClassifyFaultStratum(0.5, 0.0001, 1.0, false, 99.0, 0.1), FaultStratumClassification::PLATEAU);
}

////////////////////////////////////////////////////////////
/// @brief Every encoding except FourTwoTwo dispatches to the bounded stretched model with its tail.
////////////////////////////////////////////////////////////
TEST(FidelityPredictorTest, EncodingsDispatchToBoundedStretchedModel) {
  FidelityFitRequest request;
  request.faultLocationCount = 120;
  request.correctableFaultCount = 1;
  request.faultScalingExponent = 1.0;
  request.faultData = {{2, {0.92, 1e-5}}, {3, {0.80, 1e-5}}, {4, {0.70, 1e-4}}};
  request.faultCountFitWeights = {{2, 0.3}, {3, 0.2}, {4, 0.1}};
  for (const auto& [encoding, tail] : std::vector<std::pair<std::string, double>>{
           {"SteaneCode(1|3)", 0.5},
           {"RotatedSurfaceCode(3)", 0.5},
           {"RepetitionCode(Z|3)", 0.5},
           {"None", 0.0},
           {"CliNR(2|1)", 0.0}}) {
    SCOPED_TRACE(encoding);
    EXPECT_TRUE(Encoding::UsesBoundedStretchedModel(encoding));
    FidelityFitRequest direct = request;
    direct.tailFidelity = tail;
    const auto reference = GetBoundedStretchedFidelityPredictor(direct);
    const auto predictor = Encoding::GetFidelityPredictor(encoding, request);
    for (std::size_t k = 0; k <= 40; ++k) {
      EXPECT_DOUBLE_EQ(predictor.mean(k), reference.mean(k));
    }
  }
  EXPECT_FALSE(Encoding::UsesBoundedStretchedModel("FourTwoTwoCode(2)"));
  EXPECT_TRUE(Encoding::UsesSignedAcceptanceProjection("CliNR(4|1)"));
  EXPECT_FALSE(Encoding::UsesSignedAcceptanceProjection("FourTwoTwoCode(2)"));
  EXPECT_FALSE(Encoding::UsesSignedAcceptanceProjection("SteaneCode(1|3)"));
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
      if (k <= 1) {
        EXPECT_DOUBLE_EQ(value, 1.0);
      }
      previous = value;
    }
  }
  context.scalingExponent = 0.5;
  context.meanFaultProbability = 1e-3;
  const double first = 1 - EvaluateProtectedFidelity(2, 0, 1, context);
  context.meanFaultProbability *= 0.1;
  const double second = 1 - EvaluateProtectedFidelity(2, 0, 1, context);
  EXPECT_NEAR(second / first, 0.01, QUADRATIC_SCALING_TOLERANCE);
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
  context.observations = {{1, 1.01, 0.02}, {1, 1001, 0.01}};
  alglib::real_1d_array parameters = "[0,1.5]", residuals;
  residuals.setlength(4);
  ProtectedFidelityCallback(parameters, residuals, &context);
  EXPECT_NEAR(residuals[0] * residuals[0], 5 * std::log1p(0.25 / 4), ROUNDING_TOLERANCE);
  EXPECT_NEAR(residuals[1] * residuals[1], 5 * std::log1p(1e10 / 4), LARGE_RESIDUAL_ROUNDING_TOLERANCE);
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
  for (std::size_t k = 1; k <= 20; ++k) {
    request.faultData[k] = {EvaluateProtectedFidelity(k, std::log(4.0), 1.5, context), 1e-4};
  }
  request.faultData[1] = {1.01, 0.001};
  const auto original = request.faultData;
  const auto predictor = Encoding::GetFidelityPredictor("FourTwoTwoCode", request);
  ASSERT_EQ(predictor.parameterCIs.size(), 2U);
  EXPECT_NEAR(std::get<0>(predictor.parameterCIs[0]), std::log(4.0), PARAMETER_RECOVERY_TOLERANCE);
  EXPECT_NEAR(std::get<0>(predictor.parameterCIs[1]), 1.5, PARAMETER_RECOVERY_TOLERANCE);
  ASSERT_EQ(predictor.sampleCount, ESTIMATOR_UNCERTAINTY_SAMPLE_COUNT);
  EXPECT_EQ(request.faultData, original);
  double minimum = 1.0;
  double maximum = 0.0;
  for (std::size_t draw = 0; draw < predictor.sampleCount; ++draw) {
    EXPECT_DOUBLE_EQ(predictor.sample(1, draw), 1);
    EXPECT_GE(predictor.sample(2, draw), predictor.sample(4, draw));
    EXPECT_GE(predictor.sample(4, draw), predictor.sample(20, draw));
    EXPECT_GE(predictor.sample(1000, draw), 0.5);
    minimum = std::min(minimum, predictor.sample(4, draw));
    maximum = std::max(maximum, predictor.sample(4, draw));
  }
  EXPECT_GT(maximum - minimum, 0.001);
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
  EXPECT_NEAR(predictor.mean(1000000000), 0.5, ROUNDING_TOLERANCE);
  request.faultData[20] = {0, 0};
  predictor = GetProtectedFidelityPredictor(request, 1);
  EXPECT_DOUBLE_EQ(predictor.mean(1000000000), 0.0);
  request.faultData[20] = {0, 1};
  predictor = GetProtectedFidelityPredictor(request, 1);
  EXPECT_NEAR(predictor.mean(1000000000), 0.5, ROUNDING_TOLERANCE);
  request.faultData[20] = {0, 0};
  request.assumeEndpoint = true;
  predictor = GetProtectedFidelityPredictor(request, 1);
  EXPECT_NEAR(predictor.mean(1000000000), 0.5, ROUNDING_TOLERANCE);
  request.meanFaultProbability = 0;
  request.faultScalingExponent = 0;
  predictor = GetProtectedFidelityPredictor(request, 1);
  EXPECT_DOUBLE_EQ(predictor.mean(100), 1);
}

////////////////////////////////////////////////////////////
/// @brief Area-weighted integration gives mean curves within 0.002 of each other at 64 and 128 grid intervals per axis.
////////////////////////////////////////////////////////////
TEST(FidelityPredictorTest, ProtectedQuadratureRefinement) {
  ProtectedFidelityFitContext context;
  context.meanFaultProbability = 0.1;
  context.logScaleCenter = std::log(4.0);
  const Eigen::Vector2d mode(std::log(4.0), 1.5);
  for (std::size_t k : {2, 3, 4, 8, 12}) {
    context.observations.emplace_back(k, EvaluateProtectedFidelity(k, mode[0], mode[1], context), 0.02);
  }
  const auto coarse = GetProtectedFidelityParameterSamples(context, mode, 64);
  const auto fine = GetProtectedFidelityParameterSamples(context, mode, 128);
  for (std::size_t k : {2, 4, 8, 20}) {
    double a = 0;
    double b = 0;
    for (std::size_t i = 0; i < coarse.size(); ++i) {
      a += EvaluateProtectedFidelity(k, coarse[i][0], coarse[i][1], context);
      b += EvaluateProtectedFidelity(k, fine[i][0], fine[i][1], context);
    }
    EXPECT_NEAR(a / coarse.size(), b / fine.size(), QUADRATURE_REFINEMENT_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief Protected range: m = t for stochastic scaling, 2t+1 for coherent scaling.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, ProtectedRangeRule) {
  EXPECT_EQ(GetBoundedProtectedRange(1, 1.0), 1U);
  EXPECT_EQ(GetBoundedProtectedRange(1, 0.999), 1U);
  EXPECT_EQ(GetBoundedProtectedRange(1, 0.52), 3U);
  EXPECT_EQ(GetBoundedProtectedRange(2, 0.5), 5U);
  EXPECT_EQ(GetBoundedProtectedRange(0, 0.5), 1U);
  EXPECT_EQ(GetBoundedProtectedRange(1, 0.0), 1U);
  EXPECT_EQ(GetBoundedProtectedRange(1, 1.7), 1U);
}

////////////////////////////////////////////////////////////
/// @brief Builds a request with a resolved low stratum, noisy higher strata and coherent scaling.
///
/// @param exactRuns Runs behind the exact k = 1 stratum.
/// @param diagonal Whether the fault map is diagonal.
/// @return Fit request.
////////////////////////////////////////////////////////////
static FidelityFitRequest CoherentRequest(double exactRuns, bool diagonal) {
  FidelityFitRequest request;
  request.faultLocationCount = 200;
  request.faultScalingExponent = 0.52;
  request.faultMapDiagonal = diagonal;
  request.description = "bounded-test";
  request.faultData = {
      {1, {1.0, 0.0}}, {2, {0.99, 1e-4}}, {3, {0.97, 4e-4}}, {4, {0.55, 0.04}}, {5, {0.50, 0.25}}, {6, {0.45, 1.0}}};
  request.strata = {
      {1, {exactRuns, true}},
      {2, {5000.0, false}},
      {3, {5000.0, false}},
      {4, {5000.0, false}},
      {5, {5000.0, false}},
      {6, {5000.0, false}}};
  request.faultCountFitWeights = {{1, 0.02}, {2, 0.05}, {3, 0.1}, {4, 0.15}, {5, 0.15}, {6, 0.15}};
  return request;
}

////////////////////////////////////////////////////////////
/// @brief An exact low stratum raises the effective correctable count t_eff, the larger of the stated t and the
///        exact prefix length; the unitary constraints need t_eff >= 1.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, ExactPrefixEnablesCoherentConstraints) {
  const auto withPrefix = GetBoundedStretchedFidelityPredictor(CoherentRequest(512.0, false));
  EXPECT_TRUE(withPrefix.reportsDrawMedian) << "t_eff = 1 and m = 3 > t_eff: slope cap applies";
  EXPECT_DOUBLE_EQ(withPrefix.mean(0), 1.0);
  EXPECT_DOUBLE_EQ(withPrefix.mean(1), 1.0);
  EXPECT_DOUBLE_EQ(withPrefix.mean(2), 1.0) << "protected range m = 3: held at F0 with zero variance";
  EXPECT_DOUBLE_EQ(withPrefix.mean(3), 1.0) << "protected range m = 3: held at F0 with zero variance";
  const auto withoutPrefix = GetBoundedStretchedFidelityPredictor(CoherentRequest(255.0, false));
  EXPECT_FALSE(withoutPrefix.reportsDrawMedian) << "255 runs: no exact prefix, t_eff = 0, no constraints";
}

////////////////////////////////////////////////////////////
/// @brief Unresolved strata keep the cap rate at m + 1 (kappa 6 for diagonal maps and 12 otherwise); above it the
///        coherent hazard grows with the C(k, m + 1) ways to choose m + 1 of the k faults.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, SlopeCapFollowsDiagonalFlag) {
  std::map<bool, double> firstHazard;
  for (const bool diagonal : {true, false}) {
    SCOPED_TRACE(diagonal);
    auto request = CoherentRequest(512.0, diagonal);
    request.faultData.erase(2);
    request.faultData.erase(3);
    const auto predictor = GetBoundedStretchedFidelityPredictor(request);
    const double kappa = (diagonal ? 6.0 : 12.0);
    const double cap = 0.5 / (kappa * 3.0);
    EXPECT_LE(predictor.mean(3) - predictor.mean(4), cap * (1.0 + DECAY_CAP_RELATIVE_SLACK))
        << "the first decay step respects the cap";
    const auto Hazard = [&](std::size_t k) {
      return -std::log((predictor.mean(k) - 0.5) / 0.5);
    };
    firstHazard[diagonal] = Hazard(4);
    for (std::size_t k = 5; k <= 9; ++k) {
      const double combinations = std::exp(std::lgamma(k + 1.0) - std::lgamma(5.0) - std::lgamma(k - 3.0));
      EXPECT_NEAR(Hazard(k) / Hazard(4), combinations, HAZARD_RATIO_RELATIVE_TOLERANCE * combinations) << "k=" << k;
    }
  }
  EXPECT_GT(firstHazard.at(true), firstHazard.at(false)) << "the diagonal cap allows the faster rate";
}

////////////////////////////////////////////////////////////
/// @brief A coherent onset scale holds F0 through 2t + 1, sets 1 - F(2t + 2) from (kappa / N)^(t + 1) and spreads its
///        draws over [kappa / s, kappa s].
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, CoherentOnsetScaleSetsTheOnset) {
  auto request = CoherentRequest(512.0, false);
  request.correctableFaultCount = 1;
  request.faultCounts = {4, 6};
  request.coherentOnsetScale = {{8.0, 1.5}};
  const auto predictor = GetBoundedStretchedFidelityPredictor(request);
  for (std::size_t k = 0; k <= 3; ++k) {
    EXPECT_DOUBLE_EQ(predictor.mean(k), 1.0) << "k=" << k;
  }
  const auto Onset = [](double kappa) {
    return -0.5 * std::expm1(-std::pow(kappa / 200.0, 2.0) / COHERENT_ONSET_SATURATION);
  };
  EXPECT_NEAR(1.0 - predictor.mean(4), Onset(8.0), RELATIVE_ROUNDING_TOLERANCE * Onset(8.0));
  EXPECT_TRUE(predictor.reportsDrawMedian);
  ASSERT_EQ(predictor.sampleCount, request.bootstrapDraws);
  double lowest = 1.0;
  double highest = 0.0;
  for (std::size_t draw = 0; draw < predictor.sampleCount; ++draw) {
    lowest = std::min(lowest, 1.0 - predictor.sample(4, draw));
    highest = std::max(highest, 1.0 - predictor.sample(4, draw));
  }
  EXPECT_GT(lowest, Onset(8.0 / 1.5));
  EXPECT_LT(lowest, Onset(8.0));
  EXPECT_GT(highest, Onset(8.0));
  EXPECT_LT(highest, Onset(8.0 * 1.5));
}

////////////////////////////////////////////////////////////
/// @brief Fits that are not coherent, and states exact through the endpoint, ignore the coherent onset scale.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, CoherentOnsetScaleSkipsOtherFits) {
  auto stochastic = CoherentRequest(512.0, false);
  stochastic.correctableFaultCount = 1;
  stochastic.faultScalingExponent = 1.0;
  auto exact = CoherentRequest(512.0, false);
  exact.correctableFaultCount = 1;
  exact.faultData = {{1, {1.0, 0.0}}, {2, {1.0, 0.0}}, {200, {1.0, 0.0}}};
  for (const auto& request : {stochastic, exact}) {
    auto withScale = request;
    withScale.coherentOnsetScale = {{8.0, 1.5}};
    const auto reference = GetBoundedStretchedFidelityPredictor(request);
    const auto predictor = GetBoundedStretchedFidelityPredictor(withScale);
    for (std::size_t k = 0; k <= 40; ++k) {
      EXPECT_DOUBLE_EQ(predictor.mean(k), reference.mean(k)) << "k=" << k;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Coherent onset constants exist for the repetition, rotated surface and Steane codes at gate and circuit
/// levels 0 and 1, matched on the localization level alone.
////////////////////////////////////////////////////////////
TEST(FidelityPredictorTest, CoherentOnsetConstantsByEncodingAndLocalizationLevel) {
  const std::vector<std::tuple<std::string, std::string, double, double>> expected = {
      {"RepetitionCode(Z|3)", "GateLevel(0)", 2.28, 1.23},
      {"RepetitionCode(X|5)", "GateLevel(1)", 4.76, 1.54},
      {"RepetitionCode(X|7)", "CircuitLevel(0)", 6.73, 1.20},
      {"RepetitionCode(Z|9)", "CircuitLevel(1)", 8.23, 1.16},
      {"RotatedSurfaceCode(3)", "GateLevel(0)", 4.78, 1.25},
      {"RotatedSurfaceCode(5)", "GateLevel(1)", 2.22, 1.30},
      {"RotatedSurfaceCode(3)", "CircuitLevel(0)", 12.8, 1.18},
      {"RotatedSurfaceCode(5)", "CircuitLevel(1)", 6.82, 2.78},
      {"SteaneCode(1|3)", "GateLevel(0)", 4.09, 1.16},
      {"SteaneCode(1|3)", "GateLevel(1)", 1.79, 3.01},
      {"SteaneCode(1|3)", "CircuitLevel(0)", 60.4, 1.15},
      {"SteaneCode(1|3)", "CircuitLevel(1)", 55.9, 1.30},
      {"RotatedSurfaceCode(3)", "GateLevel(1|0.1|1)", 2.22, 1.30},
      {"RepetitionCode(X|5)", "GateLevel(1|0.1|1|SPAM)", 4.76, 1.54},
      {"SteaneCode(1|3)", "CircuitLevel(1|0.1|1)", 55.9, 1.30}};
  for (const auto& [encoding, localization, lambda, spread] : expected) {
    SCOPED_TRACE(encoding + " " + localization);
    const auto constant = Encoding::GetCoherentOnsetConstant(encoding, localization);
    ASSERT_TRUE(constant.has_value());
    EXPECT_DOUBLE_EQ(constant->first, lambda);
    EXPECT_DOUBLE_EQ(constant->second, spread);
  }
  EXPECT_FALSE(Encoding::GetCoherentOnsetConstant("FourTwoTwoCode", "GateLevel(1)").has_value());
  EXPECT_FALSE(Encoding::GetCoherentOnsetConstant("RotatedSurfaceCode(3)", "CodeCapacity").has_value());
}

////////////////////////////////////////////////////////////
/// @brief Strata resolved at the ideal beyond m select the free rate instead of a forced decay.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, ResolvedFlatStrataSelectFreeRate) {
  auto request = CoherentRequest(512.0, true);
  for (std::size_t k = 2; k <= 8; ++k) {
    request.faultData[k] = {1.0, 0.0};
    request.strata[k] = {5000.0, false};
  }
  request.faultData.erase(2);
  const auto predictor = GetBoundedStretchedFidelityPredictor(request);
  EXPECT_GT(predictor.mean(30), 0.99) << "the cap rate would give F(30) near the 0.5 tail";
  EXPECT_NEAR(predictor.mean(8), 1.0, FREE_RATE_PLATEAU_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Resolved strata that rise with k contradict the model; the monotone fit pools them.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, RisingResolvedStrataArePooled) {
  FidelityFitRequest request;
  request.faultLocationCount = 33;
  request.faultScalingExponent = 1.0;
  request.faultData = {{1, {0.37, 1e-5}}, {2, {0.53, 2e-5}}, {3, {0.48, 0.01}}};
  request.strata = {{1, {38000.0, false}}, {2, {12000.0, false}}, {3, {400.0, false}}};
  request.faultCountFitWeights = {{1, 0.12}, {2, 0.01}, {3, 0.001}};
  const auto predictor = GetBoundedStretchedFidelityPredictor(request);
  ASSERT_TRUE(predictor.measuredStrataFallback);
  EXPECT_NEAR(predictor.mean(1), predictor.mean(2), ROUNDING_TOLERANCE);
  EXPECT_GT(predictor.mean(1), 0.37);
  EXPECT_LT(predictor.mean(2), 0.53);
  for (std::size_t k = 1; k <= 40; ++k) {
    EXPECT_LE(predictor.mean(k), predictor.mean(k - 1)) << "k=" << k;
  }
}

////////////////////////////////////////////////////////////
/// @brief Strata in the observed exact prefix are held at F0; the curve never exceeds F0.
///
/// The prefix must be contiguous from k = 1. When every sampled stratum lies in it, the stated t sets the
/// decay origin and the exact strata remain held.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, ExactPrefixStrataAreHeldAtIdeal) {
  FidelityFitRequest request;
  request.faultLocationCount = 223;
  request.correctableFaultCount = 1;
  request.faultScalingExponent = 1.0;
  request.faultData = {{1, {1.0, 0.0}}, {2, {1.0, 0.0}}, {3, {1.0, 0.0}}, {4, {1.0, 0.0}}};
  request.strata = {{1, {3000.0, true}}, {2, {3000.0, true}}, {3, {3000.0, true}}, {4, {3000.0, true}}};
  request.faultCountFitWeights = {{1, 0.3}, {2, 0.2}, {3, 0.1}, {4, 0.05}};
  const auto predictor = GetBoundedStretchedFidelityPredictor(request);
  for (std::size_t k = 0; k <= 4; ++k) {
    EXPECT_DOUBLE_EQ(predictor.mean(k), 1.0) << "k=" << k;
  }
  for (std::size_t k = 5; k <= 60; ++k) {
    EXPECT_LE(predictor.mean(k), 1.0) << "k=" << k;
  }
}

////////////////////////////////////////////////////////////
/// @brief Bootstrap draws stay in [0, 1], are reproducible and give a nonzero band beyond m.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, DrawsAreBoundedDeterministicAndNonzero) {
  auto request = CoherentRequest(512.0, false);
  for (std::size_t k = 0; k <= 30; ++k) {
    request.faultCounts.push_back(k);
  }
  request.bootstrapDraws = 64;
  const auto first = GetBoundedStretchedFidelityPredictor(request);
  const auto second = GetBoundedStretchedFidelityPredictor(request);
  ASSERT_EQ(first.sampleCount, 64U);
  double lowest = 1.0;
  double highest = 0.0;
  for (std::size_t draw = 0; draw < first.sampleCount; ++draw) {
    for (std::size_t k = 0; k <= 30; ++k) {
      EXPECT_GE(first.sample(k, draw), 0.0);
      EXPECT_LE(first.sample(k, draw), 1.0);
      EXPECT_DOUBLE_EQ(first.sample(k, draw), second.sample(k, draw));
    }
    lowest = std::min(lowest, first.sample(10, draw));
    highest = std::max(highest, first.sample(10, draw));
  }
  EXPECT_GT(highest - lowest, 0.0) << "an unprotected stratum must carry nonzero uncertainty";
}

////////////////////////////////////////////////////////////
/// @brief Fit draw seeds hash the exact request values: they equal the seeds recorded here, which were computed
///        independently from the same hash, treat -0.0 as 0.0, and change when one value changes.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, FitDrawSeedsMatchRecordedSeedsExactly) {
  EXPECT_EQ(GetFitDrawSeed(FidelityFitRequest{}), 15161426437995088008ULL);
  FidelityFitRequest request;
  request.faultData = {{1, {0.9, 0.01}}, {2, {0.8, 0.02}}};
  request.faultCountFitWeights = {{1, 1.0}, {2, 0.5}};
  request.strata = {{1, {100.0, false}}, {2, {50.0, true}}};
  request.correctableFaultCount = 1;
  request.faultLocationCount = 20;
  EXPECT_EQ(GetFitDrawSeed(request), 4479053824565941014ULL);

  auto zero = request;
  zero.faultData[3] = {0.0, 0.0};
  auto negativeZero = request;
  negativeZero.faultData[3] = {-0.0, 0.0};
  EXPECT_EQ(GetFitDrawSeed(zero), GetFitDrawSeed(negativeZero));
  auto changed = request;
  changed.strata[2].runs = 51.0;
  EXPECT_NE(GetFitDrawSeed(changed), GetFitDrawSeed(request));
}

////////////////////////////////////////////////////////////
/// @brief The same request gives identical draws and the same band twice, for the bounded model and for the
///        monotone fallback of contradicting strata.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, SameRequestGivesIdenticalDrawsAndBand) {
  auto bounded = CoherentRequest(512.0, false);
  FidelityFitRequest monotone;
  monotone.faultLocationCount = 15;
  monotone.faultScalingExponent = 0.5;
  monotone.confidenceLevel = 95.0;
  monotone.faultData = {{1, {0.997, 9e-6}}, {2, {0.37, 0.0016}}, {4, {-0.2, 0.0121}}, {8, {0.2, 1.44}}};
  monotone.faultCountFitWeights = {{1, 0.3}, {2, 0.2}, {4, 0.1}, {8, 0.01}};
  for (auto* request : {&bounded, &monotone}) {
    for (std::size_t k = 0; k <= 15; ++k) {
      request->faultCounts.push_back(k);
    }
    request->bootstrapDraws = 64;
    const auto first = GetBoundedStretchedFidelityPredictor(*request);
    const auto second = GetBoundedStretchedFidelityPredictor(*request);
    ASSERT_EQ(first.sampleCount, second.sampleCount);
    ASSERT_GT(first.sampleCount, 0U);
    for (std::size_t k = 0; k <= 15; ++k) {
      EXPECT_EQ(first.mean(k), second.mean(k)) << k;
      for (std::size_t draw = 0; draw < first.sampleCount; ++draw) {
        EXPECT_EQ(first.sample(k, draw), second.sample(k, draw)) << k << " " << draw;
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Reference fits of sampled circuits are reproduced (golden fixtures in tests/unit/data).
///
/// Cases cover stochastic, amplitude-damping, stochastic-stabilizer and GateLevel(1) non-unitary noise, unitary
/// noise at the cap rate and at a resolved free rate, an exact prefix with a diagonal fault map, and zero-tail
/// None/Clifford Noise Reduction (CliNR). Counts measured with standard error at most 0.02 must lie within 4 standard
/// errors + 1e-3 of the measured mean clamped to [0, 1]; other counts within 2e-4 plus 1% of the expected infidelity
/// 1 - F(k).
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, GoldenFixturesMatchReferenceFits) {
  const auto path = GetTestFixturesPath() / "data" / "bounded_stretched_golden.json";
  std::ifstream stream(path);
  ASSERT_TRUE(stream.is_open()) << path;
  const auto fixture = nlohmann::json::parse(stream);
  ASSERT_FALSE(fixture.at("cases").empty());
  for (const auto& entry : fixture.at("cases")) {
    SCOPED_TRACE(entry.at("label").get<std::string>());
    FidelityFitRequest request;
    request.faultLocationCount = entry.at("N").get<std::size_t>();
    request.idealFidelity = entry.at("ideal").get<double>();
    if (!entry.at("correctable").is_null()) {
      request.correctableFaultCount = entry.at("correctable").get<std::size_t>();
    }
    request.faultScalingExponent = entry.at("alpha").get<double>();
    request.faultMapDiagonal = entry.at("fault_map_diagonal").get<bool>();
    request.description = entry.at("unit").get<std::string>();
    for (const auto& row : entry.at("fault_data")) {
      request.faultData[row.at(0).get<std::size_t>()] = {row.at(1).get<double>(), row.at(2).get<double>()};
    }
    for (const auto& row : entry.at("strata")) {
      request.strata[row.at(0).get<std::size_t>()] = {row.at(1).get<double>(), row.at(2).get<bool>()};
    }
    for (const auto& row : entry.at("weights")) {
      request.faultCountFitWeights.emplace_back(row.at(0).get<std::size_t>(), row.at(1).get<double>());
    }
    const auto predictor = Encoding::GetFidelityPredictor(entry.at("encoding").get<std::string>(), request);
    for (const auto& row : entry.at("expected")) {
      const auto k = row.at(0).get<std::size_t>();
      const double expected = row.at(1).get<double>();
      const auto measured = request.faultData.find(k);
      if (measured != request.faultData.end() &&
          std::sqrt(std::get<1>(measured->second)) <= MEASURED_STANDARD_ERROR_CEILING) {
        const double standardError = std::sqrt(std::get<1>(measured->second));
        EXPECT_NEAR(
            predictor.mean(k),
            std::clamp(std::get<0>(measured->second), 0.0, 1.0),
            MEASURED_STRATUM_STANDARD_ERRORS * standardError + MEASURED_STRATUM_ABSOLUTE_SLACK)
            << "k=" << k << " (measured)";
        continue;
      }
      EXPECT_NEAR(
          predictor.mean(k),
          expected,
          GOLDEN_ABSOLUTE_TOLERANCE + GOLDEN_INFIDELITY_RELATIVE_TOLERANCE * (1.0 - expected))
          << "k=" << k;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Strata below the tail (a coherent logical flip) replace the bounded model by a monotone fit to them.
///
/// The protected range is F0 with zero variance; beyond it the strata are fitted non-increasing and joined by a
/// monotone cubic. Every draw is monotone, and between sampled counts it stays between their drawn values.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, ContradictingStrataGetAMonotoneFit) {
  FidelityFitRequest request;
  request.faultLocationCount = 15;
  request.faultScalingExponent = 0.5;
  request.confidenceLevel = 95.0;
  request.faultData = {{1, {0.997, 9e-6}}, {2, {0.37, 0.0016}}, {4, {-0.2, 0.0121}}, {8, {0.2, 1.44}}};
  request.faultCountFitWeights = {{1, 0.3}, {2, 0.2}, {4, 0.1}, {8, 0.01}};
  for (std::size_t k = 0; k <= 15; ++k) {
    request.faultCounts.push_back(k);
  }
  const auto predictor = GetBoundedStretchedFidelityPredictor(request);
  ASSERT_TRUE(predictor.measuredStrataFallback);
  EXPECT_DOUBLE_EQ(predictor.mean(1), 1.0) << "t = 0 with alpha = 1/2 protects k <= 1";
  EXPECT_DOUBLE_EQ(predictor.mean(2), 0.37);
  const double pooled = 0.2 * (0.01 / 1.44) / (0.1 / 0.0121 + 0.01 / 1.44);
  EXPECT_NEAR(predictor.mean(4), pooled, ROUNDING_TOLERANCE) << "F(4) = 0 and F(8) = 0.2 rise, so they are pooled";
  EXPECT_NEAR(predictor.mean(15), pooled, ROUNDING_TOLERANCE);
  ASSERT_EQ(predictor.sampleCount, request.bootstrapDraws);
  for (std::size_t draw = 0; draw < predictor.sampleCount; ++draw) {
    EXPECT_DOUBLE_EQ(predictor.sample(0, draw), 1.0);
    EXPECT_DOUBLE_EQ(predictor.sample(1, draw), 1.0) << "protected strata carry no variance";
    for (std::size_t k = 1; k <= 15; ++k) {
      EXPECT_LE(predictor.sample(k, draw), predictor.sample(k - 1, draw)) << k;
    }
    EXPECT_LE(predictor.sample(3, draw), predictor.sample(2, draw));
    EXPECT_GE(predictor.sample(3, draw), predictor.sample(4, draw));
  }
}

////////////////////////////////////////////////////////////
/// @brief A stochastic memory curve sitting at the 1/2 tail within its noise keeps the bounded model.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, CurveAtTheTailWithinNoiseIsNotFlagged) {
  FidelityFitRequest request;
  request.faultLocationCount = 65;
  request.faultScalingExponent = 1.0;
  request.confidenceLevel = 95.0;
  request.faultData = {
      {1, {0.513, 2.5e-4}},
      {2, {0.510, 2.5e-4}},
      {3, {0.515, 2.5e-4}},
      {4, {0.485, 2.5e-4}},
      {6, {0.485, 2.5e-4}},
      {7, {0.499, 2.5e-4}},
      {8, {0.505, 2.5e-4}}};
  request.faultCountFitWeights = {{1, 0.3}, {2, 0.2}, {3, 0.1}, {4, 0.05}, {6, 0.01}, {7, 0.01}, {8, 0.01}};
  EXPECT_FALSE(GetBoundedStretchedFidelityPredictor(request).measuredStrataFallback);
}

////////////////////////////////////////////////////////////
/// @brief A resolved rise between sampled strata contradicts the non-increasing model.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, ResolvedRiseIsFlagged) {
  FidelityFitRequest request;
  request.faultLocationCount = 40;
  request.faultScalingExponent = 1.0;
  request.confidenceLevel = 95.0;
  request.faultData = {{1, {0.9, 1e-6}}, {2, {0.7, 1e-6}}, {4, {0.95, 1e-6}}};
  request.faultCountFitWeights = {{1, 0.3}, {2, 0.2}, {4, 0.1}};
  const auto predictor = GetBoundedStretchedFidelityPredictor(request);
  EXPECT_TRUE(predictor.measuredStrataFallback);
  const double pooled = (0.7 * 0.2 + 0.95 * 0.1) / 0.3;
  EXPECT_NEAR(predictor.mean(2), pooled, POOLED_FIT_TOLERANCE)
      << "the rise from 0.7 to 0.95 is pooled, weighted by P(k)";
  EXPECT_NEAR(predictor.mean(4), pooled, POOLED_FIT_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief A k = N endpoint far outside the strength's P(k) support does not force the measured-strata fallback.
///
/// Stochastic Steane memories measure F(N) well above 1/2 (every location faulted is not a scrambled state), while
/// the strata that carry the P(k) mass follow the bounded curve to 1/2. The endpoint cannot change the prediction.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, EndpointOutsideTheSupportKeepsTheBoundedModel) {
  FidelityFitRequest request;
  request.faultLocationCount = 223;
  request.correctableFaultCount = 1;
  request.faultScalingExponent = 1.0;
  request.confidenceLevel = 95.0;
  const auto Truth = [](double k) { return 0.5 + 0.5 * std::exp(-std::pow((k - 1.0) / 6.0, 1.3)); };
  for (std::size_t k : {2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32}) {
    request.faultData[k] = {Truth(k), 1e-4};
    request.strata[k] = {1000.0, false};
  }
  request.faultData[223] = {0.79, 7.9e-5};
  request.strata[223] = {1000.0, false};
  double poisson = std::exp(-4.0);
  for (std::size_t k = 0; k <= 60; ++k) {
    if (k > 0) {
      poisson *= 4.0 / static_cast<double>(k);
    }
    request.faultCountFitWeights.emplace_back(k, poisson);
  }
  const auto predictor = GetBoundedStretchedFidelityPredictor(request);
  EXPECT_FALSE(predictor.measuredStrataFallback);
  EXPECT_NEAR(predictor.mean(223), 0.5, TAIL_TOLERANCE) << "the curve keeps the 1/2 tail";
  for (std::size_t k : {2, 4, 8}) {
    EXPECT_NEAR(predictor.mean(k), Truth(k), TRUTH_RECOVERY_TOLERANCE) << "k=" << k;
  }
}

////////////////////////////////////////////////////////////
/// @brief In the measured-strata fallback a stratum outside the P(k) support does not pull the strata that carry it.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, FarStratumDoesNotPullTheMonotoneFit) {
  FidelityFitRequest request;
  request.faultLocationCount = 223;
  request.faultScalingExponent = 1.0;
  request.confidenceLevel = 95.0;
  request.faultData = {{2, {0.37, 1e-4}}, {4, {0.30, 1e-4}}, {8, {0.25, 1e-4}}, {223, {0.79, 1e-4}}};
  request.faultCountFitWeights = {{2, 0.2}, {4, 0.1}, {8, 0.05}, {9, 0.01}};
  const auto predictor = GetBoundedStretchedFidelityPredictor(request);
  ASSERT_TRUE(predictor.measuredStrataFallback) << "F(2) = 0.37 lies below the 1/2 tail";
  EXPECT_NEAR(predictor.mean(8), 0.25, POOLED_FIT_TOLERANCE) << "the k = 223 rise carries no P(k) mass";
  EXPECT_NEAR(predictor.mean(223), 0.25, POOLED_FIT_TOLERANCE);
  EXPECT_NEAR(predictor.mean(4), 0.30, POOLED_FIT_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Draws of a well-fitted curve surround the best fit, stay monotone, and leave protected strata exact.
///
/// The strata come from a known curve with small errors, so the likelihood peak is sharp; the sampler must resolve
/// it around the best fit rather than draw from a neighbouring cell.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, DrawsSurroundTheBestFit) {
  FidelityFitRequest request;
  request.faultLocationCount = 120;
  request.correctableFaultCount = 1;
  request.faultScalingExponent = 1.0;
  request.confidenceLevel = 95.0;
  const auto Truth = [](double k) { return 0.5 + 0.5 * std::exp(-std::pow((k - 1.0) / 6.0, 1.3)); };
  for (std::size_t k : {2, 3, 4, 6, 8, 12, 16, 24, 32}) {
    request.faultData[k] = {Truth(k), 1e-6};
    request.strata[k] = {250000.0, false};
    request.faultCountFitWeights.emplace_back(k, 1.0 / k);
  }
  for (std::size_t k = 0; k <= 60; ++k) {
    request.faultCounts.push_back(k);
  }
  const auto predictor = GetBoundedStretchedFidelityPredictor(request);
  ASSERT_FALSE(predictor.measuredStrataFallback);
  ASSERT_GT(predictor.sampleCount, 0U);
  for (std::size_t k : {5, 10, 20}) {
    std::size_t above = 0;
    for (std::size_t draw = 0; draw < predictor.sampleCount; ++draw) {
      above += (predictor.sample(k, draw) > predictor.mean(k));
    }
    const double share = static_cast<double>(above) / predictor.sampleCount;
    EXPECT_GT(share, 0.1) << "k=" << k;
    EXPECT_LT(share, 0.9) << "k=" << k;
  }
  for (std::size_t draw = 0; draw < predictor.sampleCount; ++draw) {
    EXPECT_DOUBLE_EQ(predictor.sample(1, draw), 1.0) << "the guaranteed correctable stratum is exact";
    for (std::size_t k = 1; k <= 60; ++k) {
      EXPECT_LE(predictor.sample(k, draw), predictor.sample(k - 1, draw));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Identical fit inputs give identical draws whatever the description, so composite memories built from
/// states that share fault samples do not average one measurement as if it were several.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, IdenticalInputsGiveIdenticalDraws) {
  FidelityFitRequest request;
  request.faultLocationCount = 120;
  request.correctableFaultCount = 1;
  request.faultScalingExponent = 1.0;
  request.confidenceLevel = 95.0;
  const auto Truth = [](double k) { return 0.5 + 0.5 * std::exp(-std::pow((k - 1.0) / 6.0, 1.3)); };
  for (std::size_t k : {2, 4, 8, 16}) {
    request.faultData[k] = {Truth(k), 1e-3};
    request.strata[k] = {1000.0, false};
    request.faultCountFitWeights.emplace_back(k, 1.0 / k);
  }
  for (std::size_t k = 0; k <= 30; ++k) {
    request.faultCounts.push_back(k);
  }
  FidelityFitRequest other = request;
  request.description = "Memory(+X) / Native";
  other.description = "Memory(-X) / Native";
  const auto first = GetBoundedStretchedFidelityPredictor(request),
             second = GetBoundedStretchedFidelityPredictor(other);
  ASSERT_GT(first.sampleCount, 0U);
  ASSERT_EQ(first.sampleCount, second.sampleCount);
  for (std::size_t draw = 0; draw < first.sampleCount; ++draw) {
    for (std::size_t k : {3, 6, 12, 30}) {
      EXPECT_DOUBLE_EQ(first.sample(k, draw), second.sample(k, draw)) << draw << ' ' << k;
    }
  }
  other.faultData[4] = {Truth(4) - 0.01, 1e-3};
  const auto changed = GetBoundedStretchedFidelityPredictor(other);
  bool differs = false;
  for (std::size_t draw = 0; draw < changed.sampleCount; ++draw) {
    differs |= (changed.sample(6, draw) != first.sample(6, draw));
  }
  EXPECT_TRUE(differs) << "different data give different draws";
}

////////////////////////////////////////////////////////////
/// @brief A sampled stratum within the code-distance guarantee with logical failures revokes the guarantee there.
///
/// Steane memories under circuit-level noise fail on about 1% of single faults; the fit must use F(1) as data rather
/// than hold it at F0. An exact stratum keeps the guarantee.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, FailingGuaranteedStratumIsFittedAsData) {
  FidelityFitRequest request;
  request.faultLocationCount = 1500;
  request.correctableFaultCount = 1;
  request.faultScalingExponent = 1.0;
  request.confidenceLevel = 95.0;
  request.faultData = {{1, {0.987, 1.3e-5}}, {2, {0.663, 2.2e-4}}, {4, {0.564, 2.5e-4}}, {8, {0.509, 2.5e-4}}};
  for (const auto& [k, stats] : request.faultData) {
    request.strata[k] = {1000.0, false};
  }
  request.faultCountFitWeights = {{1, 0.129}, {2, 0.0097}, {3, 4.8e-4}, {4, 1.8e-5}, {8, 1e-9}};
  for (std::size_t k = 0; k <= 20; ++k) {
    request.faultCounts.push_back(k);
  }
  const auto failing = GetBoundedStretchedFidelityPredictor(request);
  ASSERT_TRUE(failing.guaranteeFailsAt.has_value());
  EXPECT_EQ(*failing.guaranteeFailsAt, 1U);
  EXPECT_DOUBLE_EQ(failing.mean(1), 0.987) << "F(1) comes from its stratum, not from the guarantee";
  EXPECT_NEAR(failing.mean(2), 0.663, DECAY_BEYOND_GUARANTEE_TOLERANCE)
      << "the decay beyond t starts from the measured F(1)";
  EXPECT_NEAR(failing.mean(4), 0.564, DECAY_BEYOND_GUARANTEE_TOLERANCE);
  ASSERT_GT(failing.sampleCount, 0U);
  double low = 1.0;
  double high = 0.0;
  for (std::size_t draw = 0; draw < failing.sampleCount; ++draw) {
    EXPECT_DOUBLE_EQ(failing.sample(0, draw), 1.0);
    low = std::min(low, failing.sample(1, draw));
    high = std::max(high, failing.sample(1, draw));
    for (std::size_t k = 1; k <= 20; ++k) {
      EXPECT_LE(failing.sample(k, draw), failing.sample(k - 1, draw)) << k;
    }
  }
  EXPECT_LT(low, 0.987);
  EXPECT_GT(high, 0.987) << "F(1) is drawn within its standard error";

  request.faultData[1] = {1.0, 0.0};
  request.strata[1] = {1000.0, true};
  const auto exact = GetBoundedStretchedFidelityPredictor(request);
  EXPECT_FALSE(exact.guaranteeFailsAt.has_value());
  EXPECT_DOUBLE_EQ(exact.mean(1), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Pooling across strengths counts each sampled data set once.
///
/// Strengths reusing one data set keep its lowest-variance estimate; independent data sets pool by inverse variance;
/// a pooled stratum is constant only when every data set's is, with the same value.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, PoolingCountsEachDataSetOnce) {
  const std::vector<StrengthStrata> strengths = {
      {"a",
       {{1, {1.0, 0.0}}, {2, {0.80, 0.0004}}, {4, {0.60, 0.0009}}},
       {{1, {1000.0, 1.0}}, {2, {1000.0, std::nullopt}}, {4, {500.0, std::nullopt}}}},
      {"a",
       {{1, {1.0, 0.0}}, {2, {0.82, 0.0001}}, {4, {0.58, 0.0016}}},
       {{1, {1000.0, 1.0}}, {2, {1000.0, std::nullopt}}, {4, {500.0, std::nullopt}}}},
      {"b", {{1, {1.0, 0.0}}, {2, {0.78, 0.0001}}}, {{1, {2000.0, 1.0}}, {2, {2000.0, std::nullopt}}}},
      {"c", {{1, {0.99, 1e-5}}}, {{1, {1000.0, std::nullopt}}}}};
  const auto pooled = PoolStrataAcrossStrengths(strengths);
  const auto& data = pooled.faultData;
  const auto& samples = pooled.samples;
  EXPECT_NEAR(std::get<0>(data.at(2)), 0.80, ROUNDING_TOLERANCE);
  EXPECT_NEAR(std::get<1>(data.at(2)), 0.5e-4, POOLED_VARIANCE_ROUNDING_TOLERANCE);
  EXPECT_DOUBLE_EQ(samples.at(2).first, 3000.0);
  EXPECT_DOUBLE_EQ(std::get<0>(data.at(4)), 0.60);
  EXPECT_DOUBLE_EQ(std::get<1>(data.at(4)), 0.0009);
  EXPECT_FALSE(samples.at(1).second.has_value());
  const auto exact = PoolStrataAcrossStrengths({strengths[0], strengths[2]});
  const auto& exactData = exact.faultData;
  const auto& exactSamples = exact.samples;
  ASSERT_TRUE(exactSamples.at(1).second.has_value());
  EXPECT_DOUBLE_EQ(*exactSamples.at(1).second, 1.0);
  EXPECT_DOUBLE_EQ(std::get<1>(exactData.at(1)), 0.0);
}

////////////////////////////////////////////////////////////
/// @brief Strata contradict a curve only where the miss is resolved and carries P(k) mass.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, CurveContradictionNeedsResolvedMass) {
  FidelityFitRequest request;
  request.confidenceLevel = 95.0;
  request.faultData = {{2, {0.80, 1e-4}}, {4, {0.60, 1e-4}}, {200, {0.90, 1e-4}}};
  for (const auto& [k, stats] : request.faultData) {
    request.strata[k] = {1000.0, false};
  }
  const auto represented = GetRepresentedMass(request.faultData, 0, {{2, 0.3}, {3, 0.1}, {4, 0.05}});
  const auto Close = [](std::size_t k) { return (k == 2) ? 0.801 : (k == 4) ? 0.598 : 0.5; };
  EXPECT_FALSE(IsBoundedCurveContradicted(request.faultData, Close, 0, request, represented))
      << "k = 200 misses but carries no mass";
  const auto Off = [](std::size_t k) { return (k == 2) ? 0.70 : (k == 4) ? 0.598 : 0.5; };
  EXPECT_TRUE(IsBoundedCurveContradicted(request.faultData, Off, 0, request, represented));
}

////////////////////////////////////////////////////////////
/// @brief A guaranteed stratum fails only when it sits more than three standard errors below F0.
////////////////////////////////////////////////////////////
TEST(BoundedStretchedModelTest, GuaranteedStratumNeedsThreeStandardErrors) {
  FidelityFitRequest request;
  request.correctableFaultCount = 1;
  request.strata[1] = {1e5, false};
  request.faultData[1] = {1.0 - 2e-3, 1e-6};
  EXPECT_FALSE(FindFailingGuaranteedStratum(request).has_value()) << "two standard errors below F0";
  request.faultData[1] = {1.0 - 4e-3, 1e-6};
  ASSERT_TRUE(FindFailingGuaranteedStratum(request).has_value()) << "four standard errors below F0";
  EXPECT_EQ(*FindFailingGuaranteedStratum(request), 1U);
}

////////////////////////////////////////////////////////////
/// @brief The protected hazard rises as the number of fault pairs for beta = 2 and as k - m for beta = 1.
////////////////////////////////////////////////////////////
TEST(FidelityPredictorTest, ProtectedHazardRisesAsFaultPairs) {
  ProtectedFidelityFitContext context;
  context.meanFaultProbability = 0.3;
  context.scalingExponent = 1.0;
  const auto Hazard = [&](std::size_t k, double beta) {
    return -std::log((EvaluateProtectedFidelity(k, 0.0, beta, context) - 0.5) / 0.5);
  };
  for (std::size_t k = 2; k <= 6; ++k) {
    EXPECT_NEAR(Hazard(k, 2.0), 0.5 * k * (k - 1.0), HAZARD_RELATIVE_TOLERANCE * k * k) << "k=" << k;
    EXPECT_NEAR(Hazard(k, 1.0), k - 1.0, HAZARD_RELATIVE_TOLERANCE * k) << "k=" << k;
  }
}

////////////////////////////////////////////////////////////
/// @brief The strength-dependent curve is F0 when no sampled fault is real and G(k) when every one is.
////////////////////////////////////////////////////////////
TEST(StrengthDependentModelTest, CurveLimits) {
  const double scale = std::log(3.0);
  const double shape = std::log(1.5);
  const auto Response = [&](double real) { return 0.1 + 0.9 * std::exp(-std::pow(real / 3.0, 1.5)); };
  EXPECT_DOUBLE_EQ(EvaluateStrengthDependentFidelity(5, 0.0, 1.0, 0.1, scale, shape), 1.0);
  EXPECT_NEAR(EvaluateStrengthDependentFidelity(5, 1.0, 1.0, 0.1, scale, shape), Response(5.0), ROUNDING_TOLERANCE);
  EXPECT_NEAR(
      EvaluateStrengthDependentFidelity(1, 0.2, 1.0, 0.1, scale, shape),
      0.8 * 1.0 + 0.2 * Response(1.0),
      ROUNDING_TOLERANCE);
  EXPECT_NEAR(
      EvaluateStrengthDependentFidelity(2, 0.2, 1.0, 0.1, scale, shape),
      0.64 + 0.32 * Response(1.0) + 0.04 * Response(2.0),
      ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Strengths that reuse one data set count its trials once; a data set behind one strength is unchanged.
////////////////////////////////////////////////////////////
TEST(StrengthDependentModelTest, SharedTrialsCountOnce) {
  std::vector<StrengthDependentStrata> inputs(3);
  for (auto& input : inputs) {
    input.faultData[1] = {0.9, 1e-4};
    input.runs[1] = 600.0;
  }
  CountSharedTrialsOnce(inputs, {"reference", "reference", "other"});
  for (std::size_t index = 0; index < 2; ++index) {
    SCOPED_TRACE(index);
    EXPECT_DOUBLE_EQ(std::get<0>(inputs[index].faultData.at(1)), 0.9);
    EXPECT_DOUBLE_EQ(std::get<1>(inputs[index].faultData.at(1)), 2e-4);
    EXPECT_DOUBLE_EQ(inputs[index].runs.at(1), 300.0);
  }
  EXPECT_DOUBLE_EQ(std::get<1>(inputs[2].faultData.at(1)), 1e-4);
  EXPECT_DOUBLE_EQ(inputs[2].runs.at(1), 600.0);
  EXPECT_THROW(CountSharedTrialsOnce(inputs, {"reference"}), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Fitting synthetic strata recovers a weak-noise logical infidelity that grows as q^2, with reproducible,
///        strength-ordered draws.
////////////////////////////////////////////////////////////
TEST(StrengthDependentModelTest, FitRecoversQuadraticWeakNoiseScaling) {
  const std::size_t locations = 40;
  const double logFactor = std::log(2.0);
  const double scale = std::log(3.0);
  const double shape = std::log(1.5);
  std::vector<StrengthDependentStrata> strengths;
  const std::vector<double> fractions = {0.002, 0.005, 0.01, 0.02, 0.05, 0.1};
  for (const double q : fractions) {
    StrengthDependentStrata strength;
    for (std::size_t k = 0; k <= locations; ++k) {
      const double logProbability = std::lgamma(locations + 1.0) - std::lgamma(k + 1.0) -
          std::lgamma(locations - k + 1.0) + k * std::log(q) + (locations - k) * std::log1p(-q);
      strength.distribution.emplace_back(k, std::exp(logProbability));
    }
    for (std::size_t k = 1; k <= 8; ++k) {
      const double mean = EvaluateStrengthDependentFidelity(k, std::exp(logFactor) * q, 1.0, 0.0, scale, shape);
      strength.faultData[k] = {mean, 1e-6};
      strength.runs[k] = 1e6;
    }
    strengths.push_back(std::move(strength));
  }
  std::vector<std::size_t> faultCounts(locations + 1);
  std::iota(faultCounts.begin(), faultCounts.end(), std::size_t{0});
  const auto points = FitStrengthDependentModel(strengths, 1.0, 0.0, locations, 95.0, faultCounts);
  ASSERT_EQ(points.size(), fractions.size());
  for (std::size_t index = 0; index < points.size(); ++index) {
    ASSERT_EQ(points[index].logicalDraws.size(), STRENGTH_DEPENDENT_DRAWS);
    ASSERT_EQ(points[index].fitSeries.size(), 5U);
    EXPECT_LE(points[index].logicalSummary[2], points[index].logicalSummary[0]);
    EXPECT_GE(points[index].logicalSummary[3], points[index].logicalSummary[0]);
    if (index > 0) {
      EXPECT_LT(points[index].logicalSummary[0], points[index - 1].logicalSummary[0]);
    }
  }
  const double slope = std::log((1.0 - points[1].logicalSummary[0]) / (1.0 - points[0].logicalSummary[0])) /
      std::log(fractions[1] / fractions[0]);
  EXPECT_NEAR(slope, 2.0, WEAK_NOISE_SLOPE_TOLERANCE)
      << "a real error needs a sampled fault that is also real: q times d, d = c q";
  const auto again = FitStrengthDependentModel(strengths, 1.0, 0.0, locations, 95.0, faultCounts);
  EXPECT_EQ(again.front().logicalDraws, points.front().logicalDraws);
}
