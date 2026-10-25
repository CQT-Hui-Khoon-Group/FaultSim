////////////////////////////////////////////////////////////
/// @file test_acceptance_predictor.cpp
/// @brief Encoding-owned acceptance fitting and saved probability-plot regression tests.
///
/// Covers common single-/multi-stage curves, steep decays, sparse and boundary observations,
/// conditioning, diagnostic serialization, and plotting without a second fit.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Collation/FaultCountData.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Visualization/VisualizationHelpers.hpp>

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <test_paths.hpp>

////////////////////////////////////////////////////////////
/// @brief FourTwoTwo fits the stretched acceptance model, including multi-decade decays past the last count.
////////////////////////////////////////////////////////////
TEST(AcceptancePredictorTest, FourTwoTwoFitsStretchedAcceptance) {
  const auto expected = [](double k) { return 2e-5 + (1 - 2e-5) * std::exp(-std::pow(k / 0.37, 0.7)); };
  std::vector<std::pair<std::size_t, double>> accepted;
  std::vector<std::pair<std::size_t, double>> attempts;
  for (std::size_t k : {1, 2, 3, 4, 6, 8, 12}) {
    attempts.emplace_back(k, 1e8);
    accepted.emplace_back(k, std::round(1e8 * expected(k)));
  }
  const auto predictor = Encoding::GetAcceptancePredictor("FourTwoTwoCode", "Memory(+Z)", accepted, attempts);
  EXPECT_DOUBLE_EQ(predictor(0), 1.0);
  for (std::size_t k = 1; k <= 40; ++k) {
    EXPECT_NEAR(predictor(k) / expected(k), 1.0, 0.03) << "k=" << k;
    EXPECT_LE(predictor(k), predictor(k - 1));
  }
  EXPECT_LT(predictor(20), predictor(12)) << "the fit continues past the last sampled count";
}

////////////////////////////////////////////////////////////
/// @brief Sparse, all-rejected, all-accepted and zero-attempt observations have explicit meanings.
////////////////////////////////////////////////////////////
TEST(AcceptancePredictorTest, FourTwoTwoSparseAndBoundaryCounts) {
  for (const double fraction : {0.0, .4, 1.0}) {
    const auto predictor = Encoding::GetAcceptancePredictor(
        "FourTwoTwoCode", "Memory(+X)", {{0, 5}, {2, 0}, {4, 100 * fraction}}, {{0, 5}, {2, 0}, {4, 100}});
    EXPECT_DOUBLE_EQ(predictor(0), 1.0);
    EXPECT_NEAR(predictor(4), fraction, 1e-6);
    if (fraction == 0.0 || fraction == 1.0) {
      EXPECT_DOUBLE_EQ(predictor(2), fraction);
      EXPECT_DOUBLE_EQ(predictor(100), fraction);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Invalid FourTwoTwo accounting fails acceptance-rate validation.
////////////////////////////////////////////////////////////
TEST(AcceptancePredictorTest, FourTwoTwoRejectsInvalidObservations) {
  using Counts = std::vector<std::pair<std::size_t, double>>;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double infinity = std::numeric_limits<double>::infinity();
  for (const auto& [accepted, attempted] : std::vector<std::pair<Counts, Counts>>{
           {{}, {}},
           {{{0, 1}}, {{0, 1}}},
           {{{1, 0}}, {{1, 0}}},
           {{{1, 101}}, {{1, 100}}},
           {{{1, -1}}, {{1, 100}}},
           {{{1, 1}}, {{1, -1}}},
           {{{1, 1}}, {{2, 100}}},
           {{{1, 1}, {1, 2}}, {{1, 100}}},
           {{{1, 1}}, {{1, 100}, {1, 100}}},
           {{{0, 0}, {1, 1}}, {{0, 1}, {1, 100}}},
           {{{1, nan}}, {{1, 100}}},
           {{{1, 1}}, {{1, nan}}},
           {{{1, infinity}}, {{1, infinity}}},
           {{{1, 1}}, {{1, infinity}}}}) {
    EXPECT_THROW(
        Encoding::GetAcceptancePredictor("FourTwoTwoCode", "Memory(+Z)", accepted, attempted), std::invalid_argument);
  }
}

////////////////////////////////////////////////////////////
/// @brief A decay over several decades is not trapped by a floor started above the tail.
///
/// Rates measured for a FourTwoTwo random circuit under GateLevel(1) depolarizing noise.
////////////////////////////////////////////////////////////
TEST(AcceptancePredictorTest, SteepDecayIsNotTrappedByTheFloor) {
  const std::vector<double> rates = {0.0659, 0.0129, 0.00283, 0.000763, 0.000225, 6.9e-05};
  std::vector<std::pair<std::size_t, double>> accepted;
  std::vector<std::pair<std::size_t, double>> attempts;
  for (std::size_t k = 1; k <= rates.size(); ++k) {
    attempts.emplace_back(k, 1e7);
    accepted.emplace_back(k, std::round(1e7 * rates[k - 1]));
  }
  for (const auto& encoding : {"CliNR(2|1)", "FourTwoTwoCode"}) {
    const auto predictor = Encoding::GetAcceptancePredictor(encoding, "Random(Unitary|1|1)", accepted, attempts);
    for (std::size_t k = 1; k <= rates.size(); ++k) {
      EXPECT_NEAR(std::log(predictor(k) / rates[k - 1]), 0.0, 0.2) << encoding << " k=" << k;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief The same model recovers exponential and curved transitions without fixing the floor.
////////////////////////////////////////////////////////////
TEST(AcceptancePredictorTest, RecoversSingleAndMultiStageShapes) {
  for (const auto& encoding : {"CliNR(1|1)", "CliNR(2|5)", "CliNR(4|1)"}) {
    for (double shape : {0.7, 1.0, 1.8}) {
      std::vector<std::pair<std::size_t, double>> accepted;
      std::vector<std::pair<std::size_t, double>> attempts;
      const auto expected = [shape](double k) { return .035 + .965 * std::exp(-std::pow(k / 4.0, shape)); };
      for (std::size_t k : {1, 2, 4, 8, 12, 20, 40}) {
        attempts.emplace_back(k, 1000000);
        accepted.emplace_back(k, std::round(1000000 * expected(k)));
      }
      const auto predictor = Encoding::GetAcceptancePredictor(encoding, "Random(Unitary|10|1)", accepted, attempts);
      EXPECT_DOUBLE_EQ(predictor(0), 1);
      for (std::size_t k = 1; k < 80; ++k) {
        EXPECT_NEAR(predictor(k), expected(k), 2e-4) << encoding << " k=" << k;
        EXPECT_LE(predictor(k), predictor(k - 1));
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Sparse data yield deterministic physical point predictions without a staircase.
////////////////////////////////////////////////////////////
TEST(AcceptancePredictorTest, SparseCountsRemainBoundedAndSmooth) {
  for (const auto& accepted :
       std::vector<std::vector<std::pair<std::size_t, double>>>{{{1, 30}}, {{1, 70}, {2, 40}, {20, 5}}}) {
    std::vector<std::pair<std::size_t, double>> attempts;
    for (const auto& [k, s] : accepted) {
      attempts.emplace_back(k, 100);
    }
    const auto first = Encoding::GetAcceptancePredictor("CliNR(2|1)", "Random(Unitary|10|1)", accepted, attempts);
    const auto second = Encoding::GetAcceptancePredictor("CliNR(2|1)", "Random(Unitary|10|1)", accepted, attempts);
    for (std::size_t k = 0; k < 1000; ++k) {
      EXPECT_DOUBLE_EQ(first(k), second(k));
      EXPECT_GE(first(k), 0);
      EXPECT_LE(first(k), 1);
      if (k) {
        EXPECT_LE(first(k), first(k - 1));
      }
    }
    EXPECT_GT(first(3), first(4));
  }
}

////////////////////////////////////////////////////////////
/// @brief Exact boundary observations and non-rejecting dispatch preserve their meanings.
////////////////////////////////////////////////////////////
TEST(AcceptancePredictorTest, BoundaryCountsAndNonRejectingEncodings) {
  for (double accepted : {0., 100.}) {
    const auto predictor =
        Encoding::GetAcceptancePredictor("CliNR(1|1)", "Random(Unitary|10|1)", {{1, accepted}}, {{1, 100}});
    EXPECT_DOUBLE_EQ(predictor(0), 1);
    EXPECT_DOUBLE_EQ(predictor(100), accepted / 100);
  }
  for (const auto& encoding : {"None", "SteaneCode(1|3)", "RotatedSurfaceCode(3)"}) {
    EXPECT_EQ(Encoding::GetAcceptancePredictor(encoding, "Memory(AVG)", {}, {})(999), 1);
  }
  EXPECT_THROW(
      Encoding::GetAcceptancePredictor("CliNR(2|1)", "Random(Unitary|10|1)", {{1, 101}}, {{1, 100}}),
      std::invalid_argument);
  EXPECT_THROW(
      Encoding::GetAcceptancePredictor("CliNR(2|1)", "Random(Unitary|10|1)", {{1, 1}}, {{2, 100}}),
      std::invalid_argument);
  EXPECT_THROW(Encoding::GetAcceptancePredictor("CliNR(2|1)", "Random(Unitary|10|1)", {}, {}), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Conditioning uses the complete fault support and normalizes exactly once.
////////////////////////////////////////////////////////////
TEST(AcceptancePredictorTest, ConditionalDistributionMatchesBayesRule) {
  const auto predictor = Encoding::GetAcceptancePredictor(
      "CliNR(2|1)", "Random(Unitary|10|1)", {{1, 60}, {2, 35}, {20, 5}}, {{1, 100}, {2, 100}, {20, 100}});
  const std::vector<std::pair<std::size_t, double>> prior = {{0, .1}, {1, .2}, {3, .3}, {30, .4}};
  double normalizer = 0;
  double sum = 0;
  for (const auto& [k, p] : prior) {
    normalizer += p * predictor(k);
  }
  const auto conditioned = BuildConditionalFaultDistribution(prior, predictor);
  ASSERT_EQ(conditioned.size(), prior.size());
  for (std::size_t i = 0; i < prior.size(); ++i) {
    EXPECT_EQ(conditioned[i].first, prior[i].first);
    EXPECT_NEAR(conditioned[i].second, prior[i].second * predictor(prior[i].first) / normalizer, 1e-12);
    sum += conditioned[i].second;
  }
  EXPECT_NEAR(sum, 1, 1e-12);
}

////////////////////////////////////////////////////////////
/// @brief Full-support diagnostics survive metadata-only reads and retain independent means.
////////////////////////////////////////////////////////////
TEST(AcceptanceProductsTest, RoundTripAndAggregation) {
  FaultCountData data;
  data.exact.resize(6);
  data.fit.resize(5);
  data.probability = {{0, 1}, {.7, .3}};
  data.acceptance = {{0, 1, 2}, {.2, .5, .3}, {1, .6, .3}};
  data.acceptanceObservations = {{1, 2}, {60, 30}, {100, 100}};
  data.conditional = true;
  const auto path = GetTestResultsPath() / "acceptance-product.bin";
  WriteFaultCountData(path, data);
  const auto loaded = ReadFaultCountData(path, 99, {}, false);
  EXPECT_EQ(loaded.acceptance, data.acceptance);
  EXPECT_EQ(loaded.acceptanceObservations, data.acceptanceObservations);
  EXPECT_TRUE(loaded.fit.empty());
  const auto average = AverageAcceptanceDiagnostics({data.acceptance, {{0, 1}, {.5, .5}, {1, .2}}});
  EXPECT_EQ(average[0], (std::vector<double>{0, 1, 2}));
  EXPECT_NEAR(average[1][0], .35, 1e-12);
  EXPECT_NEAR(average[1][2], .15, 1e-12);
  EXPECT_NEAR(average[2][1], .4, 1e-12);
  EXPECT_NEAR(average[2][2], .3, 1e-12);
}

////////////////////////////////////////////////////////////
/// @brief Companion figures use saved bars and counts, with explicit composite semantics.
////////////////////////////////////////////////////////////
TEST(AcceptanceProductsTest, PlotUsesSavedDiagnostics) {
  const auto path = GetTestResultsPath() / "acceptance-plot";
  std::filesystem::create_directories(path);
  const auto config = path / "plot.ini";
  {
    std::ofstream out(config);
    out << "[CodeInit]\nCircuitLayouts = Memory(+Z)\nEncodings = None\n"
        << "Noises = Depolarizing\nDecoders = Native\nSimulators = StabilizerState\n"
        << "LogicalMetric = Infidelity\nPhysicalMetric = ChannelInfidelity(WRST)\n"
        << "[CodeSim]\nBatchSize = 10\nConvergenceThreshold = 0.1\n"
        << "MinPhysicalMetric = 1e-3\nMaxPhysicalMetric = 1e-3\nResolution = 1\n"
        << "[DataProcessing]\nEstimator = NIS\nConfidenceLevel = 99\n"
        << "Simulate = False\nCollate = False\nVisualize = True\nSweepFactors = FaultCount\n"
        << "ResultsDirectory = " << GetTestResultsPath().string() << '\n'
        << "DataDirectory = " << GetTestDataPath().string() << '\n'
        << "LogsDirectory = " << (path / "Logs").string() << '\n';
  }
  const std::string filename = config.string();
  const char* argv[] = {"FaultSim", filename.c_str()};
  Configurator cfg(2, const_cast<char**>(argv));
  ApplyTestPathRedirects();
  FaultCountData data;
  data.acceptance = {{0, 1, 2}, {.2, .5, .3}, {1, .6, .3}};
  data.acceptanceObservations = {{1, 2}, {60, 30}, {100, 100}};
  auto command =
      PrepareAcceptanceProbabilityPlot(cfg, data, path, "probability", "Test constituent\nNoise description");
  EXPECT_NE(command.find("Test constituent\\nNoise description"), std::string::npos);
  EXPECT_NE(command.find("set multiplot layout 2,1"), std::string::npos);
  EXPECT_NE(command.find("using 1:2 with boxes"), std::string::npos);
  EXPECT_NE(command.find("using 1:3 with boxes"), std::string::npos);
  EXPECT_NE(command.find("using 1:($2/$3)"), std::string::npos);
  data.averagedAcceptance = true;
  command = PrepareAcceptanceProbabilityPlot(cfg, data, path, "averaged", "Composite");
  EXPECT_NE(command.find("not a conditioning identity"), std::string::npos);
  EXPECT_TRUE(PrepareAcceptanceProbabilityPlot(cfg, FaultCountData{}, path, "empty", "Non-rejecting").empty());
}
