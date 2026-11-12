////////////////////////////////////////////////////////////
/// @file test_outcome_analysis.cpp
/// @brief Exact branch, reset, feedback, replay, and fractional-estimator tests.
///
/// Checks affine measurement dependencies and rank-based probabilities against
/// explicit branch behavior. Reset, feedback, postselection and seeded replay
/// cases verify both exact fractional estimates and ordinary sampled execution.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/CliNR.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Experiment/ExperimentHelpers.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Visualization/CircuitTrace.hpp>

#include <bit>
#include <chrono>
#include <functional>
#include <gtest/gtest.h>
#include <iostream>
#include <random>
#include <test_paths.hpp>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values that differ from their expected value only by double-precision rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values whose computation accumulates rounding over many floating-point operations.
////////////////////////////////////////////////////////////
constexpr double ACCUMULATED_ROUNDING_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Permitted deviation of a sampled Bell-pair readout mean from one half.
////////////////////////////////////////////////////////////
constexpr double SAMPLED_MEAN_TOLERANCE = 0.04;

////////////////////////////////////////////////////////////
/// @brief Evaluates a small affine expression on one exhaustive bit assignment.
///
/// @param expression Affine expression to evaluate.
/// @param bits Packed assignment of its independent binary variables.
/// @return Evaluated binary result.
////////////////////////////////////////////////////////////
static bool TestOutcomeAnalysisEvaluate(const AffineBit& expression, std::uint64_t bits) {
  return expression.constant ^
      (!expression.coefficients.empty() && (std::popcount(expression.coefficients[0] & bits) % 2));
}

////////////////////////////////////////////////////////////
/// @brief Exhaustively executes a small program, forcing each random branch in turn.
///
/// The callback returns acceptance and joint survival; no symbolic helper is used.
///
/// @param qubits Number of simulator qubits.
/// @param program Program returning acceptance and observable events for each branch.
/// @return Acceptance probability and accepted positive-outcome probability.
/// @throws std::runtime_error If a branch needs more than 14 random measurement decisions.
////////////////////////////////////////////////////////////
static std::pair<double, double> TestOutcomeAnalysisEnumerate(
    std::size_t qubits,
    const std::function<std::pair<bool, bool>(StabilizerState&)>& program) {
  std::function<std::pair<double, double>(std::vector<std::int8_t>)> Visit;
  Visit = [&](std::vector<std::int8_t> prefix) -> std::pair<double, double> {
    if (prefix.size() > 14) {
      throw std::runtime_error("Exhaustive test exceeded its branch bound.");
    }
    StabilizerState state(qubits);
    state.ReseedMeasurementRNG(31415);
    state.BeginConditionedMeasurements(prefix);
    const auto [accepted, survived] = program(state);
    const auto measurements = state.EndConditionedMeasurements();
    for (const auto& m : measurements) {
      if (m.branchDecisionIndex && *m.branchDecisionIndex >= prefix.size()) {
        prefix.push_back(1);
        const auto plus = Visit(prefix);
        prefix.back() = -1;
        const auto minus = Visit(prefix);
        return {(plus.first + minus.first) * 0.5, (plus.second + minus.second) * 0.5};
      }
    }
    return {accepted ? 1.0 : 0.0, (accepted && survived) ? 1.0 : 0.0};
  };
  return Visit({});
}

////////////////////////////////////////////////////////////
/// @brief Conditional probability that all listed explicit measurements are positive.
///
/// @param state Simulator state used for the operation.
/// @param qubits Qubit indices or coordinates in execution order.
/// @return Probability that all specified qubits read out positive.
////////////////////////////////////////////////////////////
static double TestOutcomeAnalysisPositiveReadout(
    const StabilizerState& state,
    const std::vector<QubitCoordinates>& qubits) {
  const auto& analysis = *state.GetOutcomeAnalysis();
  auto joint = analysis.acceptance;
  for (const auto& q : qubits) {
    joint.Require(state.SymbolicOutcome(q), false);
  }
  return joint.ProbabilityGiven(analysis.acceptance);
}

////////////////////////////////////////////////////////////
/// @brief Binary ranks and affine constants agree with exhaustive assignments.
////////////////////////////////////////////////////////////
TEST(OutcomeAnalysisTest, ConstraintsMatchExhaustiveAssignments) {
  std::mt19937 rng(57);
  for (int trial = 0; trial < 100; ++trial) {
    std::vector<std::pair<AffineBit, bool>> equations;
    BinaryConstraints system;
    for (int row = 0; row < 9; ++row) {
      AffineBit expression{bool(rng() & 1), {rng() & 255U}};
      const bool required = rng() & 1;
      equations.emplace_back(expression, required);
      system.Require(expression, required);
      int solutions = 0;
      for (std::uint64_t assignment = 0; assignment < 256; ++assignment) {
        bool matches = true;
        for (const auto& [e, value] : equations) {
          matches &= (TestOutcomeAnalysisEvaluate(e, assignment) == value);
        }
        solutions += matches;
      }
      EXPECT_EQ(system.IsConsistent(), solutions > 0);
      EXPECT_DOUBLE_EQ(system.ProbabilityGiven(BinaryConstraints{}), solutions / 256.0);
    }
  }
  BinaryConstraints large;
  for (std::size_t i = 0; i < 1200; ++i) {
    large.Require(AffineBit::Variable(i), false);
  }
  auto joint = large;
  joint.Require(AffineBit::Variable(1200), true);
  EXPECT_DOUBLE_EQ(joint.ProbabilityGiven(large), 0.5);
  joint.Require(AffineBit::Variable(1200), false);
  EXPECT_DOUBLE_EQ(joint.ProbabilityGiven(large), 0.0);
  EXPECT_THROW(joint.ProbabilityGiven(joint), std::logic_error);
}

////////////////////////////////////////////////////////////
/// @brief Joint sampled readout uses signs consistently with its collapse branches.
////////////////////////////////////////////////////////////
TEST(OutcomeAnalysisTest, SampledFidelityCorrelations) {
  Encoding encoding("None");
  const std::vector<QubitCoordinates> qubits = {{0}, {1}};
  EXPECT_DOUBLE_EQ(encoding().ComputeSampleFidelity({}, qubits, {{{0}, 2}, {{1}, 1}}), 1);
  EXPECT_DOUBLE_EQ(encoding().ComputeSampleFidelity({}, qubits, {{{0}, -2}, {{1}, -1}}), 0);
  EXPECT_DOUBLE_EQ(encoding().ComputeSampleFidelity({}, qubits, {{{0}, 2}, {{1}, -1}}), 0);
  EXPECT_DOUBLE_EQ(encoding().ComputeSampleFidelity({}, qubits, {{{0}, -2}, {{1}, 1}}), 0);
  const PauliEigenstate negative = {{{0}, {'Z', false}}, {{1}, {'Z', false}}};
  EXPECT_DOUBLE_EQ(encoding().ComputeSampleFidelity(negative, qubits, {{{0}, -2}, {{1}, -1}}), 1);
  EXPECT_THROW(encoding().ComputeSampleFidelity({}, qubits, {{{0}, 1}}), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Correlated and anticorrelated outcomes retain dependencies and deep-copy isolation.
////////////////////////////////////////////////////////////
TEST(OutcomeAnalysisTest, CorrelationsCopiesAndAcceptance) {
  for (bool anticorrelated : {false, true}) {
    for (std::uint64_t seed = 0; seed < 12; ++seed) {
      StabilizerState state(2);
      state.RegisterQubits({{0}, {1}});
      state.ReseedMeasurementRNG(seed);
      state.EnableOutcomeAnalysis();
      state.H({0});
      state.CNOT({0, 1});
      if (anticorrelated) {
        state.X({1});
      }
      state.MZ({0, 1});
      EXPECT_EQ(state.GetOutcomeAnalysis()->variables, 1U);
      EXPECT_DOUBLE_EQ(TestOutcomeAnalysisPositiveReadout(state, {{0}, {1}}), anticorrelated ? 0.0 : 0.5);
      auto copy = state;
      copy.GetOutcomeAnalysis()->acceptance.Require(copy.SymbolicOutcome({0}), false);
      EXPECT_DOUBLE_EQ(TestOutcomeAnalysisPositiveReadout(copy, {{1}}), anticorrelated ? 0.0 : 1.0);
      EXPECT_EQ(state.GetOutcomeAnalysis()->acceptance.Rank(), 0U);
      EXPECT_DOUBLE_EQ(state.ConditionalPauliExpectation({false, {{{0}, 'Z'}, {{1}, 'Z'}}}), anticorrelated ? -1 : 1);
      EXPECT_DOUBLE_EQ(state.ConditionalPauliExpectation({true, {{{0}, 'Z'}, {{1}, 'Z'}}}), anticorrelated ? 1 : -1);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Projected Pauli signs retain correlations and reject unmeasured random observables.
////////////////////////////////////////////////////////////
TEST(OutcomeAnalysisTest, SymbolicTerminalPauliSigns) {
  for (std::uint64_t seed = 0; seed < 12; ++seed) {
    StabilizerState state(2);
    state.RegisterQubits({{0}, {1}});
    EXPECT_THROW(state.SymbolicPauliSign({false, {{{0}, 'Z'}}}), std::logic_error);
    state.EnableOutcomeAnalysis();
    state.ReseedMeasurementRNG(seed);
    state.H({0});
    state.CNOT({0, 1});
    EXPECT_THROW(state.SymbolicPauliSign({false, {{{0}, 'Z'}}}), std::logic_error);
    state.MZ({0});
    const auto left = state.SymbolicPauliSign({false, {{{0}, 'Z'}}});
    const auto right = state.SymbolicPauliSign({false, {{{1}, 'Z'}}});
    EXPECT_FALSE((left ^ right).Pivot().has_value());
    EXPECT_FALSE((left ^ right).constant);
    const auto negative = state.SymbolicPauliSign({true, {{{0}, 'Z'}}});
    EXPECT_TRUE((left ^ negative).constant);
    EXPECT_FALSE((left ^ negative).Pivot().has_value());
    EXPECT_TRUE(left.Pivot().has_value());
  }
}

////////////////////////////////////////////////////////////
/// @brief Reset branches, including a repeated reset, preserve remote state mixtures in every basis.
////////////////////////////////////////////////////////////
TEST(OutcomeAnalysisTest, ResetKickbackMatchesDensityMatrix) {
  for (const auto& reset : {"RZ", "RX", "RY", "R_Z", "R_X", "R_Y"}) {
    const CircuitLayout program = {{{"H", {{0}}}}, {{"CX", {{0}, {1}}}}, {{reset, {{0}}}}, {{reset, {{0}}}}};
    Simulator density("DensityMatrix", 2);
    density().RegisterQubits({{0}, {1}});
    density().Evolve(program);
    for (std::uint64_t seed = 1; seed < 6; ++seed) {
      StabilizerState state(2);
      state.RegisterQubits({{0}, {1}});
      state.ReseedMeasurementRNG(seed);
      state.EnableOutcomeAnalysis();
      state.Evolve(program);
      for (char a : std::string("IXYZ")) {
        for (char b : std::string("IXYZ")) {
          const PauliOperator p{false, {{{0}, a}, {{1}, b}}};
          EXPECT_NEAR(
              state.ConditionalPauliExpectation(p), density().PeekPauliExpectation(p), ACCUMULATED_ROUNDING_TOLERANCE)
              << reset << a << b;
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief All native Clifford aliases and prepared paths transform symbolic frames exactly once.
////////////////////////////////////////////////////////////
TEST(OutcomeAnalysisTest, CliffordAliasesAndPreparedPaths) {
  const std::vector<std::string> single = {"I",  "H",   "S",   "St",  "X",  "Y",   "Z",   "SqrtX", "SqrtXt", "V",
                                           "W",  "HX",  "HY",  "HZ",  "VX", "VY",  "VZ",  "WX",    "WY",     "WZ",
                                           "HW", "HWX", "HWY", "HWZ", "HV", "HVX", "HVY", "HVZ"};
  const std::vector<std::string> paired = {"CX", "CNOT", "CY", "CZ", "XCY", "SWAP"};
  auto Check = [&](const std::string& gate, std::vector<QubitCoordinates> targets) {
    const CircuitLayout preparation = {{{"H", {{0}}}}, {{"CX", {{0}, {1}}}}, {{"MZ", {{0}}}}};
    const CircuitLayout body = {{{gate, targets}}, {{"H", {{1}}}}, {{"S", {{0}}}}};
    for (bool prepared : {false, true}) {
      StabilizerState state(2);
      state.RegisterQubits({{0}, {1}});
      state.EnableOutcomeAnalysis();
      state.Evolve(preparation);
      if (prepared) {
        state.Evolve(*state.PrepareCircuit(body));
      } else {
        state.Evolve(body);
      }
      for (char a : std::string("IXYZ")) {
        for (char b : std::string("IXYZ")) {
          const PauliOperator p{false, {{{0}, a}, {{1}, b}}};
          double expected = 0;
          for (const std::int8_t branch : {std::int8_t{1}, std::int8_t{-1}}) {
            Simulator independent("StateVector", 2);
            independent().RegisterQubits({{0}, {1}});
            independent().BeginConditionedMeasurements({branch});
            independent().Evolve(preparation);
            independent().EndConditionedMeasurements();
            independent().Evolve(body);
            expected += independent().PeekPauliExpectation(p) * 0.5;
          }
          EXPECT_NEAR(state.ConditionalPauliExpectation(p), expected, ACCUMULATED_ROUNDING_TOLERANCE)
              << gate << a << b << prepared;
        }
      }
    }
  };
  for (const auto& gate : single) {
    Check(gate, {{0}, {1}});
  }
  for (const auto& gate : paired) {
    Check(gate, {{0}, {1}});
  }
}

////////////////////////////////////////////////////////////
/// @brief Positive and negative reference branches both track prescribed feed-forward.
////////////////////////////////////////////////////////////
TEST(OutcomeAnalysisTest, FeedbackAndLaterChecksMatchEnumeration) {
  auto Program = [](StabilizerState& state) {
    state.RegisterQubits({{0}, {1}, {2}});
    state.H({0});
    state.CNOT({0, 1});
    const auto m = state.MZ({0}).front();
    if (state.GetOutcomeAnalysis()) {
      auto difference = state.SymbolicOutcome({0});
      difference.constant ^= (m < 0);
      state.TrackPauliCorrection({false, {{{2}, 'X'}}}, difference);
    }
    if (m < 0) {
      state.X({2});
    }
    state.CNOT({1, 2});
    const auto check = state.MZ({2}).front();
    if (state.GetOutcomeAnalysis()) {
      state.GetOutcomeAnalysis()->acceptance.Require(state.SymbolicOutcome({2}), false);
    }
    state.RX({0});
    state.CNOT({0, 1});
    const auto final = state.MZ({1}).front();
    return std::pair{check > 0, final > 0};
  };
  const auto [acceptance, joint] = TestOutcomeAnalysisEnumerate(3, Program);
  EXPECT_DOUBLE_EQ(acceptance, 1.0);
  EXPECT_DOUBLE_EQ(joint, 0.5);
  for (std::uint64_t seed = 0; seed < 20; ++seed) {
    StabilizerState state(3);
    state.ReseedMeasurementRNG(seed);
    state.EnableOutcomeAnalysis();
    Program(state);
    const auto& a = state.GetOutcomeAnalysis()->acceptance;
    EXPECT_DOUBLE_EQ(a.ProbabilityGiven(BinaryConstraints{}), acceptance);
    EXPECT_DOUBLE_EQ(TestOutcomeAnalysisPositiveReadout(state, {{1}}), joint / acceptance);
  }
}

////////////////////////////////////////////////////////////
/// @brief A fractional, negatively weighted contribution adds the expected weighted moments and one-trial accounting.
////////////////////////////////////////////////////////////
TEST(OutcomeAnalysisTest, FractionalStatistics) {
  ExperimentStats stats;
  AccumulateExperimentStats(stats, -2, 0.25, 1, 1);
  EXPECT_DOUBLE_EQ(stats.totalWeightSum, -2);
  EXPECT_DOUBLE_EQ(stats.totalWeightExpectSum, -0.5);
  EXPECT_DOUBLE_EQ(stats.totalSqrWeightExpectSum, 1);
  EXPECT_DOUBLE_EQ(stats.totalSqrWeightSqrExpectSum, 0.25);
  EXPECT_DOUBLE_EQ(stats.totalNumTrials, 1);
  EXPECT_DOUBLE_EQ(stats.totalConfigurationAttempts, 1);
}

////////////////////////////////////////////////////////////
/// @brief Full Clifford Noise Reduction (CliNR) acceptance and survival match explicit small-branch enumeration.
///
/// The oracle executes exported circuits with independently constructed feed-forward.
////////////////////////////////////////////////////////////
TEST(OutcomeAnalysisTest, CliNRMatchesExhaustiveFaultHistories) {
  for (const auto& [rounds, width] : {std::pair{1, 1}, std::pair{2, 1}, std::pair{1, 2}}) {
    SCOPED_TRACE(std::to_string(rounds) + "/" + std::to_string(width));
    std::vector<QubitCoordinates> logical;
    for (int q = 0; q < width; ++q) {
      logical.push_back({static_cast<std::uint16_t>(q)});
    }
    CircuitLayout layout = {{{"RZ", logical}}, {{"H", logical}}, {{"S", logical}}, {{"H", logical}}, {{"MZ", logical}}};
    if (width == 2) {
      layout.insert(layout.begin() + 3, {{"CX", logical}});
    }
    Noise noise("Depolarizing[GateLevel(1)]", {0.02, 0.02, 1});
    Encoding encoding("CliNR(" + std::to_string(rounds) + "|93711)");
    const std::string name = "SymbolicCliNR_n" + std::to_string(width);
    encoding().Initialize(
        {{name, layout}}, {{PauliEigenstate{}, {{PauliOperator{}, name}}}}, noise, true, true, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    noise.localization().UpdateNoiseParameter(0.02, 1);
    noise.localization().ConstructNoiseMap(encoding, noise);
    auto& clinr = dynamic_cast<CliNR&>(encoding());
    const auto& batches = encoding().GetEncodedCircuit();
    Decoding decoder({"Native"});
    std::vector<SampledFaultConfiguration> configurations(1);
    for (int i = 0; i < 3; ++i) {
      configurations.push_back(noise.localization().SampleCircuit().first);
    }
    const auto sampledConfigurationCount = configurations.size();
    const auto& labels = GetSerializedFaultOperationLabelTable();
    const auto reset = std::find(labels.begin(), labels.end(), "RZ");
    ASSERT_NE(reset, labels.end());
    // Add two configurations, each with one fixed reset (RZ) fault at a single-qubit location, independent of the
    // channel's sampled Pauli family.
    const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
    for (std::size_t i = 0; i < schedule.size(); ++i) {
      const auto& location = schedule[i].first;
      if (location.qubits.size() != 1) {
        continue;
      }
      SampledFaultConfiguration fault;
      fault[location.cycleIndex].second = {{i}, {static_cast<std::uint16_t>(reset - labels.begin())}};
      configurations.push_back(std::move(fault));
      if (configurations.size() == 6) {
        break;
      }
    }
    const auto& twoQubitTemplates = GetStabilizerChannelCircuitLayouts(2);
    const auto twoLabel = std::find_if(labels.begin(), labels.end(), [&](const auto& label) {
      return twoQubitTemplates.contains(label) && label != "II";
    });
    ASSERT_NE(twoLabel, labels.end());
    bool addedPair = false;
    for (std::size_t i = 0; i < schedule.size(); ++i) {
      const auto& location = schedule[i].first;
      if (location.qubits.size() != 2) {
        continue;
      }
      SampledFaultConfiguration pairFault;
      pairFault[location.cycleIndex].first = {{i}, {static_cast<std::uint16_t>(twoLabel - labels.begin())}};
      configurations.push_back(pairFault);
      // A second fault in the opposite slot exercises multi-fault compositions.
      pairFault[location.cycleIndex].second = pairFault[location.cycleIndex].first;
      configurations.push_back(std::move(pairFault));
      addedPair = true;
      break;
    }
    ASSERT_TRUE(addedPair);
    for (std::size_t configurationIndex = 0; configurationIndex < configurations.size(); ++configurationIndex) {
      const auto& faults = configurations[configurationIndex];
      auto Oracle = [&](StabilizerState& state) {
        std::set<QubitCoordinates> coordinates;
        for (const auto& batch : batches) {
          for (const auto& circuit : batch) {
            for (const auto& cycle : circuit) {
              for (const auto& [operation, targets] : cycle) {
                (void)operation;
                coordinates.insert(targets.begin(), targets.end());
              }
            }
          }
        }
        state.RegisterQubits(std::vector<QubitCoordinates>(coordinates.begin(), coordinates.end()));
        SimulatorBase::ExecutionRecord record;
        state.SetExecutionRecord(&record);
        state.Evolve(batches.at(0), faults, noise);
        std::size_t index = 1;
        for (int round = 0; round < rounds; ++round) {
          state.Evolve(batches.at(index++), faults, noise);
          const auto& body = batches.at(index++);
          state.Evolve(body, faults, noise);
          const auto start = record.measurements.size();
          state.Evolve(batches.at(index++), faults, noise);
          const auto& checks = clinr.GetPostEntangledRandomStabilizers(round);
          std::size_t check = 0;
          for (std::size_t m = start; m < record.measurements.size(); ++m) {
            if (record.measurements[m].reset) {
              continue;
            }
            if (check >= checks.size()) {
              throw std::logic_error("Unexpected oracle check measurement.");
            }
            if ((record.measurements[m].eigenvalue < 0) != checks[check++].first) {
              state.SetExecutionRecord(nullptr);
              return std::pair{false, false};
            }
          }
          state.Evolve(batches.at(index++), faults, noise);
          const auto outcomes = state.GetMeasurementRegister().rbegin()->second;
          for (const auto& q : logical) {
            for (std::uint16_t block = 0; block < 2; ++block) {
              auto measured = q;
              measured.push_back(block);
              if (outcomes.at(measured) > 0) {
                continue;
              }
              auto output = q;
              output.push_back(2);
              const PauliOperator input{false, {{output, (block == 0) ? 'Z' : 'X'}}};
              const auto propagated = StabilizerState::ConjugatePauliOperators({input}, body.at(0)).front();
              CircuitLayout correction(1);
              for (const auto& [target, basis] : propagated.second) {
                correction[0][std::string(1, basis)].push_back(target);
              }
              state.Evolve(correction);
            }
          }
          CircuitLayout swap(1);
          for (const auto& q : logical) {
            auto a = q;
            a.push_back(0);
            auto b = q;
            b.push_back(2);
            swap[0]["SWAP"].push_back(a);
            swap[0]["SWAP"].push_back(b);
          }
          state.Evolve(swap);
        }
        state.Evolve(batches.back(), faults, noise);
        bool survived = true;
        for (auto q : logical) {
          q.push_back(0);
          survived &= (state.GetMeasurementRegister().rbegin()->second.at(q) > 0);
        }
        state.SetExecutionRecord(nullptr);
        return std::pair{true, survived};
      };
      const auto [pA, pAS] = TestOutcomeAnalysisEnumerate(encoding().GetEncodedQubitCount(), Oracle);
      int accepted = 0;
      for (std::uint64_t seed = 0; seed < 32; ++seed) {
        clinr.SetOutcomeAnalysisEnabled(true);
        const auto exact = clinr.TraceFaultConfiguration(name, faults, noise, decoder, "StabilizerState", seed);
        const auto again = clinr.TraceFaultConfiguration(name, faults, noise, decoder, "StabilizerState", seed);
        EXPECT_EQ(CircuitTrajectoryKey(exact), CircuitTrajectoryKey(again));
        if (!exact.accepted) {
          continue;
        }
        ++accepted;
        ASSERT_GT(pA, 0);
        EXPECT_TRUE(exact.configurationAveraged);
        EXPECT_DOUBLE_EQ(std::ldexp(1.0, -static_cast<int>(exact.acceptanceRank.value())), pA);
        EXPECT_DOUBLE_EQ(exact.expectations.at(NATIVE_DECODER_IDENTIFIER), pAS / pA);
        TrialData saved;
        saved.randomSeed = seed;
        saved.trialWeight = 1;
        saved.SetFaultConfiguration(faults);
        saved.trialExpectation = pAS / pA;
        if (configurationIndex < sampledConfigurationCount) {
          EXPECT_DOUBLE_EQ(
              clinr.ReplayTrial(name, saved, noise, decoder, "StabilizerState")
                  .expectations.at(NATIVE_DECODER_IDENTIFIER),
              saved.trialExpectation);
        } else {
          // Forced diagnostics may inject unsupported operations or use both sides
          // of one application; these are not valid saved sampling records.
          EXPECT_THROW(clinr.ReplayTrial(name, saved, noise, decoder, "StabilizerState"), std::invalid_argument);
        }
      }
      if (pA == 0) {
        EXPECT_EQ(accepted, 0);
      } else {
        EXPECT_GT(accepted, 0);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Timing compares cost and contribution variance, without hardware-sensitive limits.
////////////////////////////////////////////////////////////
TEST(OutcomeAnalysisTest, ReportsCostAndVariance) {
  for (bool analysis : {false, true}) {
    const auto start = std::chrono::steady_clock::now();
    double sum = 0;
    double squares = 0;
    constexpr int shots = 2000;
    for (int i = 0; i < shots; ++i) {
      StabilizerState state(2);
      state.RegisterQubits({{0}, {1}});
      state.ReseedMeasurementRNG(i);
      if (analysis) {
        state.EnableOutcomeAnalysis();
      }
      state.H({0});
      state.CNOT({0, 1});
      state.RZ({0});
      const auto readout = state.MZ({1}).front();
      const double value = (analysis ? TestOutcomeAnalysisPositiveReadout(state, {{1}}) : ((readout > 0) ? 1.0 : 0.0));
      sum += value;
      squares += value * value;
    }
    const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const double variance = squares / shots - (sum / shots) * (sum / shots);
    std::cout << "Outcome analysis=" << analysis << " seconds=" << seconds << " mean=" << sum / shots
              << " variance=" << variance << '\n';
    EXPECT_NEAR(sum / shots, 0.5, SAMPLED_MEAN_TOLERANCE);
    if (analysis) {
      EXPECT_NEAR(variance, 0, ROUNDING_TOLERANCE);
    } else {
      EXPECT_GT(variance, 0.24);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Ideal/copied and noisy/shared readouts replay with both policies on the StabilizerState, StateVector and
/// DensityMatrix backends.
////////////////////////////////////////////////////////////
TEST(OutcomeAnalysisTest, CliNRReadoutPoliciesReplay) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    for (bool noisy : {false, true}) {
      for (bool analysis : {false, true}) {
        SCOPED_TRACE(backend + "/" + std::to_string(noisy) + "/" + std::to_string(analysis));
        CircuitLayout layout = {{{"H", {{0}}}}, {{"S", {{0}}}}};
        if (noisy) {
          layout.insert(layout.begin(), {{"RZ", {{0}}}});
          layout.push_back({{"MZ", {{0}}}});
        }
        const PauliEigenstate initial = {{{0}, {'Z', false}}};
        Noise noise("Unitary(X)[GateLevel]", {0.001, 0.001, 1});
        Encoding encoding("CliNR(2|93712)");
        encoding().Initialize(
            {{"SymbolicReadouts_n1", layout}},
            {{initial,
              {{PauliOperator{}, "First"},
               {PauliOperator{true, {{{0}, 'Z'}}}, "Second"},
               {PauliOperator{false, {{{0}, 'Y'}}}, "Third"}}}},
            noise,
            noisy,
            noisy,
            backend);
        noise.localization().Initialize(encoding, noise);
        noise.localization().UpdateNoiseParameter(0.001, 0);
        noise.localization().ConstructNoiseMap(encoding, noise);
        auto& clinr = dynamic_cast<CliNR&>(encoding());
        clinr.SetOutcomeAnalysisEnabled(analysis);
        Decoding decoder({"Native"});
        for (int shot = 0; shot < 4; ++shot) {
          const auto result = clinr.Run(noise, decoder, backend);
          const auto& trials = result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER);
          ASSERT_EQ(trials.size(), 3U);
          for (const std::string name : {"First", "Second", "Third"}) {
            const auto& saved = trials.at(name).at(0);
            const auto trace = clinr.ReplayTrial(name, saved, noise, decoder, backend);
            EXPECT_TRUE(trace.accepted);
            EXPECT_EQ(trace.configurationAveraged, analysis && backend == "StabilizerState");
            EXPECT_DOUBLE_EQ(trace.expectations.at(NATIVE_DECODER_IDENTIFIER), saved.trialExpectation);
            EXPECT_EQ(saved.GetNumConfigs(), 1U);
            EXPECT_GE(saved.trialExpectation, 0);
            EXPECT_LE(saved.trialExpectation, 1);
          }
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Explicit register snapshots survive later internal measurements and reset events.
////////////////////////////////////////////////////////////
TEST(OutcomeAnalysisTest, MeasurementOccurrencesDoNotAlias) {
  StabilizerState state(1);
  state.RegisterQubits({{0}});
  state.EnableOutcomeAnalysis();
  state.Evolve(CircuitLayout{{{"MZ", {{0}}}}});
  const auto earlier = state.RegisteredSymbolicOutcome(0, {0});
  state.H({0});
  state.MZ({0});
  state.RX({0});
  EXPECT_FALSE(earlier.Pivot());
  EXPECT_FALSE(earlier.constant);
  EXPECT_EQ(state.RegisteredSymbolicOutcome(0, {0}).Pivot(), earlier.Pivot());
  EXPECT_EQ(state.RegisteredSymbolicOutcome(0, {0}).constant, earlier.constant);
  EXPECT_TRUE(state.SymbolicOutcome({0}).Pivot().has_value());
  EXPECT_THROW(state.RegisteredSymbolicOutcome(99, {0}), std::out_of_range);
}

////////////////////////////////////////////////////////////
/// @brief Repeated native targets agree with explicitly enumerated reference states.
////////////////////////////////////////////////////////////
TEST(OutcomeAnalysisTest, RepeatedStabilizerTargets) {
  for (const std::string gate : {"H", "SqrtX", "VY", "RX", "RY", "RZ", "CX", "CY", "XCY", "SWAP"}) {
    const bool pair = (gate == "CX" || gate == "CY" || gate == "XCY" || gate == "SWAP");
    const std::vector<QubitCoordinates> targets =
        (pair ? std::vector<QubitCoordinates>{{0}, {1}, {1}, {0}} : std::vector<QubitCoordinates>{{0}, {1}, {0}});
    const CircuitLayout preparation = {{{"H", {{0}}}}, {{"CX", {{0}, {1}}}}, {{"MZ", {{0}}}}};
    const CircuitLayout body = {{{gate, targets}}};
    StabilizerState analyzed(2);
    analyzed.RegisterQubits({{0}, {1}});
    analyzed.EnableOutcomeAnalysis();
    analyzed.Evolve(preparation);
    analyzed.Evolve(*analyzed.PrepareCircuit(body));
    for (char a : std::string("IXYZ")) {
      for (char b : std::string("IXYZ")) {
        const PauliOperator p{false, {{{0}, a}, {{1}, b}}};
        double expected = 0;
        for (std::int8_t branch : {std::int8_t{1}, std::int8_t{-1}}) {
          StabilizerState reference(2);
          reference.RegisterQubits({{0}, {1}});
          reference.BeginConditionedMeasurements({branch});
          reference.Evolve(preparation);
          reference.EndConditionedMeasurements();
          reference.Evolve(body);
          expected += 0.5 * reference.PeekPauliExpectation(p);
        }
        EXPECT_DOUBLE_EQ(analyzed.ConditionalPauliExpectation(p), expected) << gate << a << b;
      }
    }
  }
}
