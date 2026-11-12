////////////////////////////////////////////////////////////
/// @file test_state_vector.cpp
/// @brief Unit tests for the StateVector simulator backed by the Quantum Exact Simulation Toolkit (QuEST).
///
/// Checks pure-state gates, measurements and noise application through the
/// common simulator interface. Results are compared with known states and
/// probabilities for small registers.
/// Fixed-seed multilayer Clifford sweeps check tableau signs, and Kraus tests cover branch normalization,
/// ensembles, workspace ownership and random streams. Independent asymmetric-channel oracles
/// for both QuEST backends are in test_simulator.cpp.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Random.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/DensityMatrix.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Simulator/StateVector.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <random>
#include <utility>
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
/// @brief Absolute tolerance for Bloch components of the renormalized no-jump amplitude-damping branch.
////////////////////////////////////////////////////////////
constexpr double NO_JUMP_BRANCH_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Permitted deviation of the jump fraction over 1,000 seeded shots from its exact probability.
////////////////////////////////////////////////////////////
constexpr double SAMPLED_JUMP_FRACTION_TOLERANCE = 0.05;

////////////////////////////////////////////////////////////
/// @class StateVectorTest
/// @brief QuEST state-vector fixture with a seeded construction random number generator (RNG).
////////////////////////////////////////////////////////////
class StateVectorTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Random engine used to construct simulator or circuit fixtures.
    ////////////////////////////////////////////////////////////
    std::mt19937 rng{42};
};

////////////////////////////////////////////////////////////
/// @brief Builds a one-cycle Z-basis measurement layout on @p qubit.
///
/// @param qubit Coordinate measured by the generated `MZ` operation.
/// @return Circuit layout containing one measurement cycle.
////////////////////////////////////////////////////////////
static CircuitLayout BuildStateVectorMzMeasurementLayout(const QubitCoordinates& qubit) {
  CircuitLayout measurementLayout;
  measurementLayout.push_back({{"MZ", {qubit}}});
  return measurementLayout;
}

////////////////////////////////////////////////////////////
/// @brief Initializes unitary X measurement noise for the provided one-qubit layout.
///
/// @param noise Noise object initialized against @p encoding and @p measurementLayout.
/// @param encoding Encoding wrapper used to provide circuit/observable context.
/// @param measurementLayout Circuit layout used as the measured test circuit.
////////////////////////////////////////////////////////////
static void InitializeStateVectorMeasurementNoise(
    Noise& noise,
    Encoding& encoding,
    const CircuitLayout& measurementLayout) {
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"MeasuredCircuit", measurementLayout}};
  CircuitConfigurationMap initObs = {{PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "MeasuredCircuit"}}}};
  encoding().Initialize(circuitLayouts, initObs, noise, false, true, "StateVector");
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(1e-1, 0);
  noise.localization().ConstructNoiseMap(encoding, noise);
  noise.localization().UpdateNoiseParameter(1.0, 0);
}

////////////////////////////////////////////////////////////
/// @brief Verifies construction.
////////////////////////////////////////////////////////////
TEST_F(StateVectorTest, Construction) {
  StateVector state(1, rng);
  EXPECT_EQ(state.GetNumQubits(), 1u);
}

////////////////////////////////////////////////////////////
/// @brief State-vector gate tests parameterized by register width.
////////////////////////////////////////////////////////////
class StateVectorNQubitsTest : public StateVectorTest, public ::testing::WithParamInterface<int> {};

////////////////////////////////////////////////////////////
/// @brief Checks signed Bloch components after each dispatched gate and preserves spectator qubits.
////////////////////////////////////////////////////////////
TEST_P(StateVectorNQubitsTest, SingleQubitCliffordDispatchMatchesBlochVector) {
  const std::size_t numQubits = GetParam();
  StateVector state(numQubits, rng);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  const auto ExpectBloch = [&](double x, double y, double z) {
    EXPECT_NEAR(state.PeekPauliExpectation({false, {{{0}, 'X'}}}), x, ROUNDING_TOLERANCE);
    EXPECT_NEAR(state.PeekPauliExpectation({false, {{{0}, 'Y'}}}), y, ROUNDING_TOLERANCE);
    EXPECT_NEAR(state.PeekPauliExpectation({false, {{{0}, 'Z'}}}), z, ROUNDING_TOLERANCE);
  };
  ExpectBloch(0, 0, 1);
  state.ApplyOperation("H", {0}, meas);
  ExpectBloch(1, 0, 0);
  state.ApplyOperation("S", {0}, meas);
  ExpectBloch(0, 1, 0);
  state.ApplyOperation("X", {0}, meas);
  ExpectBloch(0, -1, 0);
  state.ApplyOperation("Z", {0}, meas);
  ExpectBloch(0, 1, 0);
  state.ApplyOperation("St", {0}, meas);
  state.ApplyOperation("H", {0}, meas);
  ExpectBloch(0, 0, 1);
  state.ApplyOperation("MZ", {0}, meas);
  ASSERT_TRUE(meas.contains(0));
  EXPECT_EQ(meas.at(0), 1);
  for (std::uint16_t q = 1; q < numQubits; ++q) {
    EXPECT_NEAR(state.PeekPauliExpectation({false, {{{q}, 'Z'}}}), 1, ROUNDING_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @class StateVectorTwoQubitGateTest
/// @brief State-vector two-qubit gate tests on registers with at least two qubits.
////////////////////////////////////////////////////////////
class StateVectorTwoQubitGateTest : public StateVectorNQubitsTest {};

////////////////////////////////////////////////////////////
/// @brief CNOT creates Bell correlations and CZ reverses their transverse signs.
////////////////////////////////////////////////////////////
TEST_P(StateVectorTwoQubitGateTest, CnotAndCzProduceSignedBellCorrelations) {
  StateVector state(GetParam(), rng);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  state.ApplyOperation("H", {0}, meas);
  state.ApplyOperation("CNOT", {0, 1}, meas);
  const PauliOperator xx{false, {{{0}, 'X'}, {{1}, 'X'}}};
  const PauliOperator yy{false, {{{0}, 'Y'}, {{1}, 'Y'}}};
  const PauliOperator zz{false, {{{0}, 'Z'}, {{1}, 'Z'}}};
  EXPECT_NEAR(state.PeekPauliExpectation(PauliOperator{false, {}}), 1, ROUNDING_TOLERANCE);
  EXPECT_NEAR(state.PeekPauliExpectation(xx), 1, ROUNDING_TOLERANCE);
  EXPECT_NEAR(state.PeekPauliExpectation(yy), -1, ROUNDING_TOLERANCE);
  EXPECT_NEAR(state.PeekPauliExpectation(zz), 1, ROUNDING_TOLERANCE);
  EXPECT_NEAR(state.PeekPauliExpectation({false, {{{0}, 'Z'}}}), 0, ROUNDING_TOLERANCE);
  state.ApplyOperation("CZ", {0, 1}, meas);
  EXPECT_NEAR(state.PeekPauliExpectation(xx), -1, ROUNDING_TOLERANCE);
  EXPECT_NEAR(state.PeekPauliExpectation(yy), 1, ROUNDING_TOLERANCE);
  EXPECT_NEAR(state.PeekPauliExpectation(zz), 1, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Random Clifford evolution reproduces every tableau generator's expected Pauli sign.
////////////////////////////////////////////////////////////
TEST_P(StateVectorNQubitsTest, RandomCliffordEvolveMatchesTableauStabilizers) {
  const int n = GetParam();
  for (const auto& [seed, layers] : {std::pair{73U, 1U}, std::pair{109U, 3U}, std::pair{211U, 5U}}) {
    SCOPED_TRACE("seed=" + std::to_string(seed) + " layers=" + std::to_string(layers));
    CircuitLayout layout;
    for (unsigned layer = 0; layer < layers; ++layer) {
      const auto next = Random::GenerateRandomCliffordUnitaryCircuit(n, 1, seed + layer);
      layout.insert(layout.end(), next.begin(), next.end());
    }
    StateVector state(n, rng);
    StabilizerState reference(n, rng);
    state.Evolve(layout);
    reference.Evolve(layout);
    const auto generators = reference.GetStabilizerGenerators();
    ASSERT_EQ(generators.size(), n);
    for (const auto& generator : generators) {
      EXPECT_NEAR(
          state.PeekPauliExpectation({false, generator.second}),
          generator.first ? -1 : 1,
          ACCUMULATED_ROUNDING_TOLERANCE);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Registers the explicit qubit-count cases for the parameterized simulator tests.
////////////////////////////////////////////////////////////
INSTANTIATE_TEST_SUITE_P(N1Through7, StateVectorNQubitsTest, ::testing::Values(1, 2, 3, 4, 5, 6, 7));

////////////////////////////////////////////////////////////
/// @brief Registers two-qubit gate cases only for supported register widths.
////////////////////////////////////////////////////////////
INSTANTIATE_TEST_SUITE_P(N2Through7, StateVectorTwoQubitGateTest, ::testing::Values(2, 3, 4, 5, 6, 7));

////////////////////////////////////////////////////////////
/// @brief Verifies identity body then mz readout.
////////////////////////////////////////////////////////////
TEST_F(StateVectorTest, IdentityBodyThenMzReadout) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  constexpr std::size_t numQubits = 3;
  std::vector<QubitCoordinates> registerQubits;
  registerQubits.reserve(numQubits);
  for (std::size_t q = 0; q < numQubits; ++q) {
    registerQubits.push_back({static_cast<std::uint16_t>(q)});
  }
  CircuitLayout body;
  body.push_back({{"I", registerQubits}});
  body.push_back({{"I", registerQubits}});
  CircuitLayout observable = ConstructInverseCircuit(body);
  InstructionCycle measurementCycle;
  for (const auto& qubit : registerQubits) {
    measurementCycle["MZ"].push_back(qubit);
  }
  observable.push_back(measurementCycle);

  StateVector state(numQubits, rng);
  state.Evolve(body);
  StateVector copy(state);
  EXPECT_NO_THROW(copy.Evolve(observable));
  const auto& measurementHistory = copy.GetMeasurementRegister();
  ASSERT_FALSE(measurementHistory.empty());
  const auto& outcomes = measurementHistory.rbegin()->second;
  for (const auto& qubit : registerQubits) {
    ASSERT_TRUE(outcomes.contains(qubit));
    EXPECT_EQ(outcomes.at(qubit), 1);
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies Bell state mz outcomes valid.
////////////////////////////////////////////////////////////
TEST_F(StateVectorTest, BellStateMzOutcomesValid) {
  auto ExpectCorrelatedPauliOutcomes = [](const std::vector<std::int8_t>& outcomes) {
    ASSERT_EQ(outcomes.size(), 2u);
    for (const std::int8_t outcome : outcomes) {
      EXPECT_TRUE(outcome == 1 || outcome == -1 || outcome == 2 || outcome == -2);
    }
    const std::int8_t sign0 = ((outcomes[0] < 0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1));
    const std::int8_t sign1 = ((outcomes[1] < 0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1));
    EXPECT_EQ(sign0, sign1);
  };

  StabilizerState stab(2, rng);
  stab.H({0});
  stab.CNOT({0, 1});
  ExpectCorrelatedPauliOutcomes(stab.MZ({0, 1}));

  StateVector sv(2, rng);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  sv.ApplyOperation("H", {0}, meas);
  sv.ApplyOperation("CNOT", {0, 1}, meas);
  sv.ApplyOperation("MZ", {0, 1}, meas);
  ExpectCorrelatedPauliOutcomes(std::vector<std::int8_t>{meas.at(0), meas.at(1)});
}

////////////////////////////////////////////////////////////
/// @brief Verifies conditioned reset reports probabilities and preserves Bell branch.
////////////////////////////////////////////////////////////
TEST_F(StateVectorTest, ConditionedResetReportsProbabilitiesAndPreservesBellBranch) {
  for (const bool measuredOne : {false, true}) {
    StateVector state(2, rng);
    state.H({0});
    state.CNOT({0, 1});

    state.BeginConditionedMeasurements({measuredOne ? std::int8_t{-1} : std::int8_t{1}});
    state.RZ({0});
    const std::vector<std::int8_t> partnerOutcome = state.MZ({1});
    const std::vector<SimulatorBase::MeasurementResult> measurements = state.EndConditionedMeasurements();

    ASSERT_EQ(measurements.size(), 2U);
    EXPECT_EQ(measurements[0].measurementEigenvalue, measuredOne ? -1 : 1);
    EXPECT_DOUBLE_EQ(measurements[0].plusProbability, 0.5);
    EXPECT_DOUBLE_EQ(measurements[0].minusProbability, 0.5);
    ASSERT_TRUE(measurements[0].branchDecisionIndex.has_value());
    EXPECT_TRUE(measurements[0].IsRandom());
    EXPECT_TRUE(measurements[0].resetMeasurement);
    EXPECT_EQ(measurements[0].branchDecisionIndex.value(), 0U);
    EXPECT_FALSE(measurements[1].branchDecisionIndex.has_value());
    EXPECT_FALSE(measurements[1].IsRandom());
    EXPECT_FALSE(measurements[1].resetMeasurement);
    EXPECT_EQ(partnerOutcome.at(0), measuredOne ? -1 : 1);
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies conditioned measurements reject invalid eigenvalues.
////////////////////////////////////////////////////////////
TEST_F(StateVectorTest, ConditionedMeasurementsRejectInvalidEigenvalues) {
  StateVector state(1, rng);
  EXPECT_THROW(state.BeginConditionedMeasurements({std::int8_t{0}}), std::invalid_argument);
  EXPECT_NO_THROW(state.BeginConditionedMeasurements({std::int8_t{-1}, std::int8_t{1}}));
  EXPECT_NO_THROW((void)state.EndConditionedMeasurements());
}

////////////////////////////////////////////////////////////
/// @brief Physical Pauli coordinates resolve through a nonconsecutive, reversed backend mapping.
////////////////////////////////////////////////////////////
TEST_F(StateVectorTest, PeekPauliExpectationUsesBackendQubitIds) {
  StateVector state(2, rng);
  state.RegisterQubits({{27}, {9}});
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  state.ApplyOperation("X", {1}, meas);

  const PauliOperator z0{false, {{{27}, 'Z'}}};
  const PauliOperator z1{false, {{{9}, 'Z'}}};

  EXPECT_NEAR(state.PeekPauliExpectation(z0), 1.0, ROUNDING_TOLERANCE);
  EXPECT_NEAR(state.PeekPauliExpectation(z1), -1.0, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Verifies applies measurement noise before ideal measurement.
////////////////////////////////////////////////////////////
TEST_F(StateVectorTest, AppliesMeasurementNoiseBeforeIdealMeasurement) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  const QubitCoordinates qubit{0};
  const CircuitLayout measurementLayout = BuildStateVectorMzMeasurementLayout(qubit);
  for (const NoisePlacement placement : {NoisePlacement::BEFORE, NoisePlacement::AFTER}) {
    Noise noise("Unitary(X)[CircuitLevel]", {1.0, 1.0, 1}, "ChannelInfidelity(WRST)", placement);
    Encoding encoding("None");
    InitializeStateVectorMeasurementNoise(noise, encoding, measurementLayout);

    StateVector state(1, rng);
    EXPECT_NO_THROW(state.Evolve(measurementLayout, SampledFaultConfiguration{}, noise));
    const auto& measurementHistory = state.GetMeasurementRegister();
    ASSERT_FALSE(measurementHistory.empty());
    const auto& outcomes = measurementHistory.rbegin()->second;
    ASSERT_TRUE(outcomes.contains(qubit));
    EXPECT_EQ(outcomes.at(qubit), -1) << "placement=" << NoisePlacementToString(placement);
  }
}

////////////////////////////////////////////////////////////
/// @brief Kraus ensembles reproduce density-matrix observables on entangled asymmetric targets.
///
/// Fixed seeds and measured standard errors check physical trajectories without requiring
/// individual trajectories to equal the mixed state. Includes both localization placements,
/// multi-qubit Kraus maps, mixtures and direct compositions at average (AVG) and worst-case (WRST) strengths.
////////////////////////////////////////////////////////////
TEST_F(StateVectorTest, KrausEnsemblesMatchDensityMatrix) {
  const CircuitLayout layout = {{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}, {{"X", {{1}}}}};
  const std::vector<PauliOperator> observables = {
      {false, {{{0}, 'Z'}}},
      {false, {{{1}, 'Z'}}},
      {false, {{{0}, 'X'}}},
      {false, {{{0}, 'X'}, {{1}, 'X'}}},
      {false, {{{0}, 'Y'}, {{1}, 'Y'}}},
      {false, {{{0}, 'Z'}, {{1}, 'Z'}}}};
  // Fixed-angle diluted channels have a bounded reachable infidelity.
  for (const auto& [scheme, infidelity] : std::vector<std::pair<std::string, double>>{
           {"AmplitudeDamping", 0.1},
           {"Depolarizing", 0.1},
           {"Mixture(1|AmplitudeDamping|1|Unitary(Z))", 0.1},
           {"ScaledComposition(1|AmplitudeDamping|0.5|Unitary(Z))", 0.1},
           {"NonunitaryWithDilutedUnitaryKraus(2|74012|PI/4)", 0.05},
           {"StochasticStabilizer(2|95070)", 0.1}}) {
    for (const auto placement : {NoisePlacement::BEFORE, NoisePlacement::AFTER}) {
      for (const auto& localization : {"[CircuitLevel(0)]", "[CircuitLevel(1)]"}) {
        for (const auto& metric : {"ChannelInfidelity(AVG)", "ChannelInfidelity(WRST)"}) {
          SCOPED_TRACE(std::string(scheme) + localization + metric + NoisePlacementToString(placement));
          Noise noise(scheme + localization, {infidelity, infidelity, 1}, metric, placement);
          Encoding encoding("None");
          encoding().Initialize(
              {{"KrausEnsemble", layout}},
              {{PauliEigenstate{{{0}, {'Z', true}}, {{1}, {'Z', true}}}, {{observables.front(), "KrausEnsemble"}}}},
              noise,
              false,
              false,
              "StateVector");
          noise.localization().Initialize(encoding, noise);
          noise.localization().UpdateNoiseParameter(infidelity, 0);
          // Also exercise shared experiment initialization before direct evolution.
          ASSERT_NO_THROW(noise.localization().ConstructNoiseMap(encoding, noise));
          DensityMatrix exact(2);
          exact.RegisterQubits({{0}, {1}});
          exact.Evolve(layout, {}, noise);
          std::vector<double> sums(observables.size()), squares(observables.size());
          constexpr int shots = 4000;
          StateVector trajectory(2);
          for (int shot = 0; shot < shots; ++shot) {
            trajectory = StateVector(2);
            trajectory.RegisterQubits({{0}, {1}});
            trajectory.ReseedMeasurementRNG(static_cast<std::uint64_t>(shot));
            trajectory.Evolve(layout, {}, noise);
            for (std::size_t j = 0; j < observables.size(); ++j) {
              const double value = trajectory.PeekPauliExpectation(observables[j]);
              ASSERT_TRUE(std::isfinite(value));
              ASSERT_LE(std::abs(value), 1.0 + 1e-10);
              sums[j] += value;
              squares[j] += value * value;
            }
          }
          for (std::size_t j = 0; j < observables.size(); ++j) {
            const double mean = sums[j] / shots;
            const double variance = std::max(0.0, (squares[j] / shots - mean * mean) / (shots - 1));
            EXPECT_NEAR(mean, exact.PeekPauliExpectation(observables[j]), 6.0 * std::sqrt(variance) + 0.002);
          }
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Zero/full damping and the normalized no-jump branch retain their physical action.
///
/// Full damping faults every location, so that stratum requests all of them.
////////////////////////////////////////////////////////////
TEST_F(StateVectorTest, KrausAmplitudeDampingBranches) {
  const CircuitLayout layout = {{{"I", {{0}}}}};
  for (const double infidelity : {0.0, 0.25, 1.0}) {
    Noise noise("AmplitudeDamping[GateLevel]", {infidelity, infidelity, 1});
    Encoding encoding("None");
    encoding().Initialize(
        {{"DampingBranches", layout}},
        {{PauliEigenstate{{{0}, {'Z', true}}}, {{PauliOperator{false, {{{0}, 'Z'}}}, "DampingBranches"}}}},
        noise,
        false,
        false,
        "StateVector");
    noise.localization().Initialize(encoding, noise);
    const std::size_t faultCount = ((infidelity == 1.0) ? noise.localization().GetFaultLocationCount() : 0);
    noise.localization().UpdateNoiseParameter(infidelity, faultCount);
    noise.localization().ConstructNoiseMap(encoding, noise);
    int jumps = 0;
    for (int shot = 0; shot < 1000; ++shot) {
      StateVector state(1);
      state.RegisterQubits({{0}});
      state.H({0});
      state.ReseedMeasurementRNG(static_cast<std::uint64_t>(shot));
      state.Evolve(layout, {}, noise);
      const double z = state.PeekPauliExpectation({false, {{{0}, 'Z'}}});
      const double x = state.PeekPauliExpectation({false, {{{0}, 'X'}}});
      if (infidelity == 0.0) {
        EXPECT_NEAR(x, 1.0, ACCUMULATED_ROUNDING_TOLERANCE);
        EXPECT_NEAR(z, 0.0, ACCUMULATED_ROUNDING_TOLERANCE);
      } else if (infidelity == 1.0) {
        EXPECT_NEAR(z, 1.0, ACCUMULATED_ROUNDING_TOLERANCE);
      } else if (z > 0.99) {
        ++jumps;
        EXPECT_NEAR(x, 0.0, ACCUMULATED_ROUNDING_TOLERANCE);
      } else {
        // For WRST damping r=1/4, the no-jump branch is proportional to (1,sqrt(3/4)).
        EXPECT_NEAR(z, 1.0 / 7.0, NO_JUMP_BRANCH_TOLERANCE);
        EXPECT_NEAR(x, 4.0 * std::sqrt(3.0) / 7.0, NO_JUMP_BRANCH_TOLERANCE);
      }
    }
    if (infidelity == 0.25) {
      EXPECT_NEAR(jumps / 1000.0, 0.125, SAMPLED_JUMP_FRACTION_TOLERANCE);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Seeded Kraus evolution survives copy, assignment, register growth and all overloads.
////////////////////////////////////////////////////////////
TEST_F(StateVectorTest, KrausWorkspaceAndSeededOverloads) {
  const CircuitLayout layout = {{{"H", {{0}}}}, {{"MZ", {{0}}}}, {{"RX", {{0}}}}};
  CircuitLayout fullLayout = layout;
  fullLayout.insert(fullLayout.end(), layout.begin(), layout.end());
  Noise noise("AmplitudeDamping[GateLevel]", {0.2, 0.2, 1});
  Encoding encoding("None");
  encoding().Initialize(
      {{"KrausCopies", fullLayout}},
      {{PauliEigenstate{{{0}, {'Z', true}}}, {{PauliOperator{false, {{{0}, 'Z'}}}, "KrausCopies"}}}},
      noise,
      false,
      false,
      "StateVector");
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(0.2, 0);
  noise.localization().ConstructNoiseMap(encoding, noise);
  for (std::uint64_t seed = 0; seed < 32; ++seed) {
    StateVector initial(1);
    initial.RegisterQubits({{0}});
    initial.ReseedMeasurementRNG(seed);
    initial.Evolve(layout, {}, noise);
    initial.AddQubits(std::uint64_t{1});
    initial.RegisterQubits({{0}, {1}});
    StateVector copy(initial);
    StateVector assigned(1);
    assigned = initial;
    SimulatorBase::ExecutionRecord record;
    copy.SetExecutionRecord(&record);
    initial.Evolve(layout, {}, noise);
    copy.Evolve(std::vector<CircuitLayout>{layout}, {}, noise);
    assigned.Evolve(*assigned.PrepareCircuit(layout), {}, noise);
    EXPECT_EQ(initial.GetMeasurementRegister(), copy.GetMeasurementRegister());
    EXPECT_EQ(initial.GetMeasurementRegister(), assigned.GetMeasurementRegister());
    EXPECT_NEAR(
        initial.PeekPauliExpectation({false, {{{0}, 'X'}}}),
        assigned.PeekPauliExpectation({false, {{{0}, 'X'}}}),
        ROUNDING_TOLERANCE);
    EXPECT_FALSE(record.operations.empty());
  }
}

////////////////////////////////////////////////////////////
/// @brief The single-operator path does not consume a trajectory random draw.
////////////////////////////////////////////////////////////
TEST_F(StateVectorTest, UnitaryNoisePreservesMeasurementRandomStream) {
  const CircuitLayout layout = {{{"I", {{0}}}}};
  Noise noise("Unitary(Z)[GateLevel]", {0.1, 0.1, 1});
  Encoding encoding("None");
  encoding().Initialize(
      {{"UnitaryStream", layout}},
      {{PauliEigenstate{{{0}, {'Z', true}}}, {{PauliOperator{false, {{{0}, 'Z'}}}, "UnitaryStream"}}}},
      noise,
      false,
      false,
      "StateVector");
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(0.1, 0);
  noise.localization().ConstructNoiseMap(encoding, noise);
  for (std::uint64_t seed = 0; seed < 64; ++seed) {
    StateVector reference(1);
    StateVector noisy(1);
    reference.RegisterQubits({{0}});
    noisy.RegisterQubits({{0}});
    reference.H({0});
    noisy.H({0});
    reference.ReseedMeasurementRNG(seed);
    noisy.ReseedMeasurementRNG(seed);
    noisy.Evolve(layout, {}, noise);
    // A Z rotation changes phase, but not these Born probabilities.
    EXPECT_EQ(reference.MZ({0}), noisy.MZ({0}));
  }
}
