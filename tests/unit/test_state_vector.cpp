////////////////////////////////////////////////////////////
/// @file test_state_vector.cpp
/// @brief Unit tests for the QuEST-backed StateVector simulator.
///
/// Checks pure-state gates, measurements and noise application through the
/// common simulator interface. Results are compared with known states and
/// probabilities for small registers.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Random.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Simulator/StateVector.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <random>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief QuEST state-vector fixture with a seeded construction RNG.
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
  std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> initObs = {
      {PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "MeasuredCircuit"}}}};
  encoding().Initialize(circuitLayouts, initObs, noise, false, true, "StateVector");
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(1e-1, 0);
  noise.localization().ConstructNoiseMap(encoding, noise);
  noise.localization().UpdateNoiseParameter(1.0, 0);
}

////////////////////////////////////////////////////////////
/// @brief Verify construction.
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
/// @brief Check signed Bloch components after each dispatched gate and preserve spectator qubits.
////////////////////////////////////////////////////////////
TEST_P(StateVectorNQubitsTest, SingleQubitCliffordDispatchMatchesBlochVector) {
  const std::size_t numQubits = GetParam();
  StateVector state(numQubits, rng);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  const auto expectBloch = [&](double x, double y, double z) {
    EXPECT_NEAR(state.PeekPauliExpectation({false, {{{0}, 'X'}}}), x, 1e-12);
    EXPECT_NEAR(state.PeekPauliExpectation({false, {{{0}, 'Y'}}}), y, 1e-12);
    EXPECT_NEAR(state.PeekPauliExpectation({false, {{{0}, 'Z'}}}), z, 1e-12);
  };
  expectBloch(0, 0, 1);
  state.ApplyOperation("H", {0}, meas);
  expectBloch(1, 0, 0);
  state.ApplyOperation("S", {0}, meas);
  expectBloch(0, 1, 0);
  state.ApplyOperation("X", {0}, meas);
  expectBloch(0, -1, 0);
  state.ApplyOperation("Z", {0}, meas);
  expectBloch(0, 1, 0);
  state.ApplyOperation("St", {0}, meas);
  state.ApplyOperation("H", {0}, meas);
  expectBloch(0, 0, 1);
  state.ApplyOperation("MZ", {0}, meas);
  ASSERT_TRUE(meas.contains(0));
  EXPECT_EQ(meas.at(0), 1);
  for (std::uint16_t q = 1; q < numQubits; ++q) {
    EXPECT_NEAR(state.PeekPauliExpectation({false, {{{q}, 'Z'}}}), 1, 1e-12);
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
  EXPECT_NEAR(state.PeekPauliExpectation(xx), 1, 1e-12);
  EXPECT_NEAR(state.PeekPauliExpectation(yy), -1, 1e-12);
  EXPECT_NEAR(state.PeekPauliExpectation(zz), 1, 1e-12);
  EXPECT_NEAR(state.PeekPauliExpectation({false, {{{0}, 'Z'}}}), 0, 1e-12);
  state.ApplyOperation("CZ", {0, 1}, meas);
  EXPECT_NEAR(state.PeekPauliExpectation(xx), -1, 1e-12);
  EXPECT_NEAR(state.PeekPauliExpectation(yy), 1, 1e-12);
  EXPECT_NEAR(state.PeekPauliExpectation(zz), 1, 1e-12);
}

////////////////////////////////////////////////////////////
/// @brief Random Clifford evolution reproduces every tableau generator's expected Pauli sign.
////////////////////////////////////////////////////////////
TEST_P(StateVectorNQubitsTest, RandomCliffordEvolveMatchesTableauStabilizers) {
  const int n = GetParam();
  const CircuitLayout layout = Random::GenerateRandomCliffordUnitaryCircuit(n, 1, 73);
  StateVector state(n, rng);
  StabilizerState reference(n, rng);
  state.Evolve(layout);
  reference.Evolve(layout);
  const auto generators = reference.GetStabilizerGenerators();
  ASSERT_EQ(generators.size(), n);
  for (const auto& generator : generators) {
    EXPECT_NEAR(state.PeekPauliExpectation({false, generator.second}), generator.first ? -1 : 1, 1e-10);
  }
}

////////////////////////////////////////////////////////////
/// @brief Register the explicit qubit-count cases for the parameterized simulator tests.
////////////////////////////////////////////////////////////
INSTANTIATE_TEST_SUITE_P(N1Through7, StateVectorNQubitsTest, ::testing::Values(1, 2, 3, 4, 5, 6, 7));

////////////////////////////////////////////////////////////
/// @brief Register two-qubit gate cases only for supported register widths.
////////////////////////////////////////////////////////////
INSTANTIATE_TEST_SUITE_P(N2Through7, StateVectorTwoQubitGateTest, ::testing::Values(2, 3, 4, 5, 6, 7));

////////////////////////////////////////////////////////////
/// @brief Verify identity body then mz readout.
////////////////////////////////////////////////////////////
TEST_F(StateVectorTest, IdentityBodyThenMzReadout) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  constexpr std::size_t numQubits = 3;
  std::vector<QubitCoordinates> registerQubits;
  registerQubits.reserve(numQubits);
  for (std::size_t q = 0; q < numQubits; ++q) {
    registerQubits.push_back({{static_cast<std::uint16_t>(q)}});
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
/// @brief Verify Bell state mz outcomes valid.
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
/// @brief Verify conditioned reset reports probabilities and preserves Bell branch.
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
/// @brief Verify conditioned measurements reject invalid eigenvalues.
////////////////////////////////////////////////////////////
TEST_F(StateVectorTest, ConditionedMeasurementsRejectInvalidEigenvalues) {
  StateVector state(1, rng);
  EXPECT_THROW(state.BeginConditionedMeasurements({std::int8_t{0}}), std::invalid_argument);
  EXPECT_NO_THROW(state.BeginConditionedMeasurements({std::int8_t{-1}, std::int8_t{1}}));
  EXPECT_NO_THROW((void)state.EndConditionedMeasurements());
}

////////////////////////////////////////////////////////////
/// @brief Verify Bell state peek Pauli expectations.
////////////////////////////////////////////////////////////
TEST_F(StateVectorTest, BellStatePeekPauliExpectations) {
  StateVector state(2, rng);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  state.ApplyOperation("H", {0}, meas);
  state.ApplyOperation("CNOT", {0, 1}, meas);

  const PauliOperator identity{false, {}};
  const PauliOperator xx{false, {{{0}, 'X'}, {{1}, 'X'}}};
  const PauliOperator yy{false, {{{0}, 'Y'}, {{1}, 'Y'}}};
  const PauliOperator zz{false, {{{0}, 'Z'}, {{1}, 'Z'}}};
  const PauliOperator z0{false, {{{0}, 'Z'}}};

  EXPECT_NEAR(state.PeekPauliExpectation(identity), 1.0, 1e-12);
  EXPECT_NEAR(state.PeekPauliExpectation(xx), 1.0, 1e-12);
  EXPECT_NEAR(state.PeekPauliExpectation(yy), -1.0, 1e-12);
  EXPECT_NEAR(state.PeekPauliExpectation(zz), 1.0, 1e-12);
  EXPECT_NEAR(state.PeekPauliExpectation(z0), 0.0, 1e-12);
}

////////////////////////////////////////////////////////////
/// @brief Verify peek Pauli expectation uses backend qubit ids.
////////////////////////////////////////////////////////////
TEST_F(StateVectorTest, PeekPauliExpectationUsesBackendQubitIds) {
  StateVector state(2, rng);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  state.ApplyOperation("X", {1}, meas);

  const PauliOperator z0{false, {{{0}, 'Z'}}};
  const PauliOperator z1{false, {{{1}, 'Z'}}};

  EXPECT_NEAR(state.PeekPauliExpectation(z0), 1.0, 1e-12);
  EXPECT_NEAR(state.PeekPauliExpectation(z1), -1.0, 1e-12);
}

////////////////////////////////////////////////////////////
/// @brief Verify applies measurement noise before ideal measurement.
////////////////////////////////////////////////////////////
TEST_F(StateVectorTest, AppliesMeasurementNoiseBeforeIdealMeasurement) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  const QubitCoordinates qubit{{0}};
  const CircuitLayout measurementLayout = BuildStateVectorMzMeasurementLayout(qubit);
  for (const NoisePlacement placement : {NoisePlacement::before, NoisePlacement::after}) {
    Noise noise("Unitary(X)[CircuitLevel]", {1.0, 1.0, 1}, "ChannelInfidelity(WRST)", placement);
    Encoding encoding("None", "StateVector");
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
