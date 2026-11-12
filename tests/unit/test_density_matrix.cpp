////////////////////////////////////////////////////////////
/// @file test_density_matrix.cpp
/// @brief Unit tests for the DensityMatrix simulator backed by the Quantum Exact Simulation Toolkit (QuEST).
///
/// Parametrized gate and inverse-readout sweeps cover one through three qubits.
/// Additional cases check Bell correlations, conditioned resets, and measurement-noise placement.
/// Fixed-seed multilayer Clifford sweeps check tableau signs; a separate case checks a nonconsecutive backend
/// qubit mapping.
/// Independent asymmetric-channel and native-gate oracles are shared in test_simulator.cpp.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Random.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/DensityMatrix.hpp>
#include <Simulation/Simulator/SimulatorBase.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Simulator/StateVector.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <cstdint>
#include <gtest/gtest.h>
#include <quest.h>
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
/// @class DensityMatrixTest
/// @brief QuEST density-matrix fixture with a seeded random engine.
////////////////////////////////////////////////////////////
class DensityMatrixTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Random engine used to construct simulator or circuit fixtures.
    ////////////////////////////////////////////////////////////
    std::mt19937 rng{42};
};

////////////////////////////////////////////////////////////
/// @brief Builds consecutive register coordinates without constructing a quantum state.
///
/// @param numQubits Number of consecutive qubit coordinates to build.
/// @return Vector containing coordinates `{0}` through `{numQubits - 1}`.
////////////////////////////////////////////////////////////
static std::vector<QubitCoordinates> BuildLineRegister(const std::size_t numQubits) {
  std::vector<QubitCoordinates> registerQubits;
  registerQubits.reserve(numQubits);
  for (std::size_t q = 0; q < numQubits; ++q) {
    registerQubits.push_back({{static_cast<std::uint16_t>(q)}});
  }
  return registerQubits;
}

////////////////////////////////////////////////////////////
/// @brief Inverse of @p body followed by register-wide @c MZ.
///
/// @param body Circuit body whose inverse is prepended before measurement.
/// @param registerQubits Qubits measured by the appended `MZ` cycle.
/// @return Circuit layout containing `ConstructInverseCircuit(body)` and final Z readout.
////////////////////////////////////////////////////////////
static CircuitLayout BuildInverseBodyWithMzReadout(
    const CircuitLayout& body,
    const std::vector<QubitCoordinates>& registerQubits) {
  CircuitLayout observable = ConstructInverseCircuit(body);
  InstructionCycle measurementCycle;
  for (const auto& qubit : registerQubits) {
    measurementCycle["MZ"].push_back(qubit);
  }
  observable.push_back(measurementCycle);
  return observable;
}

////////////////////////////////////////////////////////////
/// @brief Expects the latest measurement cycle to record @f$+1@f$ on every listed qubit.
///
/// @param simulator Simulator whose latest measurement register entry is checked.
/// @param registerQubits Qubits expected to have `+1` Z-basis outcomes.
////////////////////////////////////////////////////////////
static void ExpectRegisterWideMzPlusOne(
    const SimulatorBase& simulator,
    const std::vector<QubitCoordinates>& registerQubits) {
  const auto& measurementHistory = simulator.GetMeasurementRegister();
  ASSERT_FALSE(measurementHistory.empty());
  const auto& outcomes = measurementHistory.rbegin()->second;
  for (const auto& qubit : registerQubits) {
    ASSERT_TRUE(outcomes.contains(qubit));
    EXPECT_EQ(outcomes.at(qubit), 1);
  }
}

////////////////////////////////////////////////////////////
/// @brief Evolves @p body, copies, applies inverse+@c MZ, and checks @f$+1@f$ readout.
///
/// @param state Density-matrix simulator evolved by @p body before copying.
/// @param body Clifford body applied before inverse readout.
/// @param registerQubits Register measured after inverse evolution.
////////////////////////////////////////////////////////////
static void RunBodyCopyInverseMzReadout(
    DensityMatrix& state,
    const CircuitLayout& body,
    const std::vector<QubitCoordinates>& registerQubits) {
  const CircuitLayout observable = BuildInverseBodyWithMzReadout(body, registerQubits);
  state.Evolve(body);
  DensityMatrix copy(state);
  EXPECT_NO_THROW(copy.Evolve(observable));
  ExpectRegisterWideMzPlusOne(copy, registerQubits);
}

////////////////////////////////////////////////////////////
/// @brief Builds a one-cycle Z-basis measurement layout on @p qubit.
///
/// @param qubit Coordinate measured by the generated `MZ` operation.
/// @return Circuit layout containing one measurement cycle.
////////////////////////////////////////////////////////////
static CircuitLayout BuildDensityMatrixMzMeasurementLayout(const QubitCoordinates& qubit) {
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
static void InitializeDensityMatrixMeasurementNoise(
    Noise& noise,
    Encoding& encoding,
    const CircuitLayout& measurementLayout) {
  std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{"MeasuredCircuit", measurementLayout}};
  CircuitConfigurationMap initObs = {{PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "MeasuredCircuit"}}}};
  encoding().Initialize(circuitLayouts, initObs, noise, false, true, "DensityMatrix");
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(1e-1, 0);
  noise.localization().ConstructNoiseMap(encoding, noise);
  noise.localization().UpdateNoiseParameter(1.0, 0);
}

////////////////////////////////////////////////////////////
/// @brief Hand-built Clifford body: @c H, optional @c CNOT, optional @c S.
///
/// @param registerQubits Register coordinates used by the generated gates.
/// @return Circuit body containing a small deterministic Clifford sequence.
////////////////////////////////////////////////////////////
static CircuitLayout BuildManualCliffordBody(const std::vector<QubitCoordinates>& registerQubits) {
  CircuitLayout body;
  body.push_back({{"H", {registerQubits.front()}}});
  if (registerQubits.size() >= 2) {
    body.push_back({{"CNOT", {registerQubits[0], registerQubits[1]}}});
  }
  if (registerQubits.size() >= 3) {
    body.push_back({{"S", {registerQubits[2]}}});
  }
  return body;
}

////////////////////////////////////////////////////////////
/// @brief Verifies construction.
////////////////////////////////////////////////////////////
TEST_F(DensityMatrixTest, Construction) {
  DensityMatrix state(1, rng);
  EXPECT_EQ(state.GetNumQubits(), 1u);
}

////////////////////////////////////////////////////////////
/// @brief Verifies identity body then mz readout.
////////////////////////////////////////////////////////////
TEST_F(DensityMatrixTest, IdentityBodyThenMzReadout) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  constexpr std::size_t numQubits = 3;
  const auto registerQubits = BuildLineRegister(numQubits);
  CircuitLayout body;
  body.push_back({{"I", registerQubits}});
  body.push_back({{"I", registerQubits}});

  DensityMatrix dm(numQubits, rng);
  RunBodyCopyInverseMzReadout(dm, body, registerQubits);
}

////////////////////////////////////////////////////////////
/// @brief Verifies manual Clifford body then mz readout.
////////////////////////////////////////////////////////////
TEST_F(DensityMatrixTest, ManualCliffordBodyThenMzReadout) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  constexpr std::size_t numQubits = 3;
  const auto registerQubits = BuildLineRegister(numQubits);
  const CircuitLayout body = BuildManualCliffordBody(registerQubits);

  DensityMatrix dm(numQubits, rng);
  RunBodyCopyInverseMzReadout(dm, body, registerQubits);
}

////////////////////////////////////////////////////////////
/// @brief Verifies Clifford unitary body then mz readout.
////////////////////////////////////////////////////////////
TEST_F(DensityMatrixTest, CliffordUnitaryBodyThenMzReadout) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  constexpr std::size_t numQubits = 3;
  const CircuitLayout body = Random::GenerateRandomCliffordUnitaryCircuit(numQubits, 1, 73);
  const auto registerQubits = BuildLineRegister(numQubits);

  DensityMatrix dm(numQubits, rng);
  RunBodyCopyInverseMzReadout(dm, body, registerQubits);
}

////////////////////////////////////////////////////////////
/// @brief Verifies Clifford mz readout matches state vector.
////////////////////////////////////////////////////////////
TEST_F(DensityMatrixTest, CliffordMzReadoutMatchesStateVector) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  constexpr std::size_t numQubits = 2;
  const CircuitLayout body = Random::GenerateRandomCliffordUnitaryCircuit(numQubits, 1, 73);
  const auto registerQubits = BuildLineRegister(numQubits);
  const CircuitLayout observable = BuildInverseBodyWithMzReadout(body, registerQubits);

  StateVector sv(numQubits, rng);
  DensityMatrix dm(numQubits, rng);
  sv.Evolve(body);
  dm.Evolve(body);
  StateVector svCopy(sv);
  DensityMatrix dmCopy(dm);
  svCopy.Evolve(observable);
  dmCopy.Evolve(observable);

  const auto& svOutcomes = svCopy.GetMeasurementRegister().rbegin()->second;
  const auto& dmOutcomes = dmCopy.GetMeasurementRegister().rbegin()->second;
  for (const auto& qubit : registerQubits) {
    ASSERT_TRUE(svOutcomes.contains(qubit));
    ASSERT_TRUE(dmOutcomes.contains(qubit));
    EXPECT_EQ(dmOutcomes.at(qubit), svOutcomes.at(qubit));
    EXPECT_EQ(svOutcomes.at(qubit), 1);
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies Bell state mz outcomes valid.
////////////////////////////////////////////////////////////
TEST_F(DensityMatrixTest, BellStateMzOutcomesValid) {
  auto ExpectCorrelatedPauliOutcomes = [](const std::vector<std::int8_t>& outcomes) {
    ASSERT_EQ(outcomes.size(), 2u);
    for (const std::int8_t outcome : outcomes) {
      EXPECT_TRUE(outcome == 1 || outcome == -1 || outcome == 2 || outcome == -2);
    }
    const std::int8_t sign0 = ((outcomes[0] < 0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1));
    const std::int8_t sign1 = ((outcomes[1] < 0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1));
    EXPECT_EQ(sign0, sign1);
  };

  DensityMatrix dm(2, rng);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  dm.ApplyOperation("H", {0}, meas);
  dm.ApplyOperation("CNOT", {0, 1}, meas);
  dm.ApplyOperation("MZ", {0, 1}, meas);
  ExpectCorrelatedPauliOutcomes(std::vector<std::int8_t>{meas.at(0), meas.at(1)});
}

////////////////////////////////////////////////////////////
/// @brief Physical Pauli coordinates resolve through a nonconsecutive, reversed backend mapping.
////////////////////////////////////////////////////////////
TEST_F(DensityMatrixTest, PeekPauliExpectationUsesBackendQubitIds) {
  DensityMatrix dm(2, rng);
  dm.RegisterQubits({{27}, {9}});
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  dm.ApplyOperation("X", {1}, meas);

  const PauliOperator z0{false, {{{27}, 'Z'}}};
  const PauliOperator z1{false, {{{9}, 'Z'}}};

  EXPECT_NEAR(dm.PeekPauliExpectation(z0), 1.0, ROUNDING_TOLERANCE);
  EXPECT_NEAR(dm.PeekPauliExpectation(z1), -1.0, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief MZ through ApplyOperation fills the caller's outcome map, and an MZ instruction cycle records its outcome in
/// the measurement register.
////////////////////////////////////////////////////////////
TEST_F(DensityMatrixTest, MzDispatchAndInstructionCycleRecordOutcomes) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  DensityMatrix dm(1, rng);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  dm.ApplyOperation("H", {0}, meas);
  dm.ApplyOperation("MZ", {0}, meas);
  ASSERT_EQ(meas.size(), 1u);
  EXPECT_TRUE(meas.at(0) == 1 || meas.at(0) == -1 || meas.at(0) == 2 || meas.at(0) == -2);

  const QubitCoordinates coord{{0}};
  dm.AddQubits({coord});
  InstructionCycle cycle;
  cycle["MZ"].push_back(coord);
  dm.ApplyInstructionCycle(cycle);
  const auto& history = dm.GetMeasurementRegister();
  ASSERT_FALSE(history.empty());
  const auto& outcomes = history.rbegin()->second;
  ASSERT_TRUE(outcomes.contains(coord));
  EXPECT_TRUE(outcomes.at(coord) == 1 || outcomes.at(coord) == -1);
}

////////////////////////////////////////////////////////////
/// @brief Verifies conditioned reset reports probabilities and preserves Bell branch.
////////////////////////////////////////////////////////////
TEST_F(DensityMatrixTest, ConditionedResetReportsProbabilitiesAndPreservesBellBranch) {
  for (const bool measuredOne : {false, true}) {
    DensityMatrix state(2, rng);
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
    EXPECT_TRUE(measurements[0].resetMeasurement);
    EXPECT_EQ(measurements[0].branchDecisionIndex.value(), 0U);
    EXPECT_FALSE(measurements[1].branchDecisionIndex.has_value());
    EXPECT_FALSE(measurements[1].resetMeasurement);
    EXPECT_EQ(partnerOutcome.at(0), measuredOne ? -1 : 1);
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies applies measurement noise before ideal measurement.
////////////////////////////////////////////////////////////
TEST_F(DensityMatrixTest, AppliesMeasurementNoiseBeforeIdealMeasurement) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  const QubitCoordinates qubit{{0}};
  const CircuitLayout measurementLayout = BuildDensityMatrixMzMeasurementLayout(qubit);
  for (const NoisePlacement placement : {NoisePlacement::BEFORE, NoisePlacement::AFTER}) {
    Noise noise("Unitary(X)[CircuitLevel]", {1.0, 1.0, 1}, "ChannelInfidelity(WRST)", placement);
    Encoding encoding("None");
    InitializeDensityMatrixMeasurementNoise(noise, encoding, measurementLayout);

    DensityMatrix state(1, rng);
    EXPECT_NO_THROW(state.Evolve(measurementLayout, SampledFaultConfiguration{}, noise));
    const auto& measurementHistory = state.GetMeasurementRegister();
    ASSERT_FALSE(measurementHistory.empty());
    const auto& outcomes = measurementHistory.rbegin()->second;
    ASSERT_TRUE(outcomes.contains(qubit));
    EXPECT_EQ(outcomes.at(qubit), -1) << "placement=" << NoisePlacementToString(placement);
  }
}

////////////////////////////////////////////////////////////
/// @brief Density-matrix gate tests parameterized by register width.
////////////////////////////////////////////////////////////
class DensityMatrixNQubitsTest : public DensityMatrixTest, public ::testing::WithParamInterface<int> {};

////////////////////////////////////////////////////////////
/// @brief Checks signed Bloch components after each dispatched gate and preserves spectator qubits.
////////////////////////////////////////////////////////////
TEST_P(DensityMatrixNQubitsTest, SingleQubitCliffordDispatchMatchesBlochVector) {
  const std::size_t numQubits = GetParam();
  DensityMatrix dm(numQubits, rng);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  const auto ExpectBloch = [&](double x, double y, double z) {
    EXPECT_NEAR(dm.PeekPauliExpectation({false, {{{0}, 'X'}}}), x, ROUNDING_TOLERANCE);
    EXPECT_NEAR(dm.PeekPauliExpectation({false, {{{0}, 'Y'}}}), y, ROUNDING_TOLERANCE);
    EXPECT_NEAR(dm.PeekPauliExpectation({false, {{{0}, 'Z'}}}), z, ROUNDING_TOLERANCE);
  };
  ExpectBloch(0, 0, 1);
  dm.ApplyOperation("H", {0}, meas);
  ExpectBloch(1, 0, 0);
  dm.ApplyOperation("S", {0}, meas);
  ExpectBloch(0, 1, 0);
  dm.ApplyOperation("X", {0}, meas);
  ExpectBloch(0, -1, 0);
  dm.ApplyOperation("Z", {0}, meas);
  ExpectBloch(0, 1, 0);
  dm.ApplyOperation("St", {0}, meas);
  dm.ApplyOperation("H", {0}, meas);
  ExpectBloch(0, 0, 1);
  dm.ApplyOperation("MZ", {0}, meas);
  ASSERT_TRUE(meas.contains(0));
  EXPECT_EQ(meas.at(0), 1);
  for (std::uint16_t q = 1; q < numQubits; ++q) {
    EXPECT_NEAR(dm.PeekPauliExpectation({false, {{{q}, 'Z'}}}), 1, ROUNDING_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @class DensityMatrixTwoQubitGateTest
/// @brief Density-matrix two-qubit gate tests on registers with at least two qubits.
////////////////////////////////////////////////////////////
class DensityMatrixTwoQubitGateTest : public DensityMatrixNQubitsTest {};

////////////////////////////////////////////////////////////
/// @brief CNOT creates Bell correlations and CZ reverses their transverse signs.
////////////////////////////////////////////////////////////
TEST_P(DensityMatrixTwoQubitGateTest, CnotAndCzProduceSignedBellCorrelations) {
  DensityMatrix dm(GetParam(), rng);
  std::unordered_map<std::uint64_t, std::int8_t> meas;
  dm.ApplyOperation("H", {0}, meas);
  dm.ApplyOperation("CNOT", {0, 1}, meas);
  const PauliOperator xx{false, {{{0}, 'X'}, {{1}, 'X'}}};
  const PauliOperator yy{false, {{{0}, 'Y'}, {{1}, 'Y'}}};
  const PauliOperator zz{false, {{{0}, 'Z'}, {{1}, 'Z'}}};
  EXPECT_NEAR(dm.PeekPauliExpectation(PauliOperator{false, {}}), 1, ROUNDING_TOLERANCE);
  EXPECT_NEAR(dm.PeekPauliExpectation(xx), 1, ROUNDING_TOLERANCE);
  EXPECT_NEAR(dm.PeekPauliExpectation(yy), -1, ROUNDING_TOLERANCE);
  EXPECT_NEAR(dm.PeekPauliExpectation(zz), 1, ROUNDING_TOLERANCE);
  EXPECT_NEAR(dm.PeekPauliExpectation({false, {{{0}, 'Z'}}}), 0, ROUNDING_TOLERANCE);
  dm.ApplyOperation("CZ", {0, 1}, meas);
  EXPECT_NEAR(dm.PeekPauliExpectation(xx), -1, ROUNDING_TOLERANCE);
  EXPECT_NEAR(dm.PeekPauliExpectation(yy), 1, ROUNDING_TOLERANCE);
  EXPECT_NEAR(dm.PeekPauliExpectation(zz), 1, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Random Clifford evolution reproduces every tableau generator's expected Pauli sign.
////////////////////////////////////////////////////////////
TEST_P(DensityMatrixNQubitsTest, RandomCliffordEvolveMatchesTableauStabilizers) {
  const int n = GetParam();
  for (const auto& [seed, layers] : {std::pair{73U, 1U}, std::pair{109U, 3U}, std::pair{211U, 5U}}) {
    SCOPED_TRACE("seed=" + std::to_string(seed) + " layers=" + std::to_string(layers));
    CircuitLayout layout;
    for (unsigned layer = 0; layer < layers; ++layer) {
      const auto next = Random::GenerateRandomCliffordUnitaryCircuit(n, 1, seed + layer);
      layout.insert(layout.end(), next.begin(), next.end());
    }
    DensityMatrix dm(n, rng);
    StabilizerState reference(n, rng);
    dm.Evolve(layout);
    reference.Evolve(layout);
    const auto generators = reference.GetStabilizerGenerators();
    ASSERT_EQ(generators.size(), n);
    for (const auto& generator : generators) {
      EXPECT_NEAR(
          dm.PeekPauliExpectation({false, generator.second}), generator.first ? -1 : 1, ACCUMULATED_ROUNDING_TOLERANCE);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies manual Clifford Body Then Mz Readout.
////////////////////////////////////////////////////////////
TEST_P(DensityMatrixNQubitsTest, ManualCliffordBodyThenMzReadout) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  const std::size_t numQubits = GetParam();
  const auto registerQubits = BuildLineRegister(numQubits);
  const CircuitLayout body = BuildManualCliffordBody(registerQubits);

  DensityMatrix dm(numQubits, rng);
  RunBodyCopyInverseMzReadout(dm, body, registerQubits);
}

////////////////////////////////////////////////////////////
/// @brief Verifies Clifford body then mz readout.
////////////////////////////////////////////////////////////
TEST_P(DensityMatrixNQubitsTest, CliffordBodyThenMzReadout) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  const std::size_t numQubits = GetParam();
  const CircuitLayout body = Random::GenerateRandomCliffordUnitaryCircuit(numQubits, 1, 73);
  const auto registerQubits = BuildLineRegister(numQubits);

  DensityMatrix dm(numQubits, rng);
  RunBodyCopyInverseMzReadout(dm, body, registerQubits);
}

////////////////////////////////////////////////////////////
/// @brief Registers the explicit qubit-count cases for the parameterized simulator tests.
////////////////////////////////////////////////////////////
INSTANTIATE_TEST_SUITE_P(N1Through3, DensityMatrixNQubitsTest, ::testing::Values(1, 2, 3));

////////////////////////////////////////////////////////////
/// @brief Registers two-qubit gate cases only for supported register widths.
////////////////////////////////////////////////////////////
INSTANTIATE_TEST_SUITE_P(N2Through3, DensityMatrixTwoQubitGateTest, ::testing::Values(2, 3));
