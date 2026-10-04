////////////////////////////////////////////////////////////
/// @file test_stabilizer_state.cpp
/// @brief Unit tests for the StabilizerState class in FaultSim
///
/// Covers construction, representative single- and two-qubit Clifford operations,
/// measurements, stabilizer queries, and integration with statistics helpers.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Numerics/Statistics.hpp>
#include <stabilizer_test_helpers.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <vector>

StabilizerTestCoordinateState::StabilizerTestCoordinateState(const StabilizerState& source) : StabilizerState(source) {
  qubitCoordinateToID.clear();
  qubitIDToCoordinate.clear();
  for (std::uint64_t index = 0; index < GetNumQubits(); ++index) {
    const QubitCoordinates coordinate{CheckedIntegerCast<std::uint16_t>(index, "Test overlap qubit index")};
    qubitCoordinateToID.emplace(coordinate, index);
    qubitIDToCoordinate.emplace(index, coordinate);
  }
}

double GetStabilizerTestOverlap(const StabilizerState& first, const StabilizerState& second) {
  if (first.GetNumQubits() != second.GetNumQubits()) return 0.0;
  StabilizerTestCoordinateState projected(first), reference(second);
  double probability = 1.0;
  for (const auto& generator : reference.GetStabilizerGenerators()) {
    if (generator.second.empty()) continue;
    CircuitLayout basis;
    const auto pivot = generator.second.begin()->first;
    for (const auto& [qubit, axis] : generator.second) {
      if (axis == 'Y') basis.push_back({{"St", {qubit}}});
      if (axis != 'Z') basis.push_back({{"H", {qubit}}});
    }
    for (const auto& [qubit, axis] : generator.second) {
      (void)axis;
      if (qubit != pivot) basis.push_back({{"CNOT", {qubit, pivot}}});
    }
    projected.Evolve(basis);
    projected.BeginPostselectedMeasurements({{pivot, static_cast<std::int8_t>(generator.first ? -1 : 1)}});
    projected.Evolve({{{"MZ", {pivot}}}});
    probability *= projected.EndPostselectedMeasurements();
    if (probability == 0.0) return 0.0;
    projected.Evolve(ConstructInverseCircuit(basis));
  }
  return std::sqrt(probability);
}

////////////////////////////////////////////////////////////
/// @brief Test-only overlap resolves entangled, orthogonal and phase-sensitive reference states.
////////////////////////////////////////////////////////////
TEST(StabilizerStateOverlapTest, ExactTestOverlapUsesJointProjectors) {
  StabilizerState zero(2), bell(2), opposite(2);
  bell.H({0});
  bell.CNOT({0, 1});
  opposite.X({0});
  EXPECT_NEAR(GetStabilizerTestOverlap(zero, bell), std::sqrt(0.5), 1e-12);
  EXPECT_NEAR(GetStabilizerTestOverlap(bell, zero), std::sqrt(0.5), 1e-12);
  EXPECT_DOUBLE_EQ(GetStabilizerTestOverlap(bell, bell), 1.0);
  EXPECT_DOUBLE_EQ(GetStabilizerTestOverlap(bell, opposite), 0.0);
  StabilizerState yPlus(1), yMinus(1);
  yPlus.H({0});
  yPlus.S({0});
  yMinus.H({0});
  yMinus.St({0});
  EXPECT_DOUBLE_EQ(GetStabilizerTestOverlap(yPlus, yMinus), 0.0);
}

////////////////////////////////////////////////////////////
/// @brief Member-function pointer used to compare batched and sequential gate application.
////////////////////////////////////////////////////////////
using TestStabilizerStateBatchedGate = void (StabilizerState::*)(const std::vector<std::uint64_t>&);

////////////////////////////////////////////////////////////
/// @brief Prepares two entangled pairs with additional S and H gates for gate comparisons.
///
/// @return Four-qubit stabilizer state used by the batching tests.
////////////////////////////////////////////////////////////
static StabilizerState TestStabilizerStatePrepareBatchGateState() {
  StabilizerState state(4, std::mt19937(42));
  state.H({0, 2});
  state.CNOT({0, 1, 2, 3});
  state.S({1});
  state.H({3});
  return state;
}

////////////////////////////////////////////////////////////
/// @brief Prepares two Bell pairs whose reset-basis outcomes match partner Z outcomes.
///
/// @param state Four-qubit state to prepare.
/// @param basis Reset basis, X, Y, or Z.
////////////////////////////////////////////////////////////
static void TestStabilizerStatePrepareResetBellPairs(StabilizerState& state, char basis) {
  state.H({0, 2});
  state.CNOT({0, 1, 2, 3});
  if (basis != 'Z')
    state.H({0, 2});
  if (basis == 'Y')
    state.S({0, 2});
}

////////////////////////////////////////////////////////////
/// @brief Batched single-qubit Cliffords match sequential application, including repeated targets.
////////////////////////////////////////////////////////////
TEST(StabilizerStateBatchTest, SingleQubitCliffordsMatchSequentialTargets) {
  const std::vector<TestStabilizerStateBatchedGate> gates = {
      &StabilizerState::H,   &StabilizerState::S,   &StabilizerState::X,     &StabilizerState::Y,
      &StabilizerState::Z,   &StabilizerState::St,  &StabilizerState::SqrtX, &StabilizerState::SqrtXt,
      &StabilizerState::V,   &StabilizerState::W,   &StabilizerState::VX,    &StabilizerState::VY,
      &StabilizerState::VZ,  &StabilizerState::WX,  &StabilizerState::WY,    &StabilizerState::WZ,
      &StabilizerState::HX,  &StabilizerState::HY,  &StabilizerState::HZ,    &StabilizerState::HV,
      &StabilizerState::HVX, &StabilizerState::HVY, &StabilizerState::HVZ,   &StabilizerState::HW,
      &StabilizerState::HWX, &StabilizerState::HWY, &StabilizerState::HWZ};
  const std::vector<std::vector<std::uint64_t>> lists = {{}, {1}, {0, 1, 2, 3}, {3, 0, 2}, {0, 0, 1, 1, 1, 1}};
  for (std::size_t index = 0; index < gates.size(); ++index) {
    SCOPED_TRACE(index);
    for (const auto& targets : lists) {
      auto batched = TestStabilizerStatePrepareBatchGateState();
      auto sequential = batched;
      (batched.*gates[index])(targets);
      for (auto target : targets)
        (sequential.*gates[index])({target});
      EXPECT_DOUBLE_EQ(GetStabilizerTestOverlap(batched, sequential), 1.0);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Batched pair gates preserve disjoint, overlapping, reversed, and repeated pair order.
////////////////////////////////////////////////////////////
TEST(StabilizerStateBatchTest, TwoQubitGatesMatchSequentialPairs) {
  const std::vector<TestStabilizerStateBatchedGate> gates = {
      &StabilizerState::CNOT,
      &StabilizerState::CZ,
      &StabilizerState::CY,
      &StabilizerState::XCY,
      &StabilizerState::SWAP};
  const std::vector<std::vector<std::uint64_t>> lists = {
      {}, {0, 1}, {0, 1, 2, 3}, {0, 1, 1, 2}, {2, 1, 1, 0}, {0, 1, 0, 1}};
  for (std::size_t index = 0; index < gates.size(); ++index) {
    SCOPED_TRACE(index);
    for (const auto& targets : lists) {
      auto batched = TestStabilizerStatePrepareBatchGateState();
      auto sequential = batched;
      (batched.*gates[index])(targets);
      for (std::size_t i = 0; i < targets.size(); i += 2) {
        (sequential.*gates[index])({targets[i], targets[i + 1]});
      }
      EXPECT_DOUBLE_EQ(GetStabilizerTestOverlap(batched, sequential), 1.0);
    }
  }
  StabilizerState forward(3), reversed(3);
  forward.X({0});
  reversed.X({0});
  forward.CNOT({0, 1, 1, 2});
  reversed.CNOT({1, 2, 0, 1});
  EXPECT_DOUBLE_EQ(GetStabilizerTestOverlap(forward, reversed), 0.0);
}

////////////////////////////////////////////////////////////
/// @brief Invalid lengths and index conversions fail before a batched instruction executes.
////////////////////////////////////////////////////////////
TEST(StabilizerStateBatchTest, InvalidTargetsDoNotPartiallyExecute) {
  const auto invalid = std::numeric_limits<std::uint64_t>::max();
  auto state = TestStabilizerStatePrepareBatchGateState();
  const auto original = state;
  EXPECT_THROW(state.H({0, invalid}), std::overflow_error);
  EXPECT_DOUBLE_EQ(GetStabilizerTestOverlap(state, original), 1.0);
  EXPECT_THROW(state.CNOT({0, 1, 2}), std::invalid_argument);
  EXPECT_DOUBLE_EQ(GetStabilizerTestOverlap(state, original), 1.0);
  EXPECT_THROW(state.CNOT({0, 1, 2, invalid}), std::overflow_error);
  EXPECT_DOUBLE_EQ(GetStabilizerTestOverlap(state, original), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Unconditioned resets preserve partner distributions and produce positive basis eigenstates.
////////////////////////////////////////////////////////////
TEST(StabilizerStateBatchTest, ResetBatchesPreserveBellPartnerDistributions) {
  const std::array<TestStabilizerStateBatchedGate, 3> resets = {
      &StabilizerState::RZ, &StabilizerState::RX, &StabilizerState::RY};
  const std::array<char, 3> bases = {'Z', 'X', 'Y'};
  const std::vector<std::vector<std::uint64_t>> lists = {{}, {0}, {0, 2}, {2, 0}, {2, 0, 2}};
  constexpr unsigned samples = 2048;
  for (std::size_t basis = 0; basis < resets.size(); ++basis) {
    SCOPED_TRACE(bases[basis]);
    for (const auto& targets : lists) {
      std::array<unsigned, 4> batchedCounts{}, sequentialCounts{};
      for (unsigned sample = 0; sample < samples; ++sample) {
        StabilizerState batched(4, std::mt19937(7189 + sample));
        TestStabilizerStatePrepareResetBellPairs(batched, bases[basis]);
        auto sequential = batched;
        (batched.*resets[basis])(targets);
        for (auto target : targets)
          (sequential.*resets[basis])({target});
        for (auto* state : {&batched, &sequential}) {
          const auto outcomes = state->MZ({1, 3});
          const unsigned bin = ((outcomes[0] < 0) ? 1 : 0) + ((outcomes[1] < 0) ? 2 : 0);
          ++((state == &batched) ? batchedCounts : sequentialCounts)[bin];
          const auto resetOutcomes =
              ((bases[basis] == 'Z') ? state->MZ(targets)
                                     : ((bases[basis] == 'X') ? state->MX(targets) : state->MY(targets)));
          for (auto outcome : resetOutcomes)
            ASSERT_EQ(outcome, 1);
        }
      }
      for (std::size_t bin = 0; bin < 4; ++bin) {
        EXPECT_NEAR(double(batchedCounts[bin]) / samples, 0.25, 0.055);
        EXPECT_NEAR(double(sequentialCounts[bin]) / samples, 0.25, 0.055);
        EXPECT_NEAR(double(batchedCounts[bin]) / samples, double(sequentialCounts[bin]) / samples, 0.075);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Resetting correlated GHZ targets retains a balanced untouched partner.
////////////////////////////////////////////////////////////
TEST(StabilizerStateBatchTest, ResetBatchPreservesGHZPartnerDistribution) {
  unsigned negative = 0;
  for (unsigned seed = 0; seed < 2048; ++seed) {
    StabilizerState state(3, std::mt19937(17001 + seed));
    state.H({0});
    state.CNOT({0, 1, 1, 2});
    state.RZ({1, 0});
    EXPECT_EQ(state.MZ({0, 1}), (std::vector<std::int8_t>{1, 1}));
    negative += state.MZ({2})[0] < 0;
  }
  EXPECT_NEAR(double(negative) / 2048, 0.5, 0.055);
}

////////////////////////////////////////////////////////////
/// @brief Conditioned resets retain Z-collapse records and rotate targets to the requested basis.
////////////////////////////////////////////////////////////
TEST(StabilizerStateBatchTest, ConditionedResetBatchesPreserveRecords) {
  const std::array<TestStabilizerStateBatchedGate, 3> resets = {
      &StabilizerState::RZ, &StabilizerState::RX, &StabilizerState::RY};
  const std::array<char, 3> bases = {'Z', 'X', 'Y'};
  for (std::size_t basis = 0; basis < resets.size(); ++basis) {
    SCOPED_TRACE(bases[basis]);
    StabilizerState state(4, std::mt19937(71));
    TestStabilizerStatePrepareResetBellPairs(state, 'Z');
    state.BeginConditionedMeasurements({-1, 1});
    (state.*resets[basis])({2, 0});
    const auto records = state.EndConditionedMeasurements();
    ASSERT_EQ(records.size(), 2U);
    for (std::size_t i = 0; i < records.size(); ++i) {
      EXPECT_TRUE(records[i].resetMeasurement);
      EXPECT_EQ(records[i].branchDecisionIndex, i);
      EXPECT_DOUBLE_EQ(records[i].plusProbability, 0.5);
      EXPECT_DOUBLE_EQ(records[i].minusProbability, 0.5);
      EXPECT_EQ(records[i].measurementEigenvalue, (i == 0) ? -1 : 1);
    }
    EXPECT_EQ(state.MZ({3, 1}), (std::vector<std::int8_t>{-1, 1}));
    const auto resetOutcomes =
        ((bases[basis] == 'Z') ? state.MZ({2, 0}) : ((bases[basis] == 'X') ? state.MX({2, 0}) : state.MY({2, 0})));
    EXPECT_EQ(resetOutcomes, (std::vector<std::int8_t>{1, 1}));
  }
}

////////////////////////////////////////////////////////////
/// @brief Test fixture for StabilizerState tests
///
/// Shared setup hook for stabilizer tests (currently minimal; tests construct local states).
////////////////////////////////////////////////////////////
class StabilizerStateTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief No-op fixture hook; this fixture needs no shared setup.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      // Set up any common test data
    }

    ////////////////////////////////////////////////////////////
    /// @brief No-op fixture hook; this fixture needs no shared cleanup.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      // Clean up any test data
    }
};

////////////////////////////////////////////////////////////
/// @test Construction with an explicit qubit count
///
/// Verifies: a one-qubit state reports `GetNumQubits() == 1` after construction.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, Construction) {
  EXPECT_NO_THROW({
    StabilizerState state(1);
    EXPECT_EQ(state.GetNumQubits(), 1);
  });
}

////////////////////////////////////////////////////////////
/// @test Default construction
///
/// Verifies: the default constructor creates the documented one-qubit state.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, DefaultConstruction) {
  EXPECT_NO_THROW({
    StabilizerState state;
    EXPECT_EQ(state.GetNumQubits(), 1);
  });
}

////////////////////////////////////////////////////////////
/// @test Representative single-qubit gates and one Z-basis measurement
///
/// Verifies: H, S, X, Y, Z complete without exceptions and MZ returns one result.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, SingleQubitOperations) {
  StabilizerState state(1);
  std::unordered_map<std::uint64_t, std::int8_t> measurementRegister;

  // Test H gate
  EXPECT_NO_THROW(state.H({0}));

  // Test S gate
  EXPECT_NO_THROW(state.S({0}));

  // Test X gate
  EXPECT_NO_THROW(state.X({0}));

  // Test Y gate
  EXPECT_NO_THROW(state.Y({0}));

  // Test Z gate
  EXPECT_NO_THROW(state.Z({0}));

  // Test measurement. Outcomes use ±1 for deterministic eigenvalues and ±2 for
  // random collapse outcomes when the pre-measurement Pauli was not fixed.
  EXPECT_NO_THROW({
    auto results = state.MZ({0});
    EXPECT_EQ(results.size(), 1);
  });
}

////////////////////////////////////////////////////////////
/// @test Two-qubit Clifford operations
///
/// Verifies: CNOT, CZ, and XCY on two qubits complete without throw.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, TwoQubitOperations) {
  StabilizerState state(2);
  std::unordered_map<std::uint64_t, std::int8_t> measurementRegister;

  // Test CNOT gate
  EXPECT_NO_THROW(state.CNOT({0, 1}));

  // Test CZ gate
  EXPECT_NO_THROW(state.CZ({0, 1}));

  // Test XCY gate
  EXPECT_NO_THROW(state.XCY({0, 1}));
}

////////////////////////////////////////////////////////////
/// @test Reset-style single-qubit channels
///
/// Verifies: RZ, R_Z, RX, R_X, RY, R_Y complete without throw on one qubit.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, ResetOperations) {
  StabilizerState state(1);

  // Test RZ gate
  EXPECT_NO_THROW(state.RZ({0}));

  // Test R_Z gate
  EXPECT_NO_THROW(state.R_Z({0}));

  // Test RX gate
  EXPECT_NO_THROW(state.RX({0}));

  // Test R_X gate
  EXPECT_NO_THROW(state.R_X({0}));

  // Test RY gate
  EXPECT_NO_THROW(state.RY({0}));

  // Test R_Y gate
  EXPECT_NO_THROW(state.R_Y({0}));
}

////////////////////////////////////////////////////////////
/// @brief Verify forced reset branches preserve both Bell outcomes.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, ForcedResetBranchesPreserveBothBellOutcomes) {
  const auto ResetBellBranch = [](const bool measuredOne) {
    StabilizerState state(2, std::mt19937(7));
    state.H({0});
    state.CNOT({0, 1});
    state.BeginConditionedMeasurements({measuredOne ? std::int8_t{-1} : std::int8_t{1}});
    state.RZ({0});
    const auto partnerOutcome = state.MZ({1});
    const std::vector<SimulatorBase::MeasurementResult> measurements = state.EndConditionedMeasurements();
    const std::size_t randomMeasurementCount = std::count_if(
        measurements.begin(), measurements.end(), [](const SimulatorBase::MeasurementResult& measurement) {
          return measurement.branchDecisionIndex.has_value();
        });
    EXPECT_EQ(measurements.front().plusProbability, 0.5);
    EXPECT_EQ(measurements.front().minusProbability, 0.5);
    EXPECT_EQ(measurements.front().measurementEigenvalue, measuredOne ? -1 : 1);
    EXPECT_TRUE(measurements.front().resetMeasurement);
    EXPECT_FALSE(measurements.back().resetMeasurement);
    return std::pair{partnerOutcome.at(0), randomMeasurementCount};
  };

  const auto [zeroBranchOutcome, zeroBranchRandomCount] = ResetBellBranch(false);
  const auto [oneBranchOutcome, oneBranchRandomCount] = ResetBellBranch(true);

  EXPECT_EQ(zeroBranchRandomCount, 1U);
  EXPECT_EQ(oneBranchRandomCount, 1U);
  EXPECT_EQ(zeroBranchOutcome, 1);
  EXPECT_EQ(oneBranchOutcome, -1);
}

////////////////////////////////////////////////////////////
/// @brief Verify conditioned measurements do not consume decisions for deterministic results.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, ConditionedMeasurementsDoNotConsumeDecisionsForDeterministicResults) {
  StabilizerState state(2, std::mt19937(9));
  state.H({1});

  state.BeginConditionedMeasurements({std::int8_t{-1}});
  const std::vector<std::int8_t> outcomes = state.MZ({0, 1});
  const std::vector<SimulatorBase::MeasurementResult> measurements = state.EndConditionedMeasurements();

  ASSERT_EQ(outcomes.size(), 2U);
  ASSERT_EQ(measurements.size(), 2U);
  EXPECT_EQ(outcomes[0], 1);
  EXPECT_EQ(outcomes[1], -2);
  EXPECT_FALSE(measurements[0].branchDecisionIndex.has_value());
  ASSERT_TRUE(measurements[1].branchDecisionIndex.has_value());
  EXPECT_EQ(measurements[1].branchDecisionIndex.value(), 0U);
  EXPECT_EQ(measurements[1].measurementEigenvalue, -1);
}

////////////////////////////////////////////////////////////
/// @test Additional single-qubit Clifford gates
///
/// Verifies: V, W, SqrtX, SqrtXt, and St complete without throw.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, CliffordGroupOperations) {
  StabilizerState state(1);

  // Test V gate
  EXPECT_NO_THROW(state.V({0}));

  // Test W gate
  EXPECT_NO_THROW(state.W({0}));

  // Test SqrtX gate
  EXPECT_NO_THROW(state.SqrtX({0}));

  // Test SqrtXt gate
  EXPECT_NO_THROW(state.SqrtXt({0}));

  // Test St gate
  EXPECT_NO_THROW(state.St({0}));
}

////////////////////////////////////////////////////////////
/// @test Composite labeled single-qubit gates
///
/// Verifies: VX–VZ, WX–WZ, HX–HZ complete without throw.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, CompositeOperations) {
  StabilizerState state(1);

  // Test VX gate
  EXPECT_NO_THROW(state.VX({0}));

  // Test VY gate
  EXPECT_NO_THROW(state.VY({0}));

  // Test VZ gate
  EXPECT_NO_THROW(state.VZ({0}));

  // Test WX gate
  EXPECT_NO_THROW(state.WX({0}));

  // Test WY gate
  EXPECT_NO_THROW(state.WY({0}));

  // Test WZ gate
  EXPECT_NO_THROW(state.WZ({0}));

  // Test HX gate
  EXPECT_NO_THROW(state.HX({0}));

  // Test HY gate
  EXPECT_NO_THROW(state.HY({0}));

  // Test HZ gate
  EXPECT_NO_THROW(state.HZ({0}));
}

////////////////////////////////////////////////////////////
/// @test Multi-qubit Pauli-basis measurements
///
/// Verifies: MZ, MX, MY on two qubits each return two results without throw.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, MeasurementOperations) {
  StabilizerState state(2);

  // Test Z measurement; ±2 denotes a random collapse outcome.
  EXPECT_NO_THROW({
    auto results = state.MZ({0, 1});
    EXPECT_EQ(results.size(), 2);
  });

  // Test X measurement; ±2 denotes a random collapse outcome.
  EXPECT_NO_THROW({
    auto results = state.MX({0, 1});
    EXPECT_EQ(results.size(), 2);
  });

  // Test Y measurement; ±2 denotes a random collapse outcome.
  EXPECT_NO_THROW({
    auto results = state.MY({0, 1});
    EXPECT_EQ(results.size(), 2);
  });
}

////////////////////////////////////////////////////////////
/// @test Multi-qubit Z measurement outcome order matches qubit index order
///
/// Prepares |0⟩|1⟩|0⟩|1⟩ (+Z, -Z, +Z, -Z) and checks that a single batched MZ
/// returns +1, -1, +1, -1 in the same order as the qubit list.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, MultiQubitZMeasurementOrder) {
  StabilizerState state(4);

  // |0000⟩ then flip qubits 1 and 3 to |0101⟩ = (+Z, -Z, +Z, -Z) on qubits 0..3.
  state.X({1, 3});

  const std::vector<int> expectedOutcomes = {1, -1, 1, -1};
  const std::vector<std::int8_t> outcomes = state.MZ({0, 1, 2, 3});

  ASSERT_EQ(outcomes.size(), expectedOutcomes.size());
  for (std::size_t i = 0; i < expectedOutcomes.size(); ++i) {
    EXPECT_EQ(outcomes[i], expectedOutcomes[i])
        << "Z measurement on qubit " << i << " should match prepared eigenvalue";
  }
}

////////////////////////////////////////////////////////////
/// @test Stabilizer generator queries
///
/// Verifies: `GetStabilizerGenerators` with default and restricted qubit sets completes without throw.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, StabilizerGenerators) {
  StabilizerState state(2);

  // Backend-index construction does not register logical coordinates, so there
  // are no coordinate-labeled generators to return.
  EXPECT_NO_THROW({
    const auto& generators = state.GetStabilizerGenerators();
    EXPECT_TRUE(generators.empty());
  });

  // Restricting to coordinates that have not been registered also returns no
  // coordinate-labeled generators.
  std::set<QubitCoordinates> qubits = {{0, 0}, {0, 1}};
  const auto& generators = state.GetStabilizerGenerators(qubits);
  EXPECT_TRUE(generators.empty());
}

////////////////////////////////////////////////////////////
/// @test Measurement register initially empty
///
/// Verifies: `GetMeasurementRegister()` returns an empty map on a fresh two-qubit state.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, MeasurementRegister) {
  StabilizerState state(2);

  // Test getting measurement register
  const auto& measurementRegister = state.GetMeasurementRegister();
  // Should be empty initially
  EXPECT_TRUE(measurementRegister.empty());
}

////////////////////////////////////////////////////////////
/// @test String conversion operator
///
/// Verifies: `static_cast<std::string>(state)` yields a non-empty string without throw.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, StringConversion) {
  StabilizerState state(1);

  // Test string conversion
  EXPECT_NO_THROW({
    std::string str = static_cast<std::string>(state);
    EXPECT_FALSE(str.empty());
  });
}

////////////////////////////////////////////////////////////
/// @test Stream insertion operator
///
/// Verifies: streaming a state to `ostringstream` produces non-empty output without throw.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, StreamInsertion) {
  StabilizerState state(1);

  // Test stream insertion
  EXPECT_NO_THROW({
    std::ostringstream oss;
    oss << state;
    EXPECT_FALSE(oss.str().empty());
  });
}

////////////////////////////////////////////////////////////
/// @test Identity gate on one qubit
///
/// Verifies: `I` on qubit 0 completes without throw.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, IdentityGate) {
  StabilizerState state(1);

  // Test identity gate
  EXPECT_NO_THROW(state.I({0}));
}

////////////////////////////////////////////////////////////
/// @test Statistics helpers used alongside stabilizer tests
///
/// Verifies: `Mean` with and without weights behaves as expected on a fixed sample.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, StatisticalFunctionsIntegration) {
  std::vector<double> data = {1.0, 2.0, 3.0, 4.0, 5.0};
  double mean = Mean(data);
  EXPECT_NEAR(mean, 3.0, 1e-10);

  std::vector<double> weights = {1.0, 2.0, 3.0, 4.0, 5.0};
  double weightedMean = Mean(data, weights);
  EXPECT_GT(weightedMean, mean);
}
