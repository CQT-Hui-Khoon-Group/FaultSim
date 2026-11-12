////////////////////////////////////////////////////////////
/// @file test_stabilizer_state.cpp
/// @brief Checks StabilizerState construction, gates, resets, measurements and state queries.
///
/// Defines the test-only exact overlap declared in stabilizer_test_helpers.hpp and checks gates against the signed
/// Paulis they map Z and X to, batched calls against sequential ones, and measurements against their outcomes.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <stabilizer_test_helpers.hpp>
#include <stdexcept>
#include <string>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values that differ from their expected value only by double-precision rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance on an outcome frequency from 2048 seeded samples, about five binomial standard
///        deviations.
////////////////////////////////////////////////////////////
constexpr double SAMPLED_FRACTION_TOLERANCE = 0.055;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance on the difference of two outcome frequencies, each from 2048 seeded samples.
////////////////////////////////////////////////////////////
constexpr double SAMPLED_FRACTION_DIFFERENCE_TOLERANCE = 0.075;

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
  if (first.GetNumQubits() != second.GetNumQubits()) {
    return 0.0;
  }
  StabilizerTestCoordinateState projected(first);
  StabilizerTestCoordinateState reference(second);
  double probability = 1.0;
  for (const auto& generator : reference.GetStabilizerGenerators()) {
    if (generator.second.empty()) {
      continue;
    }
    CircuitLayout basis;
    const auto pivot = generator.second.begin()->first;
    for (const auto& [qubit, axis] : generator.second) {
      if (axis == 'Y') {
        basis.push_back({{"St", {qubit}}});
      }
      if (axis != 'Z') {
        basis.push_back({{"H", {qubit}}});
      }
    }
    for (const auto& [qubit, axis] : generator.second) {
      (void)axis;
      if (qubit != pivot) {
        basis.push_back({{"CNOT", {qubit, pivot}}});
      }
    }
    projected.Evolve(basis);
    projected.BeginPostselectedMeasurements({{pivot, static_cast<std::int8_t>(generator.first ? -1 : 1)}});
    projected.Evolve({{{"MZ", {pivot}}}});
    probability *= projected.EndPostselectedMeasurements();
    if (probability == 0.0) {
      return 0.0;
    }
    projected.Evolve(ConstructInverseCircuit(basis));
  }
  return std::sqrt(probability);
}

////////////////////////////////////////////////////////////
/// @brief Test-only overlap resolves entangled, orthogonal and phase-sensitive reference states.
////////////////////////////////////////////////////////////
TEST(StabilizerStateOverlapTest, ExactTestOverlapUsesJointProjectors) {
  StabilizerState zero(2);
  StabilizerState bell(2);
  StabilizerState opposite(2);
  bell.H({0});
  bell.CNOT({0, 1});
  opposite.X({0});
  EXPECT_NEAR(GetStabilizerTestOverlap(zero, bell), std::sqrt(0.5), ROUNDING_TOLERANCE);
  EXPECT_NEAR(GetStabilizerTestOverlap(bell, zero), std::sqrt(0.5), ROUNDING_TOLERANCE);
  EXPECT_DOUBLE_EQ(GetStabilizerTestOverlap(bell, bell), 1.0);
  EXPECT_DOUBLE_EQ(GetStabilizerTestOverlap(bell, opposite), 0.0);
  StabilizerState yPlus(1);
  StabilizerState yMinus(1);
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
  if (basis != 'Z') {
    state.H({0, 2});
  }
  if (basis == 'Y') {
    state.S({0, 2});
  }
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
      for (auto target : targets) {
        (sequential.*gates[index])({target});
      }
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
  StabilizerState forward(3);
  StabilizerState reversed(3);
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
      std::array<unsigned, 4> batchedCounts{};
      std::array<unsigned, 4> sequentialCounts{};
      for (unsigned sample = 0; sample < samples; ++sample) {
        StabilizerState batched(4, std::mt19937(7189 + sample));
        TestStabilizerStatePrepareResetBellPairs(batched, bases[basis]);
        auto sequential = batched;
        (batched.*resets[basis])(targets);
        for (auto target : targets) {
          (sequential.*resets[basis])({target});
        }
        for (auto* state : {&batched, &sequential}) {
          const auto outcomes = state->MZ({1, 3});
          const unsigned bin = ((outcomes[0] < 0) ? 1 : 0) + ((outcomes[1] < 0) ? 2 : 0);
          ++((state == &batched) ? batchedCounts : sequentialCounts)[bin];
          const auto resetOutcomes =
              ((bases[basis] == 'Z') ? state->MZ(targets)
                                     : ((bases[basis] == 'X') ? state->MX(targets) : state->MY(targets)));
          for (auto outcome : resetOutcomes) {
            ASSERT_EQ(outcome, 1);
          }
        }
      }
      for (std::size_t bin = 0; bin < 4; ++bin) {
        EXPECT_NEAR(double(batchedCounts[bin]) / samples, 0.25, SAMPLED_FRACTION_TOLERANCE);
        EXPECT_NEAR(double(sequentialCounts[bin]) / samples, 0.25, SAMPLED_FRACTION_TOLERANCE);
        EXPECT_NEAR(
            double(batchedCounts[bin]) / samples,
            double(sequentialCounts[bin]) / samples,
            SAMPLED_FRACTION_DIFFERENCE_TOLERANCE);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Resetting correlated Greenberger-Horne-Zeilinger (GHZ) targets retains a balanced untouched partner.
////////////////////////////////////////////////////////////
TEST(StabilizerStateBatchTest, ResetBatchPreservesGHZPartnerDistribution) {
  unsigned negative = 0;
  for (unsigned seed = 0; seed < 2048; ++seed) {
    StabilizerState state(3, std::mt19937(17001 + seed));
    state.H({0});
    state.CNOT({0, 1, 1, 2});
    state.RZ({1, 0});
    EXPECT_EQ(state.MZ({0, 1}), (std::vector<std::int8_t>{1, 1}));
    negative += (state.MZ({2})[0] < 0);
  }
  EXPECT_NEAR(double(negative) / 2048, 0.5, SAMPLED_FRACTION_TOLERANCE);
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
/// @struct TestStabilizerStateOperationImages
/// @brief A single-qubit operation and the signed Paulis that stabilize its outputs from |0> and |+>.
///
/// A single-qubit Clifford gate is fixed, up to a global phase, by the signed Paulis it maps Z and X to; its output
/// from |0> is the +1 eigenstate of the image of Z, and its output from |+> that of the image of X. A reset gives the
/// same output from both inputs.
////////////////////////////////////////////////////////////
struct TestStabilizerStateOperationImages {
    ////////////////////////////////////////////////////////////
    /// @brief Operation name printed with failures.
    ////////////////////////////////////////////////////////////
    std::string name;

    ////////////////////////////////////////////////////////////
    /// @brief Operation applied to qubit 0.
    ////////////////////////////////////////////////////////////
    TestStabilizerStateBatchedGate operation;

    ////////////////////////////////////////////////////////////
    /// @brief Axis of the Pauli that stabilizes the output from |0>.
    ////////////////////////////////////////////////////////////
    char zImageAxis;

    ////////////////////////////////////////////////////////////
    /// @brief Sign of that Pauli, +1 or -1.
    ////////////////////////////////////////////////////////////
    double zImageSign;

    ////////////////////////////////////////////////////////////
    /// @brief Axis of the Pauli that stabilizes the output from |+>.
    ////////////////////////////////////////////////////////////
    char xImageAxis;

    ////////////////////////////////////////////////////////////
    /// @brief Sign of that Pauli, +1 or -1.
    ////////////////////////////////////////////////////////////
    double xImageSign;
};

////////////////////////////////////////////////////////////
/// @brief Returns one Pauli expectation after a single-qubit operation acts on |0> or |+>.
///
/// @param operation Operation applied to qubit 0.
/// @param plusInput True to start from |+>, false to start from |0>.
/// @param axis Pauli axis whose expectation is returned.
/// @return Expectation of @p axis on qubit 0 after @p operation.
////////////////////////////////////////////////////////////
static double TestStabilizerStateOutputExpectation(
    const TestStabilizerStateBatchedGate operation,
    const bool plusInput,
    const char axis) {
  StabilizerState state(1, std::mt19937(5));
  state.RegisterQubits({{0}});
  if (plusInput) {
    state.H({0});
  }
  (state.*operation)({0});
  return state.PeekPauliExpectation({false, {{{0}, axis}}});
}

////////////////////////////////////////////////////////////
/// @brief Expects each operation to prepare the +1 eigenstates of its listed images from |0> and |+>.
///
/// @param cases Operations with their expected images.
////////////////////////////////////////////////////////////
static void TestStabilizerStateExpectOperationImages(const std::vector<TestStabilizerStateOperationImages>& cases) {
  for (const auto& entry : cases) {
    SCOPED_TRACE(entry.name);
    EXPECT_DOUBLE_EQ(TestStabilizerStateOutputExpectation(entry.operation, false, entry.zImageAxis), entry.zImageSign);
    EXPECT_DOUBLE_EQ(TestStabilizerStateOutputExpectation(entry.operation, true, entry.xImageAxis), entry.xImageSign);
  }
}

////////////////////////////////////////////////////////////
/// @class StabilizerStateTest
/// @brief Groups the StabilizerState tests; each test constructs its own states.
////////////////////////////////////////////////////////////
class StabilizerStateTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief No-op fixture hook; this fixture needs no shared setup.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
    }

    ////////////////////////////////////////////////////////////
    /// @brief No-op fixture hook; this fixture needs no shared cleanup.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
    }
};

////////////////////////////////////////////////////////////
/// @brief A state constructed with an explicit qubit count has that many qubits, each in |0>.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, Construction) {
  const StabilizerState state(3);
  EXPECT_EQ(state.GetNumQubits(), 3U);
  const StabilizerTestCoordinateState registered(state);
  for (std::uint16_t qubit = 0; qubit < 3; ++qubit) {
    EXPECT_DOUBLE_EQ(registered.PeekPauliExpectation({false, {{{qubit}, 'Z'}}}), 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief The default constructor creates one qubit in |0>.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, DefaultConstruction) {
  const StabilizerState state;
  EXPECT_EQ(state.GetNumQubits(), 1U);
  const StabilizerTestCoordinateState registered(state);
  EXPECT_DOUBLE_EQ(registered.PeekPauliExpectation({false, {{{0}, 'Z'}}}), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief H, S, X, Y and Z map Z and X to their Clifford images, and a Z measurement of |1> returns the
///        deterministic outcome -1.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, SingleQubitOperations) {
  TestStabilizerStateExpectOperationImages(
      {{"H", &StabilizerState::H, 'X', 1.0, 'Z', 1.0},
       {"S", &StabilizerState::S, 'Z', 1.0, 'Y', 1.0},
       {"X", &StabilizerState::X, 'Z', -1.0, 'X', 1.0},
       {"Y", &StabilizerState::Y, 'Z', -1.0, 'X', -1.0},
       {"Z", &StabilizerState::Z, 'Z', 1.0, 'X', -1.0}});

  StabilizerState state(1);
  state.X({0});
  EXPECT_EQ(state.MZ({0}), (std::vector<std::int8_t>{-1}));
}

////////////////////////////////////////////////////////////
/// @brief CNOT on |+0> prepares the Bell state, CZ on |++> prepares the graph state stabilized by XZ and ZX, and XCY
///        applies Y to its target only when the control is |->.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, TwoQubitOperations) {
  StabilizerState bell(2);
  bell.RegisterQubits({{0}, {1}});
  bell.H({0});
  bell.CNOT({0, 1});
  EXPECT_DOUBLE_EQ(bell.PeekPauliExpectation({false, {{{0}, 'X'}, {{1}, 'X'}}}), 1.0);
  EXPECT_DOUBLE_EQ(bell.PeekPauliExpectation({false, {{{0}, 'Z'}, {{1}, 'Z'}}}), 1.0);

  StabilizerState graph(2);
  graph.RegisterQubits({{0}, {1}});
  graph.H({0, 1});
  graph.CZ({0, 1});
  EXPECT_DOUBLE_EQ(graph.PeekPauliExpectation({false, {{{0}, 'X'}, {{1}, 'Z'}}}), 1.0);
  EXPECT_DOUBLE_EQ(graph.PeekPauliExpectation({false, {{{0}, 'Z'}, {{1}, 'X'}}}), 1.0);

  for (const bool minusControl : {false, true}) {
    SCOPED_TRACE(minusControl);
    StabilizerState controlled(2);
    controlled.RegisterQubits({{0}, {1}});
    if (minusControl) {
      controlled.X({0});
    }
    controlled.H({0});
    controlled.XCY({0, 1});
    const double controlSign = (minusControl ? -1.0 : 1.0);
    EXPECT_DOUBLE_EQ(controlled.PeekPauliExpectation({false, {{{0}, 'X'}}}), controlSign);
    EXPECT_DOUBLE_EQ(controlled.PeekPauliExpectation({false, {{{1}, 'Z'}}}), controlSign);
  }
}

////////////////////////////////////////////////////////////
/// @brief RZ, R_Z, RX, R_X, RY and R_Y prepare the eigenstate of their basis with their sign from both |0> and |+>.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, ResetOperations) {
  TestStabilizerStateExpectOperationImages(
      {{"RZ", &StabilizerState::RZ, 'Z', 1.0, 'Z', 1.0},
       {"R_Z", &StabilizerState::R_Z, 'Z', -1.0, 'Z', -1.0},
       {"RX", &StabilizerState::RX, 'X', 1.0, 'X', 1.0},
       {"R_X", &StabilizerState::R_X, 'X', -1.0, 'X', -1.0},
       {"RY", &StabilizerState::RY, 'Y', 1.0, 'Y', 1.0},
       {"R_Y", &StabilizerState::R_Y, 'Y', -1.0, 'Y', -1.0}});
}

////////////////////////////////////////////////////////////
/// @brief Conditioning a Bell-pair reset on either Z outcome records that outcome with probability one half and leaves
///        the partner qubit with the same Z value.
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
/// @brief A conditioned measurement batch spends a branch decision only on its random outcome, not on the
///        deterministic one.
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
/// @brief V, W, SqrtX, SqrtXt and St map Z and X to their Clifford images, with V = S-dagger H and W = V squared.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, CliffordGroupOperations) {
  TestStabilizerStateExpectOperationImages(
      {{"V", &StabilizerState::V, 'Y', -1.0, 'Z', 1.0},
       {"W", &StabilizerState::W, 'X', 1.0, 'Y', -1.0},
       {"SqrtX", &StabilizerState::SqrtX, 'Y', -1.0, 'X', 1.0},
       {"SqrtXt", &StabilizerState::SqrtXt, 'Y', 1.0, 'X', 1.0},
       {"St", &StabilizerState::St, 'Z', 1.0, 'Y', -1.0}});
}

////////////////////////////////////////////////////////////
/// @brief VX to VZ, WX to WZ and HX to HZ map Z and X to the images of their Pauli followed by V, W or H.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, CompositeOperations) {
  TestStabilizerStateExpectOperationImages(
      {{"VX", &StabilizerState::VX, 'Y', 1.0, 'Z', 1.0},
       {"VY", &StabilizerState::VY, 'Y', 1.0, 'Z', -1.0},
       {"VZ", &StabilizerState::VZ, 'Y', -1.0, 'Z', -1.0},
       {"WX", &StabilizerState::WX, 'X', -1.0, 'Y', -1.0},
       {"WY", &StabilizerState::WY, 'X', -1.0, 'Y', 1.0},
       {"WZ", &StabilizerState::WZ, 'X', 1.0, 'Y', 1.0},
       {"HX", &StabilizerState::HX, 'X', -1.0, 'Z', 1.0},
       {"HY", &StabilizerState::HY, 'X', -1.0, 'Z', -1.0},
       {"HZ", &StabilizerState::HZ, 'X', 1.0, 'Z', -1.0}});
}

////////////////////////////////////////////////////////////
/// @brief Z measurements of |00> return the deterministic outcomes +1; the following X and then Y measurements are
///        random, return +2 or -2, and leave each qubit in the eigenstate of the reported sign.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, MeasurementOperations) {
  StabilizerState state(2, std::mt19937(23));
  state.RegisterQubits({{0}, {1}});
  EXPECT_EQ(state.MZ({0, 1}), (std::vector<std::int8_t>{1, 1}));
  for (const char axis : {'X', 'Y'}) {
    SCOPED_TRACE(axis);
    const std::vector<std::int8_t> outcomes = ((axis == 'X') ? state.MX({0, 1}) : state.MY({0, 1}));
    ASSERT_EQ(outcomes.size(), 2U);
    for (std::uint16_t qubit = 0; qubit < 2; ++qubit) {
      EXPECT_EQ(std::abs(outcomes[qubit]), 2);
      EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{qubit}, axis}}}), outcomes[qubit] / 2.0);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Multi-qubit Z measurement outcome order matches qubit index order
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
/// @brief GetStabilizerGenerators returns no generators, with or without a qubit restriction, when no coordinates are
///        registered.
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
/// @brief A fresh two-qubit state has an empty measurement register.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, MeasurementRegister) {
  StabilizerState state(2);

  const auto& measurementRegister = state.GetMeasurementRegister();
  EXPECT_TRUE(measurementRegister.empty());
}

////////////////////////////////////////////////////////////
/// @brief The string conversion of |1> lists the destabilizer X, the stabilizer -Z (sign column 2) and the zero row
///        in tableau form.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, StringConversion) {
  StabilizerState state(1);
  state.X({0});
  EXPECT_EQ(
      static_cast<std::string>(state),
      "Tableau (Stabilizer Representation) for 1 qubits:\n"
      "1 | 0 | 0\n"
      "----------\n"
      "0 | 1 | 2\n"
      "----------\n"
      "0 | 0 | 0\n");
}

////////////////////////////////////////////////////////////
/// @brief Streaming a Bell state writes its string conversion.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, StreamInsertion) {
  StabilizerState state(2);
  state.H({0});
  state.CNOT({0, 1});
  std::ostringstream oss;
  oss << state;
  EXPECT_EQ(oss.str(), static_cast<std::string>(state));
}

////////////////////////////////////////////////////////////
/// @brief I leaves both |0> and |+> unchanged.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, IdentityGate) {
  TestStabilizerStateExpectOperationImages({{"I", &StabilizerState::I, 'Z', 1.0, 'X', 1.0}});
}

////////////////////////////////////////////////////////////
/// @brief Checks that a fault on a new coordinate in a full register leaves the coordinate unregistered.
///
/// Verifies: the capacity check throws before the coordinate is mapped, so the registered coordinates stay unchanged;
/// after one qubit is added, the same fault registers the coordinate at the next identifier (ID) and applies its X.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, FullRegisterFaultLeavesCoordinateMapsUnchanged) {
  StabilizerState state(1);
  state.RegisterQubits({{0}});
  const CircuitLocation location{0, "X", {{1}}};

  EXPECT_THROW(state.ApplyTemplateInstructionCycles(location, "X"), std::invalid_argument);
  EXPECT_EQ(state.GetRegisteredQubits(), (std::vector<QubitCoordinates>{{0}}));
  EXPECT_EQ(state.GetNumQubits(), 1U);

  state.AddQubits(std::uint64_t{1});
  EXPECT_NO_THROW(state.ApplyTemplateInstructionCycles(location, "X"));
  EXPECT_EQ(state.GetRegisteredQubits(), (std::vector<QubitCoordinates>{{0}, {1}}));
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{1}, 'Z'}}}), -1.0);
}
