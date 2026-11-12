////////////////////////////////////////////////////////////
/// @file test_stabilizer_state_comprehensive.cpp
/// @brief Checks StabilizerState gates, resets, measurements, generator queries and register growth.
///
/// Covers gate and reset results, named-operation dispatch, state-equivalence checks, Bell and
/// Greenberger-Horne-Zeilinger (GHZ) measurement correlations, generator access and register growth. Signed Pauli
/// expectations and the test-only exact stabilizer overlap compare the results.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <random>
#include <set>
#include <sstream>
#include <stabilizer_test_helpers.hpp>
#include <string>
#include <unordered_map>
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
/// @brief Absolute tolerance on the exact overlap of two gate sequences that prepare the same state.
////////////////////////////////////////////////////////////
constexpr double LOOSE_OVERLAP_TOLERANCE = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Member-function pointer to a StabilizerState gate or reset on a list of backend qubit indices.
////////////////////////////////////////////////////////////
using TestStabilizerStateComprehensiveGate = void (StabilizerState::*)(const std::vector<std::uint64_t>&);

////////////////////////////////////////////////////////////
/// @struct TestStabilizerStateComprehensiveGateImages
/// @brief A single-qubit gate and the signed Paulis that stabilize its outputs from |0> and |+>.
///
/// A single-qubit Clifford gate is fixed, up to a global phase, by the signed Paulis it maps Z and X to; its output
/// from |0> is the +1 eigenstate of the image of Z, and its output from |+> that of the image of X.
////////////////////////////////////////////////////////////
struct TestStabilizerStateComprehensiveGateImages {
    ////////////////////////////////////////////////////////////
    /// @brief Gate name printed with failures.
    ////////////////////////////////////////////////////////////
    std::string name;

    ////////////////////////////////////////////////////////////
    /// @brief Gate applied to qubit 0.
    ////////////////////////////////////////////////////////////
    TestStabilizerStateComprehensiveGate gate;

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
/// @brief Returns a Pauli expectation of a state whose qubits may have no registered coordinates.
///
/// Reads the expectation from a copy in which coordinate {i} names backend qubit i, so @p state is left unchanged.
///
/// @param state State to inspect.
/// @param pauli Pauli operator on coordinates {0}, {1}, and so on.
/// @return Expectation of @p pauli.
////////////////////////////////////////////////////////////
static double TestStabilizerStateComprehensivePeek(const StabilizerState& state, const PauliOperator& pauli) {
  const StabilizerTestCoordinateState registered(state);
  return registered.PeekPauliExpectation(pauli);
}

////////////////////////////////////////////////////////////
/// @brief Expects each gate to prepare the +1 eigenstates of its listed images from |0> and |+>.
///
/// @param cases Gates with their expected images.
////////////////////////////////////////////////////////////
static void TestStabilizerStateComprehensiveExpectGateImages(
    const std::vector<TestStabilizerStateComprehensiveGateImages>& cases) {
  for (const auto& entry : cases) {
    SCOPED_TRACE(entry.name);
    for (const bool plusInput : {false, true}) {
      StabilizerState state(1, std::mt19937(5));
      if (plusInput) {
        state.H({0});
      }
      (state.*entry.gate)({0});
      const char axis = (plusInput ? entry.xImageAxis : entry.zImageAxis);
      const double sign = (plusInput ? entry.xImageSign : entry.zImageSign);
      EXPECT_DOUBLE_EQ(TestStabilizerStateComprehensivePeek(state, {false, {{{0}, axis}}}), sign);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Returns whether verbose stabilizer-state debug output is enabled for tests.
///
/// This is controlled through the `FAULTSIM_TEST_DEBUG` environment variable so
/// developers can opt into extra diagnostics without changing test code.
///
/// @return True when debug output should be printed by this test file.
////////////////////////////////////////////////////////////
static bool TestStabilizerStateComprehensiveTestDebugOutputEnabled() {
  return std::getenv("FAULTSIM_TEST_DEBUG") != nullptr;
}

////////////////////////////////////////////////////////////
/// @class StabilizerStateComprehensiveTest
/// @brief Fixture with a seeded random engine and helpers that prepare states and compare them by exact overlap.
///
/// Seeds the construction random number generator (RNG) and supplies local state-preparation and comparison
/// helpers. States are owned by individual tests; teardown performs no cleanup.
////////////////////////////////////////////////////////////
class StabilizerStateComprehensiveTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initializes the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      rng.seed(42);
    }

    ////////////////////////////////////////////////////////////
    /// @brief No-op fixture hook; this fixture needs no shared cleanup.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Constructs an all-zero register with coordinates matching backend indices.
    ///
    /// @param numQubits Number of qubits in the test state.
    /// @return State initialized using the fixture RNG and registered coordinates.
    ////////////////////////////////////////////////////////////
    StabilizerState CreateKnownState(std::size_t numQubits) {
      StabilizerState state(0, rng);
      for (std::uint16_t qubit = 0; qubit < numQubits; ++qubit) {
        state.AddQubits({{qubit}});
      }
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Checks whether two pure stabilizer states are equal up to a global phase.
    ///
    /// @param state1 The first state to compare.
    /// @param state2 The second state to compare.
    /// @return True when their exact overlap is within ACCUMULATED_ROUNDING_TOLERANCE of one.
    ////////////////////////////////////////////////////////////
    bool StatesAreEquivalent(const StabilizerState& state1, const StabilizerState& state2) {
      double innerProduct = GetStabilizerTestOverlap(state1, state2);
      return std::abs(innerProduct - 1.0) < ACCUMULATED_ROUNDING_TOLERANCE;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Prepares a Bell state on two qubits using H then CNOT from computational basis.
    ///
    /// @return Two-qubit stabilizer state equivalent to entangling qubit 0 with qubit 1.
    ////////////////////////////////////////////////////////////
    StabilizerState CreateBellState() {
      StabilizerState state(2, rng);
      state.H({0});
      state.CNOT({0, 1});
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Creates the X +1 eigenstate (plus state) on qubit zero.
    ///
    /// @return One-qubit stabilizer state after applying H to the computational zero state.
    ////////////////////////////////////////////////////////////
    StabilizerState CreatePlusState() {
      StabilizerState state(1, rng);
      state.H({0});
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Creates the X -1 eigenstate (minus state) on qubit zero.
    ///
    /// @return One-qubit stabilizer state after H then Z on the computational zero state.
    ////////////////////////////////////////////////////////////
    StabilizerState CreateMinusState() {
      StabilizerState state(1, rng);
      state.H({0});
      state.Z({0});
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Creates a Y +1 eigenstate on qubit zero using H then S.
    ///
    /// @return One-qubit stabilizer state constructed from the computational zero state.
    ////////////////////////////////////////////////////////////
    StabilizerState CreatePlusIState() {
      StabilizerState state(1, rng);
      state.H({0});
      state.S({0});
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Creates the complementary Y-basis eigenstate to CreatePlusIState using H, S, and Z.
    ///
    /// @return One-qubit stabilizer state on qubit zero.
    ////////////////////////////////////////////////////////////
    StabilizerState CreateMinusIState() {
      StabilizerState state(1, rng);
      state.H({0});
      state.S({0});
      state.Z({0});
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Random engine used to construct simulator or circuit fixtures.
    ////////////////////////////////////////////////////////////
    std::mt19937 rng;
};

////////////////////////////////////////////////////////////
/// @brief States constructed with one to five qubits report that many qubits, each in |0>, and the default
///        constructor creates one qubit.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, BasicConstruction) {
  for (std::size_t n = 1; n <= 5; ++n) {
    SCOPED_TRACE(n);
    const StabilizerState state(n, rng);
    EXPECT_EQ(state.GetNumQubits(), n);
    for (std::uint16_t qubit = 0; qubit < n; ++qubit) {
      EXPECT_DOUBLE_EQ(TestStabilizerStateComprehensivePeek(state, {false, {{{qubit}, 'Z'}}}), 1.0);
    }
  }

  const StabilizerState defaultState;
  EXPECT_EQ(defaultState.GetNumQubits(), 1U);
}

////////////////////////////////////////////////////////////
/// @brief X and Y flip a Z eigenstate, Z flips an X eigenstate, I leaves it unchanged, X twice restores |0>, and
///        Pauli calls on a qubit list act on every listed qubit.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, PauliDispatchAndXSquaredOnZeroState) {
  StabilizerState state = CreateKnownState(1);
  state.X({0});
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Z'}}}), -1.0);
  state.Y({0});
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Z'}}}), 1.0);
  state.H({0});
  state.Z({0});
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'X'}}}), -1.0);
  state.I({0});
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'X'}}}), -1.0);

  StabilizerState state2(1, rng);
  StabilizerState state2b(1, rng);
  state2.X({0});
  state2.X({0});
  EXPECT_TRUE(StatesAreEquivalent(state2, state2b));

  StabilizerState state3 = CreateKnownState(3);
  state3.X({0, 1, 2});
  for (const std::uint16_t qubit : {0, 1, 2}) {
    EXPECT_DOUBLE_EQ(state3.PeekPauliExpectation({false, {{{qubit}, 'Z'}}}), -1.0);
  }
  state3.Y({0, 1, 2});
  for (const std::uint16_t qubit : {0, 1, 2}) {
    EXPECT_DOUBLE_EQ(state3.PeekPauliExpectation({false, {{{qubit}, 'Z'}}}), 1.0);
  }
  state3.H({0, 1, 2});
  state3.Z({0, 1, 2});
  for (const std::uint16_t qubit : {0, 1, 2}) {
    EXPECT_DOUBLE_EQ(state3.PeekPauliExpectation({false, {{{qubit}, 'X'}}}), -1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief H maps |0> to |+>, H twice restores |0>, and H on a qubit list prepares |+> on every listed qubit.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, HadamardPreparesPlusAndSquaresToIdentity) {
  StabilizerState state = CreateKnownState(1);

  state.H({0});
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'X'}}}), 1.0);

  StabilizerState state2 = CreateKnownState(1);
  state2.H({0});
  state2.H({0});
  EXPECT_DOUBLE_EQ(state2.PeekPauliExpectation({false, {{{0}, 'Z'}}}), 1.0);

  StabilizerState state3 = CreateKnownState(3);
  state3.H({0, 1, 2});
  for (const std::uint16_t qubit : {0, 1, 2}) {
    EXPECT_DOUBLE_EQ(state3.PeekPauliExpectation({false, {{{qubit}, 'X'}}}), 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief S moves |+> around the orbit +X, +Y, -X, -Y, +X, St undoes one S, and S and St on a qubit list act on every
///        listed qubit.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, SRotatesPauliEigenstatesAndStReverses) {
  StabilizerState state = CreateKnownState(1);
  state.H({0});

  state.S({0});
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Y'}}}), 1.0);

  StabilizerState state2 = CreateKnownState(1);
  state2.H({0});
  state2.S({0});
  EXPECT_DOUBLE_EQ(state2.PeekPauliExpectation({false, {{{0}, 'Y'}}}), 1.0);
  state2.S({0});
  EXPECT_DOUBLE_EQ(state2.PeekPauliExpectation({false, {{{0}, 'X'}}}), -1.0);
  state2.S({0});
  EXPECT_DOUBLE_EQ(state2.PeekPauliExpectation({false, {{{0}, 'Y'}}}), -1.0);
  state2.S({0});
  EXPECT_DOUBLE_EQ(state2.PeekPauliExpectation({false, {{{0}, 'X'}}}), 1.0);

  state.St({0});
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'X'}}}), 1.0);

  StabilizerState state3 = CreateKnownState(3);
  state3.H({0, 1, 2});
  state3.S({0, 1, 2});
  for (const std::uint16_t qubit : {0, 1, 2}) {
    EXPECT_DOUBLE_EQ(state3.PeekPauliExpectation({false, {{{qubit}, 'Y'}}}), 1.0);
  }
  state3.St({0, 1, 2});
  for (const std::uint16_t qubit : {0, 1, 2}) {
    EXPECT_DOUBLE_EQ(state3.PeekPauliExpectation({false, {{{qubit}, 'X'}}}), 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief V maps |0> to the -Y eigenstate and W then restores |0>, V matches H followed by St, W matches V twice, and
///        V and W on a qubit list act on every listed qubit.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, VAndWGates) {
  StabilizerState state = CreateKnownState(1);
  state.V({0});
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Y'}}}), -1.0);
  state.W({0});
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Z'}}}), 1.0);

  StabilizerState state1(1, rng);
  StabilizerState state2(1, rng);

  state1.V({0});
  state2.H({0});
  state2.St({0});
  EXPECT_TRUE(StatesAreEquivalent(state1, state2)) << "V should be equivalent to H followed by St";

  StabilizerState state3(1, rng);
  StabilizerState state4(1, rng);

  state3.W({0});
  state4.V({0});
  state4.V({0});
  EXPECT_TRUE(StatesAreEquivalent(state3, state4)) << "W should be equivalent to V followed by V";

  StabilizerState state5 = CreateKnownState(3);
  state5.V({0, 1, 2});
  for (const std::uint16_t qubit : {0, 1, 2}) {
    EXPECT_DOUBLE_EQ(state5.PeekPauliExpectation({false, {{{qubit}, 'Y'}}}), -1.0);
  }
  state5.W({0, 1, 2});
  for (const std::uint16_t qubit : {0, 1, 2}) {
    EXPECT_DOUBLE_EQ(state5.PeekPauliExpectation({false, {{{qubit}, 'Z'}}}), 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief SqrtX maps |0> to the -Y eigenstate, SqrtXt undoes it, SqrtX twice acts as X, and both gates on a qubit
///        list act on every listed qubit.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, SquareRootXSquaresToXAndInverseRestoresState) {
  StabilizerState state = CreateKnownState(1);

  state.SqrtX({0});
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Y'}}}), -1.0);

  state.SqrtXt({0});
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Z'}}}), 1.0);

  StabilizerState state1 = CreateKnownState(1);
  StabilizerState state2 = CreateKnownState(1);

  state1.SqrtX({0});
  state1.SqrtX({0});

  state2.X({0});
  EXPECT_DOUBLE_EQ(state1.PeekPauliExpectation({false, {{{0}, 'Z'}}}), -1.0);
  EXPECT_DOUBLE_EQ(state2.PeekPauliExpectation({false, {{{0}, 'Z'}}}), -1.0);

  StabilizerState state3 = CreateKnownState(3);
  state3.SqrtX({0, 1, 2});
  for (const std::uint16_t qubit : {0, 1, 2}) {
    EXPECT_DOUBLE_EQ(state3.PeekPauliExpectation({false, {{{qubit}, 'Y'}}}), -1.0);
  }
  state3.SqrtXt({0, 1, 2});
  for (const std::uint16_t qubit : {0, 1, 2}) {
    EXPECT_DOUBLE_EQ(state3.PeekPauliExpectation({false, {{{qubit}, 'Z'}}}), 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Every composite single-qubit gate maps Z and X to the images of its listed component gates, and VX, WY and
///        HZ on a qubit list act on every listed qubit.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, CompositeGatesMapZAndXToTheirImages) {
  TestStabilizerStateComprehensiveExpectGateImages(
      {{"VX", &StabilizerState::VX, 'Y', 1.0, 'Z', 1.0},
       {"VY", &StabilizerState::VY, 'Y', 1.0, 'Z', -1.0},
       {"VZ", &StabilizerState::VZ, 'Y', -1.0, 'Z', -1.0},
       {"WX", &StabilizerState::WX, 'X', -1.0, 'Y', -1.0},
       {"WY", &StabilizerState::WY, 'X', -1.0, 'Y', 1.0},
       {"WZ", &StabilizerState::WZ, 'X', 1.0, 'Y', 1.0},
       {"HX", &StabilizerState::HX, 'X', -1.0, 'Z', 1.0},
       {"HY", &StabilizerState::HY, 'X', -1.0, 'Z', -1.0},
       {"HZ", &StabilizerState::HZ, 'X', 1.0, 'Z', -1.0},
       {"HV", &StabilizerState::HV, 'Y', 1.0, 'X', 1.0},
       {"HVX", &StabilizerState::HVX, 'Y', -1.0, 'X', 1.0},
       {"HVY", &StabilizerState::HVY, 'Y', -1.0, 'X', -1.0},
       {"HVZ", &StabilizerState::HVZ, 'Y', 1.0, 'X', -1.0},
       {"HW", &StabilizerState::HW, 'Z', 1.0, 'Y', 1.0},
       {"HWX", &StabilizerState::HWX, 'Z', -1.0, 'Y', 1.0},
       {"HWY", &StabilizerState::HWY, 'Z', -1.0, 'Y', -1.0},
       {"HWZ", &StabilizerState::HWZ, 'Z', 1.0, 'Y', -1.0}});

  StabilizerState state = CreateKnownState(3);
  state.VX({0, 1, 2});
  for (const std::uint16_t qubit : {0, 1, 2}) {
    EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{qubit}, 'Y'}}}), 1.0);
  }
  state.WY({0, 1, 2});
  for (const std::uint16_t qubit : {0, 1, 2}) {
    EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{qubit}, 'Z'}}}), -1.0);
  }
  state.HZ({0, 1, 2});
  for (const std::uint16_t qubit : {0, 1, 2}) {
    EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{qubit}, 'X'}}}), -1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief CNOT on |+0> prepares the Bell state, CZ on |++> prepares the graph state stabilized by XZ and ZX, XCY with
///        control |-> flips its target, and a CNOT chain from |100> flips exactly the targets whose control is set.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, CnotCzAndXcyPrepareExpectedStates) {
  StabilizerState bell = CreateKnownState(2);
  bell.H({0});
  bell.CNOT({0, 1});
  EXPECT_DOUBLE_EQ(bell.PeekPauliExpectation({false, {{{0}, 'X'}, {{1}, 'X'}}}), 1.0);
  EXPECT_DOUBLE_EQ(bell.PeekPauliExpectation({false, {{{0}, 'Z'}, {{1}, 'Z'}}}), 1.0);

  StabilizerState graph = CreateKnownState(2);
  graph.H({0, 1});
  graph.CZ({0, 1});
  EXPECT_DOUBLE_EQ(graph.PeekPauliExpectation({false, {{{0}, 'X'}, {{1}, 'Z'}}}), 1.0);
  EXPECT_DOUBLE_EQ(graph.PeekPauliExpectation({false, {{{0}, 'Z'}, {{1}, 'X'}}}), 1.0);

  StabilizerState controlled = CreateKnownState(2);
  controlled.X({0});
  controlled.H({0});
  controlled.XCY({0, 1});
  EXPECT_DOUBLE_EQ(controlled.PeekPauliExpectation({false, {{{0}, 'X'}}}), -1.0);
  EXPECT_DOUBLE_EQ(controlled.PeekPauliExpectation({false, {{{1}, 'Z'}}}), -1.0);

  StabilizerState chain = CreateKnownState(3);
  chain.X({0});
  chain.CNOT({0, 1});
  chain.CNOT({1, 2});
  chain.CNOT({0, 2});
  EXPECT_DOUBLE_EQ(chain.PeekPauliExpectation({false, {{{0}, 'Z'}}}), -1.0);
  EXPECT_DOUBLE_EQ(chain.PeekPauliExpectation({false, {{{1}, 'Z'}}}), -1.0);
  EXPECT_DOUBLE_EQ(chain.PeekPauliExpectation({false, {{{2}, 'Z'}}}), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Each signed Pauli reset prepares the eigenstate of its basis with its sign, and RZ, RX and RY on a qubit list
///        leave every listed qubit in the +Y eigenstate.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, PauliResetsPrepareRequestedEigenstates) {
  StabilizerState state = CreateKnownState(1);

  state.RZ({0});
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Z'}}}), 1.0);

  state.R_Z({0});
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Z'}}}), -1.0);

  state.RX({0});
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'X'}}}), 1.0);

  state.R_X({0});
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'X'}}}), -1.0);

  state.RY({0});
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Y'}}}), 1.0);

  state.R_Y({0});
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Y'}}}), -1.0);

  StabilizerState state2 = CreateKnownState(3);
  state2.RZ({0, 1, 2});
  state2.RX({0, 1, 2});
  state2.RY({0, 1, 2});
  for (const std::uint16_t qubit : {0, 1, 2}) {
    EXPECT_DOUBLE_EQ(state2.PeekPauliExpectation({false, {{{qubit}, 'Y'}}}), 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Z measurements of |00> return the deterministic outcomes +1; the following X and then Y measurements are
///        random, return +2 or -2, and leave each qubit in the eigenstate of the reported sign.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, MeasurementOperations) {
  StabilizerState state = CreateKnownState(2);
  EXPECT_EQ(state.MZ({0, 1}), (std::vector<std::int8_t>{1, 1}));
  for (const char axis : {'X', 'Y'}) {
    SCOPED_TRACE(axis);
    const std::vector<std::int8_t> results = ((axis == 'X') ? state.MX({0, 1}) : state.MY({0, 1}));
    ASSERT_EQ(results.size(), 2U);
    for (std::uint16_t qubit = 0; qubit < 2; ++qubit) {
      EXPECT_EQ(std::abs(results[qubit]), 2) << "A random outcome is reported as +2 or -2";
      EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{qubit}, axis}}}), results[qubit] / 2.0);
    }
  }

  StabilizerState state2(1, rng);
  EXPECT_EQ(state2.MZ({0}), (std::vector<std::int8_t>{1}));
}

////////////////////////////////////////////////////////////
/// @brief H then CNOT prepares a Bell state whose two Z outcomes have the same sign, whether prepared inline or by
///        the fixture helper.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, BellStateConstruction) {
  StabilizerState state(2, rng);

  state.H({0});
  state.CNOT({0, 1});

  {
    auto results = state.MZ({0, 1});
    ASSERT_EQ(results.size(), 2U);
    EXPECT_EQ(
        (results[0] < 0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1),
        (results[1] < 0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1))
        << "Bell state qubits should have same measurement sign";
    EXPECT_EQ(std::abs(results[0]), 2) << "The first Bell-state outcome is random";
  }

  {
    StabilizerState bellState = CreateBellState();
    auto results = bellState.MZ({0, 1});
    ASSERT_EQ(results.size(), 2U);
    EXPECT_EQ(
        (results[0] < 0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1),
        (results[1] < 0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1))
        << "Bell state qubits should have same measurement sign";
    EXPECT_EQ(std::abs(results[0]), 2) << "The first Bell-state outcome is random";
  }
}

////////////////////////////////////////////////////////////
/// @brief States built on backend indices without registered coordinates return no generators, with or without a
///        coordinate restriction, including after Bell preparation.
///
/// Coordinate-labeled generator content is covered by the registered-coordinate tests.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, StabilizerGenerators) {
  StabilizerState state(2, rng);

  // Direct backend-index construction does not register logical coordinates.
  EXPECT_NO_THROW({
    const auto& generators = state.GetStabilizerGenerators();
    EXPECT_TRUE(generators.empty());
  });

  // Restricting to unregistered coordinates should also produce no coordinate-labeled output.
  std::set<QubitCoordinates> qubits = {{0, 0}, {0, 1}};
  EXPECT_NO_THROW({
    const auto& generators = state.GetStabilizerGenerators(qubits);
    EXPECT_TRUE(generators.empty());
  });

  // Directly prepared Bell state uses backend indices; coordinates have not been registered.
  StabilizerState bellState = CreateBellState();
  EXPECT_NO_THROW({
    const auto& generators = bellState.GetStabilizerGenerators();
    EXPECT_TRUE(generators.empty());
  });
}

////////////////////////////////////////////////////////////
/// @brief The measurement register starts empty and, after an MZ instruction cycle, holds both outcomes under the
///        current cycle index.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, MeasurementRegister) {
  StabilizerState state(2, rng);

  const auto& initialRegister = state.GetMeasurementRegister();
  EXPECT_TRUE(initialRegister.empty()) << "Initial measurement register should be empty";

  // Recording into `GetMeasurementRegister()` follows `ApplyInstructionCycle` (not bare `MZ`).
  InstructionCycle measurementCycle;
  measurementCycle["MZ"] = {EncodeFlatQubitIndex(0), EncodeFlatQubitIndex(1)};
  EXPECT_NO_THROW(state.ApplyInstructionCycle(measurementCycle));

  const auto& registerAfterMeasure = state.GetMeasurementRegister();
  EXPECT_FALSE(registerAfterMeasure.empty())
      << "Measurement register should hold outcomes after an MZ instruction cycle";
  const auto cycleEntryIt = registerAfterMeasure.find(state.GetCycleIndex());
  ASSERT_NE(cycleEntryIt, registerAfterMeasure.end())
      << "Expected measurement outcomes keyed by the current cycle index";
  EXPECT_EQ(cycleEntryIt->second.size(), 2u) << "Both Z-basis measurement outcomes should be recorded for this cycle";
}

////////////////////////////////////////////////////////////
/// @brief The string conversion of |0> lists the destabilizer X, the stabilizer Z and the zero row in tableau form,
///        streaming writes the same text, and a Bell state's text names its two qubits.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, StringConversion) {
  StabilizerState state(1, rng);
  const std::string text = static_cast<std::string>(state);
  EXPECT_EQ(
      text,
      "Tableau (Stabilizer Representation) for 1 qubits:\n"
      "1 | 0 | 0\n"
      "----------\n"
      "0 | 1 | 0\n"
      "----------\n"
      "0 | 0 | 0\n");

  std::ostringstream oss;
  oss << state;
  EXPECT_EQ(oss.str(), text);

  StabilizerState bellState = CreateBellState();
  EXPECT_TRUE(static_cast<std::string>(bellState).starts_with("Tableau (Stabilizer Representation) for 2 qubits:\n"));
}

////////////////////////////////////////////////////////////
/// @brief Evolving through an empty circuit layout, with or without an empty fault configuration, leaves the state
///        unchanged.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, CircuitEvolution) {
  StabilizerState state = CreateKnownState(2);
  state.H({0});
  const StabilizerState before = state;

  CircuitLayout layout;
  state.Evolve(layout);
  EXPECT_TRUE(StatesAreEquivalent(state, before));

  SampledFaultConfiguration faultConfig;
  Noise noise("Depolarizing", std::make_tuple(0.001, 0.001, 1));
  state.Evolve(layout, faultConfig, noise);
  EXPECT_TRUE(StatesAreEquivalent(state, before));
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'X'}}}), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Gates and measurements with empty qubit lists do nothing on an empty register, and H on a valid index of a
///        one-qubit state prepares |+>.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, EmptyOperationsAndValidIndexAreAccepted) {
  StabilizerState state(0, rng);
  state.H({});
  state.X({});
  EXPECT_TRUE(state.MZ({}).empty());
  EXPECT_EQ(state.GetNumQubits(), 0U);

  StabilizerState state2 = CreateKnownState(1);
  state2.H({0});
  EXPECT_DOUBLE_EQ(state2.PeekPauliExpectation({false, {{{0}, 'X'}}}), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief H then two CNOTs from qubit 0 prepare a GHZ state whose three Z outcomes agree, and CNOTs between qubits in
///        |+> leave |+++> unchanged.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, ComplexCircuitConstruction) {
  StabilizerState state(3, rng);

  state.H({0});
  state.CNOT({0, 1});
  state.CNOT({0, 2});

  auto results = state.MZ({0, 1, 2});
  ASSERT_EQ(results.size(), 3U);
  EXPECT_EQ(
      (results[0] < 0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1),
      (results[1] < 0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1))
      << "First two qubits should have same measurement sign";
  EXPECT_EQ(results[1], results[2]) << "Last two qubits should have same measurement";
  EXPECT_EQ(std::abs(results[0]), 2) << "The first GHZ outcome is random";

  StabilizerState plusState = CreateKnownState(3);
  plusState.H({0});
  plusState.H({1});
  plusState.H({2});
  plusState.CNOT({0, 1});
  plusState.CNOT({1, 2});
  for (const std::uint16_t qubit : {0, 1, 2}) {
    EXPECT_DOUBLE_EQ(plusState.PeekPauliExpectation({false, {{{qubit}, 'X'}}}), 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief H, X and Z on ten qubits prepare |-> on each, CNOTs on disjoint pairs kick the phase back so each control
///        becomes |+>, and the following Z measurements are all random.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, TenQubitParallelGatesKickBackPhase) {
  StabilizerState state(10, rng);

  state.H({0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
  state.X({0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
  state.Z({0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
  state.CNOT({0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
  for (std::uint16_t qubit = 0; qubit < 10; ++qubit) {
    EXPECT_DOUBLE_EQ(
        TestStabilizerStateComprehensivePeek(state, {false, {{{qubit}, 'X'}}}), ((qubit % 2 == 0) ? 1.0 : -1.0));
  }

  const auto results = state.MZ({0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
  ASSERT_EQ(results.size(), 10U);
  for (const std::int8_t result : results) {
    EXPECT_EQ(std::abs(result), 2) << "Z measurements of X eigenstates are random";
  }
}

////////////////////////////////////////////////////////////
/// @brief A two-qubit state grown with AddQubits matches a four-qubit state, before and after the same gates on the
///        first two qubits, and adding zero qubits keeps the count.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, AddQubitEquivalence) {
  const int N = 4;
  const int N_half = N / 2;

  StabilizerState stateFull(N, rng);
  StabilizerState stateHalf(N_half, rng);

  if (TestStabilizerStateComprehensiveTestDebugOutputEnabled()) {
    std::cout << "Initial stateFull (4 qubits):" << std::endl;
    std::cout << stateFull << std::endl;
  }

  if (TestStabilizerStateComprehensiveTestDebugOutputEnabled()) {
    std::cout << "Initial stateHalf (2 qubits):" << std::endl;
    std::cout << stateHalf << std::endl;
  }

  EXPECT_NO_THROW(stateHalf.AddQubits(N_half));

  EXPECT_EQ(stateFull.GetNumQubits(), N);
  EXPECT_EQ(stateHalf.GetNumQubits(), N);

  if (TestStabilizerStateComprehensiveTestDebugOutputEnabled()) {
    std::cout << "After adding qubits, stateHalf (4 qubits):" << std::endl;
    std::cout << stateHalf << std::endl;
  }

  // Compute the inner product - should be 1 (up to a phase)
  double innerProduct = GetStabilizerTestOverlap(stateFull, stateHalf);
  if (TestStabilizerStateComprehensiveTestDebugOutputEnabled()) {
    std::cout << "Inner product: " << innerProduct << std::endl;
  }

  EXPECT_NEAR(innerProduct, 1.0, ACCUMULATED_ROUNDING_TOLERANCE) << "Inner product should be 1";

  StabilizerState stateFull2(N, rng);
  StabilizerState stateHalf2(N_half, rng);

  if (TestStabilizerStateComprehensiveTestDebugOutputEnabled()) {
    std::cout << "Initial stateFull2 (4 qubits):" << std::endl;
    std::cout << stateFull2 << std::endl;
  }

  if (TestStabilizerStateComprehensiveTestDebugOutputEnabled()) {
    std::cout << "Initial stateHalf2 (2 qubits):" << std::endl;
    std::cout << stateHalf2 << std::endl;
  }

  EXPECT_NO_THROW(stateFull2.H({0, 1}));
  EXPECT_NO_THROW(stateHalf2.H({0, 1}));

  EXPECT_NO_THROW(stateFull2.Y({0, 1}));
  EXPECT_NO_THROW(stateHalf2.Y({0, 1}));

  EXPECT_NO_THROW(stateFull2.S({0, 1}));
  EXPECT_NO_THROW(stateHalf2.S({0, 1}));

  EXPECT_NO_THROW(stateFull2.CNOT({0, 1}));
  EXPECT_NO_THROW(stateHalf2.CNOT({0, 1}));

  if (TestStabilizerStateComprehensiveTestDebugOutputEnabled()) {
    std::cout << "After operations, stateFull2 (4 qubits):" << std::endl;
    std::cout << stateFull2 << std::endl;
  }

  if (TestStabilizerStateComprehensiveTestDebugOutputEnabled()) {
    std::cout << "After operations, stateHalf2 (2 qubits):" << std::endl;
    std::cout << stateHalf2 << std::endl;
  }

  EXPECT_NO_THROW(stateHalf2.AddQubits(N_half));

  if (TestStabilizerStateComprehensiveTestDebugOutputEnabled()) {
    std::cout << "After adding qubits, stateHalf2 (4 qubits):" << std::endl;
    std::cout << stateHalf2 << std::endl;
  }

  double innerProduct2 = GetStabilizerTestOverlap(stateFull2, stateHalf2);
  if (TestStabilizerStateComprehensiveTestDebugOutputEnabled()) {
    std::cout << "Inner product with operations: " << innerProduct2 << std::endl;
  }

  EXPECT_NEAR(innerProduct2, 1.0, ACCUMULATED_ROUNDING_TOLERANCE) << "Inner product with operations should be 1";

  uint64_t qubitsBefore = stateHalf2.GetNumQubits();
  EXPECT_NO_THROW(stateHalf2.AddQubits(0));
  EXPECT_EQ(stateHalf2.GetNumQubits(), qubitsBefore) << "Adding 0 qubits should not change count";

  EXPECT_EQ(stateHalf.GetNumQubits(), N) << "After adding qubits, state should have correct number of qubits";
  EXPECT_EQ(stateHalf2.GetNumQubits(), N) << "After adding qubits, state should have correct number of qubits";
}

////////////////////////////////////////////////////////////
/// @brief Returns whether the gate property tests should print extra diagnostics.
///
/// Enabled when `FAULTSIM_TEST_DEBUG` is set in the environment.
///
/// @return True if `FAULTSIM_TEST_DEBUG` is non-null.
////////////////////////////////////////////////////////////
static bool TestStabilizerStateGatePropertyTestDebugOutputEnabled() {
  return std::getenv("FAULTSIM_TEST_DEBUG") != nullptr;
}

////////////////////////////////////////////////////////////
/// @class StabilizerStateGatePropertyTest
/// @brief Fixture comparing gate sequences by exact stabilizer overlap, with optional diagnostics.
////////////////////////////////////////////////////////////
class StabilizerStateGatePropertyTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initializes the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      rng.seed(42);
    }

    ////////////////////////////////////////////////////////////
    /// @brief No-op fixture hook; this fixture needs no shared cleanup.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Compares the exact test-only stabilizer overlap with unity.
    ///
    /// @param state1 First state.
    /// @param state2 Second state.
    /// @return True when the overlap is within ACCUMULATED_ROUNDING_TOLERANCE of one.
    ////////////////////////////////////////////////////////////
    bool StatesAreEquivalent(const StabilizerState& state1, const StabilizerState& state2) {
      double innerProduct = GetStabilizerTestOverlap(state1, state2);
      return std::abs(innerProduct - 1.0) < ACCUMULATED_ROUNDING_TOLERANCE;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Prints string form and qubit count when debug output is enabled.
    ///
    /// No-op unless `TestStabilizerStateGatePropertyTestDebugOutputEnabled()` returns true.
    ///
    /// @param state State to describe on `std::cout`.
    /// @param name Label printed before the diagnostic lines.
    ////////////////////////////////////////////////////////////
    void PrintStateInfo(const StabilizerState& state, const std::string& name) {
      if (!TestStabilizerStateGatePropertyTestDebugOutputEnabled()) {
        return;
      }
      std::cout << "\n" << name << " state info:" << std::endl;
      std::cout << "String representation: " << static_cast<std::string>(state) << std::endl;
      std::cout << "Number of qubits: " << state.GetNumQubits() << std::endl;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Random engine used to construct simulator or circuit fixtures.
    ////////////////////////////////////////////////////////////
    std::mt19937 rng;
};

////////////////////////////////////////////////////////////
/// @brief On |0>, V matches S, H, S, H; W matches two V gates; and W matches S, H, S, H applied twice.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateGatePropertyTest, VAndWGateDefinitions) {
  // Test V = (HS)^2 equivalence step by step. The calls below execute as
  // S, H, S, H, which corresponds to product notation (HS)^2.
  StabilizerState state1(1, rng);
  StabilizerState state2(1, rng);
  StabilizerState state3(1, rng);
  StabilizerState state4(1, rng);

  state1.V({0});
  PrintStateInfo(state1, "After V");

  state2.S({0});
  PrintStateInfo(state2, "After S");
  state2.H({0});
  PrintStateInfo(state2, "After HS");
  state2.S({0});
  PrintStateInfo(state2, "After SHS");
  state2.H({0});
  PrintStateInfo(state2, "After (HS)^2");

  bool equivalent = StatesAreEquivalent(state1, state2);
  EXPECT_TRUE(equivalent) << "V should be equivalent to (HS)^2";

  if (!equivalent) {
    if (TestStabilizerStateGatePropertyTestDebugOutputEnabled()) {
      std::cout << "V and (HS)^2 are not equivalent!" << std::endl;
      std::cout << "Inner product: " << GetStabilizerTestOverlap(state1, state2) << std::endl;
    }
  }

  // Test W = V² equivalence
  state3.W({0});
  PrintStateInfo(state3, "After W");

  state4.V({0});
  PrintStateInfo(state4, "After first V");
  state4.V({0});
  PrintStateInfo(state4, "After VV");

  equivalent = StatesAreEquivalent(state3, state4);
  EXPECT_TRUE(equivalent) << "W should be equivalent to VV";

  if (!equivalent) {
    if (TestStabilizerStateGatePropertyTestDebugOutputEnabled()) {
      std::cout << "W and VV are not equivalent!" << std::endl;
      std::cout << "Inner product: " << GetStabilizerTestOverlap(state3, state4) << std::endl;
    }
  }

  // Test W = V^2 = ((HS)^2)^2 equivalence.
  StabilizerState state5(1, rng);
  StabilizerState state6(1, rng);

  state5.W({0});
  PrintStateInfo(state5, "After W (second test)");

  state6.S({0});
  state6.H({0});
  state6.S({0});
  state6.H({0});  // (HS)^2
  PrintStateInfo(state6, "After (HS)^2");
  state6.S({0});
  state6.H({0});
  state6.S({0});
  state6.H({0});  // ((HS)^2)^2
  PrintStateInfo(state6, "After ((HS)^2)^2");

  equivalent = StatesAreEquivalent(state5, state6);
  EXPECT_TRUE(equivalent) << "W should be equivalent to ((HS)^2)^2";

  if (!equivalent) {
    if (TestStabilizerStateGatePropertyTestDebugOutputEnabled()) {
      std::cout << "W and ((HS)^2)^2 are not equivalent!" << std::endl;
      std::cout << "Inner product: " << GetStabilizerTestOverlap(state5, state6) << std::endl;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief On |0>, four S gates and St followed by S both leave the state unchanged.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateGatePropertyTest, SGateProperties) {
  // Test S⁴ = I equivalence
  StabilizerState state1(1, rng);
  StabilizerState state2(1, rng);

  state1.S({0});
  PrintStateInfo(state1, "After S");
  state1.S({0});
  PrintStateInfo(state1, "After SS");
  state1.S({0});
  PrintStateInfo(state1, "After SSS");
  state1.S({0});
  PrintStateInfo(state1, "After SSSS");

  state2.I({0});
  PrintStateInfo(state2, "Identity");

  bool equivalent = StatesAreEquivalent(state1, state2);
  EXPECT_TRUE(equivalent) << "S⁴ should be equivalent to I";

  if (!equivalent) {
    if (TestStabilizerStateGatePropertyTestDebugOutputEnabled()) {
      std::cout << "S⁴ and I are not equivalent!" << std::endl;
      std::cout << "Inner product: " << GetStabilizerTestOverlap(state1, state2) << std::endl;
    }
  }

  // Test St S = I equivalence
  StabilizerState state3(1, rng);
  StabilizerState state4(1, rng);

  state3.St({0});
  PrintStateInfo(state3, "After St");
  state3.S({0});
  PrintStateInfo(state3, "After St S");

  state4.I({0});
  PrintStateInfo(state4, "Identity (second test)");

  equivalent = StatesAreEquivalent(state3, state4);
  EXPECT_TRUE(equivalent) << "St S should be equivalent to I";

  if (!equivalent) {
    if (TestStabilizerStateGatePropertyTestDebugOutputEnabled()) {
      std::cout << "St S and I are not equivalent!" << std::endl;
      std::cout << "Inner product: " << GetStabilizerTestOverlap(state3, state4) << std::endl;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief On |0>, four S gates and the sequence H, V, H, V both leave the state unchanged.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateGatePropertyTest, ComplexGateSequences) {
  // Test S-S-S-S = I equivalence
  StabilizerState state1(1, rng);
  StabilizerState state2(1, rng);

  state1.S({0});
  PrintStateInfo(state1, "After S");
  state1.S({0});
  PrintStateInfo(state1, "After S-S");
  state1.S({0});
  PrintStateInfo(state1, "After S-S-S");
  state1.S({0});
  PrintStateInfo(state1, "After S-S-S-S");

  state2.I({0});
  PrintStateInfo(state2, "Identity");

  bool equivalent = StatesAreEquivalent(state1, state2);
  EXPECT_TRUE(equivalent) << "S-S-S-S should be equivalent to I";

  if (!equivalent) {
    if (TestStabilizerStateGatePropertyTestDebugOutputEnabled()) {
      std::cout << "S-S-S-S and I are not equivalent!" << std::endl;
      std::cout << "Inner product: " << GetStabilizerTestOverlap(state1, state2) << std::endl;
    }
  }

  // H-V-H-V equals St·St = Z up to phase, so it leaves |0> unchanged.
  StabilizerState state3(1, rng);
  StabilizerState state4(1, rng);

  state3.H({0});
  PrintStateInfo(state3, "After H");
  state3.V({0});
  PrintStateInfo(state3, "After H-V");
  state3.H({0});
  PrintStateInfo(state3, "After H-V-H");
  state3.V({0});
  PrintStateInfo(state3, "After H-V-H-V");

  state4.I({0});
  PrintStateInfo(state4, "Identity (second test)");

  equivalent = StatesAreEquivalent(state3, state4);
  EXPECT_TRUE(equivalent) << "H-V-H-V should leave |0> unchanged";

  if (!equivalent) {
    if (TestStabilizerStateGatePropertyTestDebugOutputEnabled()) {
      std::cout << "H-V-H-V did not leave |0> unchanged!" << std::endl;
      std::cout << "Inner product: " << GetStabilizerTestOverlap(state3, state4) << std::endl;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief On |0>, H, X, Y and Z each applied twice leave the state unchanged.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateGatePropertyTest, BasicGateProperties) {
  // Test H² = I
  StabilizerState state1(1, rng);
  StabilizerState state2(1, rng);

  state1.H({0});
  state1.H({0});

  state2.I({0});

  bool equivalent = StatesAreEquivalent(state1, state2);
  EXPECT_TRUE(equivalent) << "H² should be equivalent to I";

  if (!equivalent) {
    if (TestStabilizerStateGatePropertyTestDebugOutputEnabled()) {
      std::cout << "H² and I are not equivalent!" << std::endl;
      std::cout << "Inner product: " << GetStabilizerTestOverlap(state1, state2) << std::endl;
    }
  }

  // Test X² = I
  StabilizerState state3(1, rng);
  StabilizerState state4(1, rng);

  state3.X({0});
  state3.X({0});

  state4.I({0});

  equivalent = StatesAreEquivalent(state3, state4);
  EXPECT_TRUE(equivalent) << "X² should be equivalent to I";

  if (!equivalent) {
    if (TestStabilizerStateGatePropertyTestDebugOutputEnabled()) {
      std::cout << "X² and I are not equivalent!" << std::endl;
      std::cout << "Inner product: " << GetStabilizerTestOverlap(state3, state4) << std::endl;
    }
  }

  // Test Y² = I
  StabilizerState state5(1, rng);
  StabilizerState state6(1, rng);

  state5.Y({0});
  state5.Y({0});

  state6.I({0});

  equivalent = StatesAreEquivalent(state5, state6);
  EXPECT_TRUE(equivalent) << "Y² should be equivalent to I";

  if (!equivalent) {
    if (TestStabilizerStateGatePropertyTestDebugOutputEnabled()) {
      std::cout << "Y² and I are not equivalent!" << std::endl;
      std::cout << "Inner product: " << GetStabilizerTestOverlap(state5, state6) << std::endl;
    }
  }

  // Test Z² = I
  StabilizerState state7(1, rng);
  StabilizerState state8(1, rng);

  state7.Z({0});
  state7.Z({0});

  state8.I({0});

  equivalent = StatesAreEquivalent(state7, state8);
  EXPECT_TRUE(equivalent) << "Z² should be equivalent to I";

  if (!equivalent) {
    if (TestStabilizerStateGatePropertyTestDebugOutputEnabled()) {
      std::cout << "Z² and I are not equivalent!" << std::endl;
      std::cout << "Inner product: " << GetStabilizerTestOverlap(state7, state8) << std::endl;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Measuring |0> in Z, |+> and |-> in X, and |+i> in Y returns one outcome, the eigenvalue of the prepared
///        state.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateGatePropertyTest, PauliEigenstateMeasurementsReturnPreparedSigns) {
  // Test measuring |0⟩ in Z basis should give +1
  StabilizerState state1(1, rng);
  // |0⟩ is the default state

  auto results = state1.MZ({0});
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0], 1);

  // Test measuring |+⟩ in X basis should give +1
  StabilizerState state2(1, rng);
  state2.H({0});  // |+⟩

  auto results2 = state2.MX({0});
  ASSERT_EQ(results2.size(), 1);
  EXPECT_EQ(results2[0], 1);

  // Test measuring |-⟩ in X basis should give -1
  StabilizerState state3(1, rng);
  state3.H({0});
  state3.Z({0});  // |-⟩

  auto results3 = state3.MX({0});
  ASSERT_EQ(results3.size(), 1);
  EXPECT_EQ(results3[0], -1);

  // Test measuring |+i⟩ in Y basis should give +1
  StabilizerState state4(1, rng);
  state4.H({0});
  state4.S({0});  // |+i⟩

  auto results4 = state4.MY({0});
  ASSERT_EQ(results4.size(), 1);
  EXPECT_EQ(results4[0], 1);
}

////////////////////////////////////////////////////////////
/// @class StabilizerStateOperationTest
/// @brief Fixture for stabilizer construction, dispatch, measurement and gate-equivalence tests.
///
/// Seeds the construction RNG and supplies local state-preparation and comparison
/// helpers. States are owned by individual tests; teardown performs no cleanup.
////////////////////////////////////////////////////////////
class StabilizerStateOperationTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initializes the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      rng.seed(42);
    }

    ////////////////////////////////////////////////////////////
    /// @brief No-op fixture hook; this fixture needs no shared cleanup.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Creates a stabilizer state with deterministic RNG state for reproducible tests.
    ///
    /// @param numQubits Number of qubits in the test state.
    /// @return A reproducibly initialized stabilizer state.
    ////////////////////////////////////////////////////////////
    StabilizerState CreateKnownState(std::size_t numQubits) {
      StabilizerState state(numQubits, rng);
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Checks state equivalence with an exact commuting-projector overlap.
    ///
    /// @param state1 The first state to compare.
    /// @param state2 The second state to compare.
    /// @return True when the absolute overlap differs from one by less than ACCUMULATED_ROUNDING_TOLERANCE.
    ////////////////////////////////////////////////////////////
    bool StatesAreEquivalent(const StabilizerState& state1, const StabilizerState& state2) {
      double innerProduct = GetStabilizerTestOverlap(state1, state2);
      return std::abs(innerProduct - 1.0) < ACCUMULATED_ROUNDING_TOLERANCE;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Creates a single-qubit computational zero state for these tests.
    ///
    /// @return A stabilizer state representing `|0>`.
    ////////////////////////////////////////////////////////////
    StabilizerState CreateZeroState() {
      StabilizerState state(1, rng);
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Prepares the -Z eigenstate on one qubit.
    ///
    /// @return One-qubit |1> state.
    ////////////////////////////////////////////////////////////
    StabilizerState CreateOneState() {
      StabilizerState state(1, rng);
      state.X({0});  // |1⟩ = X|0⟩
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Prepares the +X eigenstate on one qubit.
    ///
    /// @return One-qubit |+> state.
    ////////////////////////////////////////////////////////////
    StabilizerState CreatePlusState() {
      StabilizerState state(1, rng);
      state.H({0});  // |+⟩ = H|0⟩
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Prepares the -X eigenstate on one qubit.
    ///
    /// @return One-qubit |-> state.
    ////////////////////////////////////////////////////////////
    StabilizerState CreateMinusState() {
      StabilizerState state(1, rng);
      state.H({0});
      state.Z({0});  // |-⟩ = ZH|0⟩
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Prepares the +Y eigenstate on one qubit.
    ///
    /// @return One-qubit |+i> state.
    ////////////////////////////////////////////////////////////
    StabilizerState CreatePlusIState() {
      StabilizerState state(1, rng);
      state.H({0});
      state.S({0});  // |+i⟩ = SH|0⟩
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Prepares the -Y eigenstate on one qubit.
    ///
    /// @return One-qubit |-i> state.
    ////////////////////////////////////////////////////////////
    StabilizerState CreateMinusIState() {
      StabilizerState state(1, rng);
      state.H({0});
      state.S({0});
      state.Z({0});  // |-i⟩ = ZSH|0⟩
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Prepares a positive Bell pair with H followed by CNOT.
    ///
    /// @return Two-qubit (|00> + |11>) / sqrt(2) state.
    ////////////////////////////////////////////////////////////
    StabilizerState CreateBellState() {
      StabilizerState state(2, rng);
      state.H({0});
      state.CNOT({0, 1});
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Random engine used to construct simulator or circuit fixtures.
    ////////////////////////////////////////////////////////////
    std::mt19937 rng;
};

////////////////////////////////////////////////////////////
/// @brief States report their constructed qubit count, and a chain of single-qubit gates, CNOT, CZ and measurements
///        on two qubits gives the analytically expected stabilizers and outcomes after every step.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateOperationTest, BasicConstructionAndOperations) {
  for (std::size_t n = 1; n <= 5; ++n) {
    const StabilizerState sized(n, rng);
    EXPECT_EQ(sized.GetNumQubits(), n);
  }

  StabilizerState state(2, rng);
  state.H({0});
  EXPECT_DOUBLE_EQ(TestStabilizerStateComprehensivePeek(state, {false, {{{0}, 'X'}}}), 1.0);
  state.X({0});
  EXPECT_DOUBLE_EQ(TestStabilizerStateComprehensivePeek(state, {false, {{{0}, 'X'}}}), 1.0);
  state.Y({0});
  EXPECT_DOUBLE_EQ(TestStabilizerStateComprehensivePeek(state, {false, {{{0}, 'X'}}}), -1.0);
  state.Z({0});
  EXPECT_DOUBLE_EQ(TestStabilizerStateComprehensivePeek(state, {false, {{{0}, 'X'}}}), 1.0);
  state.S({0});
  EXPECT_DOUBLE_EQ(TestStabilizerStateComprehensivePeek(state, {false, {{{0}, 'Y'}}}), 1.0);
  state.V({0});
  EXPECT_DOUBLE_EQ(TestStabilizerStateComprehensivePeek(state, {false, {{{0}, 'X'}}}), -1.0);
  state.W({0});
  EXPECT_DOUBLE_EQ(TestStabilizerStateComprehensivePeek(state, {false, {{{0}, 'Y'}}}), 1.0);
  state.CNOT({0, 1});
  EXPECT_DOUBLE_EQ(TestStabilizerStateComprehensivePeek(state, {false, {{{0}, 'Y'}, {{1}, 'X'}}}), 1.0);
  EXPECT_DOUBLE_EQ(TestStabilizerStateComprehensivePeek(state, {false, {{{0}, 'Z'}, {{1}, 'Z'}}}), 1.0);
  state.CZ({0, 1});
  EXPECT_DOUBLE_EQ(TestStabilizerStateComprehensivePeek(state, {false, {{{0}, 'X'}, {{1}, 'Y'}}}), -1.0);
  EXPECT_DOUBLE_EQ(TestStabilizerStateComprehensivePeek(state, {false, {{{0}, 'Z'}, {{1}, 'Z'}}}), 1.0);

  const std::vector<std::int8_t> zOutcomes = state.MZ({0, 1});
  ASSERT_EQ(zOutcomes.size(), 2U);
  EXPECT_EQ(std::abs(zOutcomes[0]), 2);
  EXPECT_EQ((zOutcomes[0] < 0), (zOutcomes[1] < 0));
  for (const char axis : {'X', 'Y'}) {
    SCOPED_TRACE(axis);
    const std::vector<std::int8_t> outcomes = ((axis == 'X') ? state.MX({0, 1}) : state.MY({0, 1}));
    ASSERT_EQ(outcomes.size(), 2U);
    for (const std::int8_t outcome : outcomes) {
      EXPECT_EQ(std::abs(outcome), 2);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief ApplyOperation dispatches every single-qubit gate and reset name to the member of the same name: from |0>,
///        |+> and |+i>, both give the same state.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateOperationTest, NamedSingleQubitOperationsMatchDirectCalls) {
  const std::vector<std::pair<std::string, TestStabilizerStateComprehensiveGate>> operations = {
      {"I", &StabilizerState::I},         {"X", &StabilizerState::X},           {"Y", &StabilizerState::Y},
      {"Z", &StabilizerState::Z},         {"H", &StabilizerState::H},           {"S", &StabilizerState::S},
      {"St", &StabilizerState::St},       {"V", &StabilizerState::V},           {"W", &StabilizerState::W},
      {"SqrtX", &StabilizerState::SqrtX}, {"SqrtXt", &StabilizerState::SqrtXt}, {"VX", &StabilizerState::VX},
      {"VY", &StabilizerState::VY},       {"VZ", &StabilizerState::VZ},         {"WX", &StabilizerState::WX},
      {"WY", &StabilizerState::WY},       {"WZ", &StabilizerState::WZ},         {"HX", &StabilizerState::HX},
      {"HY", &StabilizerState::HY},       {"HZ", &StabilizerState::HZ},         {"HV", &StabilizerState::HV},
      {"HVX", &StabilizerState::HVX},     {"HVY", &StabilizerState::HVY},       {"HVZ", &StabilizerState::HVZ},
      {"HW", &StabilizerState::HW},       {"HWX", &StabilizerState::HWX},       {"HWY", &StabilizerState::HWY},
      {"HWZ", &StabilizerState::HWZ},     {"RZ", &StabilizerState::RZ},         {"R_Z", &StabilizerState::R_Z},
      {"RX", &StabilizerState::RX},       {"R_X", &StabilizerState::R_X},       {"RY", &StabilizerState::RY},
      {"R_Y", &StabilizerState::R_Y}};
  const std::vector<std::vector<std::string>> preparations = {{}, {"H"}, {"H", "S"}};
  std::unordered_map<std::uint64_t, std::int8_t> measurementRegister;
  for (const auto& [name, operation] : operations) {
    for (const auto& preparation : preparations) {
      SCOPED_TRACE(name + " after " + std::to_string(preparation.size()) + " preparation gates");
      StabilizerState named(1, std::mt19937(31));
      StabilizerState direct(1, std::mt19937(31));
      for (const auto& gate : preparation) {
        named.ApplyOperation(gate, {0}, measurementRegister);
        direct.ApplyOperation(gate, {0}, measurementRegister);
      }
      named.ApplyOperation(name, {0}, measurementRegister);
      (direct.*operation)({0});
      EXPECT_TRUE(StatesAreEquivalent(named, direct));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief CNOT flips only its target, so CNOT(1, 0) on |01> gives |11> and CNOT(0, 1) then gives |10>, and CZ gives
///        the same state with either qubit listed first.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateOperationTest, CnotOrientationAndCzSymmetry) {
  StabilizerState cnot = CreateKnownState(2);
  cnot.X({1});
  cnot.CNOT({1, 0});
  EXPECT_DOUBLE_EQ(TestStabilizerStateComprehensivePeek(cnot, {false, {{{0}, 'Z'}}}), -1.0);
  EXPECT_DOUBLE_EQ(TestStabilizerStateComprehensivePeek(cnot, {false, {{{1}, 'Z'}}}), -1.0);
  cnot.CNOT({0, 1});
  EXPECT_DOUBLE_EQ(TestStabilizerStateComprehensivePeek(cnot, {false, {{{0}, 'Z'}}}), -1.0);
  EXPECT_DOUBLE_EQ(TestStabilizerStateComprehensivePeek(cnot, {false, {{{1}, 'Z'}}}), 1.0);

  StabilizerState forward = CreateKnownState(2);
  StabilizerState reversed = CreateKnownState(2);
  forward.H({0, 1});
  reversed.H({0, 1});
  forward.CZ({0, 1});
  reversed.CZ({1, 0});
  EXPECT_TRUE(StatesAreEquivalent(forward, reversed));
  EXPECT_DOUBLE_EQ(TestStabilizerStateComprehensivePeek(forward, {false, {{{0}, 'X'}, {{1}, 'Z'}}}), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Measuring |1> in Z, |-> in X and |-i> in Y returns the deterministic outcome -1, and repeating a Z
///        measurement of |00> returns the same outcomes +1.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateOperationTest, MeasurementOperations) {
  StabilizerState one = CreateOneState();
  EXPECT_EQ(one.MZ({0}), (std::vector<std::int8_t>{-1}));

  StabilizerState minus = CreateMinusState();
  EXPECT_EQ(minus.MX({0}), (std::vector<std::int8_t>{-1}));

  StabilizerState minusI = CreateMinusIState();
  EXPECT_EQ(minusI.MY({0}), (std::vector<std::int8_t>{-1}));

  StabilizerState state(2, rng);
  EXPECT_EQ(state.MZ({0, 1}), (std::vector<std::int8_t>{1, 1}));
  EXPECT_EQ(state.MZ({0, 1}), (std::vector<std::int8_t>{1, 1}));
}

////////////////////////////////////////////////////////////
/// @brief H then two CNOTs from qubit 0 prepare a GHZ state whose three Z outcomes agree.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateOperationTest, GHZStateConstruction) {
  // Test GHZ state |000⟩ + |111⟩ construction
  StabilizerState state(3, rng);

  EXPECT_NO_THROW(state.H({0}));

  EXPECT_NO_THROW(state.CNOT({0, 1}));
  EXPECT_NO_THROW(state.CNOT({0, 2}));

  EXPECT_NO_THROW({
    auto results = state.MZ({0, 1, 2});
    EXPECT_EQ(results.size(), 3);
    EXPECT_EQ(
        (results[0] < 0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1),
        (results[1] < 0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1))
        << "First two qubits should have same measurement sign";
    EXPECT_EQ(results[1], results[2]) << "Last two qubits should have same measurement";
    // Results may be deterministic (+/-1) or random-collapse encoded (+/-2).
    EXPECT_TRUE(std::abs(results[0]) == 1 || std::abs(results[0]) == 2) << "GHZ state measurement should be ±1 or ±2";
  });
}

////////////////////////////////////////////////////////////
/// @brief On |0>, V matches H followed by St, and S, H, S, H gives a state whose overlap with |0> is one over the
///        square root of two.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateOperationTest, RepresentativeGateSequences) {
  // V is equivalent to applying H followed by St in the FaultSim convention.
  StabilizerState state1(1, rng);
  StabilizerState state2(1, rng);

  state1.V({0});
  state2.H({0});
  state2.St({0});

  double innerProduct = GetStabilizerTestOverlap(state1, state2);
  EXPECT_NEAR(innerProduct, 1.0, LOOSE_OVERLAP_TOLERANCE) << "V and H followed by St should be equivalent";

  // S-H-S-H maps |0> to a state with equal computational-basis probabilities.
  StabilizerState state3(1, rng);
  StabilizerState state4(1, rng);

  state3.S({0});
  state3.H({0});
  state3.S({0});
  state3.H({0});  // S-H-S-H

  state4.I({0});

  double innerProduct2 = GetStabilizerTestOverlap(state3, state4);
  EXPECT_NEAR(innerProduct2, std::sqrt(0.5), ROUNDING_TOLERANCE);
}
