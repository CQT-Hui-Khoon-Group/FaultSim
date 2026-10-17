////////////////////////////////////////////////////////////
/// @file test_stabilizer_state_comprehensive.cpp
/// @brief Tests for StabilizerState class
///
/// Covers representative gate dispatch, selected state-equivalence checks, Bell/GHZ
/// measurement correlations, generator access, register growth, and the consolidated
/// reset/phase regression cases. Signed Pauli expectations and the test-only exact
/// stabilizer overlap are used where equivalence is asserted; smoke cases remain
/// separate from full operator-equivalence checks.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Noise/Noise.hpp>
#include <stabilizer_test_helpers.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <cmath>
#include <complex>
#include <cstdlib>
#include <gtest/gtest.h>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <vector>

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
/// @brief Test fixture for  StabilizerState tests
///
/// Seeds the construction RNG and supplies local state-preparation and comparison
/// helpers. States are owned by individual tests; teardown performs no cleanup.
////////////////////////////////////////////////////////////
class StabilizerStateComprehensiveTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initialize the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      // Set up any common test data
      rng.seed(42);  // Fixed seed for reproducible tests
    }

    ////////////////////////////////////////////////////////////
    /// @brief No-op fixture hook; this fixture needs no shared cleanup.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      // Clean up any test data
    }

    ////////////////////////////////////////////////////////////
    /// @brief Construct an all-zero register with coordinates matching backend indices.
    ///
    /// @param numQubits Number of qubits in the test state.
    /// @return State initialized using the fixture RNG and registered coordinates.
    ////////////////////////////////////////////////////////////
    StabilizerState CreateKnownState(std::size_t numQubits) {
      StabilizerState state(0, rng);
      for (std::uint16_t qubit = 0; qubit < numQubits; ++qubit)
        state.AddQubits({{qubit}});
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Checks whether two stabilizer states are effectively identical.
    ///
    /// Uses the inner product as a compact equivalence check for the purposes of
    /// these unit tests.
    ///
    /// @param state1 The first state to compare.
    /// @param state2 The second state to compare.
    /// @return True if the states are equivalent within numerical tolerance.
    ////////////////////////////////////////////////////////////
    bool StatesAreEquivalent(const StabilizerState& state1, const StabilizerState& state2) {
      // The inner product is sufficient for these pure stabilizer-state equivalence checks.
      double innerProduct = GetStabilizerTestOverlap(state1, state2);
      return std::abs(innerProduct - 1.0) < 1e-10;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Prepares a Bell state on two qubits using H then CNOT from computational basis.
    ///
    /// @return Two-qubit stabilizer state equivalent to entangling qubit 0 with qubit 1.
    ////////////////////////////////////////////////////////////
    StabilizerState CreateBellState() {
      StabilizerState state(2, rng);
      // |00⟩ state
      // Apply H to first qubit, then CNOT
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
/// @brief Test basic construction and initialization
///
/// This test checks that StabilizerState objects can be constructed
/// correctly with different numbers of qubits and that basic properties
/// are set correctly.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, BasicConstruction) {
  // Test single qubit
  EXPECT_NO_THROW({
    StabilizerState state(1, rng);
    EXPECT_EQ(state.GetNumQubits(), 1);
  });

  // Test multiple qubits
  for (std::size_t n = 2; n <= 5; ++n) {
    EXPECT_NO_THROW({
      StabilizerState state(n, rng);
      EXPECT_EQ(state.GetNumQubits(), n);
    });
  }

  // Test default construction
  EXPECT_NO_THROW({
    StabilizerState state;
    EXPECT_EQ(state.GetNumQubits(), 1);
  });
}

////////////////////////////////////////////////////////////
/// @brief Test Pauli gate operations and their properties
///
/// Checks Pauli dispatch and compares X² with the initial one-qubit state.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, PauliDispatchAndXSquaredOnZeroState) {
  StabilizerState state(1, rng);

  // Test X gate
  EXPECT_NO_THROW(state.X({0}));

  // Test Y gate
  EXPECT_NO_THROW(state.Y({0}));

  // Test Z gate
  EXPECT_NO_THROW(state.Z({0}));

  // Test identity gate
  EXPECT_NO_THROW(state.I({0}));

  // Test that applying a gate twice should return to original state (for some gates)
  // Compare the X² result with an unchanged one-qubit state.
  StabilizerState state2(1, rng);
  StabilizerState state2b(1, rng);
  state2.X({0});
  state2.X({0});  // X² = I
  EXPECT_TRUE(StatesAreEquivalent(state2, state2b));

  // Test multiple qubits
  StabilizerState state3(3, rng);
  EXPECT_NO_THROW(state3.X({0, 1, 2}));
  EXPECT_NO_THROW(state3.Y({0, 1, 2}));
  EXPECT_NO_THROW(state3.Z({0, 1, 2}));
}

////////////////////////////////////////////////////////////
/// @brief Test Hadamard gate and its properties
///
/// Checks +X after H, +Z after H², and +X on each qubit after parallel H gates.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, HadamardPreparesPlusAndSquaresToIdentity) {
  StabilizerState state = CreateKnownState(1);

  // Test H gate
  EXPECT_NO_THROW(state.H({0}));
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'X'}}}), 1.0);

  // Test H² = I property
  StabilizerState state2 = CreateKnownState(1);
  state2.H({0});
  state2.H({0});  // H² = I
  EXPECT_DOUBLE_EQ(state2.PeekPauliExpectation({false, {{{0}, 'Z'}}}), 1.0);

  // Test multiple qubits
  StabilizerState state3 = CreateKnownState(3);
  EXPECT_NO_THROW(state3.H({0, 1, 2}));
  for (const std::uint16_t qubit : {0, 1, 2}) {
    EXPECT_DOUBLE_EQ(state3.PeekPauliExpectation({false, {{{qubit}, 'X'}}}), 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Test S gate and its properties
///
/// Checks the +X → +Y → -X → -Y → +X orbit and reversal by St.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, SRotatesPauliEigenstatesAndStReverses) {
  StabilizerState state = CreateKnownState(1);
  state.H({0});

  // Test S gate
  EXPECT_NO_THROW(state.S({0}));
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Y'}}}), 1.0);

  // Test S⁴ = I property
  StabilizerState state2 = CreateKnownState(1);
  state2.H({0});
  state2.S({0});
  EXPECT_DOUBLE_EQ(state2.PeekPauliExpectation({false, {{{0}, 'Y'}}}), 1.0);
  state2.S({0});
  EXPECT_DOUBLE_EQ(state2.PeekPauliExpectation({false, {{{0}, 'X'}}}), -1.0);
  state2.S({0});
  EXPECT_DOUBLE_EQ(state2.PeekPauliExpectation({false, {{{0}, 'Y'}}}), -1.0);
  state2.S({0});  // S⁴ = I
  EXPECT_DOUBLE_EQ(state2.PeekPauliExpectation({false, {{{0}, 'X'}}}), 1.0);

  // Test St gate (S†)
  EXPECT_NO_THROW(state.St({0}));
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'X'}}}), 1.0);

  // Test multiple qubits
  StabilizerState state3 = CreateKnownState(3);
  EXPECT_NO_THROW(state3.S({0, 1, 2}));
  EXPECT_NO_THROW(state3.St({0, 1, 2}));
}

////////////////////////////////////////////////////////////
/// @brief Test V and W gates under the FaultSim Clifford convention.
///
/// This test checks the current FaultSim convention: V is equivalent to
/// applying H then St, and W is equivalent to applying V twice.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, VAndWGates) {
  StabilizerState state(1, rng);

  // Test native V and W gates.
  EXPECT_NO_THROW(state.V({0}));

  EXPECT_NO_THROW(state.W({0}));

  // Test equivalence: V should match H followed by St.
  StabilizerState state1(1, rng);
  StabilizerState state2(1, rng);

  state1.V({0});
  state2.H({0});
  state2.St({0});
  EXPECT_TRUE(StatesAreEquivalent(state1, state2)) << "V should be equivalent to H followed by St";

  // Test equivalence: W should be equivalent to V followed by V.
  StabilizerState state3(1, rng);
  StabilizerState state4(1, rng);

  state3.W({0});
  state4.V({0});
  state4.V({0});
  EXPECT_TRUE(StatesAreEquivalent(state3, state4)) << "W should be equivalent to V followed by V";

  // Test multiple qubits
  StabilizerState state5(3, rng);
  EXPECT_NO_THROW(state5.V({0, 1, 2}));
  EXPECT_NO_THROW(state5.W({0, 1, 2}));
}

////////////////////////////////////////////////////////////
/// @brief Test square root gates
///
/// Checks the -Y eigenstate after SqrtX, recovery by SqrtXt, and -Z after SqrtX².
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, SquareRootXSquaresToXAndInverseRestoresState) {
  StabilizerState state = CreateKnownState(1);

  // Test SqrtX gate
  EXPECT_NO_THROW(state.SqrtX({0}));
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Y'}}}), -1.0);

  // Test SqrtXt gate (SqrtX†)
  EXPECT_NO_THROW(state.SqrtXt({0}));
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Z'}}}), 1.0);

  // Test that SqrtX² = X
  StabilizerState state1 = CreateKnownState(1);
  StabilizerState state2 = CreateKnownState(1);

  state1.SqrtX({0});
  state1.SqrtX({0});  // SqrtX²

  state2.X({0});
  EXPECT_DOUBLE_EQ(state1.PeekPauliExpectation({false, {{{0}, 'Z'}}}), -1.0);
  EXPECT_DOUBLE_EQ(state2.PeekPauliExpectation({false, {{{0}, 'Z'}}}), -1.0);

  // Test multiple qubits
  StabilizerState state3 = CreateKnownState(3);
  EXPECT_NO_THROW(state3.SqrtX({0, 1, 2}));
  EXPECT_NO_THROW(state3.SqrtXt({0, 1, 2}));
}

////////////////////////////////////////////////////////////
/// @brief Test composite gates (VX, VY, VZ, etc.)
///
/// Checks that the listed composite operations complete without exceptions.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, CompositeGateDispatchSmoke) {
  StabilizerState state(1, rng);

  // Test VX dispatch (X followed by V).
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

  // Test HX dispatch (X followed by H).
  EXPECT_NO_THROW(state.HX({0}));

  // Test HY gate
  EXPECT_NO_THROW(state.HY({0}));

  // Test HZ gate
  EXPECT_NO_THROW(state.HZ({0}));

  // Test HV gate
  EXPECT_NO_THROW(state.HV({0}));

  // Test HVX gate
  EXPECT_NO_THROW(state.HVX({0}));

  // Test HVY gate
  EXPECT_NO_THROW(state.HVY({0}));

  // Test HVZ gate
  EXPECT_NO_THROW(state.HVZ({0}));

  // Test HW gate
  EXPECT_NO_THROW(state.HW({0}));

  // Test HWX gate
  EXPECT_NO_THROW(state.HWX({0}));

  // Test HWY gate
  EXPECT_NO_THROW(state.HWY({0}));

  // Test HWZ gate
  EXPECT_NO_THROW(state.HWZ({0}));

  // Test multiple qubits
  StabilizerState state2(3, rng);
  EXPECT_NO_THROW(state2.VX({0, 1, 2}));
  EXPECT_NO_THROW(state2.WY({0, 1, 2}));
  EXPECT_NO_THROW(state2.HZ({0, 1, 2}));
}

////////////////////////////////////////////////////////////
/// @brief Test two-qubit gates
///
/// Checks CNOT, CZ, and XCY dispatch without comparing resulting states.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, CnotCzAndXcyDispatchSmoke) {
  StabilizerState state(2, rng);

  // Test CNOT gate
  EXPECT_NO_THROW(state.CNOT({0, 1}));

  // Test CZ gate
  EXPECT_NO_THROW(state.CZ({0, 1}));

  // Test XCY gate
  EXPECT_NO_THROW(state.XCY({0, 1}));

  // Test multiple CNOT operations
  StabilizerState state2(3, rng);
  EXPECT_NO_THROW(state2.CNOT({0, 1}));
  EXPECT_NO_THROW(state2.CNOT({1, 2}));
  EXPECT_NO_THROW(state2.CNOT({0, 2}));
}

////////////////////////////////////////////////////////////
/// @brief Test reset operations
///
/// Checks the requested eigenvalue after each signed Pauli reset and parallel +Y reset.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, PauliResetsPrepareRequestedEigenstates) {
  StabilizerState state = CreateKnownState(1);

  // Test +Z reset
  EXPECT_NO_THROW(state.RZ({0}));
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Z'}}}), 1.0);

  // Test -Z reset
  EXPECT_NO_THROW(state.R_Z({0}));
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Z'}}}), -1.0);

  // Test +X reset
  EXPECT_NO_THROW(state.RX({0}));
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'X'}}}), 1.0);

  // Test -X reset
  EXPECT_NO_THROW(state.R_X({0}));
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'X'}}}), -1.0);

  // Test +Y reset
  EXPECT_NO_THROW(state.RY({0}));
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Y'}}}), 1.0);

  // Test -Y reset
  EXPECT_NO_THROW(state.R_Y({0}));
  EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'Y'}}}), -1.0);

  // Test multiple qubits
  StabilizerState state2 = CreateKnownState(3);
  EXPECT_NO_THROW(state2.RZ({0, 1, 2}));
  EXPECT_NO_THROW(state2.RX({0, 1, 2}));
  EXPECT_NO_THROW(state2.RY({0, 1, 2}));
  for (const std::uint16_t qubit : {0, 1, 2}) {
    EXPECT_DOUBLE_EQ(state2.PeekPauliExpectation({false, {{{qubit}, 'Y'}}}), 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Test measurement operations
///
/// This test checks that measurement operations (MX, MY, MZ) match expected behavior
/// and return valid measurement outcomes.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, MeasurementOperations) {
  StabilizerState state(2, rng);

  // Test Z measurement
  EXPECT_NO_THROW({
    auto results = state.MZ({0, 1});
    EXPECT_EQ(results.size(), 2);
    for (int result : results) {
      EXPECT_TRUE(std::abs(result) == 1 || std::abs(result) == 2)
          << "Z measurement result should be ±1 (deterministic) or ±2 (random), got " << result;
    }
  });

  // Test X measurement
  EXPECT_NO_THROW({
    auto results = state.MX({0, 1});
    EXPECT_EQ(results.size(), 2);
    for (int result : results) {
      EXPECT_TRUE(std::abs(result) == 1 || std::abs(result) == 2)
          << "X measurement result should be ±1 (deterministic) or ±2 (random), got " << result;
    }
  });

  // Test Y measurement
  EXPECT_NO_THROW({
    auto results = state.MY({0, 1});
    EXPECT_EQ(results.size(), 2);
    for (int result : results) {
      EXPECT_TRUE(std::abs(result) == 1 || std::abs(result) == 2)
          << "Y measurement result should be ±1 (deterministic) or ±2 (random), got " << result;
    }
  });

  // Test single qubit measurement
  StabilizerState state2(1, rng);
  EXPECT_NO_THROW({
    auto results = state2.MZ({0});
    EXPECT_EQ(results.size(), 1);
    EXPECT_TRUE(std::abs(results[0]) == 1 || std::abs(results[0]) == 2)
        << "Single qubit Z measurement result should be ±1 or ±2, got " << results[0];
  });
}

////////////////////////////////////////////////////////////
/// @brief Test Bell state construction
///
/// This test checks that we can construct Bell states correctly
/// using the standard circuit: H on first qubit, then CNOT.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, BellStateConstruction) {
  // Test Bell state |00⟩ + |11⟩ construction
  StabilizerState state(2, rng);

  // Apply H to first qubit
  EXPECT_NO_THROW(state.H({0}));

  // Apply CNOT with first qubit as control
  EXPECT_NO_THROW(state.CNOT({0, 1}));

  // Test that we can measure the state
  EXPECT_NO_THROW({
    auto results = state.MZ({0, 1});
    EXPECT_EQ(results.size(), 2);
    // In a Bell state, both qubits should have the same measurement outcome
    EXPECT_EQ(
        (results[0] < 0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1),
        (results[1] < 0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1))
        << "Bell state qubits should have same measurement sign";
    // Results may be deterministic (+/-1) or random-collapse encoded (+/-2).
    EXPECT_TRUE(std::abs(results[0]) == 1 || std::abs(results[0]) == 2) << "Bell state measurement should be ±1 or ±2";
  });

  // Test using helper function
  EXPECT_NO_THROW({
    StabilizerState bellState = CreateBellState();
    auto results = bellState.MZ({0, 1});
    EXPECT_EQ(results.size(), 2);
    EXPECT_EQ(
        (results[0] < 0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1),
        (results[1] < 0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1))
        << "Bell state qubits should have same measurement sign";
    EXPECT_TRUE(std::abs(results[0]) == 1 || std::abs(results[0]) == 2) << "Bell state measurement should be ±1 or ±2";
  });
}

////////////////////////////////////////////////////////////
/// @brief Test stabilizer generators
///
/// This test checks the no-throw API path for direct backend-index states.
/// Coordinate-labeled generator content is covered by the dedicated registered-coordinate tests.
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
/// @brief Test measurement register
///
/// This test checks that the measurement register matches expected behavior
/// and stores measurement results as expected.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, MeasurementRegister) {
  StabilizerState state(2, rng);

  // Test initial measurement register (should be empty)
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
/// @brief Test string conversion and output
///
/// This test checks that string conversion and stream output match expected behavior.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, StringConversion) {
  StabilizerState state(1, rng);

  // Test string conversion
  EXPECT_NO_THROW({
    std::string str = static_cast<std::string>(state);
    EXPECT_FALSE(str.empty()) << "String conversion should produce non-empty string";
  });

  // Test stream insertion
  EXPECT_NO_THROW({
    std::ostringstream oss;
    oss << state;
    EXPECT_FALSE(oss.str().empty()) << "Stream insertion should produce non-empty string";
  });

  // Test with Bell state
  StabilizerState bellState = CreateBellState();
  EXPECT_NO_THROW({
    std::string str = static_cast<std::string>(bellState);
    EXPECT_FALSE(str.empty());
  });
}

////////////////////////////////////////////////////////////
/// @brief Test circuit evolution
///
/// This test checks that an empty circuit-layout batch is accepted as a no-op.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, CircuitEvolution) {
  StabilizerState state(2, rng);

  // Empty layout exercises the no-op Evolve path.
  CircuitLayout layout;

  // Test evolution without faults
  EXPECT_NO_THROW({ state.Evolve(layout); });

  // Test evolution with empty fault configuration (noise ignored on stabilizer backend)
  SampledFaultConfiguration faultConfig;
  Noise noise("Depolarizing", std::make_tuple(0.001, 0.001, 1));
  EXPECT_NO_THROW({ state.Evolve(layout, faultConfig, noise); });
}

////////////////////////////////////////////////////////////
/// @brief Test gate equivalences
///
/// This test checks that certain gate combinations are equivalent
/// to single gates, following quantum circuit identities.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, GateEquivalences) {
  // Test Z = SS equivalence
  StabilizerState state1(1, rng);
  StabilizerState state2(1, rng);

  state1.Z({0});
  state2.S({0});
  state2.S({0});  // SS = Z
  EXPECT_TRUE(StatesAreEquivalent(state1, state2)) << "Z should be equivalent to SS";

  // Test HXH = Z equivalence
  StabilizerState state3(1, rng);
  StabilizerState state4(1, rng);

  state3.H({0});
  state3.X({0});
  state3.H({0});  // HXH = Z

  state4.Z({0});
  EXPECT_TRUE(StatesAreEquivalent(state3, state4)) << "HXH should be equivalent to Z";

  // Test HZH = X equivalence
  StabilizerState state5(1, rng);
  StabilizerState state6(1, rng);

  state5.H({0});
  state5.Z({0});
  state5.H({0});  // HZH = X

  state6.X({0});
  EXPECT_TRUE(StatesAreEquivalent(state5, state6)) << "HZH should be equivalent to X";
}

////////////////////////////////////////////////////////////
/// @brief Verify empty operation lists and a valid qubit index are accepted.
///
/// No invalid-index operation is executed by this test.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, EmptyOperationsAndValidIndexAreAccepted) {
  // Test operations on empty state
  StabilizerState state(0, rng);

  // Empty operation lists must complete without exceptions.
  EXPECT_NO_THROW({
    state.H({});
    state.X({});
    state.MZ({});
  });

  // Exercise a valid index on a one-qubit state.
  StabilizerState state2(1, rng);

  // The invalid-index example below is not executed.
  EXPECT_NO_THROW({
    state2.H({0});  // Valid
    // state2.H({1}); // Invalid - should throw for invalid input
  });
}

////////////////////////////////////////////////////////////
/// @brief Test statistical functions integration
///
/// This test checks that statistical functions match expected behavior
/// when used with StabilizerState.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, StatisticalFunctionsIntegration) {
  // Test basic statistical functions
  std::vector<double> data = {1.0, 2.0, 3.0, 4.0, 5.0};
  double mean = Mean(data);
  EXPECT_NEAR(mean, 3.0, 1e-10) << "Mean calculation should be correct";

  std::vector<double> weights = {1.0, 2.0, 3.0, 4.0, 5.0};
  double weightedMean = Mean(data, weights);
  EXPECT_GT(weightedMean, mean) << "Weighted mean should be different from unweighted mean";

  // Test with measurement results
  StabilizerState state(3, rng);
  auto results = state.MZ({0, 1, 2});

  std::vector<double> measurementData(results.begin(), results.end());
  double measurementMean = Mean(measurementData);
  EXPECT_GE(measurementMean, 0.0) << "Measurement mean should be non-negative";
  EXPECT_LE(measurementMean, 1.0) << "Measurement mean should be at most 1";
}

////////////////////////////////////////////////////////////
/// @brief Test complex circuit construction
///
/// This test checks that complex quantum circuits can be constructed
/// and executed correctly.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, ComplexCircuitConstruction) {
  // Test GHZ state construction: |000⟩ + |111⟩
  StabilizerState state(3, rng);

  // Apply H to first qubit
  EXPECT_NO_THROW(state.H({0}));

  // Apply CNOTs to create GHZ state
  EXPECT_NO_THROW(state.CNOT({0, 1}));
  EXPECT_NO_THROW(state.CNOT({0, 2}));

  // Measure all qubits - they should all have the same outcome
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

  // Exercise a short three-qubit Clifford sequence. W-state preparation is
  // outside this test because W states are non-stabilizer states.
  StabilizerState wState(3, rng);

  EXPECT_NO_THROW(wState.H({0}));
  EXPECT_NO_THROW(wState.H({1}));
  EXPECT_NO_THROW(wState.H({2}));
  EXPECT_NO_THROW(wState.CNOT({0, 1}));
  EXPECT_NO_THROW(wState.CNOT({1, 2}));
}

////////////////////////////////////////////////////////////
/// @brief Smoke-test ten-qubit gates and measurement result sizes; runtime is not measured.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, TenQubitGateAndMeasurementSmoke) {
  // Test with 10 qubits
  StabilizerState state(10, rng);

  // Apply operations to all qubits
  EXPECT_NO_THROW(state.H({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}));
  EXPECT_NO_THROW(state.X({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}));
  EXPECT_NO_THROW(state.Z({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}));

  // Apply some two-qubit gates
  EXPECT_NO_THROW(state.CNOT({0, 1}));
  EXPECT_NO_THROW(state.CNOT({2, 3}));
  EXPECT_NO_THROW(state.CNOT({4, 5}));
  EXPECT_NO_THROW(state.CNOT({6, 7}));
  EXPECT_NO_THROW(state.CNOT({8, 9}));

  // Measure all qubits
  EXPECT_NO_THROW({
    auto results = state.MZ({0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
    EXPECT_EQ(results.size(), 10);
    for (int result : results) {
      EXPECT_TRUE(std::abs(result) == 1 || std::abs(result) == 2) << "Measurement result should be ±1 or ±2";
    }
  });
}

////////////////////////////////////////////////////////////
/// @brief Test AddQubit function equivalence
///
/// This test checks that the AddQubit function matches expected behavior by
/// comparing two equivalent states: one initialized with N qubits and
/// another initialized with N/2 qubits, then expanded to N qubits.
/// The inner product should be 1, indicating the states are equivalent.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, AddQubitEquivalence) {
  const int N = 4;  // Total number of qubits
  const int N_half = N / 2;  // Half the qubits

  // Test 1: Simple case with no operations
  StabilizerState stateFull(N, rng);
  StabilizerState stateHalf(N_half, rng);

  // Print initial states for debugging
  if (TestStabilizerStateComprehensiveTestDebugOutputEnabled()) {
    std::cout << "Initial stateFull (4 qubits):" << std::endl;
    std::cout << stateFull << std::endl;
  }

  if (TestStabilizerStateComprehensiveTestDebugOutputEnabled()) {
    std::cout << "Initial stateHalf (2 qubits):" << std::endl;
    std::cout << stateHalf << std::endl;
  }

  // Add qubits to the half state
  EXPECT_NO_THROW(stateHalf.AddQubits(N_half));

  // Verify both states now have the same number of qubits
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

  EXPECT_NEAR(innerProduct, 1.0, 1e-10) << "Inner product should be 1";

  // Test 2: Test with operations on first N/2 qubits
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

  // Apply operations to first N/2 qubits only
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

  // Add qubits to the half state
  EXPECT_NO_THROW(stateHalf2.AddQubits(N_half));

  if (TestStabilizerStateComprehensiveTestDebugOutputEnabled()) {
    std::cout << "After adding qubits, stateHalf2 (4 qubits):" << std::endl;
    std::cout << stateHalf2 << std::endl;
  }

  // Compute inner product
  double innerProduct2 = GetStabilizerTestOverlap(stateFull2, stateHalf2);
  if (TestStabilizerStateComprehensiveTestDebugOutputEnabled()) {
    std::cout << "Inner product with operations: " << innerProduct2 << std::endl;
  }

  EXPECT_NEAR(innerProduct2, 1.0, 1e-10) << "Inner product with operations should be 1";

  // Test with zero addition (should do nothing)
  uint64_t qubitsBefore = stateHalf2.GetNumQubits();
  EXPECT_NO_THROW(stateHalf2.AddQubits(0));
  EXPECT_EQ(stateHalf2.GetNumQubits(), qubitsBefore) << "Adding 0 qubits should not change count";

  // Test that the AddQubit function matches expected behavior by checking the qubit count
  EXPECT_EQ(stateHalf.GetNumQubits(), N) << "After adding qubits, state should have correct number of qubits";
  EXPECT_EQ(stateHalf2.GetNumQubits(), N) << "After adding qubits, state should have correct number of qubits";
}

////////////////////////////////////////////////////////////
/// @brief Returns whether verbose stabilizer debug tests should print extra diagnostics.
///
/// Enabled when `FAULTSIM_TEST_DEBUG` is set in the environment.
///
/// @return True if `FAULTSIM_TEST_DEBUG` is non-null.
////////////////////////////////////////////////////////////
static bool TestStabilizerStateDebugTestDebugOutputEnabled() {
  return std::getenv("FAULTSIM_TEST_DEBUG") != nullptr;
}

////////////////////////////////////////////////////////////
/// @brief Test fixture for debug tests
////////////////////////////////////////////////////////////
class StabilizerStateDebugTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initialize the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      rng.seed(42);  // Fixed seed for reproducible tests
    }

    ////////////////////////////////////////////////////////////
    /// @brief No-op fixture hook; this fixture needs no shared cleanup.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      // Clean up any test data
    }

    ////////////////////////////////////////////////////////////
    /// @brief Compare the exact test-only stabilizer overlap with unity.
    ///
    /// Uses an absolute tolerance of 1e-10 on the commuting-projector overlap.
    ///
    /// @param state1 First state.
    /// @param state2 Second state.
    /// @return True if the inner product is within `1e-10` of unity.
    ////////////////////////////////////////////////////////////
    bool StatesAreEquivalent(const StabilizerState& state1, const StabilizerState& state2) {
      double innerProduct = GetStabilizerTestOverlap(state1, state2);
      return std::abs(innerProduct - 1.0) < 1e-10;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Prints string form and qubit count when debug output is enabled.
    ///
    /// No-op unless `TestDebugOutputEnabled()` returns true.
    ///
    /// @param state State to describe on `std::cout`.
    /// @param name Label printed before the diagnostic lines.
    ////////////////////////////////////////////////////////////
    void PrintStateInfo(const StabilizerState& state, const std::string& name) {
      if (!TestStabilizerStateDebugTestDebugOutputEnabled()) {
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
/// @brief Test V and W gate definitions
///
/// This test checks that V and W gates are defined correctly
/// according to the current FaultSim Clifford convention.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateDebugTest, VAndWGateDefinitions) {
  // Test V = (HS)^2 equivalence step by step. The calls below execute as
  // S, H, S, H, which corresponds to product notation (HS)^2.
  StabilizerState state1(1, rng);
  StabilizerState state2(1, rng);
  StabilizerState state3(1, rng);
  StabilizerState state4(1, rng);

  // Start with |0⟩ state
  // state1 and state2 start as |0⟩

  // Apply V gate
  state1.V({0});
  PrintStateInfo(state1, "After V");

  // Apply the (HS)^2 sequence.
  state2.S({0});
  PrintStateInfo(state2, "After S");
  state2.H({0});
  PrintStateInfo(state2, "After HS");
  state2.S({0});
  PrintStateInfo(state2, "After SHS");
  state2.H({0});
  PrintStateInfo(state2, "After (HS)^2");

  // Check equivalence
  bool equivalent = StatesAreEquivalent(state1, state2);
  EXPECT_TRUE(equivalent) << "V should be equivalent to (HS)^2";

  if (!equivalent) {
    if (TestStabilizerStateDebugTestDebugOutputEnabled()) {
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
    if (TestStabilizerStateDebugTestDebugOutputEnabled()) {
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
    if (TestStabilizerStateDebugTestDebugOutputEnabled()) {
      std::cout << "W and ((HS)^2)^2 are not equivalent!" << std::endl;
      std::cout << "Inner product: " << GetStabilizerTestOverlap(state5, state6) << std::endl;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Test S gate properties
///
/// This test checks that S gate satisfies expected properties
/// like S⁴ = I and S†S = I.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateDebugTest, SGateProperties) {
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

  state2.I({0});  // Identity
  PrintStateInfo(state2, "Identity");

  bool equivalent = StatesAreEquivalent(state1, state2);
  EXPECT_TRUE(equivalent) << "S⁴ should be equivalent to I";

  if (!equivalent) {
    if (TestStabilizerStateDebugTestDebugOutputEnabled()) {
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

  state4.I({0});  // Identity
  PrintStateInfo(state4, "Identity (second test)");

  equivalent = StatesAreEquivalent(state3, state4);
  EXPECT_TRUE(equivalent) << "St S should be equivalent to I";

  if (!equivalent) {
    if (TestStabilizerStateDebugTestDebugOutputEnabled()) {
      std::cout << "St S and I are not equivalent!" << std::endl;
      std::cout << "Inner product: " << GetStabilizerTestOverlap(state3, state4) << std::endl;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Test complex gate sequences
///
/// This test checks that complex gate sequences match expected behavior
/// and produce expected results.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateDebugTest, ComplexGateSequences) {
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

  state2.I({0});  // Identity
  PrintStateInfo(state2, "Identity");

  bool equivalent = StatesAreEquivalent(state1, state2);
  EXPECT_TRUE(equivalent) << "S-S-S-S should be equivalent to I";

  if (!equivalent) {
    if (TestStabilizerStateDebugTestDebugOutputEnabled()) {
      std::cout << "S-S-S-S and I are not equivalent!" << std::endl;
      std::cout << "Inner product: " << GetStabilizerTestOverlap(state1, state2) << std::endl;
    }
  }

  // Test H-V-H-V = I equivalence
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

  state4.I({0});  // Identity
  PrintStateInfo(state4, "Identity (second test)");

  equivalent = StatesAreEquivalent(state3, state4);
  EXPECT_TRUE(equivalent) << "H-V-H-V should be equivalent to I";

  if (!equivalent) {
    if (TestStabilizerStateDebugTestDebugOutputEnabled()) {
      std::cout << "H-V-H-V and I are not equivalent!" << std::endl;
      std::cout << "Inner product: " << GetStabilizerTestOverlap(state3, state4) << std::endl;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Test basic gate properties
///
/// This test checks that basic gates satisfy their expected properties.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateDebugTest, BasicGateProperties) {
  // Test H² = I
  StabilizerState state1(1, rng);
  StabilizerState state2(1, rng);

  state1.H({0});
  state1.H({0});  // H²

  state2.I({0});  // Identity

  bool equivalent = StatesAreEquivalent(state1, state2);
  EXPECT_TRUE(equivalent) << "H² should be equivalent to I";

  if (!equivalent) {
    if (TestStabilizerStateDebugTestDebugOutputEnabled()) {
      std::cout << "H² and I are not equivalent!" << std::endl;
      std::cout << "Inner product: " << GetStabilizerTestOverlap(state1, state2) << std::endl;
    }
  }

  // Test X² = I
  StabilizerState state3(1, rng);
  StabilizerState state4(1, rng);

  state3.X({0});
  state3.X({0});  // X²

  state4.I({0});  // Identity

  equivalent = StatesAreEquivalent(state3, state4);
  EXPECT_TRUE(equivalent) << "X² should be equivalent to I";

  if (!equivalent) {
    if (TestStabilizerStateDebugTestDebugOutputEnabled()) {
      std::cout << "X² and I are not equivalent!" << std::endl;
      std::cout << "Inner product: " << GetStabilizerTestOverlap(state3, state4) << std::endl;
    }
  }

  // Test Y² = I
  StabilizerState state5(1, rng);
  StabilizerState state6(1, rng);

  state5.Y({0});
  state5.Y({0});  // Y²

  state6.I({0});  // Identity

  equivalent = StatesAreEquivalent(state5, state6);
  EXPECT_TRUE(equivalent) << "Y² should be equivalent to I";

  if (!equivalent) {
    if (TestStabilizerStateDebugTestDebugOutputEnabled()) {
      std::cout << "Y² and I are not equivalent!" << std::endl;
      std::cout << "Inner product: " << GetStabilizerTestOverlap(state5, state6) << std::endl;
    }
  }

  // Test Z² = I
  StabilizerState state7(1, rng);
  StabilizerState state8(1, rng);

  state7.Z({0});
  state7.Z({0});  // Z²

  state8.I({0});  // Identity

  equivalent = StatesAreEquivalent(state7, state8);
  EXPECT_TRUE(equivalent) << "Z² should be equivalent to I";

  if (!equivalent) {
    if (TestStabilizerStateDebugTestDebugOutputEnabled()) {
      std::cout << "Z² and I are not equivalent!" << std::endl;
      std::cout << "Inner product: " << GetStabilizerTestOverlap(state7, state8) << std::endl;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Test measurement consistency
///
/// Checks result size and the prepared eigenvalue sign in each Pauli basis.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateDebugTest, PauliEigenstateMeasurementsReturnPreparedSigns) {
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
/// @brief Consolidated stabilizer gate-equivalence and register-growth regression fixture.
///
/// Seeds the construction RNG and supplies local state-preparation and comparison
/// helpers. States are owned by individual tests; teardown performs no cleanup.
////////////////////////////////////////////////////////////
class StabilizerStateFinalTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initialize the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      rng.seed(42);  // Fixed seed for reproducible tests
    }

    ////////////////////////////////////////////////////////////
    /// @brief No-op fixture hook; this fixture needs no shared cleanup.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      // Clean up any test data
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
    /// @return True when the absolute overlap differs from one by less than 1e-10.
    ////////////////////////////////////////////////////////////
    bool StatesAreEquivalent(const StabilizerState& state1, const StabilizerState& state2) {
      double innerProduct = GetStabilizerTestOverlap(state1, state2);
      return std::abs(innerProduct - 1.0) < 1e-10;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Creates a single-qubit computational zero state for regression tests.
    ///
    /// @return A stabilizer state representing `|0>`.
    ////////////////////////////////////////////////////////////
    StabilizerState CreateZeroState() {
      StabilizerState state(1, rng);
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Prepare the -Z eigenstate on one qubit.
    ///
    /// @return One-qubit |1> state.
    ////////////////////////////////////////////////////////////
    StabilizerState CreateOneState() {
      StabilizerState state(1, rng);
      state.X({0});  // |1⟩ = X|0⟩
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Prepare the +X eigenstate on one qubit.
    ///
    /// @return One-qubit |+> state.
    ////////////////////////////////////////////////////////////
    StabilizerState CreatePlusState() {
      StabilizerState state(1, rng);
      state.H({0});  // |+⟩ = H|0⟩
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Prepare the -X eigenstate on one qubit.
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
    /// @brief Prepare the +Y eigenstate on one qubit.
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
    /// @brief Prepare the -Y eigenstate on one qubit.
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
    /// @brief Prepare a positive Bell pair with H followed by CNOT.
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
/// @brief Test basic construction and operations
///
/// This test checks that StabilizerState objects can be constructed
/// with the requested qubit count and that selected operations complete.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateFinalTest, BasicConstructionAndOperations) {
  // Test single qubit construction
  EXPECT_NO_THROW({
    StabilizerState state(1, rng);
    EXPECT_EQ(state.GetNumQubits(), 1);
  });

  // Test multiple qubit construction
  for (std::size_t n = 2; n <= 5; ++n) {
    EXPECT_NO_THROW({
      StabilizerState state(n, rng);
      EXPECT_EQ(state.GetNumQubits(), n);
    });
  }

  // Test basic operations don't crash
  StabilizerState state(2, rng);
  EXPECT_NO_THROW(state.H({0}));
  EXPECT_NO_THROW(state.X({0}));
  EXPECT_NO_THROW(state.Y({0}));
  EXPECT_NO_THROW(state.Z({0}));
  EXPECT_NO_THROW(state.S({0}));
  EXPECT_NO_THROW(state.V({0}));
  EXPECT_NO_THROW(state.W({0}));
  EXPECT_NO_THROW(state.CNOT({0, 1}));
  EXPECT_NO_THROW(state.CZ({0, 1}));
  EXPECT_NO_THROW(state.MZ({0, 1}));
  EXPECT_NO_THROW(state.MX({0, 1}));
  EXPECT_NO_THROW(state.MY({0, 1}));
}

////////////////////////////////////////////////////////////
/// @brief Test all single-qubit gates
///
/// This test applies the single-qubit operations exposed by this suite and
/// checks that each call completes.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateFinalTest, RepresentativeSingleQubitDispatchSmoke) {
  StabilizerState state(1, rng);

  // Test basic Pauli gates
  EXPECT_NO_THROW(state.I({0}));
  EXPECT_NO_THROW(state.X({0}));
  EXPECT_NO_THROW(state.Y({0}));
  EXPECT_NO_THROW(state.Z({0}));

  // Test Clifford gates
  EXPECT_NO_THROW(state.H({0}));
  EXPECT_NO_THROW(state.S({0}));
  EXPECT_NO_THROW(state.St({0}));

  // Test V and W gates
  EXPECT_NO_THROW(state.V({0}));
  EXPECT_NO_THROW(state.W({0}));

  // Test square root gates
  EXPECT_NO_THROW(state.SqrtX({0}));
  EXPECT_NO_THROW(state.SqrtXt({0}));

  // Test composite gates
  EXPECT_NO_THROW(state.VX({0}));
  EXPECT_NO_THROW(state.VY({0}));
  EXPECT_NO_THROW(state.VZ({0}));
  EXPECT_NO_THROW(state.WX({0}));
  EXPECT_NO_THROW(state.WY({0}));
  EXPECT_NO_THROW(state.WZ({0}));
  EXPECT_NO_THROW(state.HX({0}));
  EXPECT_NO_THROW(state.HY({0}));
  EXPECT_NO_THROW(state.HZ({0}));
  EXPECT_NO_THROW(state.HV({0}));
  EXPECT_NO_THROW(state.HVX({0}));
  EXPECT_NO_THROW(state.HVY({0}));
  EXPECT_NO_THROW(state.HVZ({0}));
  EXPECT_NO_THROW(state.HW({0}));
  EXPECT_NO_THROW(state.HWX({0}));
  EXPECT_NO_THROW(state.HWY({0}));
  EXPECT_NO_THROW(state.HWZ({0}));

  // Test reset operations
  EXPECT_NO_THROW(state.RZ({0}));
  EXPECT_NO_THROW(state.R_Z({0}));
  EXPECT_NO_THROW(state.RX({0}));
  EXPECT_NO_THROW(state.R_X({0}));
  EXPECT_NO_THROW(state.RY({0}));
  EXPECT_NO_THROW(state.R_Y({0}));
}

////////////////////////////////////////////////////////////
/// @brief Test all two-qubit gates
///
/// This test applies the two-qubit operations exposed by this suite and
/// checks that each call completes.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateFinalTest, CnotCzAndXcyDispatchSmoke) {
  StabilizerState state(2, rng);

  // Test basic two-qubit gates
  EXPECT_NO_THROW(state.CNOT({0, 1}));
  EXPECT_NO_THROW(state.CZ({0, 1}));
  EXPECT_NO_THROW(state.XCY({0, 1}));

  // Test multiple two-qubit operations
  EXPECT_NO_THROW(state.CNOT({0, 1}));
  EXPECT_NO_THROW(state.CNOT({1, 0}));
  EXPECT_NO_THROW(state.CZ({0, 1}));
  EXPECT_NO_THROW(state.CZ({1, 0}));
}

////////////////////////////////////////////////////////////
/// @brief Test measurement operations
///
/// This test checks that measurement operations match expected behavior
/// and return valid measurement outcomes.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateFinalTest, MeasurementOperations) {
  StabilizerState state(2, rng);

  // Test Z measurement
  EXPECT_NO_THROW({
    auto results = state.MZ({0, 1});
    EXPECT_EQ(results.size(), 2);
    for (int result : results) {
      EXPECT_TRUE(std::abs(result) == 1 || std::abs(result) == 2)
          << "Z measurement result should be ±1 or ±2, got " << result;
    }
  });

  // Test X measurement
  EXPECT_NO_THROW({
    auto results = state.MX({0, 1});
    EXPECT_EQ(results.size(), 2);
    for (int result : results) {
      EXPECT_TRUE(std::abs(result) == 1 || std::abs(result) == 2)
          << "X measurement result should be ±1 or ±2, got " << result;
    }
  });

  // Test Y measurement
  EXPECT_NO_THROW({
    auto results = state.MY({0, 1});
    EXPECT_EQ(results.size(), 2);
    for (int result : results) {
      EXPECT_TRUE(std::abs(result) == 1 || std::abs(result) == 2)
          << "Y measurement result should be ±1 or ±2, got " << result;
    }
  });

  // Test single qubit measurement
  StabilizerState state2(1, rng);
  EXPECT_NO_THROW({
    auto results = state2.MZ({0});
    EXPECT_EQ(results.size(), 1);
    EXPECT_TRUE(std::abs(results[0]) == 1 || std::abs(results[0]) == 2)
        << "Single qubit Z measurement result should be ±1 or ±2, got " << results[0];
  });
}

////////////////////////////////////////////////////////////
/// @brief Test GHZ state construction
///
/// This test checks that GHZ states can be constructed correctly
/// and have the expected properties.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateFinalTest, GHZStateConstruction) {
  // Test GHZ state |000⟩ + |111⟩ construction
  StabilizerState state(3, rng);

  // Apply H to first qubit
  EXPECT_NO_THROW(state.H({0}));

  // Apply CNOTs to create GHZ state
  EXPECT_NO_THROW(state.CNOT({0, 1}));
  EXPECT_NO_THROW(state.CNOT({0, 2}));

  // Measure all qubits - they should all have the same outcome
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
/// @brief Smoke-test representative gate equivalences.
///
/// This test checks that certain gate combinations are equivalent
/// to single gates using the relaxed comparison helper for this suite.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateFinalTest, GateEquivalencesApproximateSmoke) {
  // Test Z = SS equivalence
  StabilizerState state1(1, rng);
  StabilizerState state2(1, rng);

  state1.Z({0});
  state2.S({0});
  state2.S({0});  // SS = Z

  EXPECT_TRUE(StatesAreEquivalent(state1, state2)) << "Z should be equivalent to SS";

  // Test HXH = Z equivalence
  StabilizerState state3(1, rng);
  StabilizerState state4(1, rng);

  state3.H({0});
  state3.X({0});
  state3.H({0});  // HXH = Z

  state4.Z({0});

  EXPECT_TRUE(StatesAreEquivalent(state3, state4)) << "HXH should be equivalent to Z";

  // Test HZH = X equivalence
  StabilizerState state5(1, rng);
  StabilizerState state6(1, rng);

  state5.H({0});
  state5.Z({0});
  state5.H({0});  // HZH = X

  state6.X({0});

  EXPECT_TRUE(StatesAreEquivalent(state5, state6)) << "HZH should be equivalent to X";
}

////////////////////////////////////////////////////////////
/// @brief Regression coverage for representative gate sequences.
///
/// Checks V on the initial state and the exact overlap of a phase-sensitive sequence.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateFinalTest, RepresentativeGateSequenceRegression) {
  // V is equivalent to applying H followed by St in the current FaultSim convention.
  StabilizerState state1(1, rng);
  StabilizerState state2(1, rng);

  state1.V({0});
  state2.H({0});
  state2.St({0});

  double innerProduct = GetStabilizerTestOverlap(state1, state2);
  EXPECT_NEAR(innerProduct, 1.0, 1e-6) << "V and H followed by St should be equivalent";

  // S-H-S-H maps |0> to a state with equal computational-basis probabilities.
  StabilizerState state3(1, rng);
  StabilizerState state4(1, rng);

  state3.S({0});
  state3.H({0});
  state3.S({0});
  state3.H({0});  // S-H-S-H

  state4.I({0});  // Identity

  double innerProduct2 = GetStabilizerTestOverlap(state3, state4);
  EXPECT_NEAR(innerProduct2, std::sqrt(0.5), 1e-12);
}
