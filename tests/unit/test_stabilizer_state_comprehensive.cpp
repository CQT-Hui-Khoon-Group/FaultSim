////////////////////////////////////////////////////////////
/// @file test_stabilizer_state_comprehensive.cpp
/// @brief Tests for StabilizerState class
///
/// Covers representative gate dispatch, selected state-equivalence checks, Bell/GHZ
/// measurement correlations, generator access, and register growth. Several gate
/// cases are smoke tests rather than full operator-equivalence checks.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <cstdlib>
#include <vector>
#include <map>
#include <set>
#include <sstream>
#include <complex>
#include <cmath>
#include <random>

namespace {
///////////////////////////////////////////
/// @brief Returns whether verbose stabilizer-state debug output is enabled for tests.
///
/// This is controlled through the `FAULTSIM_TEST_DEBUG` environment variable so
/// developers can opt into extra diagnostics without changing test code.
///
/// @return True when debug output should be printed by this test file.
///////////////////////////////////////////
bool TestDebugOutputEnabled() {
    return std::getenv("FAULTSIM_TEST_DEBUG") != nullptr;
}
}  // namespace

///////////////////////////////////////////
/// @brief Test fixture for  StabilizerState tests
///
/// Seeds the construction RNG and supplies local state-preparation and comparison
/// helpers. States are owned by individual tests; teardown performs no cleanup.
///////////////////////////////////////////
class StabilizerStateComprehensiveTest : public ::testing::Test {
protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initialize the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
        // Set up any common test data
        rng.seed(42); // Fixed seed for reproducible tests
    }

    ////////////////////////////////////////////////////////////
    /// @brief No-op fixture hook; this fixture needs no shared cleanup.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
        // Clean up any test data
    }

    ///////////////////////////////////////////
    /// @brief Construct an all-zero register with coordinates matching backend indices.
    ///
    /// @param numQubits Number of qubits in the test state.
    /// @return State initialized using the fixture RNG and registered coordinates.
    ///////////////////////////////////////////
    StabilizerState CreateKnownState(std::size_t numQubits) {
        StabilizerState state(0, rng);
        for (std::uint16_t qubit = 0; qubit < numQubits; ++qubit) state.AddQubits({{qubit}});
        return state;
    }

    ///////////////////////////////////////////
    /// @brief Checks whether two stabilizer states are effectively identical.
    ///
    /// Uses the inner product as a compact equivalence check for the purposes of
    /// these unit tests.
    ///
    /// @param state1 The first state to compare.
    /// @param state2 The second state to compare.
    /// @return True if the states are equivalent within numerical tolerance.
    ///////////////////////////////////////////
    bool StatesAreEquivalent(const StabilizerState& state1, const StabilizerState& state2) {
        // The inner product is sufficient for these pure stabilizer-state equivalence checks.
        double innerProduct = state1.InnerProduct(state2);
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

///////////////////////////////////////////
/// @brief Test basic construction and initialization
///
/// This test checks that StabilizerState objects can be constructed
/// correctly with different numbers of qubits and that basic properties
/// are set correctly.
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief Test Pauli gate operations and their properties
///
/// Checks Pauli dispatch and compares X² with the initial one-qubit state.
///////////////////////////////////////////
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
    state2.X({0}); // X² = I
    EXPECT_TRUE(StatesAreEquivalent(state2, state2b));
    
    // Test multiple qubits
    StabilizerState state3(3, rng);
    EXPECT_NO_THROW(state3.X({0, 1, 2}));
    EXPECT_NO_THROW(state3.Y({0, 1, 2}));
    EXPECT_NO_THROW(state3.Z({0, 1, 2}));
}

///////////////////////////////////////////
/// @brief Test Hadamard gate and its properties
///
/// Checks +X after H, +Z after H², and +X on each qubit after parallel H gates.
///////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, HadamardPreparesPlusAndSquaresToIdentity) {
    StabilizerState state = CreateKnownState(1);
    
    // Test H gate
    EXPECT_NO_THROW(state.H({0}));
    EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'X'}}}), 1.0);
    
    // Test H² = I property
    StabilizerState state2 = CreateKnownState(1);
    state2.H({0});
    state2.H({0}); // H² = I
    EXPECT_DOUBLE_EQ(state2.PeekPauliExpectation({false, {{{0}, 'Z'}}}), 1.0);
    
    // Test multiple qubits
    StabilizerState state3 = CreateKnownState(3);
    EXPECT_NO_THROW(state3.H({0, 1, 2}));
    for (const std::uint16_t qubit : {0, 1, 2}) {
        EXPECT_DOUBLE_EQ(state3.PeekPauliExpectation({false, {{{qubit}, 'X'}}}), 1.0);
    }
}

///////////////////////////////////////////
/// @brief Test S gate and its properties
///
/// Checks the +X → +Y → -X → -Y → +X orbit and reversal by St.
///////////////////////////////////////////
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
    state2.S({0}); // S⁴ = I
    EXPECT_DOUBLE_EQ(state2.PeekPauliExpectation({false, {{{0}, 'X'}}}), 1.0);
    
    // Test St gate (S†)
    EXPECT_NO_THROW(state.St({0}));
    EXPECT_DOUBLE_EQ(state.PeekPauliExpectation({false, {{{0}, 'X'}}}), 1.0);
    
    // Test multiple qubits
    StabilizerState state3 = CreateKnownState(3);
    EXPECT_NO_THROW(state3.S({0, 1, 2}));
    EXPECT_NO_THROW(state3.St({0, 1, 2}));
}

///////////////////////////////////////////
/// @brief Test V and W gates under the FaultSim Clifford convention.
///
/// This test checks the current FaultSim convention: V is equivalent to
/// applying H then St, and W is equivalent to applying V twice.
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief Test square root gates
///
/// Checks the -Y eigenstate after SqrtX, recovery by SqrtXt, and -Z after SqrtX².
///////////////////////////////////////////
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
    state1.SqrtX({0}); // SqrtX²
    
    state2.X({0});
    EXPECT_DOUBLE_EQ(state1.PeekPauliExpectation({false, {{{0}, 'Z'}}}), -1.0);
    EXPECT_DOUBLE_EQ(state2.PeekPauliExpectation({false, {{{0}, 'Z'}}}), -1.0);
    
    // Test multiple qubits
    StabilizerState state3 = CreateKnownState(3);
    EXPECT_NO_THROW(state3.SqrtX({0, 1, 2}));
    EXPECT_NO_THROW(state3.SqrtXt({0, 1, 2}));
}

///////////////////////////////////////////
/// @brief Test composite gates (VX, VY, VZ, etc.)
///
/// Checks that the listed composite operations complete without exceptions.
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief Test two-qubit gates
///
/// Checks CNOT, CZ, and XCY dispatch without comparing resulting states.
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief Test reset operations
///
/// Checks the requested eigenvalue after each signed Pauli reset and parallel +Y reset.
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief Test measurement operations
///
/// This test checks that measurement operations (MX, MY, MZ) match expected behavior
/// and return valid measurement outcomes.
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief Test Bell state construction
///
/// This test checks that we can construct Bell states correctly
/// using the standard circuit: H on first qubit, then CNOT.
///////////////////////////////////////////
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
            results[0] < 0 ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1),
            results[1] < 0 ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1))
            << "Bell state qubits should have same measurement sign";
        // Results may be deterministic (+/-1) or random-collapse encoded (+/-2).
        EXPECT_TRUE(std::abs(results[0]) == 1 || std::abs(results[0]) == 2)
            << "Bell state measurement should be ±1 or ±2";
    });
    
    // Test using helper function
    EXPECT_NO_THROW({
        StabilizerState bellState = CreateBellState();
        auto results = bellState.MZ({0, 1});
        EXPECT_EQ(results.size(), 2);
        EXPECT_EQ(
            results[0] < 0 ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1),
            results[1] < 0 ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1))
            << "Bell state qubits should have same measurement sign";
        EXPECT_TRUE(std::abs(results[0]) == 1 || std::abs(results[0]) == 2)
            << "Bell state measurement should be ±1 or ±2";
    });
}

///////////////////////////////////////////
/// @brief Test stabilizer generators
///
/// This test checks the no-throw API path for direct backend-index states.
/// Coordinate-labeled generator content is covered by the dedicated registered-coordinate tests.
///////////////////////////////////////////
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
    
    // Directly prepared Bell state still uses backend indices rather than registered coordinates.
    StabilizerState bellState = CreateBellState();
    EXPECT_NO_THROW({
        const auto& generators = bellState.GetStabilizerGenerators();
        EXPECT_TRUE(generators.empty());
    });
}

///////////////////////////////////////////
/// @brief Test measurement register
///
/// This test checks that the measurement register matches expected behavior
/// and stores measurement results as expected.
///////////////////////////////////////////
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
    EXPECT_EQ(cycleEntryIt->second.size(), 2u)
        << "Both Z-basis measurement outcomes should be recorded for this cycle";
}

///////////////////////////////////////////
/// @brief Test inner product calculation
///
/// This test checks that inner product calculations match expected behavior
/// and return values in the expected range [0, 1].
///////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, InnerProduct) {
    StabilizerState state1(1, rng);
    StabilizerState state2(1, rng);
    
    // Test inner product between two states
    EXPECT_NO_THROW({
        double product = state1.InnerProduct(state2);
        EXPECT_GE(product, 0.0) << "Inner product should be non-negative";
        EXPECT_LE(product, 1.0) << "Inner product should be at most 1";
    });
    
    // Test inner product with itself (should be 1)
    EXPECT_NO_THROW({
        double product = state1.InnerProduct(state1);
        EXPECT_NEAR(product, 1.0, 1e-10) << "Inner product of state with itself should be 1";
    });
    
    // Test inner product with Bell states
    StabilizerState bell1 = CreateBellState();
    StabilizerState bell2 = CreateBellState();
    EXPECT_NO_THROW({
        double product = bell1.InnerProduct(bell2);
        EXPECT_GE(product, 0.0);
        EXPECT_LE(product, 1.0);
    });
}

///////////////////////////////////////////
/// @brief Test string conversion and output
///
/// This test checks that string conversion and stream output match expected behavior.
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief Test circuit evolution
///
/// This test checks that an empty circuit-layout batch is accepted as a no-op.
///////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, CircuitEvolution) {
    StabilizerState state(2, rng);
    
    // Empty layout exercises the no-op Evolve path.
    CircuitLayout layout;
    
    // Test evolution without faults
    EXPECT_NO_THROW({
        state.Evolve({layout});
    });
    
    // Test evolution with empty fault configuration (noise ignored on stabilizer backend)
    SampledFaultConfiguration faultConfig;
    Noise noise("Depolarizing", std::make_tuple(0.001, 0.001, 1));
    EXPECT_NO_THROW({
        state.Evolve({layout}, faultConfig, noise);
    });
}

///////////////////////////////////////////
/// @brief Test gate equivalences
///
/// This test checks that certain gate combinations are equivalent
/// to single gates, following quantum circuit identities.
///////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, GateEquivalences) {
    // Test Z = SS equivalence
    StabilizerState state1(1, rng);
    StabilizerState state2(1, rng);
    
    state1.Z({0});
    state2.S({0});
    state2.S({0}); // SS = Z
    EXPECT_TRUE(StatesAreEquivalent(state1, state2)) << "Z should be equivalent to SS";
    
    // Test HXH = Z equivalence  
    StabilizerState state3(1, rng);
    StabilizerState state4(1, rng);
    
    state3.H({0});
    state3.X({0});
    state3.H({0}); // HXH = Z
    
    state4.Z({0});
    EXPECT_TRUE(StatesAreEquivalent(state3, state4)) << "HXH should be equivalent to Z";
    
    // Test HZH = X equivalence
    StabilizerState state5(1, rng);
    StabilizerState state6(1, rng);
    
    state5.H({0});
    state5.Z({0});
    state5.H({0}); // HZH = X
    
    state6.X({0});
    EXPECT_TRUE(StatesAreEquivalent(state5, state6)) << "HZH should be equivalent to X";
}

///////////////////////////////////////////
/// @brief Verify empty operation lists and a valid qubit index are accepted.
///
/// No invalid-index operation is executed by this test.
///////////////////////////////////////////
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
        state2.H({0}); // Valid
        // state2.H({1}); // Invalid - should throw for invalid input
    });
}

///////////////////////////////////////////
/// @brief Test statistical functions integration
///
/// This test checks that statistical functions match expected behavior
/// when used with StabilizerState.
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief Test complex circuit construction
///
/// This test checks that complex quantum circuits can be constructed
/// and executed correctly.
///////////////////////////////////////////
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
            results[0] < 0 ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1),
            results[1] < 0 ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1))
            << "First two qubits should have same measurement sign";
        EXPECT_EQ(results[1], results[2]) << "Last two qubits should have same measurement";
        // Results may be deterministic (+/-1) or random-collapse encoded (+/-2).
        EXPECT_TRUE(std::abs(results[0]) == 1 || std::abs(results[0]) == 2)
            << "GHZ state measurement should be ±1 or ±2";
    });
    
    // Exercise a short three-qubit Clifford sequence. This is not a W-state
    // preparation check; W states are non-stabilizer states.
    StabilizerState wState(3, rng);
    
    EXPECT_NO_THROW(wState.H({0}));
    EXPECT_NO_THROW(wState.H({1}));
    EXPECT_NO_THROW(wState.H({2}));
    EXPECT_NO_THROW(wState.CNOT({0, 1}));
    EXPECT_NO_THROW(wState.CNOT({1, 2}));
}

///////////////////////////////////////////
/// @brief Smoke-test ten-qubit gates and measurement result sizes; runtime is not measured.
///////////////////////////////////////////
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
            EXPECT_TRUE(std::abs(result) == 1 || std::abs(result) == 2)
                << "Measurement result should be ±1 or ±2";
        }
    });
}

///////////////////////////////////////////
/// @brief Test AddQubit function equivalence
///
/// This test checks that the AddQubit function matches expected behavior by
/// comparing two equivalent states: one initialized with N qubits and
/// another initialized with N/2 qubits, then expanded to N qubits.
/// The inner product should be 1, indicating the states are equivalent.
///////////////////////////////////////////
TEST_F(StabilizerStateComprehensiveTest, AddQubitEquivalence) {
    const int N = 4;  // Total number of qubits
    const int N_half = N / 2;  // Half the qubits
    
    // Test 1: Simple case with no operations
    StabilizerState stateFull(N, rng);
    StabilizerState stateHalf(N_half, rng);
    
    // Print initial states for debugging
    if (TestDebugOutputEnabled()) {
        std::cout << "Initial stateFull (4 qubits):" << std::endl;
        std::cout << stateFull << std::endl;
    }
    
    if (TestDebugOutputEnabled()) {
        std::cout << "Initial stateHalf (2 qubits):" << std::endl;
        std::cout << stateHalf << std::endl;
    }
    
    // Add qubits to the half state
    EXPECT_NO_THROW(stateHalf.AddQubits(N_half));
    
    // Verify both states now have the same number of qubits
    EXPECT_EQ(stateFull.GetNumQubits(), N);
    EXPECT_EQ(stateHalf.GetNumQubits(), N);
    
    if (TestDebugOutputEnabled()) {
        std::cout << "After adding qubits, stateHalf (4 qubits):" << std::endl;
        std::cout << stateHalf << std::endl;
    }
    
    // Compute the inner product - should be 1 (up to a phase)
    double innerProduct = stateFull.InnerProduct(stateHalf);
    if (TestDebugOutputEnabled()) {
        std::cout << "Inner product: " << innerProduct << std::endl;
    }
    
    EXPECT_NEAR(innerProduct, 1.0, 1e-10) << "Inner product should be 1";

    // Test 2: Test with operations on first N/2 qubits
    StabilizerState stateFull2(N, rng);
    StabilizerState stateHalf2(N_half, rng);
    
    if (TestDebugOutputEnabled()) {
        std::cout << "Initial stateFull2 (4 qubits):" << std::endl;
        std::cout << stateFull2 << std::endl;
    }
    
    if (TestDebugOutputEnabled()) {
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
    
    if (TestDebugOutputEnabled()) {
        std::cout << "After operations, stateFull2 (4 qubits):" << std::endl;
        std::cout << stateFull2 << std::endl;
    }
    
    if (TestDebugOutputEnabled()) {
        std::cout << "After operations, stateHalf2 (2 qubits):" << std::endl;
        std::cout << stateHalf2 << std::endl;
    }

    // Add qubits to the half state
    EXPECT_NO_THROW(stateHalf2.AddQubits(N_half));
    
    if (TestDebugOutputEnabled()) {
        std::cout << "After adding qubits, stateHalf2 (4 qubits):" << std::endl;
        std::cout << stateHalf2 << std::endl;
    }

    // Compute inner product
    double innerProduct2 = stateFull2.InnerProduct(stateHalf2);
    if (TestDebugOutputEnabled()) {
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
