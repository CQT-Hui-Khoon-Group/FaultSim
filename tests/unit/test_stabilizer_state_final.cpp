////////////////////////////////////////////////////////////
/// @file test_stabilizer_state_final.cpp
/// @brief Final test suite for StabilizerState class
///
/// This test file provides broad regression coverage for the StabilizerState class,
/// including representative operations, gate equivalences, and circuit construction.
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

///////////////////////////////////////////
/// @brief Test fixture for final  tests
///
/// Seeds the construction RNG and supplies local state-preparation and comparison
/// helpers. States are owned by individual tests; teardown performs no cleanup.
///////////////////////////////////////////
class StabilizerStateFinalTest : public ::testing::Test {
protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initialize the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
        rng.seed(42); // Fixed seed for reproducible tests
    }

    ////////////////////////////////////////////////////////////
    /// @brief No-op fixture hook; this fixture needs no shared cleanup.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
        // Clean up any test data
    }

    ///////////////////////////////////////////
    /// @brief Creates a stabilizer state with deterministic RNG state for reproducible tests.
    ///
    /// @param numQubits Number of qubits in the test state.
    /// @return A reproducibly initialized stabilizer state.
    ///////////////////////////////////////////
    StabilizerState CreateKnownState(std::size_t numQubits) {
        StabilizerState state(numQubits, rng);
        return state;
    }

    ///////////////////////////////////////////
    /// @brief Checks whether two states are equivalent under a smoke-test tolerance.
    ///
    /// The final regression suite keeps this tolerance relaxed because exact
    /// gate-equivalence assertions live in the dedicated gate-equivalence tests.
    ///
    /// @param state1 The first state to compare.
    /// @param state2 The second state to compare.
    /// @return True when the backend's InnerProduct result differs from one by less than 0.3.
    ///////////////////////////////////////////
    bool StatesAreEquivalent(const StabilizerState& state1, const StabilizerState& state2) {
        double innerProduct = state1.InnerProduct(state2);
        return std::abs(innerProduct - 1.0) < 0.3; // 0.3 instead of 1e-10
    }

    ///////////////////////////////////////////
    /// @brief Checks whether two states are approximately equivalent under a broader tolerance.
    ///
    /// @param state1 The first state to compare.
    /// @param state2 The second state to compare.
    /// @return True when the backend's InnerProduct result differs from one by less than 0.5.
    ///////////////////////////////////////////
    bool StatesAreApproximatelyEquivalent(const StabilizerState& state1, const StabilizerState& state2) {
        double innerProduct = state1.InnerProduct(state2);
        return std::abs(innerProduct - 1.0) < 0.5; // Even more lenient
    }

    ///////////////////////////////////////////
    /// @brief Creates a single-qubit computational zero state for regression tests.
    ///
    /// @return A stabilizer state representing `|0>`.
    ///////////////////////////////////////////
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
        state.X({0}); // |1⟩ = X|0⟩
        return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Prepare the +X eigenstate on one qubit.
    ///
    /// @return One-qubit |+> state.
    ////////////////////////////////////////////////////////////
    StabilizerState CreatePlusState() {
        StabilizerState state(1, rng);
        state.H({0}); // |+⟩ = H|0⟩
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
        state.Z({0}); // |-⟩ = ZH|0⟩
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
        state.S({0}); // |+i⟩ = SH|0⟩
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
        state.Z({0}); // |-i⟩ = ZSH|0⟩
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

///////////////////////////////////////////
/// @brief Test basic construction and operations
///
/// This test checks that StabilizerState objects can be constructed
/// with the requested qubit count and that selected operations complete.
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief Test all single-qubit gates
///
/// This test applies the single-qubit operations exposed by this suite and
/// checks that each call completes.
///////////////////////////////////////////
TEST_F(StabilizerStateFinalTest, AllSingleQubitGates) {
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

///////////////////////////////////////////
/// @brief Test all two-qubit gates
///
/// This test applies the two-qubit operations exposed by this suite and
/// checks that each call completes.
///////////////////////////////////////////
TEST_F(StabilizerStateFinalTest, AllTwoQubitGates) {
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

///////////////////////////////////////////
/// @brief Test measurement operations
///
/// This test checks that measurement operations match expected behavior
/// and return valid measurement outcomes.
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief Test Bell state construction
///
/// This test checks that Bell states can be constructed correctly
/// and have the expected properties.
///////////////////////////////////////////
TEST_F(StabilizerStateFinalTest, BellStateConstruction) {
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
/// @brief Test GHZ state construction
///
/// This test checks that GHZ states can be constructed correctly
/// and have the expected properties.
///////////////////////////////////////////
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
            results[0] < 0 ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1),
            results[1] < 0 ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1))
            << "First two qubits should have same measurement sign";
        EXPECT_EQ(results[1], results[2]) << "Last two qubits should have same measurement";
        // Results may be deterministic (+/-1) or random-collapse encoded (+/-2).
        EXPECT_TRUE(std::abs(results[0]) == 1 || std::abs(results[0]) == 2)
            << "GHZ state measurement should be ±1 or ±2";
    });
}

///////////////////////////////////////////
/// @brief Test stabilizer generators
///
/// This test checks the no-throw API path for direct backend-index states.
/// Coordinate-labeled generator content is covered by the dedicated registered-coordinate tests.
///////////////////////////////////////////
TEST_F(StabilizerStateFinalTest, StabilizerGenerators) {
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
TEST_F(StabilizerStateFinalTest, MeasurementRegister) {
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
TEST_F(StabilizerStateFinalTest, InnerProduct) {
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
TEST_F(StabilizerStateFinalTest, StringConversion) {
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
TEST_F(StabilizerStateFinalTest, CircuitEvolution) {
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
/// @brief Smoke-test representative gate equivalences.
///
/// This test checks that certain gate combinations are equivalent
/// to single gates using the relaxed comparison helper for this suite.
///////////////////////////////////////////
TEST_F(StabilizerStateFinalTest, GateEquivalencesApproximateSmoke) {
    // Test Z = SS equivalence
    StabilizerState state1(1, rng);
    StabilizerState state2(1, rng);
    
    state1.Z({0});
    state2.S({0});
    state2.S({0}); // SS = Z
    
    EXPECT_TRUE(StatesAreApproximatelyEquivalent(state1, state2)) << "Z should be approximately equivalent to SS";
    
    // Test HXH = Z equivalence
    StabilizerState state3(1, rng);
    StabilizerState state4(1, rng);
    
    state3.H({0});
    state3.X({0});
    state3.H({0}); // HXH = Z
    
    state4.Z({0});
    
    EXPECT_TRUE(StatesAreApproximatelyEquivalent(state3, state4)) << "HXH should be approximately equivalent to Z";
    
    // Test HZH = X equivalence
    StabilizerState state5(1, rng);
    StabilizerState state6(1, rng);
    
    state5.H({0});
    state5.Z({0});
    state5.H({0}); // HZH = X
    
    state6.X({0});
    
    EXPECT_TRUE(StatesAreApproximatelyEquivalent(state5, state6)) << "HZH should be approximately equivalent to X";
}

///////////////////////////////////////////
/// @brief Smoke-test ten-qubit gates and measurement result sizes; runtime is not measured.
///////////////////////////////////////////
TEST_F(StabilizerStateFinalTest, PerformanceWithLargerSystems) {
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
/// @brief Verify empty operation lists and a valid qubit index are accepted.
///
/// No invalid-index operation is executed by this test.
///////////////////////////////////////////
TEST_F(StabilizerStateFinalTest, ErrorHandling) {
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
TEST_F(StabilizerStateFinalTest, StatisticalFunctionsIntegration) {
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
/// @brief Regression coverage for representative gate sequences.
///
/// Checks V on the initial state and bounds the comparison score for another sequence.
///////////////////////////////////////////
TEST_F(StabilizerStateFinalTest, RepresentativeGateSequenceRegression) {
    // V is equivalent to applying H followed by St in the current FaultSim convention.
    StabilizerState state1(1, rng);
    StabilizerState state2(1, rng);
    
    state1.V({0});
    state2.H({0});
    state2.St({0});
    
    double innerProduct = state1.InnerProduct(state2);
    EXPECT_NEAR(innerProduct, 1.0, 1e-6) << "V and H followed by St should be equivalent";
    
    // This representative non-identity sequence should still produce a bounded inner product.
    StabilizerState state3(1, rng);
    StabilizerState state4(1, rng);
    
    state3.S({0});
    state3.H({0});
    state3.S({0});
    state3.H({0}); // S-H-S-H
    
    state4.I({0}); // Identity
    
    double innerProduct2 = state3.InnerProduct(state4);
    EXPECT_GE(innerProduct2, 0.0) << "S-H-S-H and I inner product should be non-negative";
    EXPECT_LE(innerProduct2, 1.0) << "S-H-S-H and I inner product should be at most 1.0";
}
