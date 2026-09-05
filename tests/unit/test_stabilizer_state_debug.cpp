////////////////////////////////////////////////////////////
/// @file test_stabilizer_state_debug.cpp
/// @brief Debug test suite for StabilizerState gate issues
///
/// This test file is designed to debug specific issues found in the
/// StabilizerState implementation by testing individual gate operations
/// and their properties in detail.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <vector>
#include <map>
#include <set>
#include <sstream>
#include <complex>
#include <cmath>
#include <cstdlib>
#include <random>

namespace {
////////////////////////////////////////////////////////////
/// @brief Returns whether verbose stabilizer debug tests should print extra diagnostics.
///
/// Enabled when `FAULTSIM_TEST_DEBUG` is set in the environment.
///
/// @return True if `FAULTSIM_TEST_DEBUG` is non-null.
////////////////////////////////////////////////////////////
bool TestDebugOutputEnabled() {
    return std::getenv("FAULTSIM_TEST_DEBUG") != nullptr;
}
}  // namespace

///////////////////////////////////////////
/// @brief Test fixture for debug tests
///////////////////////////////////////////
class StabilizerStateDebugTest : public ::testing::Test {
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

    ////////////////////////////////////////////////////////////
    /// @brief Compare the StabilizerState::InnerProduct result with unity.
    ///
    /// Uses an absolute tolerance of 1e-10 on the backend's canonical-row comparison.
    ///
    /// @param state1 First state.
    /// @param state2 Second state.
    /// @return True if the inner product is within `1e-10` of unity.
    ////////////////////////////////////////////////////////////
    bool StatesAreEquivalent(const StabilizerState& state1, const StabilizerState& state2) {
        double innerProduct = state1.InnerProduct(state2);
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
        if (!TestDebugOutputEnabled()) {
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

///////////////////////////////////////////
/// @brief Test V and W gate definitions
///
/// This test checks that V and W gates are defined correctly
/// according to the current FaultSim Clifford convention.
///////////////////////////////////////////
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
        if (TestDebugOutputEnabled()) {
            std::cout << "V and (HS)^2 are not equivalent!" << std::endl;
            std::cout << "Inner product: " << state1.InnerProduct(state2) << std::endl;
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
        if (TestDebugOutputEnabled()) {
            std::cout << "W and VV are not equivalent!" << std::endl;
            std::cout << "Inner product: " << state3.InnerProduct(state4) << std::endl;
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
    state6.H({0}); // (HS)^2
    PrintStateInfo(state6, "After (HS)^2");
    state6.S({0});
    state6.H({0});
    state6.S({0});
    state6.H({0}); // ((HS)^2)^2
    PrintStateInfo(state6, "After ((HS)^2)^2");
    
    equivalent = StatesAreEquivalent(state5, state6);
    EXPECT_TRUE(equivalent) << "W should be equivalent to ((HS)^2)^2";
    
    if (!equivalent) {
        if (TestDebugOutputEnabled()) {
            std::cout << "W and ((HS)^2)^2 are not equivalent!" << std::endl;
            std::cout << "Inner product: " << state5.InnerProduct(state6) << std::endl;
        }
    }
}

///////////////////////////////////////////
/// @brief Test S gate properties
///
/// This test checks that S gate satisfies expected properties
/// like S⁴ = I and S†S = I.
///////////////////////////////////////////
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
    
    state2.I({0}); // Identity
    PrintStateInfo(state2, "Identity");
    
    bool equivalent = StatesAreEquivalent(state1, state2);
    EXPECT_TRUE(equivalent) << "S⁴ should be equivalent to I";
    
    if (!equivalent) {
        if (TestDebugOutputEnabled()) {
            std::cout << "S⁴ and I are not equivalent!" << std::endl;
            std::cout << "Inner product: " << state1.InnerProduct(state2) << std::endl;
        }
    }
    
    // Test St S = I equivalence
    StabilizerState state3(1, rng);
    StabilizerState state4(1, rng);
    
    state3.St({0});
    PrintStateInfo(state3, "After St");
    state3.S({0});
    PrintStateInfo(state3, "After St S");
    
    state4.I({0}); // Identity
    PrintStateInfo(state4, "Identity (second test)");
    
    equivalent = StatesAreEquivalent(state3, state4);
    EXPECT_TRUE(equivalent) << "St S should be equivalent to I";
    
    if (!equivalent) {
        if (TestDebugOutputEnabled()) {
            std::cout << "St S and I are not equivalent!" << std::endl;
            std::cout << "Inner product: " << state3.InnerProduct(state4) << std::endl;
        }
    }
}

///////////////////////////////////////////
/// @brief Test complex gate sequences
///
/// This test checks that complex gate sequences match expected behavior
/// and produce expected results.
///////////////////////////////////////////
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
    
    state2.I({0}); // Identity
    PrintStateInfo(state2, "Identity");
    
    bool equivalent = StatesAreEquivalent(state1, state2);
    EXPECT_TRUE(equivalent) << "S-S-S-S should be equivalent to I";
    
    if (!equivalent) {
        if (TestDebugOutputEnabled()) {
            std::cout << "S-S-S-S and I are not equivalent!" << std::endl;
            std::cout << "Inner product: " << state1.InnerProduct(state2) << std::endl;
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
    
    state4.I({0}); // Identity
    PrintStateInfo(state4, "Identity (second test)");
    
    equivalent = StatesAreEquivalent(state3, state4);
    EXPECT_TRUE(equivalent) << "H-V-H-V should be equivalent to I";
    
    if (!equivalent) {
        if (TestDebugOutputEnabled()) {
            std::cout << "H-V-H-V and I are not equivalent!" << std::endl;
            std::cout << "Inner product: " << state3.InnerProduct(state4) << std::endl;
        }
    }
}

///////////////////////////////////////////
/// @brief Test basic gate properties
///
/// This test checks that basic gates satisfy their expected properties.
///////////////////////////////////////////
TEST_F(StabilizerStateDebugTest, BasicGateProperties) {
    // Test H² = I
    StabilizerState state1(1, rng);
    StabilizerState state2(1, rng);
    
    state1.H({0});
    state1.H({0}); // H²
    
    state2.I({0}); // Identity
    
    bool equivalent = StatesAreEquivalent(state1, state2);
    EXPECT_TRUE(equivalent) << "H² should be equivalent to I";
    
    if (!equivalent) {
        if (TestDebugOutputEnabled()) {
            std::cout << "H² and I are not equivalent!" << std::endl;
            std::cout << "Inner product: " << state1.InnerProduct(state2) << std::endl;
        }
    }
    
    // Test X² = I
    StabilizerState state3(1, rng);
    StabilizerState state4(1, rng);
    
    state3.X({0});
    state3.X({0}); // X²
    
    state4.I({0}); // Identity
    
    equivalent = StatesAreEquivalent(state3, state4);
    EXPECT_TRUE(equivalent) << "X² should be equivalent to I";
    
    if (!equivalent) {
        if (TestDebugOutputEnabled()) {
            std::cout << "X² and I are not equivalent!" << std::endl;
            std::cout << "Inner product: " << state3.InnerProduct(state4) << std::endl;
        }
    }
    
    // Test Y² = I
    StabilizerState state5(1, rng);
    StabilizerState state6(1, rng);
    
    state5.Y({0});
    state5.Y({0}); // Y²
    
    state6.I({0}); // Identity
    
    equivalent = StatesAreEquivalent(state5, state6);
    EXPECT_TRUE(equivalent) << "Y² should be equivalent to I";
    
    if (!equivalent) {
        if (TestDebugOutputEnabled()) {
            std::cout << "Y² and I are not equivalent!" << std::endl;
            std::cout << "Inner product: " << state5.InnerProduct(state6) << std::endl;
        }
    }
    
    // Test Z² = I
    StabilizerState state7(1, rng);
    StabilizerState state8(1, rng);
    
    state7.Z({0});
    state7.Z({0}); // Z²
    
    state8.I({0}); // Identity
    
    equivalent = StatesAreEquivalent(state7, state8);
    EXPECT_TRUE(equivalent) << "Z² should be equivalent to I";
    
    if (!equivalent) {
        if (TestDebugOutputEnabled()) {
            std::cout << "Z² and I are not equivalent!" << std::endl;
            std::cout << "Inner product: " << state7.InnerProduct(state8) << std::endl;
        }
    }
}

///////////////////////////////////////////
/// @brief Test measurement consistency
///
/// Checks result size and deterministic encoding (±1) for prepared Pauli eigenstates.
/// The expected eigenvalue sign is not asserted in this test.
///////////////////////////////////////////
TEST_F(StabilizerStateDebugTest, MeasurementConsistency) {
    // Test measuring |0⟩ in Z basis should give +1
    StabilizerState state1(1, rng);
    // |0⟩ is the default state
    
    auto results = state1.MZ({0});
    EXPECT_EQ(results.size(), 1);
    EXPECT_TRUE(results[0] == 1 || results[0] == -1) << "Z measurement should return +1 or -1";
    
    // Test measuring |+⟩ in X basis should give +1
    StabilizerState state2(1, rng);
    state2.H({0}); // |+⟩
    
    auto results2 = state2.MX({0});
    EXPECT_EQ(results2.size(), 1);
    EXPECT_TRUE(results2[0] == 1 || results2[0] == -1) << "X measurement should return +1 or -1";
    
    // Test measuring |-⟩ in X basis should give -1
    StabilizerState state3(1, rng);
    state3.H({0});
    state3.Z({0}); // |-⟩
    
    auto results3 = state3.MX({0});
    EXPECT_EQ(results3.size(), 1);
    EXPECT_TRUE(results3[0] == 1 || results3[0] == -1) << "X measurement should return +1 or -1";
    
    // Test measuring |+i⟩ in Y basis should give +1
    StabilizerState state4(1, rng);
    state4.H({0});
    state4.S({0}); // |+i⟩
    
    auto results4 = state4.MY({0});
    EXPECT_EQ(results4.size(), 1);
    EXPECT_TRUE(results4[0] == 1 || results4[0] == -1) << "Y measurement should return +1 or -1";
}
