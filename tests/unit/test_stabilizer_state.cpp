////////////////////////////////////////////////////////////
/// @file test_stabilizer_state.cpp
/// @brief Unit tests for the StabilizerState class in FaultSim
///
/// Covers construction, representative single- and two-qubit Clifford operations,
/// measurements, stabilizer queries, and integration with statistics helpers.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Numerics/Statistics.hpp>
#include <algorithm>
#include <vector>
#include <map>
#include <set>
#include <sstream>

///////////////////////////////////////////
/// @brief Test fixture for StabilizerState tests
///
/// Shared setup hook for stabilizer tests (currently minimal; tests construct local states).
///////////////////////////////////////////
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
        const std::vector<SimulatorBase::MeasurementResult> measurements =
            state.EndConditionedMeasurements();
        const std::size_t randomMeasurementCount = std::count_if(
            measurements.begin(),
            measurements.end(),
            [](const SimulatorBase::MeasurementResult& measurement) {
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
    const std::vector<SimulatorBase::MeasurementResult> measurements =
        state.EndConditionedMeasurements();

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
/// @test Overlap between two single-qubit states
///
/// Verifies: `InnerProduct` returns a value in [0, 1] for two one-qubit states.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateTest, InnerProduct) {
    StabilizerState state1(1);
    StabilizerState state2(1);

    // Test inner product
    EXPECT_NO_THROW({
        double product = state1.InnerProduct(state2);
        EXPECT_GE(product, 0.0);
        EXPECT_LE(product, 1.0);
    });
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
