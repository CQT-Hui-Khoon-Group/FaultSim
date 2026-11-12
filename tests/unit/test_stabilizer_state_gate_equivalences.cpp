////////////////////////////////////////////////////////////
/// @file test_stabilizer_state_gate_equivalences.cpp
/// @brief Checks StabilizerState gate identities, state preparations and basis-change measurements.
///
/// Compares gate combinations with single gates on the selected input states,
/// using FaultSim's Clifford conventions. Also checks prepared Pauli eigenstates
/// and basis-change measurement decompositions; it does not exhaust all inputs.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <gtest/gtest.h>
#include <random>
#include <vector>

////////////////////////////////////////////////////////////
/// @class StabilizerStateGateEquivalenceTest
/// @brief Fixture with a seeded random engine and helpers that prepare registered states and compare all Pauli
///        expectations.
///
/// Seeds the construction random number generator (RNG) and supplies local state-preparation and comparison
/// helpers. States are owned by individual tests; teardown performs no cleanup.
////////////////////////////////////////////////////////////
class StabilizerStateGateEquivalenceTest : public ::testing::Test {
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
    /// @param numQubits Number of qubits in the test register.
    /// @return New all-zero state.
    ////////////////////////////////////////////////////////////
    StabilizerState CreateKnownState(int numQubits) {
      StabilizerState state(0, rng);
      for (std::uint16_t qubit = 0; qubit < numQubits; ++qubit) {
        state.AddQubits({{qubit}});
      }
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Compares all Pauli expectations of the one- and two-qubit fixtures.
    ///
    /// @param state1 First simulator state.
    /// @param state2 Second simulator state.
    /// @return True when register sizes and every Pauli expectation agree.
    ////////////////////////////////////////////////////////////
    bool StatesAreEquivalent(const StabilizerState& state1, const StabilizerState& state2) {
      if (state1.GetNumQubits() != state2.GetNumQubits()) {
        return false;
      }
      std::size_t pauliCount = 1;
      for (std::size_t qubit = 0; qubit < state1.GetNumQubits(); ++qubit) {
        pauliCount *= 4;
      }
      for (std::size_t index = 0; index < pauliCount; ++index) {
        PauliOperator pauli{false, {}};
        std::size_t digits = index;
        for (std::uint16_t qubit = 0; qubit < state1.GetNumQubits(); ++qubit) {
          const char letter = "IXYZ"[digits % 4];
          if (letter != 'I') {
            pauli.second[{qubit}] = letter;
          }
          digits /= 4;
        }
        if (state1.PeekPauliExpectation(pauli) != state2.PeekPauliExpectation(pauli)) {
          return false;
        }
      }
      return true;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Prepares the +Z eigenstate on one qubit.
    ///
    /// @return One-qubit |0> state.
    ////////////////////////////////////////////////////////////
    StabilizerState CreateZeroState() {
      StabilizerState state = CreateKnownState(1);
      // |0⟩ is the default state
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Prepares the -Z eigenstate on one qubit.
    ///
    /// @return One-qubit |1> state.
    ////////////////////////////////////////////////////////////
    StabilizerState CreateOneState() {
      StabilizerState state = CreateKnownState(1);
      state.X({0});  // |1⟩ = X|0⟩
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Prepares the +X eigenstate on one qubit.
    ///
    /// @return One-qubit |+> state.
    ////////////////////////////////////////////////////////////
    StabilizerState CreatePlusState() {
      StabilizerState state = CreateKnownState(1);
      state.H({0});  // |+⟩ = H|0⟩
      return state;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Prepares the -X eigenstate on one qubit.
    ///
    /// @return One-qubit |-> state.
    ////////////////////////////////////////////////////////////
    StabilizerState CreateMinusState() {
      StabilizerState state = CreateKnownState(1);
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
      StabilizerState state = CreateKnownState(1);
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
      StabilizerState state = CreateKnownState(1);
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
      StabilizerState state = CreateKnownState(2);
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
/// @brief On |0>, SS matches Z, HXH matches Z, HZH matches X, and St, X, S matches Y.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateGateEquivalenceTest, PauliGateEquivalences) {
  StabilizerState state1 = CreateKnownState(1);
  StabilizerState state2 = CreateKnownState(1);

  state1.Z({0});

  state2.S({0});
  state2.S({0});  // SS = Z

  EXPECT_TRUE(StatesAreEquivalent(state1, state2)) << "Z should be equivalent to SS";

  StabilizerState state3 = CreateKnownState(1);
  StabilizerState state4 = CreateKnownState(1);

  state3.H({0});
  state3.X({0});
  state3.H({0});  // HXH = Z

  state4.Z({0});

  EXPECT_TRUE(StatesAreEquivalent(state3, state4)) << "HXH should be equivalent to Z";

  StabilizerState state5 = CreateKnownState(1);
  StabilizerState state6 = CreateKnownState(1);

  state5.H({0});
  state5.Z({0});
  state5.H({0});  // HZH = X

  state6.X({0});

  EXPECT_TRUE(StatesAreEquivalent(state5, state6)) << "HZH should be equivalent to X";

  // Test S X St = Y using calls St, X, then S.
  StabilizerState state7 = CreateKnownState(1);
  StabilizerState state8 = CreateKnownState(1);

  state7.St({0});
  state7.X({0});
  state7.S({0});  // SXSt = Y

  state8.Y({0});

  EXPECT_TRUE(StatesAreEquivalent(state7, state8)) << "SXSt should be equivalent to Y";
}

////////////////////////////////////////////////////////////
/// @brief On |0>, V matches H followed by St, and W matches two V gates and the sequence H, St, H, St.
///
/// V = S†·H (Hadamard then S† on the ket); W = V·V.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateGateEquivalenceTest, VAndWGateEquivalences) {
  StabilizerState state1 = CreateKnownState(1);
  StabilizerState state2 = CreateKnownState(1);

  state1.V({0});

  state2.H({0});
  state2.St({0});

  EXPECT_TRUE(StatesAreEquivalent(state1, state2)) << "V should be S†·H";

  StabilizerState state3 = CreateKnownState(1);
  StabilizerState state4 = CreateKnownState(1);

  state3.W({0});

  state4.V({0});
  state4.V({0});

  EXPECT_TRUE(StatesAreEquivalent(state3, state4)) << "W should be V·V";

  StabilizerState state5 = CreateKnownState(1);
  StabilizerState state6 = CreateKnownState(1);

  state5.W({0});

  state6.H({0});
  state6.St({0});
  state6.H({0});
  state6.St({0});

  EXPECT_TRUE(StatesAreEquivalent(state5, state6)) << "W should be H·St·H·St";
}

////////////////////////////////////////////////////////////
/// @brief Each composite gate matches its component gates applied in sequence on all six Pauli eigenstates.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateGateEquivalenceTest, CompositeGateEquivalences) {
  std::unordered_map<std::string, std::vector<std::string>> gateEquivalences = {
      {"VX", {"X", "V"}},
      {"VY", {"Y", "V"}},
      {"VZ", {"Z", "V"}},
      {"WX", {"X", "W"}},
      {"WY", {"Y", "W"}},
      {"WZ", {"Z", "W"}},
      {"HX", {"X", "H"}},
      {"HY", {"Y", "H"}},
      {"HZ", {"Z", "H"}},
      {"HW", {"W", "H"}},
      {"HWX", {"X", "W", "H"}},
      {"HWY", {"Y", "W", "H"}},
      {"HWZ", {"Z", "W", "H"}},
      {"HV", {"V", "H"}},
      {"HVX", {"X", "V", "H"}},
      {"HVY", {"Y", "V", "H"}},
      {"HVZ", {"Z", "V", "H"}}};

  std::unordered_map<std::uint64_t, std::int8_t> cycleMeasurementRegister;
  for (const auto& [gate, equivalentGates] : gateEquivalences) {
    for (const auto& preparation :
         std::vector<std::vector<std::string>>{{}, {"X"}, {"H"}, {"H", "Z"}, {"H", "S"}, {"H", "S", "Z"}}) {
      StabilizerState state1 = CreateKnownState(1);
      StabilizerState state2 = CreateKnownState(1);
      for (const auto& operation : preparation) {
        state1.ApplyOperation(operation, {0}, cycleMeasurementRegister);
        state2.ApplyOperation(operation, {0}, cycleMeasurementRegister);
      }

      state1.ApplyOperation(gate, {0}, cycleMeasurementRegister);

      std::string equivalentGatesString = "(";
      for (const auto& equivalentGate : equivalentGates) {
        state2.ApplyOperation(equivalentGate, {0}, cycleMeasurementRegister);
        equivalentGatesString += equivalentGate + ", ";
      }
      equivalentGatesString += ")";

      EXPECT_TRUE(StatesAreEquivalent(state1, state2))
          << gate << " should be equivalent to the component gates " << equivalentGatesString;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief On |0>, SqrtX twice and SqrtXt twice each match X, and SqrtX followed by SqrtXt matches I.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateGateEquivalenceTest, SquareRootGateEquivalences) {
  // Test SqrtX² = X equivalence
  StabilizerState state1 = CreateKnownState(1);
  StabilizerState state2 = CreateKnownState(1);

  state1.SqrtX({0});
  state1.SqrtX({0});

  state2.X({0});

  EXPECT_TRUE(StatesAreEquivalent(state1, state2)) << "SqrtX² should be equivalent to X";

  // Test SqrtXt² = X equivalence
  StabilizerState state3 = CreateKnownState(1);
  StabilizerState state4 = CreateKnownState(1);

  state3.SqrtXt({0});
  state3.SqrtXt({0});

  state4.X({0});

  EXPECT_TRUE(StatesAreEquivalent(state3, state4)) << "SqrtXt² should be equivalent to X";

  // Test SqrtX SqrtXt = I equivalence
  StabilizerState state5 = CreateKnownState(1);
  StabilizerState state6 = CreateKnownState(1);

  state5.SqrtX({0});
  state5.SqrtXt({0});

  state6.I({0});

  EXPECT_TRUE(StatesAreEquivalent(state5, state6)) << "SqrtX SqrtXt should be equivalent to I";
}

////////////////////////////////////////////////////////////
/// @brief On |0>, four S gates, St then S, and S then St each match I, and three S gates match St.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateGateEquivalenceTest, SGateEquivalences) {
  // Test S⁴ = I equivalence
  StabilizerState state1 = CreateKnownState(1);
  StabilizerState state2 = CreateKnownState(1);

  state1.S({0});
  state1.S({0});
  state1.S({0});
  state1.S({0});

  state2.I({0});

  EXPECT_TRUE(StatesAreEquivalent(state1, state2)) << "S⁴ should be equivalent to I";

  // Test St S = I equivalence
  StabilizerState state3 = CreateKnownState(1);
  StabilizerState state4 = CreateKnownState(1);

  state3.St({0});
  state3.S({0});

  state4.I({0});

  EXPECT_TRUE(StatesAreEquivalent(state3, state4)) << "St S should be equivalent to I";

  // Test S St = I equivalence
  StabilizerState state5 = CreateKnownState(1);
  StabilizerState state6 = CreateKnownState(1);

  state5.S({0});
  state5.St({0});

  state6.I({0});

  EXPECT_TRUE(StatesAreEquivalent(state5, state6)) << "S St should be equivalent to I";

  // Test S*S*S = St equivalence
  StabilizerState state7 = CreateKnownState(1);
  StabilizerState state8 = CreateKnownState(1);

  state7.S({0});
  state7.S({0});
  state7.S({0});

  state8.St({0});

  EXPECT_TRUE(StatesAreEquivalent(state7, state8)) << "S*S*S should be equivalent to St";
}

////////////////////////////////////////////////////////////
/// @brief On |00>, CNOT, CZ and XCY each applied twice match I.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateGateEquivalenceTest, TwoQubitGateEquivalences) {
  // Test CNOT² = I equivalence
  StabilizerState state1 = CreateKnownState(2);
  StabilizerState state2 = CreateKnownState(2);

  state1.CNOT({0, 1});
  state1.CNOT({0, 1});

  state2.I({0, 1});

  EXPECT_TRUE(StatesAreEquivalent(state1, state2)) << "CNOT² should be equivalent to I";

  // Test CZ² = I equivalence
  StabilizerState state3 = CreateKnownState(2);
  StabilizerState state4 = CreateKnownState(2);

  state3.CZ({0, 1});
  state3.CZ({0, 1});

  state4.I({0, 1});

  EXPECT_TRUE(StatesAreEquivalent(state3, state4)) << "CZ² should be equivalent to I";

  // Test XCY² = I equivalence
  StabilizerState state5 = CreateKnownState(2);
  StabilizerState state6 = CreateKnownState(2);

  state5.XCY({0, 1});
  state5.XCY({0, 1});

  state6.I({0, 1});

  EXPECT_TRUE(StatesAreEquivalent(state5, state6)) << "XCY² should be equivalent to I";
}

////////////////////////////////////////////////////////////
/// @brief H, H then Z, H then S, and H, S, Z prepare the same states as the fixture's |+>, |->, |+i> and |-i>
///        helpers.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateGateEquivalenceTest, StatePreparationEquivalences) {
  StabilizerState state1 = CreateKnownState(1);
  StabilizerState state2 = CreatePlusState();

  state1.H({0});  // |+⟩ = H|0⟩

  EXPECT_TRUE(StatesAreEquivalent(state1, state2)) << "H|0⟩ should be equivalent to |+⟩";

  StabilizerState state3 = CreateKnownState(1);
  StabilizerState state4 = CreateMinusState();

  state3.H({0});
  state3.Z({0});  // |-⟩ = ZH|0⟩

  EXPECT_TRUE(StatesAreEquivalent(state3, state4)) << "HZ|0⟩ should be equivalent to |-⟩";

  StabilizerState state5 = CreateKnownState(1);
  StabilizerState state6 = CreatePlusIState();

  state5.H({0});
  state5.S({0});  // |+i⟩ = SH|0⟩

  EXPECT_TRUE(StatesAreEquivalent(state5, state6)) << "HS|0⟩ should be equivalent to |+i⟩";

  StabilizerState state7 = CreateKnownState(1);
  StabilizerState state8 = CreateMinusIState();

  state7.H({0});
  state7.S({0});
  state7.Z({0});  // |-i⟩ = ZSH|0⟩

  EXPECT_TRUE(StatesAreEquivalent(state7, state8)) << "HSZ|0⟩ should be equivalent to |-i⟩";
}

////////////////////////////////////////////////////////////
/// @brief H then CNOT matches the fixture's Bell pair, and Z on either qubit of that pair gives the same state.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateGateEquivalenceTest, BellStatePreparationEquivalences) {
  // Test |00⟩ + |11⟩ Bell state preparation
  StabilizerState state1 = CreateKnownState(2);
  StabilizerState state2 = CreateBellState();

  state1.H({0});
  state1.CNOT({0, 1});

  EXPECT_TRUE(StatesAreEquivalent(state1, state2)) << "Both methods should create same Bell state";

  // Test |00⟩ - |11⟩ Bell state preparation
  StabilizerState state3 = CreateKnownState(2);
  StabilizerState state4 = CreateKnownState(2);

  // Method 1: H, CNOT to |Φ+⟩, then Z on qubit 1 → |Φ−⟩
  state3.H({0});
  state3.CNOT({0, 1});
  state3.Z({1});

  // Method 2: same, then Z on qubit 0 → |Φ−⟩ (same stabilizer subspace)
  state4.H({0});
  state4.CNOT({0, 1});
  state4.Z({0});

  // These should be equivalent (up to global phase)
  EXPECT_TRUE(StatesAreEquivalent(state3, state4)) << "Both methods should create same Bell state";
}

////////////////////////////////////////////////////////////
/// @brief Pauli eigenstates measure to their eigenvalues, and MX and MY match basis-change MZ sequences in outcome and
///        post-measurement state.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateGateEquivalenceTest, MeasurementEquivalences) {
  // Test that measuring |+⟩ in X basis gives +1
  StabilizerState state1 = CreatePlusState();

  auto results = state1.MX({0});
  EXPECT_EQ(results.size(), 1);
  EXPECT_EQ(results[0], 1) << "Measuring |+⟩ in X basis should give +1";

  // Test that measuring |-⟩ in X basis gives -1
  StabilizerState state2 = CreateMinusState();

  auto results2 = state2.MX({0});
  EXPECT_EQ(results2.size(), 1);
  EXPECT_EQ(results2[0], -1) << "Measuring |-⟩ in X basis should give -1";

  // Test that measuring |+i⟩ in Y basis gives +1
  StabilizerState state3 = CreatePlusIState();

  auto results3 = state3.MY({0});
  EXPECT_EQ(results3.size(), 1);
  EXPECT_EQ(results3[0], 1) << "Measuring |+i⟩ in Y basis should give +1";

  // Test that measuring |-i⟩ in Y basis gives -1
  StabilizerState state4 = CreateMinusIState();

  auto results4 = state4.MY({0});
  EXPECT_EQ(results4.size(), 1);
  EXPECT_EQ(results4[0], -1) << "Measuring |-i⟩ in Y basis should give -1";

  // Test that measuring |0⟩ in Z basis gives +1
  StabilizerState state5 = CreateZeroState();

  auto results5 = state5.MZ({0});
  EXPECT_EQ(results5.size(), 1);
  EXPECT_EQ(results5[0], 1) << "Measuring |0⟩ in Z basis should give +1";

  // Test that measuring |1⟩ in Z basis gives -1
  StabilizerState state6 = CreateOneState();

  auto results6 = state6.MZ({0});
  EXPECT_EQ(results6.size(), 1);
  EXPECT_EQ(results6[0], -1) << "Measuring |1⟩ in Z basis should give -1";

  // Test MX = H * MZ * H
  StabilizerState state7 = CreatePlusState();
  StabilizerState state8 = CreatePlusState();

  auto results7 = state7.MX({0});

  state8.H({0});
  auto results8 = state8.MZ({0});
  state8.H({0});

  EXPECT_EQ(results7.size(), 1);
  EXPECT_EQ(results7[0], results8[0]) << "MX should be equivalent to H * MZ";
  EXPECT_TRUE(StatesAreEquivalent(state7, state8)) << "MX should be equivalent to H * MZ";

  // Test MY = S * H * MZ * H * St
  StabilizerState state9 = CreatePlusIState();
  StabilizerState state10 = CreatePlusIState();

  auto results9 = state9.MY({0});

  state10.St({0});
  state10.H({0});
  auto results10 = state10.MZ({0});
  state10.H({0});
  state10.S({0});

  EXPECT_EQ(results9.size(), 1);
  EXPECT_EQ(results9[0], results10[0]) << "MY should be equivalent to S * H * MZ * H * St";
  EXPECT_TRUE(StatesAreEquivalent(state9, state10)) << "MY should be equivalent to S * H * MZ * H * St";
}

////////////////////////////////////////////////////////////
/// @brief Ten sequences of randomly selected single-qubit gates, each gate immediately followed by its inverse, leave
///        |0> unchanged.
///
/// Gates are drawn with DrawIndex() on std::mt19937_64 from the sorted gate list, so the sequences are the same with
/// every standard library.
////////////////////////////////////////////////////////////
TEST_F(StabilizerStateGateEquivalenceTest, RandomSingleQubitInversePairsRestoreZeroState) {
  std::mt19937_64 gateEngine(DeriveSeed("RandomSingleQubitInversePairsRestoreZeroState"));
  std::vector<std::string> gates(SQ_CLIFFORD_OPERATIONS.begin(), SQ_CLIFFORD_OPERATIONS.end());
  std::sort(gates.begin(), gates.end());

  std::unordered_map<std::uint64_t, std::int8_t> cycleMeasurementRegister;
  for (std::size_t i = 0; i < 10; i++) {
    StabilizerState state1 = CreateKnownState(1);
    StabilizerState state2 = CreateKnownState(1);

    for (std::size_t k = 0; k < 10; k++) {
      const std::string& gate = gates[DrawIndex(gateEngine, gates.size())];
      state1.ApplyOperation(gate, {0}, cycleMeasurementRegister);
      state1.ApplyOperation(INVERSE_CLIFFORD_OPERATIONS.at(gate), {0}, cycleMeasurementRegister);
    }

    EXPECT_TRUE(StatesAreEquivalent(state1, state2)) << "Complex gate sequences should be equivalent";
  }
}
