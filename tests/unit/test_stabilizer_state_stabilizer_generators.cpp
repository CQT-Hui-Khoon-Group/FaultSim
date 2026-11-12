////////////////////////////////////////////////////////////
/// @file test_stabilizer_state_stabilizer_generators.cpp
/// @brief Checks the stabilizer generators StabilizerState returns for standard Clifford states.
///
/// This test file checks that `GetStabilizerGenerators` returns mathematically
/// correct Pauli generators for standard Clifford states (product, Bell, Greenberger-Horne-Zeilinger (GHZ), |+⟩),
/// including sign, support on registered coordinates, pairwise commutation, and
/// coordinate filtering. Qubit coordinates must be registered via `AddQubits` so the indices of
/// Stim, a stabilizer-circuit simulator, map to `QubitCoordinates`.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <cstdint>
#include <gtest/gtest.h>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

// Helpers for comparing and validating stabilizer Pauli lists.
// Serialization is deterministic so multiset equality is order-independent.
// `TestStabilizerStateStabilizerGeneratorsMakeRegisteredState` wires sequential coordinates to Stim indices;
// pairwise commutation uses `MultiplyPauliOperators` equality.

////////////////////////////////////////////////////////////
/// @brief Serializes a Pauli operator's sign and sorted support deterministically for multiset comparison.
///
/// @param p Pauli operator to serialize.
/// @return Stable string containing sign and sorted support entries.
////////////////////////////////////////////////////////////
static std::string TestStabilizerStateStabilizerGeneratorsSerializePauliOperator(const PauliOperator& p) {
  std::ostringstream oss;
  oss << (p.first ? '-' : '+');
  std::vector<std::pair<std::string, char>> entries;
  entries.reserve(p.second.size());
  for (const auto& [coord, ch] : p.second) {
    std::ostringstream key;
    key << '(';
    for (std::size_t i = 0; i < coord.size(); ++i) {
      if (i != 0) {
        key << ',';
      }
      key << coord[i];
    }
    key << ')';
    entries.emplace_back(key.str(), ch);
  }
  std::sort(entries.begin(), entries.end());
  for (const auto& [k, ch] : entries) {
    oss << k << ch;
  }
  return oss.str();
}

////////////////////////////////////////////////////////////
/// @brief Collects serialized Pauli operators into a multiset for order-independent equality checks.
///
/// @param gens Pauli generators to serialize.
/// @return Multiset of serialized generator strings.
////////////////////////////////////////////////////////////
static std::multiset<std::string> TestStabilizerStateStabilizerGeneratorsToMultiset(
    const std::vector<PauliOperator>& gens) {
  std::multiset<std::string> out;
  for (const auto& g : gens) {
    out.insert(TestStabilizerStateStabilizerGeneratorsSerializePauliOperator(g));
  }
  return out;
}

////////////////////////////////////////////////////////////
/// @brief Builds an n-qubit state with coordinates `{0},{1},...,{n-1}` mapped to Stim indices `0..n-1`.
///
/// @param numQubits Number of qubits to add to the state.
/// @param rng Random generator forwarded to the stabilizer-state constructor.
/// @return Stabilizer state with consecutive registered coordinates.
////////////////////////////////////////////////////////////
static StabilizerState TestStabilizerStateStabilizerGeneratorsMakeRegisteredState(
    std::size_t numQubits,
    std::mt19937& rng) {
  StabilizerState state(0, rng);
  const std::uint16_t n = numQubits;
  for (std::uint16_t i = 0; i < n; ++i) {
    QubitSet one = {QubitCoordinates{i}};
    state.AddQubits(one);
  }
  return state;
}

////////////////////////////////////////////////////////////
/// @brief Returns true iff every pair of generators multiplies in either order to the same signed Pauli.
///
/// @param gens Pauli generators checked pairwise.
/// @return True if all generator pairs commute under `MultiplyPauliOperators`.
////////////////////////////////////////////////////////////
static bool TestStabilizerStateStabilizerGeneratorsPauliGeneratorsPairwiseCommute(
    const std::vector<PauliOperator>& gens) {
  for (std::size_t i = 0; i < gens.size(); ++i) {
    for (std::size_t j = i + 1; j < gens.size(); ++j) {
      PauliOperator ab = MultiplyPauliOperators(gens[i], gens[j]);
      PauliOperator ba = MultiplyPauliOperators(gens[j], gens[i]);
      if (ab.second != ba.second || ab.first != ba.first) {
        return false;
      }
    }
  }
  return true;
}

////////////////////////////////////////////////////////////
/// @class StabilizerGeneratorsMathTest
/// @brief Fixture holding a fixed-seed random engine for the generator checks.
///
/// Provides a fixed-seed random engine. Tests build states with
/// `TestStabilizerStateStabilizerGeneratorsMakeRegisteredState` so coordinate maps align with Stim qubit indices.
////////////////////////////////////////////////////////////
class StabilizerGeneratorsMathTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initializes the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      rng.seed(12345);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Random engine used to construct simulator or circuit fixtures.
    ////////////////////////////////////////////////////////////
    std::mt19937 rng;
};

////////////////////////////////////////////////////////////
/// @brief Product state |00⟩ yields independent Z stabilizers on each qubit
///
/// Verifies multiset {+Z₀, +Z₁} and pairwise commutation for two registered qubits
/// with no further gates applied.
////////////////////////////////////////////////////////////
TEST_F(StabilizerGeneratorsMathTest, ProductStateTwoQubitsZZGenerators) {
  StabilizerState state = TestStabilizerStateStabilizerGeneratorsMakeRegisteredState(2, rng);
  const auto& gens = state.GetStabilizerGenerators();

  ASSERT_EQ(gens.size(), 2u);
  PauliOperator z0{false, {{{0}, 'Z'}}};
  PauliOperator z1{false, {{{1}, 'Z'}}};
  EXPECT_EQ(
      TestStabilizerStateStabilizerGeneratorsToMultiset(gens),
      TestStabilizerStateStabilizerGeneratorsToMultiset({z0, z1}));
  EXPECT_TRUE(TestStabilizerStateStabilizerGeneratorsPauliGeneratorsPairwiseCommute(gens));
}

////////////////////////////////////////////////////////////
/// @brief Bell state |Φ⁺⟩ has stabilizers +XX and +ZZ
///
/// Builds H(0) then CNOT(0,1) and checks exact Pauli strings and signs against
/// the multiset {+XX, +ZZ} on coordinates {0} and {1}.
////////////////////////////////////////////////////////////
TEST_F(StabilizerGeneratorsMathTest, BellPhiPlusXXAndZZ) {
  StabilizerState state = TestStabilizerStateStabilizerGeneratorsMakeRegisteredState(2, rng);
  state.H({0});
  state.CNOT({0, 1});

  const auto& gens = state.GetStabilizerGenerators();
  ASSERT_EQ(gens.size(), 2u);

  PauliOperator xx{false, {{{0}, 'X'}, {{1}, 'X'}}};
  PauliOperator zz{false, {{{0}, 'Z'}, {{1}, 'Z'}}};
  EXPECT_EQ(
      TestStabilizerStateStabilizerGeneratorsToMultiset(gens),
      TestStabilizerStateStabilizerGeneratorsToMultiset({xx, zz}));
  EXPECT_TRUE(TestStabilizerStateStabilizerGeneratorsPauliGeneratorsPairwiseCommute(gens));
}

////////////////////////////////////////////////////////////
/// @brief GHZ state has three commuting generators matching Stim canonical form
///
/// Circuit H(0); CNOT(0,1); CNOT(0,2). Expects +XXX and two independent Z-type
/// rows in Stim’s canonical basis (here +Z₀Z₂ and +Z₁Z₂). Equivalent generators may differ.
////////////////////////////////////////////////////////////
TEST_F(StabilizerGeneratorsMathTest, GHZStateThreeGeneratorsCommute) {
  StabilizerState state = TestStabilizerStateStabilizerGeneratorsMakeRegisteredState(3, rng);
  state.H({0});
  state.CNOT({0, 1});
  state.CNOT({0, 2});

  const auto& gens = state.GetStabilizerGenerators();
  ASSERT_EQ(gens.size(), 3u);
  EXPECT_TRUE(TestStabilizerStateStabilizerGeneratorsPauliGeneratorsPairwiseCommute(gens));

  // Canonical generators from Stim for H(0); CX(0,1); CX(0,2) — Z-types need not be ZZI/IZZ.
  PauliOperator xxx{false, {{{0}, 'X'}, {{1}, 'X'}, {{2}, 'X'}}};
  PauliOperator ziz{false, {{{0}, 'Z'}, {{2}, 'Z'}}};
  PauliOperator izz{false, {{{1}, 'Z'}, {{2}, 'Z'}}};
  EXPECT_EQ(
      TestStabilizerStateStabilizerGeneratorsToMultiset(gens),
      TestStabilizerStateStabilizerGeneratorsToMultiset({xxx, ziz, izz}));
}

////////////////////////////////////////////////////////////
/// @brief |+⟩ on one qubit is stabilized by +X
///
/// Applies H to |0⟩ on a single registered qubit and expects one generator +X.
////////////////////////////////////////////////////////////
TEST_F(StabilizerGeneratorsMathTest, PlusStateSingleXGenerator) {
  StabilizerState state = TestStabilizerStateStabilizerGeneratorsMakeRegisteredState(1, rng);
  state.H({0});

  const auto& gens = state.GetStabilizerGenerators();
  ASSERT_EQ(gens.size(), 1u);
  PauliOperator x{false, {{{0}, 'X'}}};
  EXPECT_EQ(
      TestStabilizerStateStabilizerGeneratorsToMultiset(gens), TestStabilizerStateStabilizerGeneratorsToMultiset({x}));
}

////////////////////////////////////////////////////////////
/// @brief Coordinate filter drops generators with support outside the chosen set
///
/// With both coordinates, Bell stabilizers are returned; with only one coordinate,
/// neither +XX nor +ZZ is fully supported on that subset, so the result is empty.
////////////////////////////////////////////////////////////
TEST_F(StabilizerGeneratorsMathTest, FilterByCoordinatesKeepsOnlyGeneratorsSupportedOnSubset) {
  StabilizerState state = TestStabilizerStateStabilizerGeneratorsMakeRegisteredState(2, rng);
  state.H({0});
  state.CNOT({0, 1});

  std::set<QubitCoordinates> both = {{0}, {1}};
  const auto& full = state.GetStabilizerGenerators(both);
  ASSERT_EQ(full.size(), 2u);

  // Neither Bell stabilizer is supported entirely on a single coordinate.
  std::set<QubitCoordinates> only0 = {{0}};
  EXPECT_TRUE(state.GetStabilizerGenerators(only0).empty());

  std::set<QubitCoordinates> only1 = {{1}};
  EXPECT_TRUE(state.GetStabilizerGenerators(only1).empty());
}

////////////////////////////////////////////////////////////
/// @brief Pure n-qubit stabilizer states have n independent commuting generators
///
/// For n = 1..4 on the default product state, checks generator count, non-empty
/// support on each row, and pairwise commutation.
////////////////////////////////////////////////////////////
TEST_F(StabilizerGeneratorsMathTest, GeneratorCountMatchesQubitCountForPureStabilizerState) {
  for (std::size_t n = 1; n <= 4; ++n) {
    StabilizerState state = TestStabilizerStateStabilizerGeneratorsMakeRegisteredState(n, rng);
    const auto& gens = state.GetStabilizerGenerators();
    EXPECT_EQ(gens.size(), n) << "Expected n independent stabilizer generators for an n-qubit pure Clifford state.";
    for (const auto& g : gens) {
      EXPECT_FALSE(g.second.empty()) << "Each generator should act non-trivially somewhere.";
    }
    EXPECT_TRUE(TestStabilizerStateStabilizerGeneratorsPauliGeneratorsPairwiseCommute(gens));
  }
}

////////////////////////////////////////////////////////////
/// @brief H conjugates +X₀ to +Z₀ under the default convention.
////////////////////////////////////////////////////////////
TEST_F(StabilizerGeneratorsMathTest, ConjugatePauliOperatorsHMapsXToZ) {
  const PauliOperator xPauli{false, {{{0}, 'X'}}};
  const CircuitLayout hCircuit = {{{"H", {{{0}}}}}};
  const auto conjugated = StabilizerState::ConjugatePauliOperators({xPauli}, hCircuit);
  ASSERT_EQ(conjugated.size(), 1u);
  const PauliOperator zPauli{false, {{{0}, 'Z'}}};
  EXPECT_EQ(
      TestStabilizerStateStabilizerGeneratorsSerializePauliOperator(conjugated[0]),
      TestStabilizerStateStabilizerGeneratorsSerializePauliOperator(zPauli));
}

////////////////////////////////////////////////////////////
/// @brief Conjugating |00⟩ Z generators through Bell prep matches evolved stabilizers.
////////////////////////////////////////////////////////////
TEST_F(StabilizerGeneratorsMathTest, ConjugatePauliOperatorsMatchesEvolveStabilizers) {
  StabilizerState productState = TestStabilizerStateStabilizerGeneratorsMakeRegisteredState(2, rng);
  const auto zGenerators = productState.GetStabilizerGenerators();

  const CircuitLayout bellPrep = {{{"H", {{{0}}}}}, {{"CNOT", {{{0}}, {{1}}}}}};

  const auto conjugatedGenerators = StabilizerState::ConjugatePauliOperators(zGenerators, bellPrep);

  StabilizerState bellState = TestStabilizerStateStabilizerGeneratorsMakeRegisteredState(2, rng);
  bellState.Evolve(bellPrep);
  const auto bellGenerators = bellState.GetStabilizerGenerators();

  EXPECT_EQ(
      TestStabilizerStateStabilizerGeneratorsToMultiset(conjugatedGenerators),
      TestStabilizerStateStabilizerGeneratorsToMultiset(bellGenerators));
}

////////////////////////////////////////////////////////////
/// @brief Inverse tableau conjugation differs from forward on S applied to +X₀.
////////////////////////////////////////////////////////////
TEST_F(StabilizerGeneratorsMathTest, ConjugatePauliOperatorsInverseConvention) {
  const PauliOperator xPauli{false, {{{0}, 'X'}}};
  const CircuitLayout sCircuit = {{{"S", {{0}}}}};
  const auto forwardConjugated = StabilizerState::ConjugatePauliOperators({xPauli}, sCircuit, false);
  const auto inverseConjugated = StabilizerState::ConjugatePauliOperators({xPauli}, sCircuit, true);
  ASSERT_EQ(forwardConjugated.size(), 1u);
  ASSERT_EQ(inverseConjugated.size(), 1u);
  EXPECT_NE(
      TestStabilizerStateStabilizerGeneratorsSerializePauliOperator(forwardConjugated[0]),
      TestStabilizerStateStabilizerGeneratorsSerializePauliOperator(inverseConjugated[0]));
}
