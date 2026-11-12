////////////////////////////////////////////////////////////
/// @file test_clifford_fault_statistics.cpp
/// @brief Exact literal-Clifford measurement statistics and per-operation twirl comparisons.
///
/// Compares exact measurement-outcome probabilities for literal Clifford
/// faults with sampled and twirled alternatives. The cases distinguish genuine
/// branching behavior from an averaged Pauli approximation.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Noise/Channel/PauliTwirling.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>

#include <gtest/gtest.h>
#include <map>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values that differ from their expected value only by double-precision rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values whose computation accumulates rounding over many floating-point operations.
////////////////////////////////////////////////////////////
constexpr double ACCUMULATED_ROUNDING_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Enumerates all measurement branches of a small stabilizer circuit.
///
/// Prefix expansion branches on each random measurement decision of the circuit. Intended only for small tests.
///
/// @param circuit Circuit including the measurements whose joint distribution is returned.
/// @param numQubits Register size; coordinates are initialized in ascending order.
/// @return Joint eigenvalue strings and their probabilities, including reset measurements.
/// @throws std::runtime_error If a branch needs more than 16 random measurement decisions.
////////////////////////////////////////////////////////////
static std::map<std::vector<std::int8_t>, double> TestCliffordFaultStatisticsExactMeasurementDistribution(
    const CircuitLayout& circuit,
    const std::size_t numQubits = 1) {
  std::vector<std::vector<std::int8_t>> pending(1);
  std::map<std::vector<std::int8_t>, double> distribution;
  while (!pending.empty()) {
    auto prefix = std::move(pending.back());
    pending.pop_back();
    Simulator state("StabilizerState", numQubits);
    for (std::size_t qubit = 0; qubit < numQubits; ++qubit) {
      state().ApplyInstructionCycle({{"I", {{CheckedIntegerCast<std::uint16_t>(qubit, "test qubit")}}}});
    }
    state().BeginConditionedMeasurements(prefix);
    state().Evolve(circuit);
    const auto measurements = state().EndConditionedMeasurements();
    bool expanded = false;
    double probability = 1.0;
    std::vector<std::int8_t> outcomes;
    for (const auto& measurement : measurements) {
      if (measurement.branchDecisionIndex && *measurement.branchDecisionIndex == prefix.size()) {
        if (prefix.size() >= 16) {
          throw std::runtime_error("ExactMeasurementDistribution: small-circuit branch limit exceeded.");
        }
        for (const std::int8_t sign : {std::int8_t{1}, std::int8_t{-1}}) {
          auto next = prefix;
          next.push_back(sign);
          pending.push_back(std::move(next));
        }
        expanded = true;
        break;
      }
      probability *=
          ((measurement.measurementEigenvalue == 1) ? measurement.plusProbability : measurement.minusProbability);
      outcomes.push_back(measurement.measurementEigenvalue);
    }
    if (!expanded) {
      distribution[outcomes] += probability;
    }
  }
  return distribution;
}

////////////////////////////////////////////////////////////
/// @brief Builds a signed matrix for a Pauli on coordinates {0},...,{n-1}.
///
/// @param pauli Signed Pauli in simulator coordinates.
/// @param numQubits Matrix arity.
/// @return Matrix in the same tensor ordering as the channel operators.
////////////////////////////////////////////////////////////
static Eigen::MatrixXcd TestCliffordFaultStatisticsPauliMatrix(
    const PauliOperator& pauli,
    const std::size_t numQubits) {
  const auto basis = GetPauliOperators(1);
  Eigen::MatrixXcd matrix = Eigen::MatrixXcd::Ones(1, 1);
  for (std::size_t qubit = 0; qubit < numQubits; ++qubit) {
    const QubitCoordinates coordinates{CheckedIntegerCast<std::uint16_t>(qubit, "test Pauli")};
    const auto it = pauli.second.find(coordinates);
    const std::string letter(1, (it == pauli.second.end()) ? 'I' : it->second);
    matrix = Eigen::kroneckerProduct(matrix, basis.at(letter)).eval();
  }
  return pauli.first ? -matrix : matrix;
}

////////////////////////////////////////////////////////////
/// @brief One literal Hadamard has the same Bell-check distribution as its X/Z mixture.
////////////////////////////////////////////////////////////
TEST(CliffordFaultStatisticsTest, HadamardTwirlMatchesDistinguishingBellChecks) {
  ////////////////////////////////////////////////////////////
  /// @brief Inserts the selected fault between Bell preparation and Bell-basis readout.
  ////////////////////////////////////////////////////////////
  const auto Circuit = [](const std::string& fault) {
    return CircuitLayout{
        {{"H", {{0}}}},
        {{"CNOT", {{0}, {1}}}},
        {{fault, {{0}}}},
        {{"CNOT", {{0}, {1}}}},
        {{"H", {{0}}}},
        {{"MZ", {{0}, {1}}}}};
  };
  const auto literal = TestCliffordFaultStatisticsExactMeasurementDistribution(Circuit("H"), 2);
  std::map<std::vector<std::int8_t>, double> mixture;
  for (const auto& fault : {"X", "Z"}) {
    for (const auto& [outcome, probability] :
         TestCliffordFaultStatisticsExactMeasurementDistribution(Circuit(fault), 2)) {
      mixture[outcome] += 0.5 * probability;
    }
  }
  EXPECT_EQ(literal, mixture);
  ASSERT_EQ(literal.size(), 2U);
  for (const auto& [outcome, probability] : literal) {
    EXPECT_NE(outcome[0], outcome[1]);
    EXPECT_DOUBLE_EQ(probability, 0.5);
  }
}

////////////////////////////////////////////////////////////
/// @brief Every single-qubit Clifford matches its own Pauli mixture under complete Bell-check readout.
////////////////////////////////////////////////////////////
TEST(CliffordFaultStatisticsTest, EverySingleCliffordTwirlMatchesCompleteBellChecks) {
  ////////////////////////////////////////////////////////////
  /// @brief Preserves the literal fault template between Bell preparation and readout.
  ////////////////////////////////////////////////////////////
  const auto Circuit = [](const CircuitLayout& fault) {
    CircuitLayout circuit{{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}};
    circuit.insert(circuit.end(), fault.begin(), fault.end());
    const CircuitLayout readout{{{"CNOT", {{0}, {1}}}}, {{"H", {{0}}}}, {{"MZ", {{0}, {1}}}}};
    circuit.insert(circuit.end(), readout.begin(), readout.end());
    return circuit;
  };
  const auto& layouts = GetStabilizerChannelCircuitLayouts(1);
  for (const auto& [label, matrix] : GetSingleQubitCliffordOperators()) {
    SCOPED_TRACE(label);
    const auto literal = TestCliffordFaultStatisticsExactMeasurementDistribution(Circuit(layouts.at(label)), 2);
    std::map<std::vector<std::int8_t>, double> mixture;
    for (const auto& [pauli, weight] : PauliTwirling::CalculateTwirledPauliDistribution({matrix}, 1)) {
      if (weight == 0.0) {
        continue;
      }
      for (const auto& [outcome, probability] :
           TestCliffordFaultStatisticsExactMeasurementDistribution(Circuit(layouts.at(pauli)), 2)) {
        mixture[outcome] += weight * probability;
      }
    }
    for (const auto& [outcome, probability] : literal) {
      EXPECT_NEAR(mixture[outcome], probability, ROUNDING_TOLERANCE);
    }
    for (const auto& [outcome, probability] : mixture) {
      const auto expected = literal.find(outcome);
      EXPECT_NEAR(probability, (expected == literal.end()) ? 0.0 : expected->second, ROUNDING_TOLERANCE);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A measurement retaining H's cross terms distinguishes H from its Pauli mixture.
////////////////////////////////////////////////////////////
TEST(CliffordFaultStatisticsTest, HadamardTwirlDoesNotPreserveEveryMeasurement) {
  const auto literal = TestCliffordFaultStatisticsExactMeasurementDistribution({{{"H", {{0}}}}, {{"MX", {{0}}}}});
  ASSERT_EQ(literal.size(), 1U);
  EXPECT_DOUBLE_EQ(literal.at({1}), 1.0);
  for (const auto& fault : {"X", "Z"}) {
    const auto component = TestCliffordFaultStatisticsExactMeasurementDistribution({{{fault, {{0}}}}, {{"MX", {{0}}}}});
    EXPECT_DOUBLE_EQ(component.at({1}), 0.5);
    EXPECT_DOUBLE_EQ(component.at({-1}), 0.5);
  }
}

////////////////////////////////////////////////////////////
/// @brief Literal HH cancels, whereas independent twirls leave a half-probability Y fault.
////////////////////////////////////////////////////////////
TEST(CliffordFaultStatisticsTest, TwoHadamardsCancelOnlyBeforeIndependentTwirling) {
  const auto literal =
      TestCliffordFaultStatisticsExactMeasurementDistribution({{{"H", {{0}}}}, {{"H", {{0}}}}, {{"MZ", {{0}}}}});
  EXPECT_EQ(literal, (std::map<std::vector<std::int8_t>, double>{{{1}, 1.0}}));
  std::map<std::vector<std::int8_t>, double> mixture;
  for (const auto& first : {"X", "Z"}) {
    for (const auto& second : {"X", "Z"}) {
      for (const auto& [outcome, probability] : TestCliffordFaultStatisticsExactMeasurementDistribution(
               {{{first, {{0}}}}, {{second, {{0}}}}, {{"MZ", {{0}}}}})) {
        mixture[outcome] += 0.25 * probability;
      }
    }
  }
  EXPECT_DOUBLE_EQ(mixture.at({1}), 0.5);
  EXPECT_DOUBLE_EQ(mixture.at({-1}), 0.5);
}

////////////////////////////////////////////////////////////
/// @brief Literal SS is Z; commuting I/Z probability mixtures do not reproduce that result.
////////////////////////////////////////////////////////////
TEST(CliffordFaultStatisticsTest, TwoPhaseGatesComposeToDeterministicFlip) {
  const auto literal = TestCliffordFaultStatisticsExactMeasurementDistribution(
      {{{"H", {{0}}}}, {{"S", {{0}}}}, {{"S", {{0}}}}, {{"MX", {{0}}}}});
  EXPECT_EQ(literal, (std::map<std::vector<std::int8_t>, double>{{{-1}, 1.0}}));
  for (const auto& first : {"I", "Z"}) {
    for (const auto& second : {"I", "Z"}) {
      const auto component = TestCliffordFaultStatisticsExactMeasurementDistribution(
          {{{"H", {{0}}}}, {{first, {{0}}}}, {{second, {{0}}}}, {{"MX", {{0}}}}});
      EXPECT_DOUBLE_EQ(component.at({(first == second) ? std::int8_t{1} : std::int8_t{-1}}), 1.0);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief An intervening measurement destroys HH cancellation; a reset erases an earlier X.
////////////////////////////////////////////////////////////
TEST(CliffordFaultStatisticsTest, MeasurementsAndResetsChangeJointFaultResponse) {
  const auto measured = TestCliffordFaultStatisticsExactMeasurementDistribution(
      {{{"H", {{0}}}}, {{"MZ", {{0}}}}, {{"H", {{0}}}}, {{"MZ", {{0}}}}});
  ASSERT_EQ(measured.size(), 4U);
  for (const auto& [outcome, probability] : measured) {
    (void)outcome;
    EXPECT_DOUBLE_EQ(probability, 0.25);
  }
  const auto reset =
      TestCliffordFaultStatisticsExactMeasurementDistribution({{{"X", {{0}}}}, {{"RZ", {{0}}}}, {{"MZ", {{0}}}}});
  for (const auto& [outcome, probability] : reset) {
    EXPECT_EQ(outcome.back(), 1);
    EXPECT_DOUBLE_EQ(probability, 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Per-operation twirling gives H's X/Z and S's I/Z probabilities without a channel wrapper.
////////////////////////////////////////////////////////////
TEST(CliffordFaultStatisticsTest, FixedOperationPauliProbabilities) {
  const auto h = PauliTwirling::CalculateTwirledPauliDistribution({H}, 1);
  EXPECT_NEAR(h.at("X"), 0.5, ROUNDING_TOLERANCE);
  EXPECT_NEAR(h.at("Z"), 0.5, ROUNDING_TOLERANCE);
  const Eigen::Matrix2cd phase = (Eigen::Matrix2cd() << 1.0, 0.0, 0.0, std::complex<double>(0.0, 1.0)).finished();
  const auto s = PauliTwirling::CalculateTwirledPauliDistribution({phase}, 1);
  EXPECT_NEAR(s.at("I"), 0.5, ROUNDING_TOLERANCE);
  EXPECT_NEAR(s.at("Z"), 0.5, ROUNDING_TOLERANCE);
  const auto hh = PauliTwirling::CalculateTwirledPauliDistribution({H * H}, 1);
  EXPECT_NEAR(hh.at("I"), 1.0, ROUNDING_TOLERANCE);
  const auto ss = PauliTwirling::CalculateTwirledPauliDistribution({phase * phase}, 1);
  EXPECT_NEAR(ss.at("Z"), 1.0, ROUNDING_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief All two-qubit Clifford matrices reproduce the signed generator action of their executed templates.
////////////////////////////////////////////////////////////
TEST(CliffordFaultStatisticsTest, TwoQubitMatricesMatchExecutedTemplates) {
  const auto& layouts = GetStabilizerChannelCircuitLayouts(2);
  const std::vector<PauliOperator> generators{
      {false, {{{0}, 'X'}}}, {false, {{{0}, 'Z'}}}, {false, {{{1}, 'X'}}}, {false, {{{1}, 'Z'}}}};
  for (const auto& [label, matrix] : GetTwoQubitCliffordOperators()) {
    const auto conjugated = StabilizerState::ConjugatePauliOperators(generators, layouts.at(label));
    for (std::size_t index = 0; index < generators.size(); ++index) {
      const Eigen::MatrixXcd expected =
          matrix * TestCliffordFaultStatisticsPauliMatrix(generators[index], 2) * matrix.adjoint();
      ASSERT_LT(
          (expected - TestCliffordFaultStatisticsPauliMatrix(conjugated[index], 2)).norm(),
          ACCUMULATED_ROUNDING_TOLERANCE)
          << label << " generator " << index;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Repeated reset/H trials reproduce balanced Z outcomes using a seeded, advancing measurement stream.
////////////////////////////////////////////////////////////
TEST(CliffordFaultStatisticsTest, RandomMeasurementFrequenciesAgreeWithExactDistribution) {
  Simulator state("StabilizerState", 1);
  state.ReseedMeasurementRNG(91273);
  std::size_t minusCount = 0;
  constexpr std::size_t sampleCount = 4096;
  for (std::size_t sample = 0; sample < sampleCount; ++sample) {
    state().RZ({0});
    state().H({0});
    minusCount += (state().MZ({0}).at(0) < 0);
  }
  EXPECT_GT(minusCount, 1850U);
  EXPECT_LT(minusCount, 2250U);
}
