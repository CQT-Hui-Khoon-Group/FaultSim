////////////////////////////////////////////////////////////
/// @file test_scaled_composition.cpp
/// @brief Scaled and joint channel composition across calibration, localization, and simulation.
///
/// Exercises composition from configuration through localization, calibration,
/// sampling and backend execution, including independent child weights,
/// channel ordering, replay and decoder initialization.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Channel/ScaledComposition.hpp>
#include <Simulation/Simulator/Simulator.hpp>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <sstream>
#include <test_paths.hpp>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values that differ from their expected value only by double-precision rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values whose computation accumulates rounding over many floating-point operations.
////////////////////////////////////////////////////////////
constexpr double ACCUMULATED_ROUNDING_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for composite transfer matrices, expectations and strengths built from child channels
///        whose strengths are solved numerically.
////////////////////////////////////////////////////////////
constexpr double COMPOSED_CHANNEL_TOLERANCE = 1e-8;

////////////////////////////////////////////////////////////
/// @brief Relative tolerance for a reference strength recovered by solving the composite metric for a target value.
////////////////////////////////////////////////////////////
constexpr double STRENGTH_INVERSION_RELATIVE_TOLERANCE = 0.003;

////////////////////////////////////////////////////////////
/// @brief Relative tolerance for the infidelity achieved by Kraus operators computed for a target infidelity.
////////////////////////////////////////////////////////////
constexpr double INFIDELITY_INVERSION_RELATIVE_TOLERANCE = 0.002;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for the worst-case infidelity of a wrapper channel calibrated to its target.
////////////////////////////////////////////////////////////
constexpr double WRAPPED_INFIDELITY_TOLERANCE = 2e-6;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for composed Pauli sampling probabilities and for comparing localized sampling
///        distributions.
////////////////////////////////////////////////////////////
constexpr double SAMPLING_PROBABILITY_TOLERANCE = 1e-7;

////////////////////////////////////////////////////////////
/// @brief Builds one explicitly sequenced physical-noise rule.
///
/// @param gate Target gate type.
/// @param channel Child channel identifier.
/// @param strength Configured infidelity multiplier or absolute value.
/// @param sequence Execution-order index within the gate's rules.
/// @return JavaScript Object Notation (JSON) rule for the test localization file.
////////////////////////////////////////////////////////////
static nlohmann::json TestScaledCompositionRule(
    const std::string& gate,
    const std::string& channel,
    double strength,
    int sequence) {
  return {{"gateType", gate}, {"channel", channel}, {"channelInfidelity", strength}, {"sequence", sequence}};
}

////////////////////////////////////////////////////////////
/// @brief Writes a test localization file with the requested arity and strength interpretation.
///
/// @param rules Physical-noise rules to write.
/// @param two Whether two-qubit channels are enabled.
/// @param relative Whether configured values multiply the reference infidelity.
/// @return Filename accepted by the Noise constructor.
////////////////////////////////////////////////////////////
static std::string TestScaledCompositionFile(nlohmann::json rules, bool two = false, bool relative = true) {
  return WriteTestNoiseConfigFile(
      "composed-noise.json",
      nlohmann::json{
          {"useTwoQubitChannels", two},
          {"relativePhysicalMetricValues", relative},
          {"logicalNoise", {{"gates", "ALL"}, {"initialization", false}, {"measurement", false}}},
          {"physicalNoise", rules}}
          .dump());
}

////////////////////////////////////////////////////////////
/// @brief Initializes an unencoded test layout and optionally prepares single-fault sampling.
///
/// @param noise Noise model whose localization is initialized.
/// @param layout Circuit used to construct noise locations.
/// @param backend Simulation backend identifier.
/// @param sampling Whether to initialize the single-fault sampling map.
////////////////////////////////////////////////////////////
static void TestScaledCompositionLocalize(
    Noise& noise,
    const CircuitLayout& layout,
    const std::string& backend = "StabilizerState",
    bool sampling = false) {
  Encoding encoding("None");
  encoding().Initialize(
      {{"ComposedNoise", layout}},
      {{PauliEigenstate{}, {{PauliOperator{false, {{{0}, 'Z'}}}, "ComposedNoise"}}}},
      noise,
      false,
      false,
      backend);
  noise.localization().Initialize(encoding, noise);
  if (sampling) {
    noise.localization().UpdateNoiseParameter(0.001, 1);
    noise.localization().ConstructNoiseMap(encoding, noise);
  }
}

////////////////////////////////////////////////////////////
/// @brief Joint and scaled compositions of the same weighted children give the Pauli transfer matrix (PTM) product of
///        the children at their weighted infidelities, with the scaled composition applying its leftmost child first
///        and the joint composition its rightmost child first.
////////////////////////////////////////////////////////////
TEST(ScaledComposition, JointAndScaledCompositionsApplyChildrenInOppositeOrders) {
  const std::tuple<double, double, std::size_t> range{0.001, 0.01, 2};
  const double strength = 0.001;
  const Channel damping("AmplitudeDamping", range);
  const Channel rotation("Unitary(X)", range);
  const Channel joint("JointComposition(2|AmplitudeDamping|1|Unitary(X))", range);
  const Channel scaled("ScaledComposition(2|AmplitudeDamping|1|Unitary(X))", range);
  const Eigen::MatrixXd jointExpected =
      ScaledComposition::ComposePTM({{rotation, strength}, {damping, 2 * strength}}, 1);
  const Eigen::MatrixXd scaledExpected =
      ScaledComposition::ComposePTM({{damping, 2 * strength}, {rotation, strength}}, 1);
  EXPECT_GT((jointExpected - scaledExpected).norm(), COMPOSED_CHANNEL_TOLERANCE);
  EXPECT_LT(
      (ComputePauliTransferMatrix(joint().GenerateKrausOperators(strength, 1)) - jointExpected).norm(),
      COMPOSED_CHANNEL_TOLERANCE);
  EXPECT_LT(
      (ComputePauliTransferMatrix(scaled().GenerateKrausOperators(strength, 1)) - scaledExpected).norm(),
      COMPOSED_CHANNEL_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Ordered rules on one gate compile into one scaled-composition channel per localized target, in sequence
///        order and without extra cycles, for one- and two-qubit channels.
////////////////////////////////////////////////////////////
TEST(ScaledComposition, CompilesSequenceIntoOneChannelPerTarget) {
  for (bool two : {false, true}) {
    Noise noise(
        TestScaledCompositionFile(
            {TestScaledCompositionRule("CNOT", "Depolarizing", 0.8, 20),
             TestScaledCompositionRule("CNOT", "AmplitudeDamping", 0.4, 10)},
            two),
        {0.001, 0.01, 2});
    TestScaledCompositionLocalize(noise, {{{"CNOT", {{0}, {1}}}}});
    const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
    ASSERT_EQ(schedule.size(), two ? 1U : 2U);
    EXPECT_EQ(noise.localization().GetFaultLocationCount(), schedule.size());
    EXPECT_EQ(noise.GetChannelCount(), 1U);
    for (std::size_t i = 0; i < schedule.size(); ++i) {
      EXPECT_EQ(schedule[i].first.cycleIndex, 0U);
      EXPECT_EQ(schedule[i].first.qubits.size(), two ? 2U : 1U);
      EXPECT_EQ(noise.localization().GetEncodedLocalizedMultipliers()[i], 1);
      EXPECT_EQ(
          noise.GetChannel(schedule[i].second)().GetChannelIdentifier(),
          Channel::ConstructChannelIdentifier("ScaledComposition(0.4|AmplitudeDamping|0.8|Depolarizing)"));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief The noise cache identifier ignores rule order and sequence offsets but follows sequence order; negative,
///        fractional, text, out-of-range, duplicate and partly missing sequence values are rejected, as are
///        overlapping circuit targets.
////////////////////////////////////////////////////////////
TEST(ScaledComposition, SequenceValidationAndCacheIdentity) {
  auto a = TestScaledCompositionRule("H", "AmplitudeDamping", 0.3, 10),
       b = TestScaledCompositionRule("H", "Depolarizing", 0.7, 20);
  const auto file = TestScaledCompositionFile({b, a});
  const auto key = Noise::ConstructNoiseCacheIdentifier(file, 0, false);
  TestScaledCompositionFile({a, b});
  EXPECT_EQ(key, Noise::ConstructNoiseCacheIdentifier(file, 0, false));
  a["sequence"] = 0;
  b["sequence"] = 1;
  TestScaledCompositionFile({b, a});
  EXPECT_EQ(key, Noise::ConstructNoiseCacheIdentifier(file, 0, false));
  a["sequence"] = 2;
  TestScaledCompositionFile({a, b});
  EXPECT_NE(key, Noise::ConstructNoiseCacheIdentifier(file, 0, false));
  for (const auto& invalid :
       {nlohmann::json(-1), nlohmann::json(0.5), nlohmann::json("0"), nlohmann::json(4294967296ULL)}) {
    a["sequence"] = invalid;
    EXPECT_THROW(Noise(TestScaledCompositionFile({a}), {0.001, 0.01, 2}), std::invalid_argument);
  }
  a["sequence"] = 1;
  EXPECT_THROW(Noise(TestScaledCompositionFile({a, b}), {0.001, 0.01, 2}), std::invalid_argument);
  a.erase("sequence");
  EXPECT_NO_THROW(Noise(TestScaledCompositionFile({a}), {0.001, 0.01, 2}));
  EXPECT_THROW(Noise(TestScaledCompositionFile({a, b}), {0.001, 0.01, 2}), std::invalid_argument);
  EXPECT_THROW(ValidateDisjointTargets({{"CNOT", {{0}, {1}, {1}, {2}}}}, 0), std::invalid_argument);
  EXPECT_THROW(ValidateDisjointTargets({{"H", {{0}}}, {"X", {{0}}}}, 0), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Absolute and relative composed noise evolve a density matrix like the explicitly ordered PTM product of
///        its children, in both sequence orders.
////////////////////////////////////////////////////////////
TEST(ScaledComposition, AbsoluteAndRelativeDensityEvolution) {
  for (bool relative : {false, true}) {
    for (bool reversed : {false, true}) {
      Noise noise(
          TestScaledCompositionFile(
              {TestScaledCompositionRule("H", "AmplitudeDamping", relative ? 0.5 : 0.0005, reversed ? 1 : 0),
               TestScaledCompositionRule("H", "Unitary(X)", relative ? 1 : 0.001, reversed ? 0 : 1)},
              false,
              relative),
          {0.001, 0.01, 2});
      CircuitLayout layout = {{{"H", {{0}}}}};
      TestScaledCompositionLocalize(noise, layout, "DensityMatrix");
      noise.localization().UpdateNoiseParameter(0.001, 0);
      std::vector<std::pair<Channel, double>> children = {
          {Channel("AmplitudeDamping", {0.001, 0.01, 2}), 0.0005}, {Channel("Unitary(X)", {0.001, 0.01, 2}), 0.001}};
      if (reversed) {
        std::reverse(children.begin(), children.end());
      }
      const auto ptm = ScaledComposition::ComposePTM(children, 1);
      Simulator actual("DensityMatrix", 1, std::mt19937(21));
      actual().RegisterQubits({{0}});
      actual().Evolve(layout, {}, noise);
      for (int i = 1; i <= 3; ++i) {
        EXPECT_NEAR(
            actual().PeekPauliExpectation({false, {{{0}, std::string("IXYZ")[i]}}}),
            ptm(i, 0) + ptm(i, 1),
            COMPOSED_CHANNEL_TOLERANCE);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A composed site samples one fault per trial that validates, survives serialization, and replays as the
///        sampled stabilizer channel; a duplicated fault and a fault count above one are rejected.
////////////////////////////////////////////////////////////
TEST(ScaledComposition, SingleFaultSamplingAndReplay) {
  Noise noise(
      TestScaledCompositionFile(
          {TestScaledCompositionRule("H", "Depolarizing", 1, 0), TestScaledCompositionRule("H", "Depolarizing", 2, 1)}),
      {0.001, 0.01, 2});
  TestScaledCompositionLocalize(noise, {{{"H", {{0}}}}}, "StabilizerState", true);
  noise.localization().UpdateNoiseParameter(0.001, 1);
  for (int i = 0; i < 20; ++i) {
    const auto [faults, weight] = noise.localization().SampleCircuit();
    EXPECT_TRUE(std::isfinite(weight));
    ASSERT_EQ(faults.size(), 1U);
    EXPECT_EQ(faults.at(0).second.first, std::vector<std::size_t>{0});
    EXPECT_NO_THROW(noise.localization().ValidateFaultConfiguration(faults, noise));
    std::stringstream stream;
    WriteSampledFaultConfiguration(stream, faults);
    SampledFaultConfiguration loaded;
    ASSERT_TRUE(ReadSampledFaultConfiguration(stream, loaded));
    EXPECT_EQ(loaded, faults);
    Simulator sampled("StabilizerState", 1, std::mt19937(123));
    sampled().RegisterQubits({{0}});
    sampled().Evolve(CircuitLayout{{{"H", {{0}}}}}, loaded, noise);
    const auto& label = GetSerializedFaultOperationLabelTable().at(faults.at(0).second.second.front());
    const auto& faultPTM = GetStabilizerChannelPTMs(1).at(label);
    EXPECT_NEAR(
        sampled().PeekPauliExpectation({false, {{{0}, 'X'}}}), faultPTM(1, 0) + faultPTM(1, 1), ROUNDING_TOLERANCE);
    auto invalid = faults;
    invalid.at(0).second.first.push_back(0);
    invalid.at(0).second.second.push_back(invalid.at(0).second.second.front());
    EXPECT_THROW(noise.localization().ValidateFaultConfiguration(invalid, noise), std::invalid_argument);
  }
  EXPECT_THROW(noise.localization().UpdateNoiseParameter(0.001, 2), std::exception);
}

////////////////////////////////////////////////////////////
/// @brief For one and two qubits, the composite infidelity, strength, Kraus, PTM and average-infidelity getters agree
///        with the Kraus operators generated at the reference strength.
////////////////////////////////////////////////////////////
TEST(ScaledComposition, StrengthAndInfidelityInterfaces) {
  for (std::size_t q : {1U, 2U}) {
    Channel c("ScaledComposition(0.5|AmplitudeDamping|1|Depolarizing)", {0.001, 0.01, 2});
    const double s = 0.001;
    const auto kraus = c().GenerateKrausOperators(s, q);
    const double r = CalculateChannelInfidelity(kraus);
    EXPECT_NEAR(c().ResolveChannelInfidelity(s, q, "ChannelInfidelity(WRST)"), r, ACCUMULATED_ROUNDING_TOLERANCE);
    EXPECT_NEAR(c().GetStrength(r, q), s, COMPOSED_CHANNEL_TOLERANCE);
    Channel fresh("ScaledComposition(0.5|AmplitudeDamping|1|Depolarizing)", {0.001, 0.01, 2});
    const auto [inverse, strength] = fresh().ComputeKrausOperators(r, q);
    EXPECT_NEAR(strength, s, s * STRENGTH_INVERSION_RELATIVE_TOLERANCE);
    EXPECT_NEAR(CalculateChannelInfidelity(inverse), r, r * INFIDELITY_INVERSION_RELATIVE_TOLERANCE);
    EXPECT_LT(
        (c().GetPauliTransferMatrix(r, q) - ComputePauliTransferMatrix(kraus)).norm(), COMPOSED_CHANNEL_TOLERANCE);
    EXPECT_NEAR(
        c().ComputeChannelStrengthAtTargetAverageInfidelity(CalculateAverageChannelInfidelity(kraus), q),
        s,
        s * STRENGTH_INVERSION_RELATIVE_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief Average (AVG) child targets give the composite the PTM product of its children at their AVG strengths,
///        and the composite worst-case (WRST) infidelity maps back to the reference strength.
////////////////////////////////////////////////////////////
TEST(ScaledComposition, AverageReference) {
  Noise noise(
      "ScaledComposition(0.5|Depolarizing|1|Depolarizing)[GateLevel]", {0.001, 0.01, 2}, "ChannelInfidelity(AVG)");
  const auto& c = noise.GetChannel(0)();
  EXPECT_EQ(
      c.GetChannelIdentifier(),
      Channel::ConstructChannelIdentifier("ScaledComposition(AVG|0.5|Depolarizing|1|Depolarizing)"));
  Channel d("Depolarizing", {0.001, 0.01, 2});
  const double r1 = d().ResolveChannelInfidelity(0.0005, 1, "ChannelInfidelity(AVG)");
  const double r2 = d().ResolveChannelInfidelity(0.001, 1, "ChannelInfidelity(AVG)");
  const Eigen::MatrixXd expected = d().GetPauliTransferMatrix(r2, 1) * d().GetPauliTransferMatrix(r1, 1);
  const double r = c.ResolveChannelInfidelity(0.001, 1, "ChannelInfidelity(AVG)");
  EXPECT_LT((c.GetPauliTransferMatrix(r, 1) - expected).norm(), COMPOSED_CHANNEL_TOLERANCE);
  EXPECT_NEAR(c.GetStrength(r, 1), 0.001, COMPOSED_CHANNEL_TOLERANCE);
}

////////////////////////////////////////////////////////////
/// @brief Strengths outside the composite domain and malformed weights are rejected, repeated children keep their
///        order in the identifier, and wrapped compositions reach their target infidelity.
////////////////////////////////////////////////////////////
TEST(ScaledComposition, BoundsRepeatedChildrenAndWrappers) {
  Channel c("ScaledComposition(2|Depolarizing|1|Depolarizing)", {0.001, 0.01, 2});
  EXPECT_LE(c().GetMaximumStrength(1), 0.5);
  EXPECT_THROW(c().GenerateKrausOperators(0.6, 1), std::invalid_argument);
  EXPECT_THROW(c().GenerateKrausOperators(-0.1, 1), std::invalid_argument);
  EXPECT_THROW(c().GenerateKrausOperators(0.1, 3), std::invalid_argument);
  for (const auto& args :
       {"1|Depolarizing",
        "-1|Depolarizing|1|Depolarizing",
        "0|Depolarizing|0|Depolarizing",
        "nan|Depolarizing|1|Depolarizing",
        "inf|Depolarizing|1|Depolarizing"}) {
    EXPECT_THROW(Channel("ScaledComposition(" + std::string(args) + ")", {0.001, 0.01, 2}), std::invalid_argument);
  }
  EXPECT_EQ(
      Channel::ConstructChannelIdentifier("ScaledComposition(1|Unitary(X)|2|Unitary(Z)|1|Unitary(X))"),
      "ScaledComposition(1|Unitary(X)|2|Unitary(Z)|1|Unitary(X))");
  for (const auto& name :
       {"Mixture(1|ScaledComposition(1|Depolarizing|1|Depolarizing)|1|AmplitudeDamping)",
        "PauliTwirling(ScaledComposition(1|Depolarizing|1|Depolarizing))"}) {
    Channel wrapped(name, {0.001, 0.01, 2});
    EXPECT_NEAR(CalculateChannelInfidelity(wrapped().GetKrausOperators(0.001, 1)), 0.001, WRAPPED_INFIDELITY_TOLERANCE);
  }
  Channel folded("ScaledComposition(1|Unitary(X)|1|Unitary(X))", {0.001, 0.01, 2});
  EXPECT_LT(folded().GetMaximumStrength(1), 1);
  EXPECT_THROW(folded().ResolveChannelInfidelity(0.9, 1, "ChannelInfidelity(WRST)"), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Unitary composition evolves state-vector and density-matrix backends like the sequential PTM product.
////////////////////////////////////////////////////////////
TEST(ScaledComposition, UnitaryBackendsMatchSequentialPTM) {
  const auto file = TestScaledCompositionFile(
      {TestScaledCompositionRule("H", "Unitary(X)", 0.5, 0), TestScaledCompositionRule("H", "Unitary(Z)", 1, 1)});
  const auto expected = ScaledComposition::ComposePTM(
      {{Channel("Unitary(X)", {0.001, 0.01, 2}), 0.0005}, {Channel("Unitary(Z)", {0.001, 0.01, 2}), 0.001}}, 1);
  for (const std::string backend : {"StateVector", "DensityMatrix"}) {
    Noise noise(file, {0.001, 0.01, 2});
    const CircuitLayout layout = {{{"H", {{0}}}}};
    TestScaledCompositionLocalize(noise, layout, backend);
    noise.localization().UpdateNoiseParameter(0.001, 0);
    Simulator simulator(backend, 1, std::mt19937(123));
    simulator().RegisterQubits({{0}});
    simulator().Evolve(layout, {}, noise);
    for (int i = 1; i <= 3; ++i) {
      EXPECT_NEAR(
          simulator().PeekPauliExpectation({false, {{{0}, std::string("IXYZ")[i]}}}),
          expected(i, 0) + expected(i, 1),
          COMPOSED_CHANNEL_TOLERANCE);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Two composed bit-flip children give the combined X probability, equal sampling distributions across
///        reference strengths, and a composed-noise fault event that minimum-weight perfect matching (MWPM) decodes
///        to X.
////////////////////////////////////////////////////////////
TEST(ScaledComposition, ComposedFaultProbabilitySupportsReuseAndMwpmDecoding) {
  Noise noise(
      TestScaledCompositionFile(
          {TestScaledCompositionRule("H", "Depolarizing(X:1|Y:0|Z:0)", 1, 0),
           TestScaledCompositionRule("H", "Depolarizing(X:1|Y:0|Z:0)", 2, 1)}),
      {0.001, 0.002, 2});
  TestScaledCompositionLocalize(noise, {{{"H", {{0}}}}}, "StabilizerState", true);
  const auto& channel = noise.GetChannel(0)();
  const double r = channel.ResolveChannelInfidelity(0.001, 1, noise.GetPhysicalMetric());
  EXPECT_NEAR(channel.GetSamplingDistribution(r, 1).at("X"), 0.003 - 0.000004, SAMPLING_PROBABILITY_TOLERANCE);
  EXPECT_TRUE(noise.localization().CheckLocalizedSamplingDistributionEquality(
      noise, 0.001, 0.002, SAMPLING_PROBABILITY_TOLERANCE));
  const Detector detector{{QubitCoordinates{0}, {0}}};
  FaultEvent event;
  event.faultOperationType = "X";
  event.circuitLocation = {0, "H", {{0}}};
  event.outcomes.push_back({1.0, {detector}, {{QubitCoordinates{0}, {'X'}}}});
  Decoding decoder({"MWPM"});
  ASSERT_NO_THROW(decoder.Initialize({event}, noise));
  const auto result = decoder.Decode({detector});
  ASSERT_TRUE(result.contains("MWPM"));
  EXPECT_EQ(result.at("MWPM").at(QubitCoordinates{0}), std::vector<char>{'X'});
}
