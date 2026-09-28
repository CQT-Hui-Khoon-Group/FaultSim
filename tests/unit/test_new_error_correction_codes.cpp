////////////////////////////////////////////////////////////
/// @file test_new_error_correction_codes.cpp
/// @brief Tests for FourTwoTwoCode and axis-specific RepetitionCode.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "FourTwoTwoCodeTestProbe.hpp"

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Visualization/CircuitTrace.hpp>

#include <gtest/gtest.h>

#include <tuple>
#include <limits>

////////////////////////////////////////////////////////////
/// @brief Accepted and rejected FourTwoTwo attempts retain reproducible seeds after integration.
////////////////////////////////////////////////////////////
TEST(FourTwoTwoCodeReplay, AcceptedAndRejectedAttemptsReproduce) {
  for (const std::string backend : {"StabilizerState", "StateVector"}) {
    SCOPED_TRACE(backend);
    Noise noise("AmplitudeDamping[CircuitLevel(0)]", {0.01, 0.01, 1});
    Encoding encoding("FourTwoTwoCode", backend);
    const PauliEigenstate initialization{{{0}, {'Z', true}}};
    const std::string id = "IntegrationReplay";
    encoding().Initialize(
        {{id, {{{"I", {{0}}}}}}},
        {{initialization, {{{false, {}}, id}}}}, noise, false, false, backend);
    noise.localization().Initialize(encoding, noise);
    noise.localization().UpdateNoiseParameter(0.01, 1);
    noise.localization().ConstructNoiseMap(encoding, noise);
    Decoding decoding({"Native"});
    for (int i = 0; i < 8; ++i) {
      const auto result = encoding().Run(noise, decoding, backend);
      const auto& trial = result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(id);
      const auto replay = encoding().ReplayTrial(id, trial, noise, decoding, backend);
      ASSERT_TRUE(replay.accepted);
      EXPECT_NEAR(replay.expectations.at(NATIVE_DECODER_IDENTIFIER), trial.trialExpectation, 1e-10);
      if (result.rejectedConfigurations.contains(NATIVE_DECODER_IDENTIFIER)) {
        for (const auto& rejected : result.rejectedConfigurations.at(NATIVE_DECODER_IDENTIFIER).at(id)) {
          const auto trace = encoding().TraceFaultConfiguration(
              id, rejected.faultConfiguration, noise, decoding, backend, rejected.randomSeed);
          EXPECT_FALSE(trace.accepted);
        }
      }
    }
  }
}

TEST(NewErrorCorrectionCodeFactory, CanonicalIdentifiersAndRejectionSupport) {
  Encoding fourTwoTwo("FourTwoTwoCode");
  EXPECT_EQ(fourTwoTwo().GetEncodingIdentifier(), "FourTwoTwoCode");
  EXPECT_EQ(fourTwoTwo().GetEncodingIdentifier(true), "FourTwoTwoCode");
  EXPECT_TRUE(Encoding::CheckRejectionSupport("FourTwoTwoCode"));
  EXPECT_FALSE(fourTwoTwo().DecoderPreservesCodeDistance(NATIVE_DECODER_IDENTIFIER));
  EXPECT_THROW(
      fourTwoTwo().CheckDecoderSupport({"MWPM"}),
      std::invalid_argument);

  Encoding zDefault("RepetitionCode(z|3)");
  EXPECT_EQ(zDefault().GetEncodingIdentifier(), "RepetitionCode(Z|3)");
  EXPECT_EQ(zDefault().GetEncodingIdentifier(true), "RepetitionCode_Z_3_");
  EXPECT_TRUE(zDefault().DecoderPreservesCodeDistance(NATIVE_DECODER_IDENTIFIER));
  EXPECT_NO_THROW(zDefault().CheckDecoderSupport({NATIVE_DECODER_IDENTIFIER, "MWPM"}));

  Encoding xExplicitDefault("RepetitionCode(x|5|5)");
  EXPECT_EQ(xExplicitDefault().GetEncodingIdentifier(), "RepetitionCode(X|5)");
  Encoding xExplicitRounds("RepetitionCode(X|5|2)");
  EXPECT_EQ(xExplicitRounds().GetEncodingIdentifier(), "RepetitionCode(X|5|2)");

  Encoding whitespaceNormalized("RepetitionCode( z | 3 | 3 )");
  EXPECT_EQ(
      whitespaceNormalized().GetEncodingIdentifier(),
      "RepetitionCode(Z|3)");
}

TEST(FourTwoTwoCodeState, VerifiedYPreparationHasBothLogicalYSigns) {
  Simulator state("StabilizerState", 4);
  const QubitCoordinates q0{0, 0};
  const QubitCoordinates q1{1, 0};
  const QubitCoordinates q2{2, 0};
  const QubitCoordinates q3{3, 0};
  state().Evolve({CircuitLayout{
      {{"RZ", {q0, q1, q2, q3}}},
      {{"H", {q0}}},
      {{"S", {q0}}},
      {{"H", {q1}}},
      {{"S", {q1}}},
      {{"H", {q2}}},
      {{"CNOT", {q0, q3}}},
      {{"CNOT", {q2, q0}}},
      {{"CNOT", {q0, q1}}},
      {{"CNOT", {q1, q3}}}}});
  EXPECT_DOUBLE_EQ(
      state().PeekPauliExpectation(
          PauliOperator{false, {{q0, 'X'}, {q1, 'X'}, {q2, 'X'}, {q3, 'X'}}}),
      1.0);
  EXPECT_DOUBLE_EQ(
      state().PeekPauliExpectation(
          PauliOperator{false, {{q0, 'Z'}, {q1, 'Z'}, {q2, 'Z'}, {q3, 'Z'}}}),
      1.0);
  EXPECT_DOUBLE_EQ(
      state().PeekPauliExpectation(
          PauliOperator{false, {{q0, 'X'}, {q1, 'Y'}, {q3, 'Z'}}}),
      1.0);
  EXPECT_DOUBLE_EQ(
      state().PeekPauliExpectation(
          PauliOperator{false, {{q0, 'X'}, {q2, 'Y'}, {q3, 'Z'}}}),
      1.0);
  const QubitCoordinates xAncilla{4, 0};
  const QubitCoordinates zAncilla{5, 0};
  state().Evolve({CircuitLayout{
      {{"RZ", {xAncilla, zAncilla}}},
      {{"H", {xAncilla}}},
      {{"CNOT", {xAncilla, q0}}},
      {{"CNOT", {q0, zAncilla}}},
      {{"CNOT", {xAncilla, q1}}},
      {{"CNOT", {q1, zAncilla}}},
      {{"CNOT", {xAncilla, q2}}},
      {{"CNOT", {q2, zAncilla}}},
      {{"CNOT", {xAncilla, q3}}},
      {{"CNOT", {q3, zAncilla}}},
      {{"H", {xAncilla}}},
      {{"MZ", {xAncilla, zAncilla}}}}});
  EXPECT_DOUBLE_EQ(
      state().PeekPauliExpectation(
          PauliOperator{false, {{q0, 'X'}, {q1, 'Y'}, {q3, 'Z'}}}),
      1.0);
  EXPECT_DOUBLE_EQ(
      state().PeekPauliExpectation(
          PauliOperator{false, {{q0, 'X'}, {q2, 'Y'}, {q3, 'Z'}}}),
      1.0);
  state().Evolve({CircuitLayout{{
      {"MX", {q0}},
      {"MY", {q1, q2}},
      {"MZ", {q3}}}}});
  const auto& measured = state().GetMeasurementRegister().rbegin()->second;
  EXPECT_EQ(
      (measured.at(q0) < 0 ? -1 : 1) *
          (measured.at(q1) < 0 ? -1 : 1) *
          (measured.at(q3) < 0 ? -1 : 1),
      1);
  EXPECT_EQ(
      (measured.at(q0) < 0 ? -1 : 1) *
          (measured.at(q2) < 0 ? -1 : 1) *
          (measured.at(q3) < 0 ? -1 : 1),
      1);
}

TEST(FourTwoTwoCodeState, StabilizersAndInternalLogicalRepresentativesMatchEveryPreparedState) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  const std::string circuitIdentifier = "FourTwoTwoRepresentatives";
  const std::unordered_map<std::string, CircuitLayout> circuits = {
      {circuitIdentifier, {{{"I", {{0}}}}}}};
  const PauliEigenstate configuredInitialization{{{0}, {'Z', true}}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      configurations = {{configuredInitialization, {{PauliOperator{false, {}}, circuitIdentifier}}}};
  Encoding encoding("FourTwoTwoCode");
  Noise noise("Depolarizing[CodeCapacity]", range);
  encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
  FourTwoTwoCode* code = dynamic_cast<FourTwoTwoCode*>(&encoding());
  ASSERT_NE(code, nullptr);

  const QubitCoordinates q0{0, 0};
  const QubitCoordinates q1{1, 0};
  const QubitCoordinates q2{2, 0};
  const QubitCoordinates q3{3, 0};
  const PauliOperator xStabilizer{
      false, {{q0, 'X'}, {q1, 'X'}, {q2, 'X'}, {q3, 'X'}}};
  const PauliOperator zStabilizer{
      false, {{q0, 'Z'}, {q1, 'Z'}, {q2, 'Z'}, {q3, 'Z'}}};

  for (const char axis : {'X', 'Y', 'Z'}) {
    for (const bool plusEigen : {true, false}) {
      SCOPED_TRACE(std::string(plusEigen ? "+" : "-") + axis);
      const PauliEigenstate initialization{{{0}, {axis, plusEigen}}};
      const Simulator state = code->EncodeState(initialization, noise, "StabilizerState");
      EXPECT_DOUBLE_EQ(state().PeekPauliExpectation(xStabilizer), 1.0);
      EXPECT_DOUBLE_EQ(state().PeekPauliExpectation(zStabilizer), 1.0);

      std::vector<PauliOperator> logicalRepresentatives;
      if (axis == 'X') {
        logicalRepresentatives = {
            PauliOperator{false, {{q0, 'X'}, {q1, 'X'}}},
            PauliOperator{false, {{q0, 'X'}, {q2, 'X'}}}};
      } else if (axis == 'Z') {
        logicalRepresentatives = {
            PauliOperator{false, {{q1, 'Z'}, {q3, 'Z'}}},
            PauliOperator{false, {{q2, 'Z'}, {q3, 'Z'}}}};
      } else {
        logicalRepresentatives = {
            PauliOperator{false, {{q0, 'X'}, {q1, 'Y'}, {q3, 'Z'}}},
            PauliOperator{false, {{q0, 'X'}, {q2, 'Y'}, {q3, 'Z'}}}};
      }
      for (const PauliOperator& representative : logicalRepresentatives) {
        EXPECT_DOUBLE_EQ(
            state().PeekPauliExpectation(representative),
            plusEigen ? 1.0 : -1.0);
      }
    }
  }
}

TEST(NewErrorCorrectionCodeFactory, RejectsMalformedRepetitionArguments) {
  EXPECT_THROW(Encoding("RepetitionCode"), std::invalid_argument);
  EXPECT_THROW(Encoding("RepetitionCode(Z|1)"), std::invalid_argument);
  EXPECT_THROW(Encoding("RepetitionCode(Y|3)"), std::invalid_argument);
  EXPECT_THROW(Encoding("RepetitionCode(Z,3)"), std::invalid_argument);
  EXPECT_THROW(Encoding("RepetitionCode(Z|3|0)"), std::invalid_argument);
  EXPECT_THROW(Encoding("RepetitionCode(Z|3|2|1)"), std::invalid_argument);
  EXPECT_THROW(Encoding("RepetitionCode(3|Z)"), std::invalid_argument);
  EXPECT_THROW(Encoding("RepetitionCode(Z||3)"), std::invalid_argument);
  EXPECT_THROW(Encoding("RepetitionCode(Z|3.5)"), std::invalid_argument);
  EXPECT_THROW(Encoding("RepetitionCode(Z|-3)"), std::invalid_argument);
  EXPECT_THROW(Encoding("RepetitionCode(Z|3|-1)"), std::invalid_argument);
  EXPECT_THROW(Encoding("FourTwoTwoCode(1)"), std::invalid_argument);
}

TEST(NewErrorCorrectionCodeFactory, ClonePreservesIdentifiersAndDistances) {
  Encoding fourTwoTwo("FourTwoTwoCode");
  std::unique_ptr<EncodingBase> fourClone = fourTwoTwo().Clone();
  EXPECT_EQ(fourClone->GetEncodingIdentifier(), "FourTwoTwoCode");
  EXPECT_EQ(fourClone->GetCorrectionCapacities().at('X'), 2);
  EXPECT_EQ(fourClone->GetCorrectionCapacities().at('Z'), 2);

  Encoding zRepetition("RepetitionCode(Z|5|2)");
  std::unique_ptr<EncodingBase> zClone = zRepetition().Clone();
  EXPECT_EQ(zClone->GetEncodingIdentifier(), "RepetitionCode(Z|5|2)");
  EXPECT_EQ(zClone->GetCorrectionCapacities().at('X'), 5);
  EXPECT_EQ(zClone->GetCorrectionCapacities().at('Z'), 1);

  Encoding xRepetition("RepetitionCode(X|5)");
  EXPECT_EQ(xRepetition().GetCorrectionCapacities().at('X'), 1);
  EXPECT_EQ(xRepetition().GetCorrectionCapacities().at('Z'), 5);
}

TEST(FourTwoTwoCodeRun, AllSixCleanReplicatedPreparationsHaveUnitFidelity) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  for (const char axis : {'X', 'Y', 'Z'}) {
    for (const bool plusEigen : {true, false}) {
      const std::string circuitIdentifier =
          std::string("FourTwoTwo(") + (plusEigen ? "+" : "-") + axis + ")";
      SCOPED_TRACE(circuitIdentifier);
      const CircuitLayout logicalCircuit = {{{"I", {{0}}}}};
      const std::unordered_map<std::string, CircuitLayout> circuits = {
          {circuitIdentifier, logicalCircuit}};
      const PauliEigenstate initialization{{{0}, {axis, plusEigen}}};
      const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
          configurations = {{initialization, {{PauliOperator{false, {}}, circuitIdentifier}}}};
      Encoding encoding("FourTwoTwoCode");
      Noise noise("Depolarizing[CodeCapacity]", range);
      encoding().Initialize(
          circuits,
          configurations,
          noise,
          false,
          false,
          "StabilizerState");
      noise.localization().Initialize(encoding, noise);
      Decoding decoding({"Native"});
      const auto result = encoding().Run(noise, decoding);
      ASSERT_TRUE(result.acceptedTrials.contains(NATIVE_DECODER_IDENTIFIER));
      ASSERT_TRUE(result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).contains(circuitIdentifier));
      EXPECT_DOUBLE_EQ(
          result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(circuitIdentifier).trialExpectation,
          1.0);
      EXPECT_TRUE(result.rejectedConfigurations.empty());
    }
  }
}

TEST(FourTwoTwoCodeProjector, InternalCopyDisagreementIsLogicalFailure) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  const std::string circuitIdentifier = "Projector";
  const std::unordered_map<std::string, CircuitLayout> circuits = {
      {circuitIdentifier, {{{"I", {{0}}}}}}};
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      configurations = {{initialization, {{PauliOperator{false, {}}, circuitIdentifier}}}};
  Encoding encoding("FourTwoTwoCode");
  Noise noise("Depolarizing[CodeCapacity]", range);
  encoding().Initialize(
      circuits,
      configurations,
      noise,
      false,
      false,
      "StabilizerState");
  FourTwoTwoCode* code = dynamic_cast<FourTwoTwoCode*>(&encoding());
  ASSERT_NE(code, nullptr);
  Decoding decoding({"Native"});

  Simulator zeroZero = code->EncodeState(initialization, noise, "StabilizerState");
  EXPECT_DOUBLE_EQ(
      code->DecodeObservableExpectations(
              decoding,
              zeroZero,
              initialization,
              PauliOperator{false, {}})
          .at(NATIVE_DECODER_IDENTIFIER),
      1.0);

  for (const std::vector<QubitCoordinates>& logicalX : {
           std::vector<QubitCoordinates>{{0, 0}, {1, 0}},
           std::vector<QubitCoordinates>{{0, 0}, {2, 0}},
           std::vector<QubitCoordinates>{{1, 0}, {2, 0}}}) {
    Simulator disagreed = code->EncodeState(initialization, noise, "StabilizerState");
    disagreed().Evolve({CircuitLayout{{{"X", logicalX}}}});
    EXPECT_DOUBLE_EQ(
        code->DecodeObservableExpectations(
                decoding,
                disagreed,
                initialization,
                PauliOperator{false, {}})
            .at(NATIVE_DECODER_IDENTIFIER),
        -1.0);
  }
}

TEST(FourTwoTwoCodeGates, SupportedLogicalGatesMatchReferenceEigenstates) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  const std::vector<std::tuple<std::string, PauliEigenstate, PauliOperator>> cases = {
      {"I", PauliEigenstate{{{0}, {'Z', true}}}, PauliOperator{false, {{{0}, 'Z'}}}},
      {"X", PauliEigenstate{{{0}, {'Z', true}}}, PauliOperator{true, {{{0}, 'Z'}}}},
      {"Y", PauliEigenstate{{{0}, {'Z', true}}}, PauliOperator{true, {{{0}, 'Z'}}}},
      {"Z", PauliEigenstate{{{0}, {'X', true}}}, PauliOperator{true, {{{0}, 'X'}}}},
      {"H", PauliEigenstate{{{0}, {'Z', true}}}, PauliOperator{false, {{{0}, 'X'}}}}};
  for (const auto& [operation, initialization, observable] : cases) {
    SCOPED_TRACE(operation);
    const std::string circuitIdentifier = "FourTwoTwoGate(" + operation + ")";
    const std::unordered_map<std::string, CircuitLayout> circuits = {
        {circuitIdentifier, {{{operation, {{0}}}}}}};
    const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
        configurations = {{initialization, {{observable, circuitIdentifier}}}};
    Encoding encoding("FourTwoTwoCode");
    Noise noise("Depolarizing[CodeCapacity]", range);
    encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    Decoding decoding({"Native"});
    const auto result = encoding().Run(noise, decoding);
    EXPECT_DOUBLE_EQ(
        result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(circuitIdentifier).trialExpectation,
        1.0);
  }

  for (const std::pair<std::string, PauliOperator>& operationObservable : {
           std::pair<std::string, PauliOperator>{
               "CNOT", PauliOperator{false, {{{0}, 'X'}, {{1}, 'X'}}}},
           std::pair<std::string, PauliOperator>{
               "CX", PauliOperator{false, {{{0}, 'X'}, {{1}, 'X'}}}},
           std::pair<std::string, PauliOperator>{
               "CZ", PauliOperator{false, {{{0}, 'X'}, {{1}, 'Z'}}}}}) {
    const std::string& operation = operationObservable.first;
    SCOPED_TRACE(operation);
    const PauliEigenstate initialization = operation == "CZ" ?
        PauliEigenstate{{{0}, {'X', true}}, {{1}, {'X', true}}} :
        PauliEigenstate{{{0}, {'X', true}}, {{1}, {'Z', true}}};
    const std::string circuitIdentifier = "FourTwoTwoTwoQubit(" + operation + ")";
    const std::unordered_map<std::string, CircuitLayout> circuits = {
        {circuitIdentifier, {{{operation, {{0}, {1}}}}}}};
    const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
        configurations = {{initialization, {{operationObservable.second, circuitIdentifier}}}};
    Encoding encoding("FourTwoTwoCode");
    Noise noise("Depolarizing[CodeCapacity]", range);
    encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    Decoding decoding({"Native"});
    EXPECT_DOUBLE_EQ(
        encoding().Run(noise, decoding)
            .acceptedTrials.at(NATIVE_DECODER_IDENTIFIER)
            .at(circuitIdentifier)
            .trialExpectation,
        1.0);
  }

  const PauliEigenstate swapInitialization = {
      {{0}, {'Z', true}}, {{1}, {'Z', false}}};
  const PauliOperator swapObservable{true, {{{0}, 'Z'}}};
  const std::string swapCircuitIdentifier = "FourTwoTwoSwap";
  const std::unordered_map<std::string, CircuitLayout> swapCircuits = {
      {swapCircuitIdentifier, {{{"SWAP", {{0}, {1}}}}}}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      swapConfigurations = {
          {swapInitialization, {{swapObservable, swapCircuitIdentifier}}}};
  Encoding swapEncoding("FourTwoTwoCode");
  Noise swapNoise("Depolarizing[CodeCapacity]", range);
  swapEncoding().Initialize(
      swapCircuits,
      swapConfigurations,
      swapNoise,
      false,
      false,
      "StabilizerState");
  swapNoise.localization().Initialize(swapEncoding, swapNoise);
  Decoding swapDecoding({"Native"});
  EXPECT_DOUBLE_EQ(
      swapEncoding().Run(swapNoise, swapDecoding)
          .acceptedTrials.at(NATIVE_DECODER_IDENTIFIER)
          .at(swapCircuitIdentifier)
          .trialExpectation,
      1.0);
}

TEST(RepetitionCodeRun, BothAxesAndAllSixCleanPreparationsHaveUnitFidelity) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  for (const char checkAxis : {'X', 'Z'}) {
    for (const std::size_t distance : {2U, 3U, 5U}) {
      for (const char stateAxis : {'X', 'Y', 'Z'}) {
        for (const bool plusEigen : {true, false}) {
          const std::string encodingIdentifier =
              std::string("RepetitionCode(") + checkAxis + "|" +
              std::to_string(distance) + ")";
          const std::string circuitIdentifier =
              std::string("Repetition(") + checkAxis + "|" +
              (plusEigen ? "+" : "-") + stateAxis + ")";
          const std::unordered_map<std::string, CircuitLayout> circuits = {
              {circuitIdentifier, {{{"I", {{0}}}}}}};
          const PauliEigenstate initialization{{{0}, {stateAxis, plusEigen}}};
          const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
              configurations = {{initialization, {{PauliOperator{false, {}}, circuitIdentifier}}}};
          Encoding encoding(encodingIdentifier);
          Noise noise("Depolarizing[CodeCapacity]", range);
          encoding().Initialize(
              circuits,
              configurations,
              noise,
              false,
              false,
              "StabilizerState");
          noise.localization().Initialize(encoding, noise);
          Decoding decoding({"Native"});
          const auto result = encoding().Run(noise, decoding);
          ASSERT_TRUE(result.acceptedTrials.contains(NATIVE_DECODER_IDENTIFIER));
          ASSERT_TRUE(result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).contains(circuitIdentifier));
          EXPECT_DOUBLE_EQ(
              result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(circuitIdentifier).trialExpectation,
              1.0);
        }
      }
    }
  }
}

TEST(RepetitionCodeState, StabilizersAndLogicalRepresentativesMatchEveryPreparedState) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  const std::string circuitIdentifier = "RepetitionRepresentatives";
  const std::unordered_map<std::string, CircuitLayout> circuits = {
      {circuitIdentifier, {{{"I", {{0}}}}}}};
  const PauliEigenstate configuredInitialization{{{0}, {'Z', true}}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      configurations = {{configuredInitialization, {{PauliOperator{false, {}}, circuitIdentifier}}}};

  for (const char checkAxis : {'X', 'Z'}) {
    const std::string identifier =
        std::string("RepetitionCode(") + checkAxis + "|3)";
    Encoding encoding(identifier);
    Noise noise("Depolarizing[CodeCapacity]", range);
    encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
    RepetitionCode* code = dynamic_cast<RepetitionCode*>(&encoding());
    ASSERT_NE(code, nullptr);
    const QubitCoordinates q0{0, 0};
    const QubitCoordinates q1{1, 0};
    const QubitCoordinates q2{2, 0};

    for (const char stateAxis : {'X', 'Y', 'Z'}) {
      for (const bool plusEigen : {true, false}) {
        SCOPED_TRACE(identifier + " " + (plusEigen ? "+" : "-") + stateAxis);
        const PauliEigenstate initialization{{{0}, {stateAxis, plusEigen}}};
        const Simulator state = code->EncodeState(initialization, noise, "StabilizerState");
        for (const std::pair<QubitCoordinates, QubitCoordinates>& pair : {
                 std::pair<QubitCoordinates, QubitCoordinates>{q0, q1},
                 std::pair<QubitCoordinates, QubitCoordinates>{q1, q2}}) {
          const char stabilizerAxis = checkAxis;
          EXPECT_DOUBLE_EQ(
              state().PeekPauliExpectation(PauliOperator{
                  false,
                  {{pair.first, stabilizerAxis}, {pair.second, stabilizerAxis}}}),
              1.0);
        }

        PauliOperator logical{false, {}};
        if (checkAxis == 'Z') {
          if (stateAxis == 'Z') {
            logical.second[q0] = 'Z';
          } else if (stateAxis == 'X') {
            logical.second = {{q0, 'X'}, {q1, 'X'}, {q2, 'X'}};
          } else {
            logical.second = {{q0, 'Y'}, {q1, 'X'}, {q2, 'X'}};
          }
        } else if (stateAxis == 'Z') {
          logical.second[q0] = 'X';
        } else if (stateAxis == 'X') {
          logical.second = {{q0, 'Z'}, {q1, 'Z'}, {q2, 'Z'}};
        } else {
          logical.first = true;
          logical.second = {{q0, 'Y'}, {q1, 'Z'}, {q2, 'Z'}};
        }
        const double signedExpectation =
            (logical.first ? -1.0 : 1.0) * state().PeekPauliExpectation(logical);
        EXPECT_DOUBLE_EQ(signedExpectation, plusEigen ? 1.0 : -1.0);
      }
    }
  }
}

TEST(RepetitionCodeGates, SupportedLogicalGatesMatchReferenceEigenstates) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  for (const char checkAxis : {'X', 'Z'}) {
    const std::string encodingIdentifier =
        std::string("RepetitionCode(") + checkAxis + "|3)";
    for (const std::pair<std::string, PauliOperator>& singleGate : {
             std::pair<std::string, PauliOperator>{
                 "I", PauliOperator{false, {{{0}, 'X'}}}},
             std::pair<std::string, PauliOperator>{
                 "X", PauliOperator{false, {{{0}, 'X'}}}},
             std::pair<std::string, PauliOperator>{
                 "Y", PauliOperator{true, {{{0}, 'X'}}}},
             std::pair<std::string, PauliOperator>{
                 "Z", PauliOperator{true, {{{0}, 'X'}}}},
             std::pair<std::string, PauliOperator>{
                 "S", PauliOperator{false, {{{0}, 'Y'}}}},
             std::pair<std::string, PauliOperator>{
                 "St", PauliOperator{true, {{{0}, 'Y'}}}}}) {
      SCOPED_TRACE(encodingIdentifier + " " + singleGate.first);
      const std::string circuitIdentifier = "RepetitionGate(" + singleGate.first + ")";
      const PauliEigenstate initialization{{{0}, {'X', true}}};
      const std::unordered_map<std::string, CircuitLayout> circuits = {
          {circuitIdentifier, {{{singleGate.first, {{0}}}}}}};
      const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
          configurations = {{initialization, {{singleGate.second, circuitIdentifier}}}};
      Encoding encoding(encodingIdentifier);
      Noise noise("Depolarizing[CodeCapacity]", range);
      encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
      noise.localization().Initialize(encoding, noise);
      Decoding decoding({"Native"});
      EXPECT_DOUBLE_EQ(
          encoding().Run(noise, decoding)
              .acceptedTrials.at(NATIVE_DECODER_IDENTIFIER)
              .at(circuitIdentifier)
              .trialExpectation,
          1.0);
    }

    for (const std::pair<std::string, PauliOperator>& twoQubitGate : {
             std::pair<std::string, PauliOperator>{
                 "CNOT", PauliOperator{false, {{{0}, 'X'}, {{1}, 'X'}}}},
             std::pair<std::string, PauliOperator>{
                 "CX", PauliOperator{false, {{{0}, 'X'}, {{1}, 'X'}}}},
             std::pair<std::string, PauliOperator>{
                 "CZ", PauliOperator{false, {{{0}, 'X'}, {{1}, 'Z'}}}}}) {
      const std::string circuitIdentifier =
          "RepetitionTwoQubit(" + twoQubitGate.first + ")";
      const PauliEigenstate initialization = twoQubitGate.first == "CZ" ?
          PauliEigenstate{{{0}, {'X', true}}, {{1}, {'X', true}}} :
          PauliEigenstate{{{0}, {'X', true}}, {{1}, {'Z', true}}};
      const std::unordered_map<std::string, CircuitLayout> circuits = {
          {circuitIdentifier, {{{twoQubitGate.first, {{0}, {1}}}}}}};
      const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
          configurations = {{initialization, {{twoQubitGate.second, circuitIdentifier}}}};
      Encoding encoding(encodingIdentifier);
      Noise noise("Depolarizing[CodeCapacity]", range);
      encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
      noise.localization().Initialize(encoding, noise);
      Decoding decoding({"Native"});
      EXPECT_DOUBLE_EQ(
          encoding().Run(noise, decoding)
              .acceptedTrials.at(NATIVE_DECODER_IDENTIFIER)
              .at(circuitIdentifier)
              .trialExpectation,
          1.0);
    }

    const std::string swapCircuitIdentifier = "RepetitionSwap";
    const PauliEigenstate swapInitialization = {
        {{0}, {'Z', true}}, {{1}, {'Z', false}}};
    const PauliOperator swapObservable{true, {{{0}, 'Z'}}};
    const std::unordered_map<std::string, CircuitLayout> swapCircuits = {
        {swapCircuitIdentifier, {{{"SWAP", {{0}, {1}}}}}}};
    const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
        swapConfigurations = {
            {swapInitialization, {{swapObservable, swapCircuitIdentifier}}}};
    Encoding swapEncoding(encodingIdentifier);
    Noise swapNoise("Depolarizing[CodeCapacity]", range);
    swapEncoding().Initialize(
        swapCircuits,
        swapConfigurations,
        swapNoise,
        false,
        false,
        "StabilizerState");
    swapNoise.localization().Initialize(swapEncoding, swapNoise);
    Decoding swapDecoding({"Native"});
    EXPECT_DOUBLE_EQ(
        swapEncoding().Run(swapNoise, swapDecoding)
            .acceptedTrials.at(NATIVE_DECODER_IDENTIFIER)
            .at(swapCircuitIdentifier)
            .trialExpectation,
        1.0);
  }
}

TEST(RepetitionCodeNative, DecodesProtectedFaultsWithSpecifiedTieAndExposesComplementaryFaults) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  for (const char checkAxis : {'X', 'Z'}) {
    for (const std::size_t distance : {2U, 3U, 5U}) {
      const char correctionAxis = checkAxis == 'Z' ? 'X' : 'Z';
      const std::string encodingIdentifier =
          std::string("RepetitionCode(") + checkAxis + "|" +
          std::to_string(distance) + ")";
      const std::string circuitIdentifier = "ProtectedFault";
      const PauliEigenstate initialization{{{0}, {'Z', true}}};
      const std::unordered_map<std::string, CircuitLayout> circuits = {
          {circuitIdentifier, {{{"I", {{0}}}}}}};
      const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
          configurations = {{initialization, {{PauliOperator{false, {}}, circuitIdentifier}}}};
      Encoding encoding(encodingIdentifier);
      Noise noise("Depolarizing[CodeCapacity]", range);
      encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
      RepetitionCode* code = dynamic_cast<RepetitionCode*>(&encoding());
      ASSERT_NE(code, nullptr);
      Decoding decoding({"Native"});
      for (std::uint16_t dataIndex = 0; dataIndex < distance; ++dataIndex) {
        SCOPED_TRACE(encodingIdentifier + " data " + std::to_string(dataIndex));
        Simulator state = code->EncodeState(initialization, noise, "StabilizerState");
        state().Evolve({CircuitLayout{{
            {std::string(1, correctionAxis), {{dataIndex, 0}}}}}});
        for (const std::vector<CircuitLayout>& encodedCycle : code->GetEncodedCircuit()) {
          state().Evolve(encodedCycle);
        }
        const PauliOperator logicalZ = checkAxis == 'Z' ?
            PauliOperator{false, {{{0, 0}, 'Z'}}} :
            PauliOperator{false, {{{0, 0}, 'X'}}};
        InstructionCycle measurement;
        for (const auto& [qubit, letter] : logicalZ.second) {
          measurement[SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE.at(letter)].push_back(qubit);
        }
        state().Evolve({CircuitLayout{measurement}});
        const auto registers =
            code->DecodeLogicalRegisters(decoding, state, PauliOperator{false, {}});
        const int expectedSign =
            distance == 2 && dataIndex == 1 ? -1 : 1;
        EXPECT_EQ(
            registers.at(NATIVE_DECODER_IDENTIFIER).at({0}),
            expectedSign);
      }

      const PauliEigenstate xInitialization{{{0}, {'X', true}}};
      Simulator unprotected = code->EncodeState(xInitialization, noise, "StabilizerState");
      const char unprotectedAxis = correctionAxis == 'X' ? 'Z' : 'X';
      unprotected().Evolve({CircuitLayout{{
          {std::string(1, unprotectedAxis), {{0, 0}}}}}});
      for (const std::vector<CircuitLayout>& encodedCycle : code->GetEncodedCircuit()) {
        unprotected().Evolve(encodedCycle);
      }
      PauliOperator logicalX{false, {}};
      for (std::uint16_t dataIndex = 0; dataIndex < distance; ++dataIndex) {
        logicalX.second[{dataIndex, 0}] = checkAxis == 'Z' ? 'X' : 'Z';
      }
      InstructionCycle xMeasurement;
      for (const auto& [qubit, letter] : logicalX.second) {
        xMeasurement[SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE.at(letter)].push_back(qubit);
      }
      unprotected().Evolve({CircuitLayout{xMeasurement}});
      EXPECT_EQ(
          code->DecodeLogicalRegisters(
                  decoding,
                  unprotected,
                  PauliOperator{false, {{{0}, 'X'}}})
              .at(NATIVE_DECODER_IDENTIFIER)
              .at({0}),
          -1);
    }
  }
}

TEST(RepetitionCodeNative, EvenDistanceTieUsesLexicographicallySmallestCorrection) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  for (const char checkAxis : {'X', 'Z'}) {
    SCOPED_TRACE(std::string("check axis ") + checkAxis);
    const std::string circuitIdentifier = "EvenTie";
    const PauliEigenstate initialization{{{0}, {'Z', true}}};
    const std::unordered_map<std::string, CircuitLayout> circuits = {
        {circuitIdentifier, {{{"I", {{0}}}}}}};
    const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
        configurations = {{initialization, {{PauliOperator{false, {}}, circuitIdentifier}}}};
    Encoding encoding(
        std::string("RepetitionCode(") + checkAxis + "|2)");
    Noise noise("Depolarizing[CodeCapacity]", range);
    encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
    RepetitionCode* code = dynamic_cast<RepetitionCode*>(&encoding());
    ASSERT_NE(code, nullptr);
    Simulator state = code->EncodeState(initialization, noise, "StabilizerState");
    state().Evolve({CircuitLayout{{{
        checkAxis == 'Z' ? "X" : "Z",
        {{1, 0}}}}}});
    for (const std::vector<CircuitLayout>& encodedCycle : code->GetEncodedCircuit()) {
      state().Evolve(encodedCycle);
    }
    state().Evolve({CircuitLayout{{{
        checkAxis == 'Z' ? "MZ" : "MX",
        {{0, 0}}}}}});
    Decoding decoding({"Native"});
    EXPECT_EQ(
        code->DecodeLogicalRegisters(decoding, state, PauliOperator{false, {}})
            .at(NATIVE_DECODER_IDENTIFIER)
            .at({0}),
        -1);
  }
}

TEST(NewErrorCorrectionCodeScheduling, LocalizationSelectsEffectiveSyndromeRoundsWithoutThirdCheck) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  const std::string circuitIdentifier = "Scheduling";
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const std::unordered_map<std::string, CircuitLayout> circuits = {
      {circuitIdentifier, {{{"I", {{0}}}}}}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      configurations = {{initialization, {{PauliOperator{false, {{{0}, 'Z'}}}, circuitIdentifier}}}};
  for (const std::pair<std::string, std::size_t>& encodingExpected : {
           std::pair<std::string, std::size_t>{"FourTwoTwoCode", 0},
           std::pair<std::string, std::size_t>{"RepetitionCode(Z|3|2)", 2},
           std::pair<std::string, std::size_t>{"RepetitionCode(X|3|2)", 2},
           std::pair<std::string, std::size_t>{"RepetitionCode(Z|3)", 2},
           std::pair<std::string, std::size_t>{"RepetitionCode(X|3)", 2}}) {
    Encoding encoding(encodingExpected.first);
    Noise noise("Depolarizing[CodeCapacity]", range);
    encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
    std::size_t measurements = 0;
    for (const std::vector<CircuitLayout>& encodedCycle : encoding().GetEncodedCircuit()) {
      for (const CircuitLayout& layout : encodedCycle) {
        for (const InstructionCycle& cycle : layout) {
          for (const auto& [operation, qubits] : cycle) {
            if (!operation.empty() && operation.front() == 'M') {
              measurements += qubits.size();
            }
          }
        }
      }
    }
    EXPECT_EQ(measurements, encodingExpected.second);
  }

  for (const std::pair<std::string, std::size_t>& encodingExpected : {
           std::pair<std::string, std::size_t>{"FourTwoTwoCode", 4},
           std::pair<std::string, std::size_t>{"RepetitionCode(Z|3|2)", 4},
           std::pair<std::string, std::size_t>{"RepetitionCode(X|3|2)", 4},
           std::pair<std::string, std::size_t>{"RepetitionCode(Z|3)", 6},
           std::pair<std::string, std::size_t>{"RepetitionCode(X|3)", 6}}) {
    Encoding encoding(encodingExpected.first);
    Noise noise("Depolarizing[GateLevel]", range);
    encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
    std::size_t measurements = 0;
    for (const std::vector<CircuitLayout>& encodedCycle : encoding().GetEncodedCircuit()) {
      for (const CircuitLayout& layout : encodedCycle) {
        for (const InstructionCycle& cycle : layout) {
          for (const auto& [operation, qubits] : cycle) {
            if (!operation.empty() && operation.front() == 'M') {
              measurements += qubits.size();
            }
          }
        }
      }
    }
    EXPECT_EQ(measurements, encodingExpected.second);
  }
}

TEST(NewErrorCorrectionCodeOperations, RejectsUnsupportedAxisChangingGates) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      configurations = {{initialization, {{PauliOperator{false, {}}, "Unsupported"}}}};
  Noise repetitionNoise("Depolarizing[CodeCapacity]", range);
  for (const std::string operation : {"H", "V", "W", "CY", "XCY"}) {
    SCOPED_TRACE("RepetitionCode " + operation);
    Encoding repetition("RepetitionCode(Z|3)");
    const std::vector<QubitCoordinates> qubits =
        TWO_QUBIT_OPERATIONS.contains(operation) ?
        std::vector<QubitCoordinates>{{0}, {1}} :
        std::vector<QubitCoordinates>{{0}};
    EXPECT_THROW(
        repetition().Initialize(
            {{"Unsupported", CircuitLayout{{{operation, qubits}}}}},
            configurations,
            repetitionNoise,
            false,
            false,
            "StabilizerState"),
        std::invalid_argument);
  }

  Noise fourNoise("Depolarizing[CodeCapacity]", range);
  for (const std::string operation : {"S", "St", "V", "W", "CY", "XCY"}) {
    SCOPED_TRACE("FourTwoTwoCode " + operation);
    Encoding fourTwoTwo("FourTwoTwoCode");
    const std::vector<QubitCoordinates> qubits =
        TWO_QUBIT_OPERATIONS.contains(operation) ?
        std::vector<QubitCoordinates>{{0}, {1}} :
        std::vector<QubitCoordinates>{{0}};
    EXPECT_THROW(
        fourTwoTwo().Initialize(
            {{"Unsupported", CircuitLayout{{{operation, qubits}}}}},
            configurations,
            fourNoise,
            false,
            false,
            "StabilizerState"),
        std::invalid_argument);
  }
}

TEST(NewErrorCorrectionCodeNoisySpam, NoiselessPhysicalSpamPreservesAllPreparedStatesAndObservables) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  for (const std::string& encodingIdentifier : {
           std::string("FourTwoTwoCode"),
           std::string("RepetitionCode(Z|3)"),
           std::string("RepetitionCode(X|3)")}) {
    for (const char axis : {'X', 'Y', 'Z'}) {
      for (const bool plusEigen : {true, false}) {
        const std::string stateLabel =
            std::string(plusEigen ? "+" : "-") + axis;
        SCOPED_TRACE(encodingIdentifier + " " + stateLabel);
        const std::string reset = INITIALIZATION_OPERATIONS.at(stateLabel);
        const std::string measurement =
            SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE.at(axis);
        for (const bool useObservable : {false, true}) {
          const std::string circuitIdentifier =
              "NoisySpam(" + stateLabel + (useObservable ? "|Observable)" : "|Fidelity)");
          const PauliEigenstate initialization{{{0}, {axis, plusEigen}}};
          const PauliOperator observable = useObservable ?
              PauliOperator{!plusEigen, {{{0}, axis}}} :
              PauliOperator{false, {}};
          const std::unordered_map<std::string, CircuitLayout> circuits = {
              {circuitIdentifier,
               {{{reset, {{0}}}}, {{"I", {{0}}}}, {{measurement, {{0}}}}}}};
          const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
              configurations = {{initialization, {{observable, circuitIdentifier}}}};
          Encoding encoding(encodingIdentifier);
          Noise noise("Depolarizing[CodeCapacity]", range);
          encoding().Initialize(
              circuits,
              configurations,
              noise,
              true,
              true,
              "StabilizerState");
          noise.localization().Initialize(encoding, noise);
          Decoding decoding({"Native"});
          EXPECT_DOUBLE_EQ(
              encoding().Run(noise, decoding)
                  .acceptedTrials.at(NATIVE_DECODER_IDENTIFIER)
                  .at(circuitIdentifier)
                  .trialExpectation,
              1.0);
        }
      }
    }
  }
}

TEST(ErrorCorrectionRetry, StoresAcceptedAttemptAndRejectedConfigurations) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  FourTwoTwoCodeTestProbe probe;
  Noise noise("Depolarizing[CodeCapacity]", range);
  const std::string circuitIdentifier = "RetryProbe";
  const std::unordered_map<std::string, CircuitLayout> circuits = {
      {circuitIdentifier, {{{"I", {{0}}}}}}};
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      configurations = {{initialization, {{PauliOperator{false, {}}, circuitIdentifier}}}};
  probe.Initialize(
      circuits,
      configurations,
      noise,
      false,
      false,
      "StabilizerState");
  probe.ForceRejectedAttempts(3);
  Decoding decoding({"Native"});
  const auto result = probe.Run(noise, decoding);
  ASSERT_TRUE(result.acceptedTrials.contains(NATIVE_DECODER_IDENTIFIER));
  ASSERT_TRUE(result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).contains(circuitIdentifier));
  ASSERT_TRUE(result.rejectedConfigurations.contains(NATIVE_DECODER_IDENTIFIER));
  ASSERT_TRUE(result.rejectedConfigurations.at(NATIVE_DECODER_IDENTIFIER).contains(circuitIdentifier));
  EXPECT_EQ(
      result.rejectedConfigurations.at(NATIVE_DECODER_IDENTIFIER).at(circuitIdentifier).size(),
      3u);
  EXPECT_EQ(
      result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER)
          .at(circuitIdentifier)
          .trialFaultConfiguration.size(),
      1);
  EXPECT_EQ(probe.GetFinalizeAttemptCallCount(), 4);
  EXPECT_DOUBLE_EQ(
      result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(circuitIdentifier).trialExpectation,
      1.0);
}

////////////////////////////////////////////////////////////
/// @brief Rejections affect only their initialization and retain every completed result.
////////////////////////////////////////////////////////////
TEST(ErrorCorrectionRetry, InitializationsRetryIndependently) {
  FourTwoTwoCodeTestProbe probe;
  Noise noise("Depolarizing[CodeCapacity]", {0.0, 0.0, 1});
  const PauliEigenstate first{{{0}, {'Z', true}}};
  const PauliEigenstate second{{{0}, {'X', true}}};
  const CircuitLayout layout = {{{"I", {{0}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuits = {{"First", layout}, {"Second", layout}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> configurations = {
      {first, {{{false, {{{0}, 'Z'}}}, "First"}}},
      {second, {{{false, {{{0}, 'X'}}}, "Second"}}}};
  probe.Initialize(circuits, configurations, noise, false, false, "StabilizerState");
  probe.SetRejectionsPerInitialization(2);
  Decoding decoding({"Native"});
  const auto result = probe.Run(noise, decoding);
  ASSERT_EQ(result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).size(), 2u);
  EXPECT_EQ(probe.GetAttemptCount(first), 3u);
  EXPECT_EQ(probe.GetAttemptCount(second), 3u);
  for (const std::string id : {"First", "Second"}) {
    EXPECT_DOUBLE_EQ(result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(id).trialExpectation, 1.0);
    EXPECT_DOUBLE_EQ(result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(id).configurationAcceptanceProbability, 1.0);
    EXPECT_EQ(result.rejectedConfigurations.at(NATIVE_DECODER_IDENTIFIER).at(id).size(), 2u);
  }
}

////////////////////////////////////////////////////////////
/// @brief Retention follows the hook probability and stores that probability on accepted trials.
////////////////////////////////////////////////////////////
TEST(ErrorCorrectionRetry, SamplesAcceptanceProbabilityAndRejectsInvalidValues) {
  FourTwoTwoCodeTestProbe probe;
  Noise noise("Depolarizing[CodeCapacity]", {0.0, 0.0, 1});
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const std::unordered_map<std::string, CircuitLayout> circuits = {{"Probability", {{{"I", {{0}}}}}}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> configurations = {
      {initialization, {{{false, {}}, "Probability"}}}};
  probe.Initialize(circuits, configurations, noise, false, false, "StabilizerState");
  Decoding decoding({"Native"});
  probe.SetAcceptanceProbability(0.25);
  std::size_t rejected = 0;
  constexpr std::size_t accepted = 400;
  for (std::size_t sample = 0; sample < accepted; ++sample) {
    const auto result = probe.Run(noise, decoding);
    const auto& trial = result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at("Probability");
    EXPECT_DOUBLE_EQ(trial.configurationAcceptanceProbability, 0.25);
    EXPECT_DOUBLE_EQ(trial.trialExpectation, 1.0);
    if (!result.rejectedConfigurations.empty()) {
      rejected += result.rejectedConfigurations.at(NATIVE_DECODER_IDENTIFIER).at("Probability").size();
    }
  }
  EXPECT_EQ(probe.GetAttemptCount(initialization), accepted + rejected);
  EXPECT_NEAR(1.0 * accepted / (accepted + rejected), 0.25, 0.06);
  for (const double invalid : {-0.1, 1.1, std::numeric_limits<double>::quiet_NaN()}) {
    probe.SetAcceptanceProbability(invalid);
    EXPECT_THROW(probe.Run(noise, decoding), std::runtime_error);
  }
}

////////////////////////////////////////////////////////////
/// @brief Ideal closing checks accept clean states and reject deterministic negative syndromes.
////////////////////////////////////////////////////////////
TEST(FourTwoTwoCodeAcceptance, CleanStateAcceptsAndOneNegativeCheckRejects) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  FourTwoTwoCodeTestProbe probe;
  Noise noise("Depolarizing[CodeCapacity]", range);
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const std::string circuitIdentifier = "AcceptanceProbe";
  const std::unordered_map<std::string, CircuitLayout> circuits = {
      {circuitIdentifier, {{{"I", {{0}}}}}}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      configurations = {{initialization, {{PauliOperator{false, {}}, circuitIdentifier}}}};
  probe.Initialize(
      circuits,
      configurations,
      noise,
      false,
      false,
      "StabilizerState");

  Simulator clean = probe.EncodeState(initialization, noise, "StabilizerState");
  EXPECT_DOUBLE_EQ(probe.CheckFourTwoTwoAcceptance(clean, initialization, noise), 1.0);

  Simulator negativeZCheck =
      probe.EncodeState(initialization, noise, "StabilizerState");
  negativeZCheck().Evolve({CircuitLayout{{{"X", {{0, 0}}}}}});
  EXPECT_DOUBLE_EQ(
      probe.CheckFourTwoTwoAcceptance(negativeZCheck, initialization, noise), 0.0);

  Simulator negativeXCheck =
      probe.EncodeState(initialization, noise, "StabilizerState");
  negativeXCheck().Evolve({CircuitLayout{{{"Z", {{0, 0}}}}}});
  EXPECT_DOUBLE_EQ(
      probe.CheckFourTwoTwoAcceptance(negativeXCheck, initialization, noise), 0.0);

  Simulator replicaDisagreement =
      probe.EncodeState(initialization, noise, "StabilizerState");
  replicaDisagreement().Evolve({CircuitLayout{{{"X", {{0, 0}, {1, 0}}}}}});
  EXPECT_DOUBLE_EQ(
      probe.CheckFourTwoTwoAcceptance(replicaDisagreement, initialization, noise), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief A coherent detectable component has probability one half and projects onto the code space.
////////////////////////////////////////////////////////////
TEST(FourTwoTwoCodeAcceptance, ConditionsRandomClosingChecksAcrossBackends) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    FourTwoTwoCodeTestProbe probe(backend);
    Noise noise("Depolarizing[CodeCapacity]", {0.0, 0.0, 1});
    const PauliEigenstate initialization{{{0}, {'Z', true}}};
    const std::unordered_map<std::string, CircuitLayout> circuits = {{"Closing", {{{"I", {{0}}}}}}};
    const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>> configurations = {
        {initialization, {{{false, {}}, "Closing"}}}};
    probe.Initialize(circuits, configurations, noise, false, false, backend);
    Simulator state = probe.EncodeState(initialization, noise, backend);
    state().Evolve({CircuitLayout{{{"S", {{0, 0}}}}}});
    EXPECT_NEAR(probe.CheckFourTwoTwoAcceptance(state, initialization, noise), 0.5, 1e-12);
    for (const char axis : {'X', 'Z'}) {
      const PauliOperator stabilizer{false, {{{0, 0}, axis}, {{1, 0}, axis}, {{2, 0}, axis}, {{3, 0}, axis}}};
      EXPECT_NEAR(state().PeekPauliExpectation(stabilizer), 1.0, 1e-12);
    }
    state().BeginPostselectedMeasurements({});
    EXPECT_DOUBLE_EQ(state().EndPostselectedMeasurements(), 1.0);
  }
}

TEST(RepetitionCodeMwpm, BuildsFaultOutcomesForBothCheckAxes) {
  const std::tuple<double, double, std::size_t> range = {1e-5, 1e-3, 3};
  for (const char checkAxis : {'X', 'Z'}) {
    SCOPED_TRACE(std::string("check axis ") + checkAxis);
    const std::string encodingIdentifier =
        std::string("RepetitionCode(") + checkAxis + "|3)";
    const std::string circuitIdentifier = "Memory(+Z)";
    const std::unordered_map<std::string, CircuitLayout> circuits = {
        {circuitIdentifier, {{{"I", {{0, 0}}}}}}};
    const PauliEigenstate initialization;
    const PauliOperator observable{false, {{{0, 0}, 'Z'}}};
    const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
        configurations = {{initialization, {{observable, circuitIdentifier}}}};
    Encoding encoding(encodingIdentifier);
    Noise noise("Depolarizing[CodeCapacity]", range);
    encoding().Initialize(
        circuits,
        configurations,
        noise,
        false,
        false,
        "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    EXPECT_NO_THROW({
      const std::vector<FaultEvent>& outcomes =
          encoding().GetFaultOutcomes(noise, circuitIdentifier);
      EXPECT_FALSE(outcomes.empty());
      const DetectorFamily expectedFamily = checkAxis == 'X' ?
          DetectorFamily::XCheck : DetectorFamily::ZCheck;
      bool foundExpectedFamily = false;
      for (const FaultEvent& event : outcomes) {
        for (const FaultOutcome& outcome : event.outcomes) {
          for (const Detector& detector : outcome.detectors) {
            foundExpectedFamily =
                foundExpectedFamily || detector.family == expectedFamily;
          }
        }
      }
      EXPECT_TRUE(foundExpectedFamily);
      Decoding decoding({"MWPM"});
      decoding.Initialize(encoding, noise, circuitIdentifier);
    });
  }
}

////////////////////////////////////////////////////////////
/// @brief Fault extraction uses a stabilizer reference even when the code was initialized with StateVector.
////////////////////////////////////////////////////////////
TEST(RepetitionCodeMwpm, StateVectorInitializationUsesStabilizerFaultOutcomeReference) {
  const std::tuple<double, double, std::size_t> range = {1e-3, 1e-3, 1};
  const std::string circuitIdentifier = "StateVectorFaultOutcomeReference";
  const std::unordered_map<std::string, CircuitLayout> circuits = {
      {circuitIdentifier, {{{"I", {{0, 0}}}}}}};
  const PauliEigenstate initialization;
  const PauliOperator observable{false, {{{0, 0}, 'Z'}}};
  const std::unordered_map<
      PauliEigenstate,
      std::vector<std::pair<PauliOperator, std::string>>> configurations = {
          {initialization, {{observable, circuitIdentifier}}}};
  Encoding encoding("RepetitionCode(X|2)");
  Noise noise("AmplitudeDamping[CodeCapacity]", range);
  encoding().Initialize(
      circuits,
      configurations,
      noise,
      false,
      false,
      "StateVector");
  noise.localization().Initialize(encoding, noise);

  EXPECT_NO_THROW({
    const std::vector<FaultEvent>& outcomes =
        encoding().GetFaultOutcomes(noise, circuitIdentifier);
    EXPECT_FALSE(outcomes.empty());
  });
}

////////////////////////////////////////////////////////////
/// @brief FourTwoTwo fault outcomes retain distinct X-check and Z-check detector families.
////////////////////////////////////////////////////////////
TEST(FourTwoTwoCodeFaultOutcomes, DistinguishesXAndZCheckDetectorFamilies) {
  const std::tuple<double, double, std::size_t> range = {1e-3, 1e-3, 1};
  const std::string circuitIdentifier = "Memory(+Z)";
  const std::unordered_map<std::string, CircuitLayout> circuits = {
      {circuitIdentifier, {{{"I", {{0}}}}}}};
  const PauliEigenstate initialization;
  const PauliOperator observable{false, {{{0}, 'Z'}}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      configurations = {{initialization, {{observable, circuitIdentifier}}}};
  Encoding encoding("FourTwoTwoCode");
  Noise noise("Depolarizing[GateLevel(1)]", range);
  encoding().Initialize(
      circuits,
      configurations,
      noise,
      false,
      false,
      "StabilizerState");
  noise.localization().Initialize(encoding, noise);

  const std::vector<FaultEvent>& outcomes =
      encoding().GetFaultOutcomes(noise, circuitIdentifier);
  bool foundXCheck = false;
  bool foundZCheck = false;
  for (const FaultEvent& event : outcomes) {
    for (const FaultOutcome& outcome : event.outcomes) {
      for (const Detector& detector : outcome.detectors) {
        foundXCheck =
            foundXCheck || detector.family == DetectorFamily::XCheck;
        foundZCheck =
            foundZCheck || detector.family == DetectorFamily::ZCheck;
      }
    }
  }
  EXPECT_TRUE(foundXCheck);
  EXPECT_TRUE(foundZCheck);
}
