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

#include <gtest/gtest.h>

#include <tuple>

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

TEST(NewErrorCorrectionCodeFactory, RejectsMalformedRepetitionArguments) {
  EXPECT_THROW(Encoding("RepetitionCode"), std::invalid_argument);
  EXPECT_THROW(Encoding("RepetitionCode(Z|1)"), std::invalid_argument);
  EXPECT_THROW(Encoding("RepetitionCode(Y|3)"), std::invalid_argument);
  EXPECT_THROW(Encoding("RepetitionCode(Z,3)"), std::invalid_argument);
  EXPECT_THROW(Encoding("RepetitionCode(Z|3|0)"), std::invalid_argument);
  EXPECT_THROW(Encoding("RepetitionCode(Z|3|2|1)"), std::invalid_argument);
  EXPECT_THROW(Encoding("RepetitionCode(3|Z)"), std::invalid_argument);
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
      ASSERT_TRUE(result.contains(NATIVE_DECODER_IDENTIFIER));
      ASSERT_TRUE(result.at(NATIVE_DECODER_IDENTIFIER).contains(circuitIdentifier));
      EXPECT_DOUBLE_EQ(
          result.at(NATIVE_DECODER_IDENTIFIER).at(circuitIdentifier).trialExpectation,
          1.0);
      EXPECT_EQ(
          result.at(NATIVE_DECODER_IDENTIFIER).at(circuitIdentifier).numRejections,
          0);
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
        result.at(NATIVE_DECODER_IDENTIFIER).at(circuitIdentifier).trialExpectation,
        1.0);
  }

  for (const std::pair<std::string, PauliOperator>& operationObservable : {
           std::pair<std::string, PauliOperator>{
               "CNOT", PauliOperator{false, {{{0}, 'X'}, {{1}, 'X'}}}},
           std::pair<std::string, PauliOperator>{
               "CZ", PauliOperator{false, {{{0}, 'X'}, {{1}, 'Z'}}}}}) {
    const std::string& operation = operationObservable.first;
    SCOPED_TRACE(operation);
    const PauliEigenstate initialization = operation == "CNOT" ?
        PauliEigenstate{{{0}, {'X', true}}, {{1}, {'Z', true}}} :
        PauliEigenstate{{{0}, {'X', true}}, {{1}, {'X', true}}};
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
            .at(NATIVE_DECODER_IDENTIFIER)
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
          .at(NATIVE_DECODER_IDENTIFIER)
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
          ASSERT_TRUE(result.contains(NATIVE_DECODER_IDENTIFIER));
          ASSERT_TRUE(result.at(NATIVE_DECODER_IDENTIFIER).contains(circuitIdentifier));
          EXPECT_DOUBLE_EQ(
              result.at(NATIVE_DECODER_IDENTIFIER).at(circuitIdentifier).trialExpectation,
              1.0);
        }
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
              .at(NATIVE_DECODER_IDENTIFIER)
              .at(circuitIdentifier)
              .trialExpectation,
          1.0);
    }

    for (const std::pair<std::string, PauliOperator>& twoQubitGate : {
             std::pair<std::string, PauliOperator>{
                 "CNOT", PauliOperator{false, {{{0}, 'X'}, {{1}, 'X'}}}},
             std::pair<std::string, PauliOperator>{
                 "CZ", PauliOperator{false, {{{0}, 'X'}, {{1}, 'Z'}}}}}) {
      const std::string circuitIdentifier =
          "RepetitionTwoQubit(" + twoQubitGate.first + ")";
      const PauliEigenstate initialization = twoQubitGate.first == "CNOT" ?
          PauliEigenstate{{{0}, {'X', true}}, {{1}, {'Z', true}}} :
          PauliEigenstate{{{0}, {'X', true}}, {{1}, {'X', true}}};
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
              .at(NATIVE_DECODER_IDENTIFIER)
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
            .at(NATIVE_DECODER_IDENTIFIER)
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
  const std::string circuitIdentifier = "EvenTie";
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const std::unordered_map<std::string, CircuitLayout> circuits = {
      {circuitIdentifier, {{{"I", {{0}}}}}}};
  const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
      configurations = {{initialization, {{PauliOperator{false, {}}, circuitIdentifier}}}};
  Encoding encoding("RepetitionCode(Z|2)");
  Noise noise("Depolarizing[CodeCapacity]", range);
  encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
  RepetitionCode* code = dynamic_cast<RepetitionCode*>(&encoding());
  ASSERT_NE(code, nullptr);
  Simulator state = code->EncodeState(initialization, noise, "StabilizerState");
  state().Evolve({CircuitLayout{{{"X", {{1, 0}}}}}});
  for (const std::vector<CircuitLayout>& encodedCycle : code->GetEncodedCircuit()) {
    state().Evolve(encodedCycle);
  }
  state().Evolve({CircuitLayout{{{"MZ", {{0, 0}}}}}});
  Decoding decoding({"Native"});
  EXPECT_EQ(
      code->DecodeLogicalRegisters(decoding, state, PauliOperator{false, {}})
          .at(NATIVE_DECODER_IDENTIFIER)
          .at({0}),
      -1);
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
           std::pair<std::string, std::size_t>{"RepetitionCode(Z|3|2)", 2}}) {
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
           std::pair<std::string, std::size_t>{"RepetitionCode(Z|3|2)", 4}}) {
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
  Encoding repetition("RepetitionCode(Z|3)");
  EXPECT_THROW(
      repetition().Initialize(
          {{"Unsupported", {{{"H", {{0}}}}}}},
          configurations,
          repetitionNoise,
          false,
          false,
          "StabilizerState"),
      std::invalid_argument);

  Noise fourNoise("Depolarizing[CodeCapacity]", range);
  Encoding fourTwoTwo("FourTwoTwoCode");
  EXPECT_THROW(
      fourTwoTwo().Initialize(
          {{"Unsupported", {{{"S", {{0}}}}}}},
          configurations,
          fourNoise,
          false,
          false,
          "StabilizerState"),
      std::invalid_argument);
}

TEST(NewErrorCorrectionCodeNoisySpam, NoiselessPhysicalSpamPreservesPreparedYState) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  for (const std::string& encodingIdentifier : {
           std::string("FourTwoTwoCode"),
           std::string("RepetitionCode(Z|3)"),
           std::string("RepetitionCode(X|3)")}) {
    SCOPED_TRACE(encodingIdentifier);
    const std::string circuitIdentifier = "NoisySpamY";
    const PauliEigenstate initialization{{{0}, {'Y', true}}};
    const std::unordered_map<std::string, CircuitLayout> circuits = {
        {circuitIdentifier,
         {{{"RY", {{0}}}}, {{"I", {{0}}}}, {{"MY", {{0}}}}}}};
    const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
        configurations = {{initialization, {{PauliOperator{false, {}}, circuitIdentifier}}}};
    Encoding encoding(encodingIdentifier);
    Noise noise("Depolarizing[CodeCapacity]", range);
    encoding().Initialize(circuits, configurations, noise, true, true, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    Decoding decoding({"Native"});
    EXPECT_DOUBLE_EQ(
        encoding().Run(noise, decoding)
            .at(NATIVE_DECODER_IDENTIFIER)
            .at(circuitIdentifier)
            .trialExpectation,
        1.0);
  }
}

TEST(ErrorCorrectionRetry, StoresOnlyAcceptedAttemptAndCountsRejections) {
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
  ASSERT_TRUE(result.contains(NATIVE_DECODER_IDENTIFIER));
  ASSERT_TRUE(result.at(NATIVE_DECODER_IDENTIFIER).contains(circuitIdentifier));
  EXPECT_EQ(
      result.at(NATIVE_DECODER_IDENTIFIER).at(circuitIdentifier).numRejections,
      3);
  EXPECT_EQ(
      result.at(NATIVE_DECODER_IDENTIFIER)
          .at(circuitIdentifier)
          .trialFaultConfiguration.size(),
      1);
  EXPECT_EQ(probe.GetFinalizeAttemptCallCount(), 4);
  EXPECT_DOUBLE_EQ(
      result.at(NATIVE_DECODER_IDENTIFIER).at(circuitIdentifier).trialExpectation,
      1.0);
}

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
  EXPECT_TRUE(probe.CheckFourTwoTwoAcceptance(clean, initialization));

  Simulator negativeZCheck =
      probe.EncodeState(initialization, noise, "StabilizerState");
  negativeZCheck().Evolve({CircuitLayout{{{"X", {{0, 0}}}}}});
  EXPECT_FALSE(
      probe.CheckFourTwoTwoAcceptance(negativeZCheck, initialization));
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
      Decoding decoding({"MWPM"});
      decoding.Initialize(encoding, noise, circuitIdentifier);
    });
  }
}
