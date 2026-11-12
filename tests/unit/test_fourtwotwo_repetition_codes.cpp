////////////////////////////////////////////////////////////
/// @file test_fourtwotwo_repetition_codes.cpp
/// @brief Tests for FourTwoTwoCode and axis-specific RepetitionCode.
///
/// Verifies logical gates, restart acceptance, stored replays and single-fault
/// protection of the expanded circuits, including two-block operations.
/// Checks configurable periodic syndrome repetitions and canonical identifiers.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Visualization/CircuitTrace.hpp>

#include <gtest/gtest.h>
#include <limits>
#include <map>
#include <set>
#include <tuple>

#include "FourTwoTwoCodeTestProbe.hpp"

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values that differ from their expected value only by double-precision rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values whose computation accumulates rounding over many floating-point operations.
////////////////////////////////////////////////////////////
constexpr double ACCUMULATED_ROUNDING_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Permitted deviation of the sampled acceptance fraction over 400 accepted trials from the hook probability.
////////////////////////////////////////////////////////////
constexpr double SAMPLED_ACCEPTANCE_FRACTION_TOLERANCE = 0.06;

////////////////////////////////////////////////////////////
/// @brief Accepted and rejected FourTwoTwo attempts from Run reproduce from their stored seeds.
///
/// Checks r=1/2/3 with amplitude damping on StabilizerState and StateVector,
/// replaying accepted trials and any observed rejected configurations.
////////////////////////////////////////////////////////////
TEST(FourTwoTwoCodeReplay, AcceptedAndRejectedAttemptsReproduce) {
  for (const std::size_t rounds : {1, 2, 3}) {
    for (const std::string backend : {"StabilizerState", "StateVector"}) {
      SCOPED_TRACE(std::to_string(rounds) + " " + backend);
      Noise noise("AmplitudeDamping[CircuitLevel(0)]", {0.01, 0.01, 1});
      Encoding encoding("FourTwoTwoCode(" + std::to_string(rounds) + ")");
      const PauliEigenstate initialization{{{0}, {'Z', true}}};
      const std::string id = "IntegrationReplay";
      encoding().Initialize(
          {{id, {{{"I", {{0}}}}}}}, {{initialization, {{{false, {}}, id}}}}, noise, false, false, backend);
      noise.localization().Initialize(encoding, noise);
      noise.localization().UpdateNoiseParameter(0.01, 1);
      noise.localization().ConstructNoiseMap(encoding, noise);
      Decoding decoding({"Native"});
      for (int i = 0; i < 8; ++i) {
        const auto result = encoding().Run(noise, decoding, backend);
        const auto& trial = result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(id).at(0);
        const auto replay = encoding().ReplayTrial(id, trial, noise, decoding, backend);
        ASSERT_TRUE(replay.accepted);
        EXPECT_NEAR(
            replay.expectations.at(NATIVE_DECODER_IDENTIFIER), trial.trialExpectation, ACCUMULATED_ROUNDING_TOLERANCE);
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
}

////////////////////////////////////////////////////////////
/// @brief Default encoding identities retain the expected rejection and decoder capabilities.
////////////////////////////////////////////////////////////
TEST(ErrorCorrectionCodeFactory, CanonicalIdentifiersAndRejectionSupport) {
  Encoding fourTwoTwo("FourTwoTwoCode");
  EXPECT_EQ(fourTwoTwo().GetEncodingIdentifier(), "FourTwoTwoCode(2)");
  EXPECT_EQ(fourTwoTwo().GetEncodingIdentifier(true), "FourTwoTwoCode_2_");
  EXPECT_TRUE(Encoding::CheckRejectionSupport("FourTwoTwoCode"));
  EXPECT_FALSE(fourTwoTwo().DecoderPreservesCodeDistance(NATIVE_DECODER_IDENTIFIER));
  EXPECT_THROW(fourTwoTwo().CheckDecoderSupport({"MWPM"}), std::invalid_argument);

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
  EXPECT_EQ(whitespaceNormalized().GetEncodingIdentifier(), "RepetitionCode(Z|3)");
}

////////////////////////////////////////////////////////////
/// @brief Periodic syndrome counts are positive integers with an explicit default identity.
////////////////////////////////////////////////////////////
TEST(ErrorCorrectionCodeFactory, NormalizesAndValidatesFourTwoTwoRounds) {
  for (const std::string scheme : {"FourTwoTwoCode", "FourTwoTwoCode()", "FourTwoTwoCode( 002 )"}) {
    SCOPED_TRACE(scheme);
    Encoding encoding(scheme);
    EXPECT_EQ(encoding().GetEncodingIdentifier(), "FourTwoTwoCode(2)");
    EXPECT_EQ(Encoding::ConstructEncodingIdentifier(scheme), "FourTwoTwoCode(2)");
    EXPECT_EQ(Encoding::ConstructEncodingIdentifier(scheme, true), "FourTwoTwoCode_2_");
    EXPECT_EQ(
        Encoding::GetComponentEncodingSchemes(scheme, "Memory(+Z)", {0.0, 0.0, 1}),
        (std::vector<std::string>{"FourTwoTwoCode(2)"}));
  }
  for (const std::size_t rounds : {1, 2, 3}) {
    const std::string scheme = "FourTwoTwoCode(" + std::to_string(rounds) + ")";
    EXPECT_EQ(Encoding(scheme)().GetEncodingIdentifier(), scheme);
  }
  EXPECT_EQ(FourTwoTwoCode::NormalizeArgumentFormat(" \t "), "2");
  EXPECT_EQ(
      FourTwoTwoCode::NormalizeArgumentFormat(std::to_string(std::numeric_limits<std::size_t>::max())),
      std::to_string(std::numeric_limits<std::size_t>::max()));
  for (const std::string argument : {"0", "-1", "1.5", "1|2", "1,2", "abc", "999999999999999999999999999999999"}) {
    SCOPED_TRACE(argument);
    EXPECT_THROW(Encoding("FourTwoTwoCode(" + argument + ")"), std::invalid_argument);
    EXPECT_THROW(Encoding::ConstructEncodingIdentifier("FourTwoTwoCode(" + argument + ")"), std::invalid_argument);
  }
}

////////////////////////////////////////////////////////////
/// @brief Each touched block receives the requested noisy rounds only at existing periodic check sites.
///
/// Counts four MZ measurements per round, operation and touched block in identity/CNOT bodies.
/// Checks both original instances and clones; the ideal closing round is separate
/// from the encoded noisy body and CodeCapacity adds no periodic rounds.
////////////////////////////////////////////////////////////
TEST(FourTwoTwoCodeSyndrome, ConfiguredRoundsAndClonesRespectLocalization) {
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  for (const std::size_t rounds : {1, 2, 3}) {
    for (const std::string localization :
         {"CircuitLevel(0)", "CircuitLevel(1)", "GateLevel(1)", "Phenomenological", "CodeCapacity"}) {
      for (const auto& [circuit, touchedBlocks] : std::vector<std::pair<CircuitLayout, std::size_t>>{
               {CircuitLayout{{{"I", {{0}}}}}, 1},
               {CircuitLayout{{{"I", {{0}}}}, {{"I", {{0}}}}}, 2},
               {CircuitLayout{{{"CNOT", {{0}, {1}}}}}, 2}}) {
        SCOPED_TRACE(std::to_string(rounds) + " " + localization + " blocks " + std::to_string(touchedBlocks));
        Noise noise("Depolarizing[" + localization + "]", {0.0, 0.0, 1});
        Encoding encoding("FourTwoTwoCode(" + std::to_string(rounds) + ")");
        auto clone = encoding().Clone();
        for (EncodingBase* code : {&encoding(), clone.get()}) {
          code->Initialize({{"Rounds", circuit}}, {{initialization, {{{false, {}}, "Rounds"}}}}, noise, false, false);
          std::size_t measurements = 0;
          for (const auto& group : code->GetEncodedCircuit()) {
            for (const CircuitLayout& layout : group) {
              for (const auto& cycle : layout) {
                for (const auto& [operation, qubits] : cycle) {
                  if (operation == "MZ") {
                    measurements += qubits.size();
                  }
                }
              }
            }
          }
          EXPECT_EQ(measurements, (localization == "CodeCapacity") ? 0 : 4 * rounds * touchedBlocks);
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief One, two and three periodic repetitions preserve clean acceptance, fidelity, and recorded replay across
/// backends.
////////////////////////////////////////////////////////////
TEST(FourTwoTwoCodeRun, ConfiguredRoundsPreserveCleanAttemptsAcrossBackends) {
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  for (const std::size_t rounds : {1, 2, 3}) {
    for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
      SCOPED_TRACE(std::to_string(rounds) + " " + backend);
      Noise noise("Depolarizing[CircuitLevel(0)]", {0.0, 0.0, 1});
      Encoding encoding("FourTwoTwoCode(" + std::to_string(rounds) + ")");
      encoding().Initialize(
          {{"CleanRounds", {{{"I", {{0}}}}}}},
          {{initialization, {{{false, {}}, "CleanRounds"}}}},
          noise,
          false,
          false,
          backend);
      noise.localization().Initialize(encoding, noise);
      noise.localization().UpdateNoiseParameter(0.0, 0);
      noise.localization().ConstructNoiseMap(encoding, noise);
      Decoding decoding({"Native"});
      const auto result = encoding().Run(noise, decoding, backend);
      const auto& trial = result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at("CleanRounds").at(0);
      EXPECT_NEAR(trial.trialExpectation, 1.0, ACCUMULATED_ROUNDING_TOLERANCE);
      EXPECT_TRUE(result.rejectedConfigurations.empty());
      const auto replay = encoding().ReplayTrial("CleanRounds", trial, noise, decoding, backend);
      EXPECT_TRUE(replay.accepted);
      EXPECT_NEAR(replay.expectations.at(NATIVE_DECODER_IDENTIFIER), 1.0, ACCUMULATED_ROUNDING_TOLERANCE);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Data preparation and readout are insensitive to gauge-only Pauli errors.
////////////////////////////////////////////////////////////
TEST(FourTwoTwoCodeState, GaugeErrorsDoNotChangeDataFidelity) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    Noise noise("Depolarizing[CodeCapacity]", {0.0, 0.0, 1});
    FourTwoTwoCode code({});
    const PauliEigenstate initial{{{0}, {'Z', true}}};
    code.Initialize({{"Gauge", {{{"I", {{0}}}}}}}, {{initial, {{{false, {}}, "Gauge"}}}}, noise, false, false, backend);
    Decoding decoding({"Native"});
    for (const char axis : {'X', 'Y', 'Z'}) {
      for (const bool positive : {false, true}) {
        const PauliEigenstate preparation{{{0}, {axis, positive}}};
        for (const CircuitLayout& error :
             {CircuitLayout{{{"X", {{0, 0}, {2, 0}}}}}, CircuitLayout{{{"Z", {{2, 0}, {3, 0}}}}}}) {
          auto state = code.EncodeState(preparation, noise, backend);
          state().Evolve({error});
          EXPECT_NEAR(
              code.DecodeObservableExpectations(decoding, state, preparation, {false, {}})
                  .at(NATIVE_DECODER_IDENTIFIER),
              1.0,
              ACCUMULATED_ROUNDING_TOLERANCE)
              << backend << " axis " << axis << " sign " << positive;
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Encoded preparations of every Pauli eigenstate satisfy both checks and the internal logical representatives.
////////////////////////////////////////////////////////////
TEST(FourTwoTwoCodeState, StabilizersAndInternalLogicalRepresentativesMatchEveryPreparedState) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  const std::string circuitIdentifier = "FourTwoTwoRepresentatives";
  const std::unordered_map<std::string, CircuitLayout> circuits = {{circuitIdentifier, {{{"I", {{0}}}}}}};
  const PauliEigenstate configuredInitialization{{{0}, {'Z', true}}};
  const CircuitConfigurationMap configurations = {
      {configuredInitialization, {{PauliOperator{false, {}}, circuitIdentifier}}}};
  Encoding encoding("FourTwoTwoCode");
  Noise noise("Depolarizing[CodeCapacity]", range);
  encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
  FourTwoTwoCode* code = dynamic_cast<FourTwoTwoCode*>(&encoding());
  ASSERT_NE(code, nullptr);

  const QubitCoordinates q0{0, 0};
  const QubitCoordinates q1{1, 0};
  const QubitCoordinates q2{2, 0};
  const QubitCoordinates q3{3, 0};
  const PauliOperator xStabilizer{false, {{q0, 'X'}, {q1, 'X'}, {q2, 'X'}, {q3, 'X'}}};
  const PauliOperator zStabilizer{false, {{q0, 'Z'}, {q1, 'Z'}, {q2, 'Z'}, {q3, 'Z'}}};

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
            PauliOperator{false, {{q0, 'X'}, {q1, 'X'}}}, PauliOperator{false, {{q0, 'X'}, {q2, 'X'}}}};
      } else if (axis == 'Z') {
        logicalRepresentatives = {
            PauliOperator{false, {{q1, 'Z'}, {q3, 'Z'}}}, PauliOperator{false, {{q2, 'Z'}, {q3, 'Z'}}}};
      } else {
        logicalRepresentatives = {
            PauliOperator{false, {{q0, 'X'}, {q1, 'Y'}, {q3, 'Z'}}},
            PauliOperator{false, {{q0, 'X'}, {q2, 'Y'}, {q3, 'Z'}}}};
      }
      for (const PauliOperator& representative : {logicalRepresentatives.front()}) {
        EXPECT_DOUBLE_EQ(state().PeekPauliExpectation(representative), plusEigen ? 1.0 : -1.0);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Malformed RepetitionCode arguments are rejected.
////////////////////////////////////////////////////////////
TEST(ErrorCorrectionCodeFactory, RejectsMalformedRepetitionArguments) {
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
}

////////////////////////////////////////////////////////////
/// @brief Cloning preserves nondefault FourTwoTwo rounds and axis-specific correction metadata.
////////////////////////////////////////////////////////////
TEST(ErrorCorrectionCodeFactory, ClonePreservesIdentifiersAndDistances) {
  Encoding fourTwoTwo("FourTwoTwoCode(3)");
  std::unique_ptr<EncodingBase> fourClone = fourTwoTwo().Clone();
  EXPECT_EQ(fourClone->GetEncodingIdentifier(), "FourTwoTwoCode(3)");
  EXPECT_EQ(fourClone->GetCodeDistances().at('X'), 2);
  EXPECT_EQ(fourClone->GetCodeDistances().at('Z'), 2);

  Encoding zRepetition("RepetitionCode(Z|5|2)");
  std::unique_ptr<EncodingBase> zClone = zRepetition().Clone();
  EXPECT_EQ(zClone->GetEncodingIdentifier(), "RepetitionCode(Z|5|2)");
  EXPECT_EQ(zClone->GetCodeDistances().at('X'), 5);
  EXPECT_EQ(zClone->GetCodeDistances().at('Z'), 1);

  Encoding xRepetition("RepetitionCode(X|5)");
  EXPECT_EQ(xRepetition().GetCodeDistances().at('X'), 1);
  EXPECT_EQ(xRepetition().GetCodeDistances().at('Z'), 5);
}

////////////////////////////////////////////////////////////
/// @brief All six clean data preparations have unit fidelity.
////////////////////////////////////////////////////////////
TEST(FourTwoTwoCodeRun, AllSixCleanDataPreparationsHaveUnitFidelity) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  for (const char axis : {'X', 'Y', 'Z'}) {
    for (const bool plusEigen : {true, false}) {
      const std::string circuitIdentifier = std::string("FourTwoTwo(") + (plusEigen ? "+" : "-") + axis + ")";
      SCOPED_TRACE(circuitIdentifier);
      const CircuitLayout logicalCircuit = {{{"I", {{0}}}}};
      const std::unordered_map<std::string, CircuitLayout> circuits = {{circuitIdentifier, logicalCircuit}};
      const PauliEigenstate initialization{{{0}, {axis, plusEigen}}};
      const CircuitConfigurationMap configurations = {
          {initialization, {{PauliOperator{false, {}}, circuitIdentifier}}}};
      Encoding encoding("FourTwoTwoCode");
      Noise noise("Depolarizing[CodeCapacity]", range);
      encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
      noise.localization().Initialize(encoding, noise);
      Decoding decoding({"Native"});
      const auto result = encoding().Run(noise, decoding);
      ASSERT_TRUE(result.acceptedTrials.contains(NATIVE_DECODER_IDENTIFIER));
      ASSERT_TRUE(result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).contains(circuitIdentifier));
      EXPECT_DOUBLE_EQ(
          result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(circuitIdentifier).at(0).trialExpectation, 1.0);
      EXPECT_TRUE(result.rejectedConfigurations.empty());
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Every primitive single fault is rejected or harmless on the data subsystem.
///
/// Enumerates all one-/two-qubit Pauli errors, including Bell preparation,
/// flag checks, and gate composition. Ideal closing checks define acceptance.
////////////////////////////////////////////////////////////
TEST(FourTwoTwoCodeGates, ExpandedPrimitiveSingleFaultsPreserveAcceptedData) {
  for (const std::string operation : {"I", "S", "St", "H", "V"}) {
    for (const char axis : {'X', 'Y', 'Z'}) {
      const PauliEigenstate initial{{{0}, {axis, true}}};
      Noise noise("Depolarizing[CircuitLevel(1)]", {0.0, 0.0, 1});
      FourTwoTwoCodeTestProbe code;
      code.Initialize(
          {{"Audit", {{{operation, {{0}}}}}}},
          {{initial, {{{false, {}}, "Audit"}}}},
          noise,
          false,
          false,
          "StabilizerState");
      CircuitLayout body;
      for (const auto& group : code.GetEncodedCircuit()) {
        const auto layout = ConstructInterleavedCircuit(group);
        body.insert(body.end(), layout.begin(), layout.end());
      }
      Simulator logical("StabilizerState", 1);
      logical().Evolve({CircuitLayout{{{std::string("R") + axis, {{0}}}}, {{operation, {{0}}}}}});
      char outputAxis = 'Z';
      double expected = 0;
      for (const char candidate : {'X', 'Y', 'Z'}) {
        const auto value = logical().PeekPauliExpectation({false, {{{0}, candidate}}});
        if (std::abs(value) > 0.5) {
          outputAxis = candidate;
          expected = value;
        }
      }
      for (std::size_t cycle = 0; cycle < body.size(); ++cycle) {
        for (const auto& [gate, operands] : body[cycle]) {
          const std::size_t arity = (TWO_QUBIT_OPERATIONS.contains(gate) ? 2 : 1);
          for (std::size_t start = 0; start < operands.size(); start += arity) {
            for (std::size_t fault = 1; fault < ((arity == 2) ? 16u : 4u); ++fault) {
              SCOPED_TRACE(
                  operation + " " + axis + " cycle=" + std::to_string(cycle) + " " + gate +
                  " fault=" + std::to_string(fault));
              auto state = code.EncodeState(initial, noise, "StabilizerState");
              state().BeginPostselectedMeasurements({{{4, 0}, 1}, {{5, 0}, 1}});
              for (std::size_t i = 0; i < body.size(); ++i) {
                state().Evolve({CircuitLayout{body[i]}});
                if (i == cycle) {
                  InstructionCycle error;
                  for (std::size_t j = 0; j < arity; ++j) {
                    const char pauli = "IXYZ"[(fault >> (2 * j)) & 3];
                    if (pauli != 'I') {
                      error[std::string(1, pauli)].push_back(operands[start + j]);
                    }
                  }
                  state().Evolve({CircuitLayout{error}});
                }
              }
              const double bodyAcceptance = state().EndPostselectedMeasurements();
              if (bodyAcceptance == 0.0 || code.CheckFourTwoTwoAcceptance(state, initial, noise) == 0.0) {
                continue;
              }
              Decoding decoding({"Native"});
              const auto value =
                  code.DecodeObservableExpectations(decoding, state, initial, {false, {{{0}, outputAxis}}})
                      .at(NATIVE_DECODER_IDENTIFIER);
              ASSERT_NEAR(value, expected, ACCUMULATED_ROUNDING_TOLERANCE);
            }
          }
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Only data-qubit flips, not gauge flips, make the projector report a logical failure.
////////////////////////////////////////////////////////////
TEST(FourTwoTwoCodeProjector, OnlyDataFlipsAreLogicalFailure) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  const std::string circuitIdentifier = "Projector";
  const std::unordered_map<std::string, CircuitLayout> circuits = {{circuitIdentifier, {{{"I", {{0}}}}}}};
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const CircuitConfigurationMap configurations = {{initialization, {{PauliOperator{false, {}}, circuitIdentifier}}}};
  Encoding encoding("FourTwoTwoCode");
  Noise noise("Depolarizing[CodeCapacity]", range);
  encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
  FourTwoTwoCode* code = dynamic_cast<FourTwoTwoCode*>(&encoding());
  ASSERT_NE(code, nullptr);
  Decoding decoding({"Native"});

  Simulator zeroZero = code->EncodeState(initialization, noise, "StabilizerState");
  EXPECT_DOUBLE_EQ(
      code->DecodeObservableExpectations(decoding, zeroZero, initialization, PauliOperator{false, {}})
          .at(NATIVE_DECODER_IDENTIFIER),
      1.0);

  for (const std::vector<QubitCoordinates>& logicalX :
       {std::vector<QubitCoordinates>{{0, 0}, {1, 0}},
        std::vector<QubitCoordinates>{{0, 0}, {2, 0}},
        std::vector<QubitCoordinates>{{1, 0}, {2, 0}}}) {
    Simulator disagreed = code->EncodeState(initialization, noise, "StabilizerState");
    disagreed().Evolve({CircuitLayout{{{"X", logicalX}}}});
    EXPECT_DOUBLE_EQ(
        code->DecodeObservableExpectations(decoding, disagreed, initialization, PauliOperator{false, {}})
            .at(NATIVE_DECODER_IDENTIFIER),
        ((logicalX == std::vector<QubitCoordinates>{{0, 0}, {2, 0}}) ? 1.0 : -1.0));
  }
}

////////////////////////////////////////////////////////////
/// @brief Noisy preparation cannot turn one primitive Pauli fault into accepted data damage.
////////////////////////////////////////////////////////////
TEST(FourTwoTwoCodeState, VerifiedNoisyPreparationSingleFaults) {
  for (const char axis : {'X', 'Y', 'Z'}) {
    const PauliEigenstate initial{{{0}, {axis, true}}};
    Noise noise("Depolarizing[CircuitLevel(1)]", {0.0, 0.0, 1});
    FourTwoTwoCodeTestProbe code;
    const CircuitLayout input{{{std::string("R") + axis, {{0}}}}, {{"I", {{0}}}}};
    code.Initialize(
        {{"Preparation", input}}, {{initial, {{{false, {}}, "Preparation"}}}}, noise, true, false, "StabilizerState");
    CircuitLayout body;
    for (const auto& group : code.GetEncodedCircuit()) {
      const auto layout = ConstructInterleavedCircuit(group);
      body.insert(body.end(), layout.begin(), layout.end());
    }
    for (std::size_t cycle = 0; cycle < body.size(); ++cycle) {
      for (const auto& [gate, operands] : body[cycle]) {
        const std::size_t arity = (TWO_QUBIT_OPERATIONS.contains(gate) ? 2 : 1);
        for (std::size_t start = 0; start < operands.size(); start += arity) {
          for (std::size_t fault = 1; fault < ((arity == 2) ? 16u : 4u); ++fault) {
            SCOPED_TRACE(
                std::string(1, axis) + " cycle=" + std::to_string(cycle) + " " + gate +
                " fault=" + std::to_string(fault));
            auto state = code.EncodeState(initial, noise, "StabilizerState");
            state().BeginPostselectedMeasurements({{{4, 0}, 1}, {{5, 0}, 1}});
            for (std::size_t i = 0; i < body.size(); ++i) {
              state().Evolve({CircuitLayout{body[i]}});
              if (i == cycle) {
                InstructionCycle error;
                for (std::size_t j = 0; j < arity; ++j) {
                  const char pauli = "IXYZ"[(fault >> (2 * j)) & 3];
                  if (pauli != 'I') {
                    error[std::string(1, pauli)].push_back(operands[start + j]);
                  }
                }
                state().Evolve({CircuitLayout{error}});
              }
            }
            const double bodyAcceptance = state().EndPostselectedMeasurements();
            if (bodyAcceptance == 0.0 || code.CheckFourTwoTwoAcceptance(state, initial, noise) == 0.0) {
              continue;
            }
            Decoding decoding({"Native"});
            ASSERT_NEAR(
                code.DecodeObservableExpectations(decoding, state, initial, {false, {}}).at(NATIVE_DECODER_IDENTIFIER),
                1.0,
                ACCUMULATED_ROUNDING_TOLERANCE);
          }
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Supported logical gates map reference eigenstates to the expected signed observables.
////////////////////////////////////////////////////////////
TEST(FourTwoTwoCodeGates, SupportedLogicalGatesMatchReferenceEigenstates) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  const std::vector<std::tuple<std::string, PauliEigenstate, PauliOperator>> cases = {
      {"I", PauliEigenstate{{{0}, {'Z', true}}}, PauliOperator{false, {{{0}, 'Z'}}}},
      {"X", PauliEigenstate{{{0}, {'Z', true}}}, PauliOperator{true, {{{0}, 'Z'}}}},
      {"Y", PauliEigenstate{{{0}, {'Z', true}}}, PauliOperator{true, {{{0}, 'Z'}}}},
      {"Z", PauliEigenstate{{{0}, {'X', true}}}, PauliOperator{true, {{{0}, 'X'}}}},
      {"S", PauliEigenstate{{{0}, {'X', true}}}, PauliOperator{false, {{{0}, 'Y'}}}},
      {"St", PauliEigenstate{{{0}, {'X', true}}}, PauliOperator{true, {{{0}, 'Y'}}}},
      {"H", PauliEigenstate{{{0}, {'Z', true}}}, PauliOperator{false, {{{0}, 'X'}}}}};
  for (const auto& [operation, initialization, observable] : cases) {
    SCOPED_TRACE(operation);
    const std::string circuitIdentifier = "FourTwoTwoGate(" + operation + ")";
    const std::unordered_map<std::string, CircuitLayout> circuits = {{circuitIdentifier, {{{operation, {{0}}}}}}};
    const CircuitConfigurationMap configurations = {{initialization, {{observable, circuitIdentifier}}}};
    Encoding encoding("FourTwoTwoCode");
    Noise noise("Depolarizing[CodeCapacity]", range);
    encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    Decoding decoding({"Native"});
    const auto result = encoding().Run(noise, decoding);
    EXPECT_DOUBLE_EQ(
        result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(circuitIdentifier).at(0).trialExpectation, 1.0);
  }

  for (const std::pair<std::string, PauliOperator>& operationObservable :
       {std::pair<std::string, PauliOperator>{"CNOT", PauliOperator{false, {{{0}, 'X'}, {{1}, 'X'}}}},
        std::pair<std::string, PauliOperator>{"CX", PauliOperator{false, {{{0}, 'X'}, {{1}, 'X'}}}},
        std::pair<std::string, PauliOperator>{"CZ", PauliOperator{false, {{{0}, 'X'}, {{1}, 'Z'}}}}}) {
    const std::string& operation = operationObservable.first;
    SCOPED_TRACE(operation);
    const PauliEigenstate initialization =
        ((operation == "CZ") ? PauliEigenstate{{{0}, {'X', true}}, {{1}, {'X', true}}}
                             : PauliEigenstate{{{0}, {'X', true}}, {{1}, {'Z', true}}});
    const std::string circuitIdentifier = "FourTwoTwoTwoQubit(" + operation + ")";
    const std::unordered_map<std::string, CircuitLayout> circuits = {{circuitIdentifier, {{{operation, {{0}, {1}}}}}}};
    const CircuitConfigurationMap configurations = {
        {initialization, {{operationObservable.second, circuitIdentifier}}}};
    Encoding encoding("FourTwoTwoCode");
    Noise noise("Depolarizing[CodeCapacity]", range);
    encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    Decoding decoding({"Native"});
    EXPECT_DOUBLE_EQ(
        encoding()
            .Run(noise, decoding)
            .acceptedTrials.at(NATIVE_DECODER_IDENTIFIER)
            .at(circuitIdentifier)
            .at(0)
            .trialExpectation,
        1.0);
  }

  const PauliEigenstate swapInitialization = {{{0}, {'Z', true}}, {{1}, {'Z', false}}};
  const PauliOperator swapObservable{true, {{{0}, 'Z'}}};
  const std::string swapCircuitIdentifier = "FourTwoTwoSwap";
  const std::unordered_map<std::string, CircuitLayout> swapCircuits = {
      {swapCircuitIdentifier, {{{"SWAP", {{0}, {1}}}}}}};
  const CircuitConfigurationMap swapConfigurations = {{swapInitialization, {{swapObservable, swapCircuitIdentifier}}}};
  Encoding swapEncoding("FourTwoTwoCode");
  Noise swapNoise("Depolarizing[CodeCapacity]", range);
  swapEncoding().Initialize(swapCircuits, swapConfigurations, swapNoise, false, false, "StabilizerState");
  swapNoise.localization().Initialize(swapEncoding, swapNoise);
  Decoding swapDecoding({"Native"});
  EXPECT_DOUBLE_EQ(
      swapEncoding()
          .Run(swapNoise, swapDecoding)
          .acceptedTrials.at(NATIVE_DECODER_IDENTIFIER)
          .at(swapCircuitIdentifier)
          .at(0)
          .trialExpectation,
      1.0);
}

////////////////////////////////////////////////////////////
/// @brief Two-block Cliffords preserve every logical Pauli expectation, including entangled outputs.
////////////////////////////////////////////////////////////
TEST(FourTwoTwoCodeGates, TwoBlockCliffordsMatchLogicalPauliAlgebra) {
  for (const std::string operation : {"CNOT", "CX", "CY", "CZ", "XCY", "SWAP"}) {
    for (const auto& axes : {std::pair{'X', 'Z'}, std::pair{'Y', 'X'}, std::pair{'Z', 'Y'}}) {
      SCOPED_TRACE(operation + " " + axes.first + axes.second);
      const PauliEigenstate initial{{{0}, {axes.first, true}}, {{1}, {axes.second, true}}};
      Noise noise("Depolarizing[CircuitLevel(1)]", {0.0, 0.0, 1});
      FourTwoTwoCodeTestProbe code;
      code.Initialize(
          {{"Pair", {{{operation, {{0}, {1}}}}}}},
          {{initial, {{{false, {}}, "Pair"}}}},
          noise,
          false,
          false,
          "StabilizerState");
      auto state = code.EncodeState(initial, noise, "StabilizerState");
      // Independent gauge flips must not change the exposed two-wire channel.
      state().Evolve({CircuitLayout{{{"X", {{0, 0}, {2, 0}}}, {"Z", {{2, 1}, {3, 1}}}}}});
      state().BeginPostselectedMeasurements({{{4, 0}, 1}, {{5, 0}, 1}, {{4, 1}, 1}, {{5, 1}, 1}});
      for (const auto& group : code.GetEncodedCircuit()) {
        state().Evolve(group);
      }
      ASSERT_NEAR(state().EndPostselectedMeasurements(), 1.0, ROUNDING_TOLERANCE);
      ASSERT_NEAR(code.CheckFourTwoTwoAcceptance(state, initial, noise), 1.0, ROUNDING_TOLERANCE);
      Simulator reference("StabilizerState", 2);
      reference().Evolve({CircuitLayout{
          {{std::string("R") + axes.first, {{0}}}},
          {{std::string("R") + axes.second, {{1}}}},
          {{operation, {{0}, {1}}}}}});
      Decoding decoding({"Native"});
      for (const char first : {'I', 'X', 'Y', 'Z'}) {
        for (const char second : {'I', 'X', 'Y', 'Z'}) {
          if (first == 'I' && second == 'I') {
            continue;
          }
          PauliOperator observable{false, {}};
          if (first != 'I') {
            observable.second[{0}] = first;
          }
          if (second != 'I') {
            observable.second[{1}] = second;
          }
          EXPECT_NEAR(
              code.DecodeObservableExpectations(decoding, state, initial, observable).at(NATIVE_DECODER_IDENTIFIER),
              reference().PeekPauliExpectation(observable),
              ROUNDING_TOLERANCE);
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Accepted single primitive faults in two-block gadgets preserve logical observables.
///
/// Decomposes each logical two-block gate and checks every nonidentity Pauli
/// at each primitive location.
////////////////////////////////////////////////////////////
TEST(FourTwoTwoCodeGates, TwoBlockSingleFaultsPreserveAcceptedData) {
  for (const std::string operation : {"CNOT", "CY", "CZ", "XCY", "SWAP"}) {
    for (const auto& axes : {std::pair{'X', 'Z'}, std::pair{'Y', 'X'}, std::pair{'Z', 'Y'}}) {
      const PauliEigenstate initial{{{0}, {axes.first, true}}, {{1}, {axes.second, true}}};
      Noise noise("Depolarizing[CircuitLevel(1)]", {0.0, 0.0, 1});
      FourTwoTwoCodeTestProbe code;
      code.Initialize(
          {{"PairFault", {{{operation, {{0}, {1}}}}}}},
          {{initial, {{{false, {}}, "PairFault"}}}},
          noise,
          false,
          false,
          "StabilizerState");
      CircuitLayout body;
      for (const auto& group : code.GetEncodedCircuit()) {
        const auto layout = ConstructInterleavedCircuit(group);
        body.insert(body.end(), layout.begin(), layout.end());
      }
      Simulator reference("StabilizerState", 2);
      reference().Evolve({CircuitLayout{
          {{std::string("R") + axes.first, {{0}}}},
          {{std::string("R") + axes.second, {{1}}}},
          {{operation, {{0}, {1}}}}}});
      std::vector<std::pair<PauliOperator, double>> observables;
      for (char first : {'I', 'X', 'Y', 'Z'}) {
        for (char second : {'I', 'X', 'Y', 'Z'}) {
          if (first == 'I' && second == 'I') {
            continue;
          }
          PauliOperator observable{false, {}};
          if (first != 'I') {
            observable.second[{0}] = first;
          }
          if (second != 'I') {
            observable.second[{1}] = second;
          }
          observables.emplace_back(observable, reference().PeekPauliExpectation(observable));
        }
      }
      for (std::size_t cycle = 0; cycle < body.size(); ++cycle) {
        for (const auto& [gate, operands] : body[cycle]) {
          const std::size_t arity = (TWO_QUBIT_OPERATIONS.contains(gate) ? 2 : 1);
          for (std::size_t start = 0; start < operands.size(); start += arity) {
            for (std::size_t fault = 1; fault < ((arity == 2) ? 16u : 4u); ++fault) {
              SCOPED_TRACE(
                  operation + " cycle=" + std::to_string(cycle) + " " + gate + " fault=" + std::to_string(fault));
              auto state = code.EncodeState(initial, noise, "StabilizerState");
              state().BeginPostselectedMeasurements({{{4, 0}, 1}, {{5, 0}, 1}, {{4, 1}, 1}, {{5, 1}, 1}});
              for (std::size_t i = 0; i < body.size(); ++i) {
                state().Evolve({CircuitLayout{body[i]}});
                if (i != cycle) {
                  continue;
                }
                InstructionCycle error;
                for (std::size_t j = 0; j < arity; ++j) {
                  const char pauli = "IXYZ"[(fault >> (2 * j)) & 3];
                  if (pauli != 'I') {
                    error[std::string(1, pauli)].push_back(operands[start + j]);
                  }
                }
                state().Evolve({CircuitLayout{error}});
              }
              if (state().EndPostselectedMeasurements() == 0.0 ||
                  code.CheckFourTwoTwoAcceptance(state, initial, noise) == 0.0) {
                continue;
              }
              Decoding decoding({"Native"});
              for (const auto& [observable, expected] : observables) {
                ASSERT_NEAR(
                    code.DecodeObservableExpectations(decoding, state, initial, observable)
                        .at(NATIVE_DECODER_IDENTIFIER),
                    expected,
                    ACCUMULATED_ROUNDING_TOLERANCE);
              }
            }
          }
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Both check axes give unit fidelity for all six clean preparations.
////////////////////////////////////////////////////////////
TEST(RepetitionCodeRun, BothAxesAndAllSixCleanPreparationsHaveUnitFidelity) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  for (const char checkAxis : {'X', 'Z'}) {
    for (const std::size_t distance : {2U, 3U, 5U}) {
      for (const char stateAxis : {'X', 'Y', 'Z'}) {
        for (const bool plusEigen : {true, false}) {
          const std::string encodingIdentifier =
              std::string("RepetitionCode(") + checkAxis + "|" + std::to_string(distance) + ")";
          const std::string circuitIdentifier =
              std::string("Repetition(") + checkAxis + "|" + (plusEigen ? "+" : "-") + stateAxis + ")";
          const std::unordered_map<std::string, CircuitLayout> circuits = {{circuitIdentifier, {{{"I", {{0}}}}}}};
          const PauliEigenstate initialization{{{0}, {stateAxis, plusEigen}}};
          const CircuitConfigurationMap configurations = {
              {initialization, {{PauliOperator{false, {}}, circuitIdentifier}}}};
          Encoding encoding(encodingIdentifier);
          Noise noise("Depolarizing[CodeCapacity]", range);
          encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
          noise.localization().Initialize(encoding, noise);
          Decoding decoding({"Native"});
          const auto result = encoding().Run(noise, decoding);
          ASSERT_TRUE(result.acceptedTrials.contains(NATIVE_DECODER_IDENTIFIER));
          ASSERT_TRUE(result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).contains(circuitIdentifier));
          EXPECT_DOUBLE_EQ(
              result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(circuitIdentifier).at(0).trialExpectation, 1.0);
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Encoded preparations of every prepared state satisfy the checks and logical representatives.
////////////////////////////////////////////////////////////
TEST(RepetitionCodeState, StabilizersAndLogicalRepresentativesMatchEveryPreparedState) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  const std::string circuitIdentifier = "RepetitionRepresentatives";
  const std::unordered_map<std::string, CircuitLayout> circuits = {{circuitIdentifier, {{{"I", {{0}}}}}}};
  const PauliEigenstate configuredInitialization{{{0}, {'Z', true}}};
  const CircuitConfigurationMap configurations = {
      {configuredInitialization, {{PauliOperator{false, {}}, circuitIdentifier}}}};

  for (const char checkAxis : {'X', 'Z'}) {
    const std::string identifier = std::string("RepetitionCode(") + checkAxis + "|3)";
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
        for (const std::pair<QubitCoordinates, QubitCoordinates>& pair :
             {std::pair<QubitCoordinates, QubitCoordinates>{q0, q1},
              std::pair<QubitCoordinates, QubitCoordinates>{q1, q2}}) {
          const char stabilizerAxis = checkAxis;
          EXPECT_DOUBLE_EQ(
              state().PeekPauliExpectation(
                  PauliOperator{false, {{pair.first, stabilizerAxis}, {pair.second, stabilizerAxis}}}),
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
        const double signedExpectation = (logical.first ? -1.0 : 1.0) * state().PeekPauliExpectation(logical);
        EXPECT_DOUBLE_EQ(signedExpectation, plusEigen ? 1.0 : -1.0);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Supported logical gates map reference eigenstates to the expected signed observables.
////////////////////////////////////////////////////////////
TEST(RepetitionCodeGates, SupportedLogicalGatesMatchReferenceEigenstates) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  for (const char checkAxis : {'X', 'Z'}) {
    const std::string encodingIdentifier = std::string("RepetitionCode(") + checkAxis + "|3)";
    for (const std::pair<std::string, PauliOperator>& singleGate :
         {std::pair<std::string, PauliOperator>{"I", PauliOperator{false, {{{0}, 'X'}}}},
          std::pair<std::string, PauliOperator>{"X", PauliOperator{false, {{{0}, 'X'}}}},
          std::pair<std::string, PauliOperator>{"Y", PauliOperator{true, {{{0}, 'X'}}}},
          std::pair<std::string, PauliOperator>{"Z", PauliOperator{true, {{{0}, 'X'}}}},
          std::pair<std::string, PauliOperator>{"S", PauliOperator{false, {{{0}, 'Y'}}}},
          std::pair<std::string, PauliOperator>{"St", PauliOperator{true, {{{0}, 'Y'}}}}}) {
      SCOPED_TRACE(encodingIdentifier + " " + singleGate.first);
      const std::string circuitIdentifier = "RepetitionGate(" + singleGate.first + ")";
      const PauliEigenstate initialization{{{0}, {'X', true}}};
      const std::unordered_map<std::string, CircuitLayout> circuits = {
          {circuitIdentifier, {{{singleGate.first, {{0}}}}}}};
      const CircuitConfigurationMap configurations = {{initialization, {{singleGate.second, circuitIdentifier}}}};
      Encoding encoding(encodingIdentifier);
      Noise noise("Depolarizing[CodeCapacity]", range);
      encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
      noise.localization().Initialize(encoding, noise);
      Decoding decoding({"Native"});
      EXPECT_DOUBLE_EQ(
          encoding()
              .Run(noise, decoding)
              .acceptedTrials.at(NATIVE_DECODER_IDENTIFIER)
              .at(circuitIdentifier)
              .at(0)
              .trialExpectation,
          1.0);
    }

    for (const std::pair<std::string, PauliOperator>& twoQubitGate :
         {std::pair<std::string, PauliOperator>{"CNOT", PauliOperator{false, {{{0}, 'X'}, {{1}, 'X'}}}},
          std::pair<std::string, PauliOperator>{"CX", PauliOperator{false, {{{0}, 'X'}, {{1}, 'X'}}}},
          std::pair<std::string, PauliOperator>{"CZ", PauliOperator{false, {{{0}, 'X'}, {{1}, 'Z'}}}}}) {
      const std::string circuitIdentifier = "RepetitionTwoQubit(" + twoQubitGate.first + ")";
      const PauliEigenstate initialization =
          ((twoQubitGate.first == "CZ") ? PauliEigenstate{{{0}, {'X', true}}, {{1}, {'X', true}}}
                                        : PauliEigenstate{{{0}, {'X', true}}, {{1}, {'Z', true}}});
      const std::unordered_map<std::string, CircuitLayout> circuits = {
          {circuitIdentifier, {{{twoQubitGate.first, {{0}, {1}}}}}}};
      const CircuitConfigurationMap configurations = {{initialization, {{twoQubitGate.second, circuitIdentifier}}}};
      Encoding encoding(encodingIdentifier);
      Noise noise("Depolarizing[CodeCapacity]", range);
      encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
      noise.localization().Initialize(encoding, noise);
      Decoding decoding({"Native"});
      EXPECT_DOUBLE_EQ(
          encoding()
              .Run(noise, decoding)
              .acceptedTrials.at(NATIVE_DECODER_IDENTIFIER)
              .at(circuitIdentifier)
              .at(0)
              .trialExpectation,
          1.0);
    }

    const std::string swapCircuitIdentifier = "RepetitionSwap";
    const PauliEigenstate swapInitialization = {{{0}, {'Z', true}}, {{1}, {'Z', false}}};
    const PauliOperator swapObservable{true, {{{0}, 'Z'}}};
    const std::unordered_map<std::string, CircuitLayout> swapCircuits = {
        {swapCircuitIdentifier, {{{"SWAP", {{0}, {1}}}}}}};
    const CircuitConfigurationMap swapConfigurations = {
        {swapInitialization, {{swapObservable, swapCircuitIdentifier}}}};
    Encoding swapEncoding(encodingIdentifier);
    Noise swapNoise("Depolarizing[CodeCapacity]", range);
    swapEncoding().Initialize(swapCircuits, swapConfigurations, swapNoise, false, false, "StabilizerState");
    swapNoise.localization().Initialize(swapEncoding, swapNoise);
    Decoding swapDecoding({"Native"});
    EXPECT_DOUBLE_EQ(
        swapEncoding()
            .Run(swapNoise, swapDecoding)
            .acceptedTrials.at(NATIVE_DECODER_IDENTIFIER)
            .at(swapCircuitIdentifier)
            .at(0)
            .trialExpectation,
        1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief The native decoder corrects protected faults, breaks ties as specified, and leaves complementary faults
/// exposed.
////////////////////////////////////////////////////////////
TEST(RepetitionCodeNative, DecodesProtectedFaultsWithSpecifiedTieAndExposesComplementaryFaults) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  for (const char checkAxis : {'X', 'Z'}) {
    for (const std::size_t distance : {2U, 3U, 5U}) {
      const char correctionAxis = ((checkAxis == 'Z') ? 'X' : 'Z');
      const std::string encodingIdentifier =
          std::string("RepetitionCode(") + checkAxis + "|" + std::to_string(distance) + ")";
      const std::string circuitIdentifier = "ProtectedFault";
      const PauliEigenstate initialization{{{0}, {'Z', true}}};
      const std::unordered_map<std::string, CircuitLayout> circuits = {{circuitIdentifier, {{{"I", {{0}}}}}}};
      const CircuitConfigurationMap configurations = {
          {initialization, {{PauliOperator{false, {}}, circuitIdentifier}}}};
      Encoding encoding(encodingIdentifier);
      Noise noise("Depolarizing[CodeCapacity]", range);
      encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
      RepetitionCode* code = dynamic_cast<RepetitionCode*>(&encoding());
      ASSERT_NE(code, nullptr);
      Decoding decoding({"Native"});
      for (std::uint16_t dataIndex = 0; dataIndex < distance; ++dataIndex) {
        SCOPED_TRACE(encodingIdentifier + " data " + std::to_string(dataIndex));
        Simulator state = code->EncodeState(initialization, noise, "StabilizerState");
        state().Evolve({CircuitLayout{{{std::string(1, correctionAxis), {{dataIndex, 0}}}}}});
        for (const std::vector<CircuitLayout>& encodedCycle : code->GetEncodedCircuit()) {
          state().Evolve(encodedCycle);
        }
        const PauliOperator logicalZ =
            ((checkAxis == 'Z') ? PauliOperator{false, {{{0, 0}, 'Z'}}} : PauliOperator{false, {{{0, 0}, 'X'}}});
        InstructionCycle measurement;
        for (const auto& [qubit, letter] : logicalZ.second) {
          measurement[SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE.at(letter)].push_back(qubit);
        }
        state().Evolve({CircuitLayout{measurement}});
        const auto registers = code->DecodeLogicalRegisters(decoding, state, PauliOperator{false, {}});
        const int expectedSign = ((distance == 2 && dataIndex == 1) ? -1 : 1);
        EXPECT_EQ(registers.at(NATIVE_DECODER_IDENTIFIER).at({0}), expectedSign);
      }

      const PauliEigenstate xInitialization{{{0}, {'X', true}}};
      Simulator unprotected = code->EncodeState(xInitialization, noise, "StabilizerState");
      const char unprotectedAxis = ((correctionAxis == 'X') ? 'Z' : 'X');
      unprotected().Evolve({CircuitLayout{{{std::string(1, unprotectedAxis), {{0, 0}}}}}});
      for (const std::vector<CircuitLayout>& encodedCycle : code->GetEncodedCircuit()) {
        unprotected().Evolve(encodedCycle);
      }
      PauliOperator logicalX{false, {}};
      for (std::uint16_t dataIndex = 0; dataIndex < distance; ++dataIndex) {
        logicalX.second[{dataIndex, 0}] = ((checkAxis == 'Z') ? 'X' : 'Z');
      }
      InstructionCycle xMeasurement;
      for (const auto& [qubit, letter] : logicalX.second) {
        xMeasurement[SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE.at(letter)].push_back(qubit);
      }
      unprotected().Evolve({CircuitLayout{xMeasurement}});
      EXPECT_EQ(
          code->DecodeLogicalRegisters(decoding, unprotected, PauliOperator{false, {{{0}, 'X'}}})
              .at(NATIVE_DECODER_IDENTIFIER)
              .at({0}),
          -1);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief An even-distance tie selects the lexicographically smallest correction.
////////////////////////////////////////////////////////////
TEST(RepetitionCodeNative, EvenDistanceTieUsesLexicographicallySmallestCorrection) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  for (const char checkAxis : {'X', 'Z'}) {
    SCOPED_TRACE(std::string("check axis ") + checkAxis);
    const std::string circuitIdentifier = "EvenTie";
    const PauliEigenstate initialization{{{0}, {'Z', true}}};
    const std::unordered_map<std::string, CircuitLayout> circuits = {{circuitIdentifier, {{{"I", {{0}}}}}}};
    const CircuitConfigurationMap configurations = {{initialization, {{PauliOperator{false, {}}, circuitIdentifier}}}};
    Encoding encoding(std::string("RepetitionCode(") + checkAxis + "|2)");
    Noise noise("Depolarizing[CodeCapacity]", range);
    encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
    RepetitionCode* code = dynamic_cast<RepetitionCode*>(&encoding());
    ASSERT_NE(code, nullptr);
    Simulator state = code->EncodeState(initialization, noise, "StabilizerState");
    state().Evolve({CircuitLayout{{{(checkAxis == 'Z') ? "X" : "Z", {{1, 0}}}}}});
    for (const std::vector<CircuitLayout>& encodedCycle : code->GetEncodedCircuit()) {
      state().Evolve(encodedCycle);
    }
    state().Evolve({CircuitLayout{{{(checkAxis == 'Z') ? "MZ" : "MX", {{0, 0}}}}}});
    Decoding decoding({"Native"});
    EXPECT_EQ(
        code->DecodeLogicalRegisters(decoding, state, PauliOperator{false, {}}).at(NATIVE_DECODER_IDENTIFIER).at({0}),
        -1);
  }
}

////////////////////////////////////////////////////////////
/// @brief CodeCapacity and GateLevel schedule the expected syndrome measurements, including flag measurements.
////////////////////////////////////////////////////////////
TEST(ErrorCorrectionCodeScheduling, LocalizationSelectsSyndromeRoundsIncludingFlags) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  const std::string circuitIdentifier = "Scheduling";
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const std::unordered_map<std::string, CircuitLayout> circuits = {{circuitIdentifier, {{{"I", {{0}}}}}}};
  const CircuitConfigurationMap configurations = {
      {initialization, {{PauliOperator{false, {{{0}, 'Z'}}}, circuitIdentifier}}}};
  for (const std::pair<std::string, std::size_t>& encodingExpected :
       {std::pair<std::string, std::size_t>{"FourTwoTwoCode", 0},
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

  for (const std::pair<std::string, std::size_t>& encodingExpected :
       {std::pair<std::string, std::size_t>{"FourTwoTwoCode", 8},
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

////////////////////////////////////////////////////////////
/// @brief RepetitionCode rejects gates that change its protected axis; FourTwoTwoCode accepts XCY.
////////////////////////////////////////////////////////////
TEST(ErrorCorrectionCodeOperations, RejectsUnsupportedAxisChangingGates) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const CircuitConfigurationMap configurations = {{initialization, {{PauliOperator{false, {}}, "Unsupported"}}}};
  Noise repetitionNoise("Depolarizing[CodeCapacity]", range);
  for (const std::string operation : {"H", "V", "W", "CY", "XCY"}) {
    SCOPED_TRACE("RepetitionCode " + operation);
    Encoding repetition("RepetitionCode(Z|3)");
    const std::vector<QubitCoordinates> qubits =
        (TWO_QUBIT_OPERATIONS.contains(operation) ? std::vector<QubitCoordinates>{{0}, {1}}
                                                  : std::vector<QubitCoordinates>{{0}});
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
  for (const std::string operation : {"XCY"}) {
    SCOPED_TRACE("FourTwoTwoCode " + operation);
    Encoding fourTwoTwo("FourTwoTwoCode");
    const std::vector<QubitCoordinates> qubits =
        (TWO_QUBIT_OPERATIONS.contains(operation) ? std::vector<QubitCoordinates>{{0}, {1}}
                                                  : std::vector<QubitCoordinates>{{0}});
    EXPECT_NO_THROW(
        fourTwoTwo().Initialize(
            {{"Unsupported", CircuitLayout{{{operation, qubits}}}}},
            configurations,
            fourNoise,
            false,
            false,
            "StabilizerState"));
  }
}

////////////////////////////////////////////////////////////
/// @brief Noiseless physical state preparation and measurement (SPAM) preserves every prepared state and observable.
////////////////////////////////////////////////////////////
TEST(ErrorCorrectionCodeNoisySpam, NoiselessPhysicalSpamPreservesAllPreparedStatesAndObservables) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  for (const std::string& encodingIdentifier :
       {std::string("FourTwoTwoCode"), std::string("RepetitionCode(Z|3)"), std::string("RepetitionCode(X|3)")}) {
    for (const char axis : {'X', 'Y', 'Z'}) {
      for (const bool plusEigen : {true, false}) {
        const std::string stateLabel = std::string(plusEigen ? "+" : "-") + axis;
        SCOPED_TRACE(encodingIdentifier + " " + stateLabel);
        const std::string reset = INITIALIZATION_OPERATIONS.at(stateLabel);
        const std::string measurement = SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE.at(axis);
        for (const bool useObservable : {false, true}) {
          const std::string circuitIdentifier =
              "NoisySpam(" + stateLabel + (useObservable ? "|Observable)" : "|Fidelity)");
          const PauliEigenstate initialization{{{0}, {axis, plusEigen}}};
          const PauliOperator observable =
              (useObservable ? PauliOperator{!plusEigen, {{{0}, axis}}} : PauliOperator{false, {}});
          const std::unordered_map<std::string, CircuitLayout> circuits = {
              {circuitIdentifier, {{{reset, {{0}}}}, {{"I", {{0}}}}, {{measurement, {{0}}}}}}};
          const CircuitConfigurationMap configurations = {{initialization, {{observable, circuitIdentifier}}}};
          Encoding encoding(encodingIdentifier);
          Noise noise("Depolarizing[CodeCapacity]", range);
          encoding().Initialize(circuits, configurations, noise, true, true, "StabilizerState");
          noise.localization().Initialize(encoding, noise);
          Decoding decoding({"Native"});
          EXPECT_DOUBLE_EQ(
              encoding()
                  .Run(noise, decoding)
                  .acceptedTrials.at(NATIVE_DECODER_IDENTIFIER)
                  .at(circuitIdentifier)
                  .at(0)
                  .trialExpectation,
              1.0);
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A retried run stores its accepted attempt and each rejected configuration.
////////////////////////////////////////////////////////////
TEST(ErrorCorrectionRetry, StoresAcceptedAttemptAndRejectedConfigurations) {
  const std::tuple<double, double, std::size_t> range = {0.0, 0.0, 1};
  FourTwoTwoCodeTestProbe probe;
  Noise noise("Depolarizing[CodeCapacity]", range);
  const std::string circuitIdentifier = "RetryProbe";
  const std::unordered_map<std::string, CircuitLayout> circuits = {{circuitIdentifier, {{{"I", {{0}}}}}}};
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const CircuitConfigurationMap configurations = {{initialization, {{PauliOperator{false, {}}, circuitIdentifier}}}};
  probe.Initialize(circuits, configurations, noise, false, false, "StabilizerState");
  probe.ForceRejectedAttempts(3);
  Decoding decoding({"Native"});
  const auto result = probe.Run(noise, decoding);
  ASSERT_TRUE(result.acceptedTrials.contains(NATIVE_DECODER_IDENTIFIER));
  ASSERT_TRUE(result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).contains(circuitIdentifier));
  ASSERT_TRUE(result.rejectedConfigurations.contains(NATIVE_DECODER_IDENTIFIER));
  ASSERT_TRUE(result.rejectedConfigurations.at(NATIVE_DECODER_IDENTIFIER).contains(circuitIdentifier));
  EXPECT_EQ(result.rejectedConfigurations.at(NATIVE_DECODER_IDENTIFIER).at(circuitIdentifier).size(), 3u);
  EXPECT_EQ(
      result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(circuitIdentifier).at(0).trialFaultConfiguration.size(),
      1);
  EXPECT_EQ(probe.GetTotalAttemptCount(), 4);
  EXPECT_DOUBLE_EQ(
      result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(circuitIdentifier).at(0).trialExpectation, 1.0);
}

////////////////////////////////////////////////////////////
/// @brief Rejections affect only their initialization and retain every completed result.
////////////////////////////////////////////////////////////
TEST(ErrorCorrectionRetry, SharedPassesRetainAllInitializationOutcomes) {
  FourTwoTwoCodeTestProbe probe;
  Noise noise("Depolarizing[CodeCapacity]", {0.0, 0.0, 1});
  const PauliEigenstate first{{{0}, {'Z', true}}};
  const PauliEigenstate second{{{0}, {'X', true}}};
  const CircuitLayout layout = {{{"I", {{0}}}}};
  const std::unordered_map<std::string, CircuitLayout> circuits = {{"First", layout}, {"Second", layout}};
  const CircuitConfigurationMap configurations = {
      {first, {{{false, {{{0}, 'Z'}}}, "First"}}}, {second, {{{false, {{{0}, 'X'}}}, "Second"}}}};
  probe.Initialize(circuits, configurations, noise, false, false, "StabilizerState");
  probe.SetRejectionsPerInitialization(2);
  Decoding decoding({"Native"});
  const auto result = probe.Run(noise, decoding);
  ASSERT_EQ(result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).size(), 2u);
  EXPECT_EQ(probe.GetAttemptCount(first), 3u);
  EXPECT_EQ(probe.GetAttemptCount(second), 3u);
  for (const std::string id : {"First", "Second"}) {
    EXPECT_DOUBLE_EQ(result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(id).at(0).trialExpectation, 1.0);
    EXPECT_DOUBLE_EQ(
        result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at(id).at(0).configurationAcceptanceProbability, 1.0);
    EXPECT_EQ(result.rejectedConfigurations.at(NATIVE_DECODER_IDENTIFIER).at(id).size(), 2u);
  }
}

////////////////////////////////////////////////////////////
/// @brief Earlier acceptances accumulate while shared proposals continue for remaining states.
////////////////////////////////////////////////////////////
TEST(ErrorCorrectionRetry, SharedProposalsRetainExtraAcceptances) {
  for (const std::string backend : {"StabilizerState", "FrameFactoredStateVector"}) {
    for (const bool reverse : {false, true}) {
      SCOPED_TRACE(backend + (reverse ? " reversed" : " forward"));
      FourTwoTwoCodeTestProbe probe;
      Noise noise("Depolarizing[CodeCapacity]", {0.0, 0.0, 1});
      const PauliEigenstate a{{{0}, {'Z', true}}}, b{{{0}, {'X', true}}}, c{{{0}, {'Y', true}}};
      const CircuitLayout layout = {{{"I", {{0}}}}};
      CircuitConfigurationMap configurations;
      const std::vector<PauliEigenstate> order = (reverse ? std::vector{c, b, a} : std::vector{a, b, c});
      for (const auto& init : order) {
        const std::string id(1, init.at({0}).first);
        configurations[init] = {{{false, {}}, id}, {{false, {{{0}, init.at({0}).first}}}, id + "Readout"}};
      }
      probe.Initialize(
          {{"Z", layout},
           {"X", layout},
           {"Y", layout},
           {"ZReadout", layout},
           {"XReadout", layout},
           {"YReadout", layout}},
          configurations,
          noise,
          false,
          false,
          backend);
      probe.SetRejectionsForInitialization(a, 1);
      probe.SetRejectionsForInitialization(b, 2);
      probe.SetRejectionsForInitialization(c, 3);
      Decoding decoding({"Native"});
      const auto result = probe.Run(noise, decoding, backend);
      ASSERT_EQ(result.proposalSeeds.size(), 4U);
      for (const auto& [id, rejects] : std::map<std::string, std::size_t>{{"Z", 1}, {"X", 2}, {"Y", 3}}) {
        const auto& accepted = result.acceptedTrials.at("NATIVE").at(id);
        const auto& rejected = result.rejectedConfigurations.at("NATIVE").at(id);
        ASSERT_EQ(accepted.size(), 4 - rejects);
        ASSERT_EQ(rejected.size(), rejects);
        for (std::size_t i = 0; i < rejects; ++i) {
          EXPECT_EQ(rejected[i].randomSeed, result.proposalSeeds[i].at(id));
        }
        for (std::size_t i = rejects; i < 4; ++i) {
          EXPECT_EQ(accepted[i - rejects].randomSeed, result.proposalSeeds[i].at(id));
          EXPECT_EQ(result.proposalSeeds[i].at(id), result.proposalSeeds[i].at(id + "Readout"));
          EXPECT_DOUBLE_EQ(accepted[i - rejects].trialWeight, 1.0);
          EXPECT_DOUBLE_EQ(accepted[i - rejects].trialExpectation, 1.0);
        }
      }
      EXPECT_EQ(probe.GetAttemptFaults(a), probe.GetAttemptFaults(b));
      EXPECT_EQ(probe.GetAttemptFaults(b), probe.GetAttemptFaults(c));
    }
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
  const CircuitConfigurationMap configurations = {{initialization, {{{false, {}}, "Probability"}}}};
  probe.Initialize(circuits, configurations, noise, false, false, "StabilizerState");
  Decoding decoding({"Native"});
  probe.SetAcceptanceProbability(0.25);
  std::size_t rejected = 0;
  constexpr std::size_t accepted = 400;
  for (std::size_t sample = 0; sample < accepted; ++sample) {
    const auto result = probe.Run(noise, decoding);
    const auto& trial = result.acceptedTrials.at(NATIVE_DECODER_IDENTIFIER).at("Probability").at(0);
    EXPECT_DOUBLE_EQ(trial.configurationAcceptanceProbability, 0.25);
    EXPECT_DOUBLE_EQ(trial.trialExpectation, 1.0);
    if (!result.rejectedConfigurations.empty()) {
      rejected += result.rejectedConfigurations.at(NATIVE_DECODER_IDENTIFIER).at("Probability").size();
    }
  }
  EXPECT_EQ(probe.GetAttemptCount(initialization), accepted + rejected);
  EXPECT_NEAR(1.0 * accepted / (accepted + rejected), 0.25, SAMPLED_ACCEPTANCE_FRACTION_TOLERANCE);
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
  const std::unordered_map<std::string, CircuitLayout> circuits = {{circuitIdentifier, {{{"I", {{0}}}}}}};
  const CircuitConfigurationMap configurations = {{initialization, {{PauliOperator{false, {}}, circuitIdentifier}}}};
  probe.Initialize(circuits, configurations, noise, false, false, "StabilizerState");

  Simulator clean = probe.EncodeState(initialization, noise, "StabilizerState");
  EXPECT_DOUBLE_EQ(probe.CheckFourTwoTwoAcceptance(clean, initialization, noise), 1.0);

  Simulator negativeZCheck = probe.EncodeState(initialization, noise, "StabilizerState");
  negativeZCheck().Evolve({CircuitLayout{{{"X", {{0, 0}}}}}});
  EXPECT_DOUBLE_EQ(probe.CheckFourTwoTwoAcceptance(negativeZCheck, initialization, noise), 0.0);

  Simulator negativeXCheck = probe.EncodeState(initialization, noise, "StabilizerState");
  negativeXCheck().Evolve({CircuitLayout{{{"Z", {{0, 0}}}}}});
  EXPECT_DOUBLE_EQ(probe.CheckFourTwoTwoAcceptance(negativeXCheck, initialization, noise), 0.0);

  Simulator logicalDataFlip = probe.EncodeState(initialization, noise, "StabilizerState");
  logicalDataFlip().Evolve({CircuitLayout{{{"X", {{0, 0}, {1, 0}}}}}});
  EXPECT_DOUBLE_EQ(probe.CheckFourTwoTwoAcceptance(logicalDataFlip, initialization, noise), 1.0);
}

////////////////////////////////////////////////////////////
/// @brief A coherent detectable component has probability one half and projects onto the code space.
////////////////////////////////////////////////////////////
TEST(FourTwoTwoCodeAcceptance, ConditionsRandomClosingChecksAcrossBackends) {
  for (const std::string backend : {"StabilizerState", "StateVector", "DensityMatrix"}) {
    SCOPED_TRACE(backend);
    FourTwoTwoCodeTestProbe probe;
    Noise noise("Depolarizing[CodeCapacity]", {0.0, 0.0, 1});
    const PauliEigenstate initialization{{{0}, {'Z', true}}};
    const std::unordered_map<std::string, CircuitLayout> circuits = {{"Closing", {{{"I", {{0}}}}}}};
    const CircuitConfigurationMap configurations = {{initialization, {{{false, {}}, "Closing"}}}};
    probe.Initialize(circuits, configurations, noise, false, false, backend);
    Simulator state = probe.EncodeState(initialization, noise, backend);
    state().Evolve({CircuitLayout{{{"S", {{0, 0}}}}}});
    EXPECT_NEAR(probe.CheckFourTwoTwoAcceptance(state, initialization, noise), 0.5, ROUNDING_TOLERANCE);
    for (const char axis : {'X', 'Z'}) {
      const PauliOperator stabilizer{false, {{{0, 0}, axis}, {{1, 0}, axis}, {{2, 0}, axis}, {{3, 0}, axis}}};
      EXPECT_NEAR(state().PeekPauliExpectation(stabilizer), 1.0, ROUNDING_TOLERANCE);
    }
    state().BeginPostselectedMeasurements({});
    EXPECT_DOUBLE_EQ(state().EndPostselectedMeasurements(), 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Minimum-weight perfect matching (MWPM) fault outcomes are built for both check axes.
////////////////////////////////////////////////////////////
TEST(RepetitionCodeMwpm, BuildsFaultOutcomesForBothCheckAxes) {
  const std::tuple<double, double, std::size_t> range = {1e-5, 1e-3, 3};
  for (const char checkAxis : {'X', 'Z'}) {
    SCOPED_TRACE(std::string("check axis ") + checkAxis);
    const std::string encodingIdentifier = std::string("RepetitionCode(") + checkAxis + "|3)";
    const std::string circuitIdentifier = "Memory(+Z)";
    const std::unordered_map<std::string, CircuitLayout> circuits = {{circuitIdentifier, {{{"I", {{0, 0}}}}}}};
    const PauliEigenstate initialization;
    const PauliOperator observable{false, {{{0, 0}, 'Z'}}};
    const CircuitConfigurationMap configurations = {{initialization, {{observable, circuitIdentifier}}}};
    Encoding encoding(encodingIdentifier);
    Noise noise("Depolarizing[CodeCapacity]", range);
    encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    EXPECT_NO_THROW({
      const std::vector<FaultEvent>& outcomes = encoding().GetFaultOutcomes(noise, circuitIdentifier);
      EXPECT_FALSE(outcomes.empty());
      const DetectorFamily expectedFamily = ((checkAxis == 'X') ? DetectorFamily::X_CHECK : DetectorFamily::Z_CHECK);
      bool foundExpectedFamily = false;
      for (const FaultEvent& event : outcomes) {
        for (const FaultOutcome& outcome : event.outcomes) {
          for (const Detector& detector : outcome.detectors) {
            foundExpectedFamily = (foundExpectedFamily || detector.family == expectedFamily);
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
/// @brief Biased noise leaves only its own error sector on repetition codes, through every CNOT.
///
/// X-only noise on Z checks and Z-only noise on X checks reach the code only as X or Z errors respectively,
/// at gate level 0 (single-qubit channels after each gate) and 1 (two-qubit channels on each CNOT); unbiased
/// noise keeps both sectors, so the repetition code corrects nothing for it.
////////////////////////////////////////////////////////////
TEST(RepetitionCodeMwpm, RelevantErrorTypesFollowBiasThroughCnots) {
  const std::tuple<double, double, std::size_t> range = {1e-5, 1e-3, 3};
  const std::string circuitIdentifier = "Memory(+Z)";
  const std::unordered_map<std::string, CircuitLayout> circuits = {{circuitIdentifier, {{{"I", {{0, 0}}}}}}};
  const PauliEigenstate initialization;
  const PauliOperator observable{false, {{{0, 0}, 'Z'}}};
  const CircuitConfigurationMap configurations = {{initialization, {{observable, circuitIdentifier}}}};
  for (const auto& [encodingIdentifier, noiseIdentifier, expected] :
       std::vector<std::tuple<std::string, std::string, std::set<char>>>{
           {"RepetitionCode(Z|5)", "Depolarizing(X:1|Y:0|Z:0)[GateLevel(0)]", {'X'}},
           {"RepetitionCode(Z|5)", "Depolarizing(X:1|Y:0|Z:0)[GateLevel(1)]", {'X'}},
           {"RepetitionCode(Z|5)", "Unitary(X)[GateLevel(1)]", {'X'}},
           {"RepetitionCode(X|5)", "Depolarizing(X:0|Y:0|Z:1)[GateLevel(1)]", {'Z'}},
           {"RepetitionCode(X|5)", "Unitary(Z)[GateLevel(0)]", {'Z'}},
           {"RepetitionCode(Z|5)", "Depolarizing[GateLevel(1)]", {'X', 'Z'}}}) {
    SCOPED_TRACE(encodingIdentifier + " " + noiseIdentifier);
    Encoding encoding(encodingIdentifier);
    Noise noise(noiseIdentifier, range);
    encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    EXPECT_EQ(encoding().GetRelevantErrorTypes(noise, circuitIdentifier), expected);
  }
}

////////////////////////////////////////////////////////////
/// @brief X checks are measured without rotating the data, so both check axes have the same noisy locations.
///
/// The X-check round prepares each ancilla in |+>, applies CNOTs from the ancilla to the data and reads it out in X;
/// no Hadamard acts on the data, so gate-level noise sees the mirror image of the Z-check round.
////////////////////////////////////////////////////////////
TEST(RepetitionCodeMwpm, XCheckRoundsMirrorZCheckLocations) {
  const std::tuple<double, double, std::size_t> range = {1e-5, 1e-3, 3};
  const std::string circuitIdentifier = "Memory(+Z)";
  const std::unordered_map<std::string, CircuitLayout> circuits = {{circuitIdentifier, {{{"I", {{0, 0}}}}}}};
  const PauliEigenstate initialization;
  const PauliOperator observable{false, {{{0, 0}, 'Z'}}};
  const CircuitConfigurationMap configurations = {{initialization, {{observable, circuitIdentifier}}}};
  std::map<char, std::map<std::string, std::size_t>> operationCounts;
  for (const char checkAxis : {'X', 'Z'}) {
    Encoding encoding(std::string("RepetitionCode(") + checkAxis + "|5)");
    Noise noise("Depolarizing[GateLevel(1)]", range);
    encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    for (const auto& [location, channelIndex] : noise.localization().GetEncodedLocalizedSchedule()) {
      ++operationCounts[checkAxis][location.operationType + "/" + std::to_string(location.qubits.size())];
    }
  }
  EXPECT_FALSE(operationCounts['X'].contains("H/1"));
  EXPECT_EQ(operationCounts['X'], operationCounts['Z']);
}

////////////////////////////////////////////////////////////
/// @brief Fault extraction uses a stabilizer reference even when the code was initialized with StateVector.
////////////////////////////////////////////////////////////
TEST(RepetitionCodeMwpm, StateVectorInitializationUsesStabilizerFaultOutcomeReference) {
  const std::tuple<double, double, std::size_t> range = {1e-3, 1e-3, 1};
  const std::string circuitIdentifier = "StateVectorFaultOutcomeReference";
  const std::unordered_map<std::string, CircuitLayout> circuits = {{circuitIdentifier, {{{"I", {{0, 0}}}}}}};
  const PauliEigenstate initialization;
  const PauliOperator observable{false, {{{0, 0}, 'Z'}}};
  const CircuitConfigurationMap configurations = {{initialization, {{observable, circuitIdentifier}}}};
  Encoding encoding("RepetitionCode(X|2)");
  Noise noise("AmplitudeDamping[CodeCapacity]", range);
  encoding().Initialize(circuits, configurations, noise, false, false, "StateVector");
  noise.localization().Initialize(encoding, noise);

  EXPECT_NO_THROW({
    const std::vector<FaultEvent>& outcomes = encoding().GetFaultOutcomes(noise, circuitIdentifier);
    EXPECT_FALSE(outcomes.empty());
  });
}

////////////////////////////////////////////////////////////
/// @brief FourTwoTwo fault outcomes retain distinct X-check and Z-check detector families.
////////////////////////////////////////////////////////////
TEST(FourTwoTwoCodeFaultOutcomes, DistinguishesXAndZCheckDetectorFamilies) {
  const std::tuple<double, double, std::size_t> range = {1e-3, 1e-3, 1};
  const std::string circuitIdentifier = "Memory(+Z)";
  const std::unordered_map<std::string, CircuitLayout> circuits = {{circuitIdentifier, {{{"I", {{0}}}}}}};
  const PauliEigenstate initialization;
  const PauliOperator observable{false, {{{0}, 'Z'}}};
  const CircuitConfigurationMap configurations = {{initialization, {{observable, circuitIdentifier}}}};
  Encoding encoding("FourTwoTwoCode");
  Noise noise("Depolarizing[GateLevel(1)]", range);
  encoding().Initialize(circuits, configurations, noise, false, false, "StabilizerState");
  noise.localization().Initialize(encoding, noise);

  const std::vector<FaultEvent>& outcomes = encoding().GetFaultOutcomes(noise, circuitIdentifier);
  bool foundXCheck = false;
  bool foundZCheck = false;
  for (const FaultEvent& event : outcomes) {
    for (const FaultOutcome& outcome : event.outcomes) {
      for (const Detector& detector : outcome.detectors) {
        foundXCheck = (foundXCheck || detector.family == DetectorFamily::X_CHECK);
        foundZCheck = (foundZCheck || detector.family == DetectorFamily::Z_CHECK);
      }
    }
  }
  EXPECT_TRUE(foundXCheck);
  EXPECT_TRUE(foundZCheck);
}
